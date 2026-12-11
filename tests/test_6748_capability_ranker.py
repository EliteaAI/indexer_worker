"""#6748 - the ranking callable in the run configuration (embedding-ranking ADR, decisions 2, 7 and 8).

Exercised against a fake worker bus and a fake embedding client, so what the run sends Main, what it embeds and
what the SDK may see are checked as the contract of ``restricted_rank_discovered_capabilities``.

Run: cd tests && PYTHONPATH=.. python -m pytest -q test_6748_capability_ranker.py
"""
import copy
import hashlib
import pickle
import struct
import threading
import time
import types

import pytest

import test_6677_evaluation_attribution  # noqa: F401  pylint: disable=W0611  # the shared SDK stubs, also run alone
from test_6748_capability_fetcher import CONTEXT_REF, MESSAGE_ID, REGISTRY, TICKET, run_kwargs
from utils import capability_fetcher, capability_ranker
from utils.context_guard import PREDICT_RUN_ID_KWARGS_KEY

MODEL = "global.openai.text-embedding-3-small"
MARKER = {"mode": "embeddings", "model": MODEL, "wait_ms": 400, "floor": 0.286, "embed_request_early": True}
REQUEST = "Tell everybody what shipped in this version."
SCORES = [["agent:42", 0.71], ["toolkit:135", 0.2]]


def hashed(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Bus:
    """The run's ``RunRpcNode`` with Main's ranking handler behind it: scores for every query that has a vector, and
    kept scores for the hashes it was told about."""

    def __init__(self, kept=None, reply=None):
        self.requests, self.timeouts, self.kept, self.reply = [], [], kept or {}, reply

    def proxy(self, timeout_s):
        self.timeouts.append(timeout_s)
        return types.SimpleNamespace(restricted_rank_discovered_capabilities=self.rank)

    def rank(self, **request):
        self.requests.append(request)
        if isinstance(self.reply, BaseException):
            raise self.reply
        if self.reply is not None:
            return self.reply
        return {"ok": True, "results": [
            {"hash": query["hash"], "scores": SCORES if "vector" in query else self.kept.get(query["hash"])}
            for query in request["queries"]]}


class Client:
    """The SDK client as the ranker uses it: an embedding object per model, every text it embedded recorded."""

    def __init__(self, failure=None, gate=None):
        self.models, self.settings, self.embedded, self.failure, self.gate = [], [], [], failure, gate

    def get_embeddings(self, model, **overrides):
        self.models.append(model)
        self.settings.append(overrides)
        return types.SimpleNamespace(embed_documents=self.embed)

    def embed(self, texts):
        if self.gate is not None:
            self.gate.wait(5)
        self.embedded.append(list(texts))
        if self.failure:
            raise self.failure
        return [[0.6, 0.8, 0.0] for _ in texts]


def configured(bus, client, marker=MARKER, **kwargs):
    payload = run_kwargs(**kwargs)
    payload["project_capabilities"] = {**REGISTRY, **({"ranking": marker} if marker else {})}
    payload.setdefault("user_input", REQUEST)
    return capability_fetcher.capability_configuration(
        payload, bus, {"context_ref": CONTEXT_REF}, task_name="indexer_predict_agent", project_id=2,
        message_id=MESSAGE_ID, client=client)


def ranker_of(bus, client, **kwargs):
    return configured(bus, client, **kwargs)["capability_ranker"]


class TestConfiguration:
    def test_a_marked_registry_gets_a_ranker_that_already_scores_the_request(self):
        bus, client = Bus(), Client()

        ranker = ranker_of(bus, client)

        assert ranker([REQUEST]) == [{"agent:42": 0.71, "toolkit:135": 0.2}]
        assert client.embedded == [[REQUEST]] and len(bus.requests) == 1

    @pytest.mark.parametrize("marker", [
        None, {}, {"mode": "keywords", "model": MODEL, "wait_ms": 400}, {"mode": "embeddings", "wait_ms": 400},
        {"mode": "embeddings", "model": MODEL}, {"mode": "embeddings", "model": MODEL, "wait_ms": True}, "embeddings",
    ], ids=["no marker", "empty", "keywords", "no model", "no wait", "wait a flag", "text"])
    def test_a_registry_main_did_not_mark_gets_no_ranker_and_embeds_nothing(self, marker):
        client = Client()

        assert "capability_ranker" not in configured(Bus(), client, marker=marker)
        assert client.models == []

    def test_a_task_that_hands_over_no_client_gets_no_ranker(self):
        payload = {**run_kwargs(), "project_capabilities": {**REGISTRY, "ranking": MARKER}}

        configuration = capability_fetcher.capability_configuration(
            payload, Bus(), {"context_ref": CONTEXT_REF}, task_name="indexer_agent", project_id=2,
            message_id=MESSAGE_ID)

        assert sorted(configuration) == ["capability_fetcher", "project_capabilities"]

    def test_the_query_is_embedded_once_with_the_models_own_name_a_short_limit_and_no_retry(self):
        client = Client()

        ranker_of(Bus(), client)([REQUEST])

        assert client.models == [MODEL]
        assert client.settings == [{"request_timeout": capability_ranker.EMBED_TIMEOUT_S, "max_retries": 0,
                                    "check_embedding_ctx_length": False}]

    def test_the_ranker_is_shared_by_reference_and_never_pickled_or_shown(self):
        ranker = ranker_of(Bus(), Client())

        assert copy.deepcopy({"ranker": ranker})["ranker"] is ranker and copy.copy(ranker) is ranker
        assert repr(ranker) == "CapabilityRanker()"
        with pytest.raises(TypeError):
            pickle.dumps(ranker)


class TestRequestToMain:
    def test_main_gets_the_run_as_it_dispatched_it_a_hash_and_a_packed_vector_and_never_the_text(self):
        bus = Bus()

        ranker_of(bus, Client())([REQUEST])

        [request] = bus.requests
        [query] = request.pop("queries")
        assert request == {
            "project_id": 2, "context_ref": CONTEXT_REF, "message_id": MESSAGE_ID,
            "execution_generation": run_kwargs()["execution_generation"],
            "caller": {"kind": "indexer_worker", "task_name": "indexer_predict_agent",
                       "run_id": run_kwargs()[PREDICT_RUN_ID_KWARGS_KEY]}}
        assert query["hash"] == hashed(REQUEST)
        assert struct.unpack("<3f", query["vector"]) == pytest.approx((0.6, 0.8, 0.0))
        assert REQUEST not in repr(bus.requests) and bus.timeouts == [capability_ranker.RANK_TIMEOUT_S]

    def test_outside_enforce_the_run_presents_its_ticket(self):
        bus, client = Bus(), Client()
        payload = {**run_kwargs(), "project_capabilities": {**REGISTRY, "ranking": MARKER}, "user_input": REQUEST,
                   capability_fetcher.TICKET_KWARG: TICKET}
        marker = capability_fetcher.begin_capability_ticket(payload)
        try:
            ranker = capability_fetcher.capability_configuration(
                payload, bus, None, task_name="indexer_predict_agent", project_id=2, message_id=MESSAGE_ID,
                client=client)["capability_ranker"]
            ranker([REQUEST])
        finally:
            capability_fetcher.end_capability_ticket(marker)

        assert bus.requests[0]["capability_ticket"] == TICKET and "context_ref" not in bus.requests[0]

    def test_a_run_with_neither_a_context_nor_a_ticket_asks_nothing_and_ranks_by_keywords(self):
        bus, client = Bus(), Client()
        payload = {**run_kwargs(), "project_capabilities": {**REGISTRY, "ranking": MARKER}, "user_input": REQUEST}

        configuration = capability_fetcher.capability_configuration(
            payload, bus, None, task_name="indexer_predict_agent", project_id=2, message_id=MESSAGE_ID,
            client=client)

        assert "capability_ranker" not in configuration
        assert client.models == [] and client.embedded == [] and bus.requests == []


class TestSearchQueries:
    def test_several_texts_are_embedded_together_and_ranked_in_one_request(self):
        bus, client = Bus(), Client()
        ranker = ranker_of(bus, client, user_input="")

        answers = ranker(["announce", "weekly summary"])

        assert answers == [{"agent:42": 0.71, "toolkit:135": 0.2}] * 2
        assert client.embedded == [["announce", "weekly summary"]]
        assert [query["hash"] for query in bus.requests[0]["queries"]] == [hashed("announce"), hashed("weekly summary")]

    def test_more_texts_than_one_request_takes_are_not_asked(self):
        ranker = ranker_of(Bus(), Client(), user_input="")

        assert len(ranker([f"query {n}" for n in range(6)])) == capability_ranker.MAX_TEXTS_PER_CALL

    @pytest.mark.parametrize("texts", [None, "one text", 7])
    def test_anything_but_a_list_of_texts_is_answered_with_nothing(self, texts):
        client = Client()

        assert ranker_of(Bus(), client, user_input="")(texts) == [] and client.embedded == []


class TestFallback:
    @pytest.mark.parametrize("bus, client", [
        (Bus(), Client(failure=TimeoutError("the gateway did not answer"))),
        (Bus(reply=TimeoutError("main did not answer")), Client()),
        (Bus(reply={"ok": False, "error": "not_available"}), Client()),
        (Bus(reply={"ok": True, "results": "scores"}), Client()),
        (Bus(reply={"ok": True, "results": [{"hash": hashed(REQUEST), "scores": None}]}), Client()),
        (Bus(reply=None, kept={}), Client(failure=ValueError("the budget for shared models has been reached"))),
    ], ids=["embedding fails", "main raises", "main refuses", "malformed results", "no scores", "budget refused"])
    def test_whatever_fails_the_text_is_ranked_by_keywords_and_nothing_raises(self, bus, client):
        assert ranker_of(bus, client)([REQUEST]) == [None]

    def test_a_score_that_is_not_a_number_for_a_reference_is_dropped(self):
        bus = Bus(reply={"ok": True, "results": [{"hash": hashed(REQUEST), "scores": [
            ["agent:42", 0.7], ["agent:43", "high"], [44, 0.9], ["agent:45", True], ["agent:46"]]}]})

        assert ranker_of(bus, Client())([REQUEST]) == [{"agent:42": 0.7}]

    def test_the_run_waits_for_the_request_no_longer_than_mains_allowance(self):
        gate = threading.Event()
        ranker = ranker_of(Bus(), Client(gate=gate), marker={**MARKER, "wait_ms": 50})
        asked_at = time.monotonic()

        try:
            assert ranker([REQUEST]) == [None]
            assert time.monotonic() - asked_at < 1
        finally:
            gate.set()

    def test_a_failure_is_logged_by_its_type_and_never_with_the_text(self, monkeypatch):
        logged = []
        monkeypatch.setattr(capability_ranker, "log", types.SimpleNamespace(
            warning=lambda *args: logged.append(args), debug=lambda *args: None))

        ranker_of(Bus(), Client(failure=RuntimeError(f"cannot embed: {REQUEST}")))([REQUEST])

        assert logged == [("[Capabilities] No similarity scores for %d text(s) (%s)", 1, "RuntimeError")]


class TestGuardrail:
    def test_a_text_is_embedded_as_the_guardrail_redacts_it(self, monkeypatch):
        monkeypatch.setattr(capability_ranker, "redact_span_text", lambda text: text.replace("s3cret", "[REDACTED]"))
        bus, client = Bus(), Client()

        answers = ranker_of(bus, client, user_input="deploy with s3cret")(["deploy with s3cret"])

        assert client.embedded == [["deploy with [REDACTED]"]] and answers == [{"agent:42": 0.71, "toolkit:135": 0.2}]
        assert bus.requests[0]["queries"][0]["hash"] == hashed("deploy with [REDACTED]")

    def test_a_text_the_guardrail_cannot_inspect_is_never_embedded(self, monkeypatch):
        monkeypatch.setattr(capability_ranker, "redact_span_text", lambda text: None)
        bus, client = Bus(), Client()

        assert ranker_of(bus, client)([REQUEST, "a search"]) == [None, None]
        assert client.embedded == [] and bus.requests == []

    @pytest.mark.parametrize("user_input", [None, "", "   ", [], [{"type": "image_url", "image_url": {"url": "x"}}]])
    def test_nothing_is_started_for_a_request_without_text(self, user_input):
        client = Client()

        configured(Bus(), client, user_input=user_input)

        assert client.embedded == []


class TestResume:
    @pytest.mark.parametrize("flag", ["hitl_resume", "mcp_auth_resume", "should_continue"])
    def test_a_resumed_run_uses_the_scores_main_kept_and_embeds_nothing(self, flag):
        bus, client = Bus(kept={hashed(REQUEST): SCORES}), Client()

        answers = ranker_of(bus, client, **{flag: True})([REQUEST])

        assert answers == [{"agent:42": 0.71, "toolkit:135": 0.2}] and client.embedded == []
        assert bus.requests[0]["queries"] == [{"hash": hashed(REQUEST)}]

    @pytest.mark.parametrize("flag", ["hitl_resume", "mcp_auth_resume", "should_continue"])
    def test_a_resumed_run_embeds_nothing_before_the_sdk_asks(self, flag):
        bus, client = Bus(kept={hashed(REQUEST): SCORES}), Client()

        ranker = ranker_of(bus, client, user_input="approve", **{flag: True})
        answers = ranker([REQUEST])

        assert client.models == [MODEL] and client.embedded == [] and answers == [{"agent:42": 0.71, "toolkit:135": 0.2}]

    def test_a_resumed_run_embeds_only_what_main_did_not_keep(self):
        bus, client = Bus(kept={hashed("announce"): SCORES}), Client()
        ranker = ranker_of(bus, client, hitl_resume=True, user_input="")

        answers = ranker(["announce", "weekly summary"])

        assert client.embedded == [["weekly summary"]] and answers == [{"agent:42": 0.71, "toolkit:135": 0.2}] * 2
        assert [list(query) for query in bus.requests[1]["queries"]] == [["hash", "vector"]]

    def test_a_first_run_does_not_ask_for_kept_scores(self):
        bus = Bus()

        ranker_of(bus, Client())([REQUEST])

        assert all("vector" in query for request in bus.requests for query in request["queries"])


class TestUsage:
    def test_the_run_reports_how_many_texts_were_scored_and_how_many_fell_back(self, monkeypatch):
        monkeypatch.setattr(capability_ranker, "redact_span_text", lambda text: None if "uninspectable" in text else text)
        reported = []
        ranker = ranker_of(Bus(), Client(), user_input="")
        ranker.on_ranked = lambda scored, unscored: reported.append((scored, unscored))

        ranker(["announce", "uninspectable text"])
        ranker([])

        assert reported == [(1, 1)]

    def test_a_failing_recorder_never_reaches_the_sdk(self):
        ranker = ranker_of(Bus(), Client())
        ranker.on_ranked = lambda scored, unscored: (_ for _ in ()).throw(RuntimeError("usage database is down"))

        assert ranker([REQUEST]) == [{"agent:42": 0.71, "toolkit:135": 0.2}]


class TestChatInput:
    """A chat sends its message as a list of content blocks; the SDK ranks the text it makes of them."""

    @pytest.mark.parametrize("user_input, ranked_text", [
        ([{"type": "text", "text": "Tell everybody"}, {"type": "text", "text": "what shipped"}],
         "Tell everybody. what shipped"),
        (["Tell everybody", {"type": "text", "text": "what shipped"}], "Tell everybody. what shipped"),
        ([{"type": "text", "text": "Describe this"}, {"type": "image_url", "image_url": {"url": "x"}},
          {"type": "text", "text": "picture"}], "Describe this picture"),
    ], ids=["text blocks", "a plain string among blocks", "with an image"])
    def test_the_request_is_embedded_early_under_the_text_the_sdk_asks_for(self, user_input, ranked_text):
        bus, client = Bus(), Client()

        ranker = ranker_of(bus, client, user_input=user_input)
        answers = ranker([ranked_text])

        assert client.embedded == [[ranked_text]] and len(bus.requests) == 1
        assert answers == [{"agent:42": 0.71, "toolkit:135": 0.2}]

    def test_the_text_the_sdk_ranks_for_a_chat_message_is_the_one_started(self):
        blocks = [{"type": "text", "text": "Tell everybody"}, {"type": "text", "text": "what shipped"}]

        assert capability_ranker.request_text(blocks) == ". ".join(block["text"] for block in blocks)
        assert capability_ranker.request_text("plain") == "plain"


class TestListedRegistry:
    @pytest.mark.parametrize("marker", [
        {**MARKER, "embed_request_early": False}, {key: value for key, value in MARKER.items()
                                                   if key != "embed_request_early"}],
        ids=["listed", "no hint"])
    def test_a_registry_listed_in_full_embeds_nothing_until_a_search_asks(self, marker):
        bus, client = Bus(), Client()

        ranker = ranker_of(bus, client, marker=marker)
        assert client.embedded == [] and bus.requests == []

        assert ranker(["weekly summary"]) == [{"agent:42": 0.71, "toolkit:135": 0.2}]
        assert client.embedded == [["weekly summary"]]


class TestNoStoredMatch:
    def test_a_ranking_main_found_nothing_to_score_is_a_keyword_ranking(self):
        bus = Bus(reply={"ok": True, "results": [{"hash": hashed(REQUEST), "scores": []}]})
        reported = []
        ranker = ranker_of(bus, Client())
        ranker.on_ranked = lambda scored, unscored: reported.append((scored, unscored))

        assert ranker([REQUEST]) == [None] and reported == [(0, 1)]


class TestNoClient:
    @pytest.mark.parametrize("failure", [TypeError("unexpected keyword argument 'max_retries'"), ValueError("no key")])
    def test_a_client_that_cannot_build_the_embedder_leaves_the_run_on_keywords(self, failure):
        class Broken(Client):
            def get_embeddings(self, model, **overrides):
                raise failure

        configuration = configured(Bus(), Broken())

        assert sorted(configuration) == ["capability_fetcher", "project_capabilities"]


class TestNoVision:
    def test_a_model_without_vision_is_ranked_on_the_text_without_its_image(self):
        blocks = [{"type": "text", "text": "Describe"}, {"type": "image_url", "image_url": {"url": "x"}},
                  {"type": "text", "text": "this"}]
        bus, client = Bus(), Client()

        ranker = ranker_of(bus, client, user_input=blocks, supports_vision=False)
        ranker(["Describe. this"])

        assert capability_ranker.request_text(blocks, supports_vision=False) == "Describe. this"
        assert capability_ranker.request_text(blocks) == "Describe this"
        assert client.embedded == [["Describe. this"]]

    @pytest.mark.parametrize("supports_vision", [False, None])
    def test_a_model_whose_vision_is_off_or_unset_ranks_the_text_without_its_image(self, supports_vision):
        blocks = [{"type": "text", "text": "Describe"}, {"type": "image_url", "image_url": {"url": "x"}},
                  {"type": "text", "text": "this"}]

        assert capability_ranker.request_text(blocks, supports_vision=supports_vision) == "Describe. this"


class TestReconcile:
    def test_a_reconcile_ranks_with_the_kept_scores_and_embeds_nothing(self):
        bus, client = Bus(kept={hashed(REQUEST): SCORES}), Client()

        ranker = ranker_of(bus, client, parallel_reconcile="epoch-1")

        assert client.embedded == []
        assert ranker([REQUEST]) == [{"agent:42": 0.71, "toolkit:135": 0.2}] and client.embedded == []

    def test_a_resumed_run_main_does_not_answer_embeds_nothing(self):
        bus, client = Bus(reply={"ok": False, "error": "not_available"}), Client()

        ranker = ranker_of(bus, client, parallel_reconcile="epoch-1")

        assert ranker([REQUEST, "weekly summary"]) == [None, None]
        assert client.embedded == [] and len(bus.requests) == 1


class TestSearchBudget:
    def test_a_search_waits_for_its_embedding_and_its_ranking_each_within_its_own_limit(self, monkeypatch):
        monkeypatch.setattr(capability_ranker, "EMBED_TIMEOUT_S", 0.3)
        monkeypatch.setattr(capability_ranker, "RANK_TIMEOUT_S", 0.3)

        class SlowBus(Bus):
            def rank(self, **request):
                time.sleep(0.2)
                return super().rank(**request)

        class SlowClient(Client):
            def embed(self, texts):
                time.sleep(0.2)
                return super().embed(texts)

        ranker = ranker_of(SlowBus(), SlowClient(), user_input="")

        assert ranker(["weekly summary"]) == [{"agent:42": 0.71, "toolkit:135": 0.2}]


    def test_a_resumed_run_also_waits_for_its_lookup_of_kept_scores(self, monkeypatch):
        monkeypatch.setattr(capability_ranker, "EMBED_TIMEOUT_S", 0.3)
        monkeypatch.setattr(capability_ranker, "RANK_TIMEOUT_S", 0.3)

        class SlowBus(Bus):
            def rank(self, **request):
                time.sleep(0.2)
                return super().rank(**request)

        class SlowClient(Client):
            def embed(self, texts):
                time.sleep(0.2)
                return super().embed(texts)

        ranker = ranker_of(SlowBus(), SlowClient(), user_input="", hitl_resume=True)

        assert ranker(["weekly summary"]) == [{"agent:42": 0.71, "toolkit:135": 0.2}]
