"""#6748 D10 - capability discovery in usage_event: the source of a discovered tool's row, one row per discovery call
with its outcome, a row per parked run_agent call, and at most one row per turn for what the prompt offered and the
turn did not use.

Run: cd tests && PYTHONPATH=.. python3 -m pytest test_6748_capability_usage_rows.py
"""
import ast
import importlib
import json
import pathlib
import uuid

import pytest

from test_6926_skill_usage_rows import AGENT_RUN, rows, tool_callback_module  # noqa: F401
from test_6809_envelope_usage_token_source import _NodeInterface, agent_common  # noqa: E402

capability_callback = importlib.import_module("usage_utils_6926.usage_capability_callback")
capability_events = importlib.import_module("usage_utils_6926.usage_capability_events")
PLUGIN_ROOT = pathlib.Path(__file__).resolve().parents[1]


def capability_rows(written):
    return [row for row in written if row["event_type"] == "capability"]


def meta_of(row):
    return json.loads(row["meta"]) if row["meta"] else None


def call(callback, name, *, inputs=None, output="ok", error=None, metadata=None):
    run_id = uuid.uuid4()
    callback.on_tool_start({"name": name}, "{}", run_id=run_id, inputs=inputs or {}, metadata=metadata or {})
    if error is None:
        callback.on_tool_end(output, run_id=run_id)
    else:
        callback.on_tool_error(error, run_id=run_id)
    return run_id


@pytest.fixture
def outcomes(monkeypatch):
    """The SDK's reading of a call's end, recorded so the test sees what the worker handed it."""
    seen = []

    def call_outcome(tool_name, text, failed):
        seen.append((tool_name, text, failed))
        if failed:
            return {"outcome": "turn_limit" if "No more" in str(text) else "error"}
        if tool_name == "search_capabilities":
            return {"outcome": "no_result" if text == "No matching capabilities." else "ok", "results": 0 if text == "No matching capabilities." else 2}
        return {"outcome": "ok"}

    monkeypatch.setattr(capability_callback, "call_outcome", call_outcome)
    return seen


class TestDiscoveredToolRow:
    def test_the_inner_tool_s_own_row_carries_its_source(self, rows):  # noqa: F811
        call(tool_callback_module.UsageToolCallback(AGENT_RUN), "get_issue", metadata={
            "toolkit_type": "github", "discovered_ref": "toolkit:135", "discovered_via": "suggested"})

        (row,) = rows
        assert (row["tool_name"], meta_of(row)) == ("get_issue", {
            "toolkit_type": "github", "discovered": True, "discovered_ref": "toolkit:135", "discovered_via": "suggested"})

    def test_how_it_was_offered_is_left_out_when_the_sdk_could_not_tell(self, rows):  # noqa: F811
        call(tool_callback_module.UsageToolCallback(AGENT_RUN), "get_issue",
             metadata={"discovered_ref": "toolkit:135", "discovered_via": "remembered"})

        assert meta_of(rows[0]) == {"discovered": True, "discovered_ref": "toolkit:135"}

    @pytest.mark.parametrize("ref", ["GitHub toolkit", "toolkit:0135", {"ref": 1}, ""])
    def test_anything_but_a_reference_marks_nothing(self, rows, ref):  # noqa: F811
        call(tool_callback_module.UsageToolCallback(AGENT_RUN), "get_issue",
             metadata={"toolkit_type": "github", "discovered_ref": ref})

        assert meta_of(rows[0]) == {"toolkit_type": "github"}

    def test_an_attached_tool_s_row_is_unchanged(self, rows):  # noqa: F811
        call(tool_callback_module.UsageToolCallback(AGENT_RUN), "get_issue", metadata={"toolkit_type": "github"})

        assert meta_of(rows[0]) == {"toolkit_type": "github"}


class TestDiscoveryCallRows:
    def test_a_search_is_one_row_with_its_outcome_and_result_count_and_no_query_text(self, rows, outcomes):  # noqa: F811
        callback = capability_callback.UsageCapabilityCallback(AGENT_RUN)

        call(callback, "search_capabilities", inputs={"query": "secret project plan"}, output="<capability ...>")
        call(callback, "search_capabilities", inputs={"query": "zebra"}, output="No matching capabilities.")

        assert [(row["tool_name"], meta_of(row), row["is_error"]) for row in capability_rows(rows)] == [
            ("search_capabilities", {"source": "search_capabilities", "outcome": "ok", "results": 2}, False),
            ("search_capabilities", {"source": "search_capabilities", "outcome": "no_result", "results": 0}, False),
        ]
        assert "secret project plan" not in json.dumps([row["meta"] for row in rows])

    def test_a_refused_run_agent_records_the_refusal_code_and_its_reference(self, rows, outcomes):  # noqa: F811
        refusal = "No more agents or pipelines can be run for this message. Continue with what you have. Nothing was run."

        call(capability_callback.UsageCapabilityCallback(AGENT_RUN), "run_agent",
             inputs={"ref": "agent:42", "task": "draft the notes"}, error=Exception(refusal))

        (row,) = capability_rows(rows)
        assert meta_of(row) == {"source": "run_agent", "outcome": "turn_limit", "ref": "agent:42"}
        assert row["is_error"] is True
        assert outcomes == [("run_agent", refusal, True)]

    def test_a_tool_message_with_error_status_is_a_failed_call(self, rows, outcomes):  # noqa: F811
        message = type("ToolMessage", (), {"status": "error", "content": "Error executing load_toolkit: boom"})()

        call(capability_callback.UsageCapabilityCallback(AGENT_RUN), "load_toolkit", inputs={"ref": "toolkit:7"},
             output=message)

        assert outcomes == [("load_toolkit", "Error executing load_toolkit: boom", True)]
        assert meta_of(capability_rows(rows)[0]) == {"source": "load_toolkit", "outcome": "error", "ref": "toolkit:7"}

    def test_a_run_that_ran_names_the_reference_the_sdk_stamped_on_it(self, rows, outcomes):  # noqa: F811
        """An accepted call runs the agent with the agent's own arguments, which hold no reference."""
        call(capability_callback.UsageCapabilityCallback(AGENT_RUN), "run_agent",
             inputs={"version": "2.1", "tone": "formal", "task": "Draft the notes"}, output="drafted",
             metadata={"toolkit_type": "application", "discovered_ref": "agent:42", "discovered_via": "listed"})

        assert meta_of(capability_rows(rows)[0]) == {"source": "run_agent", "outcome": "ok", "ref": "agent:42"}

    def test_an_agent_variable_named_ref_is_never_taken_for_the_reference(self, rows, outcomes):  # noqa: F811
        call(capability_callback.UsageCapabilityCallback(AGENT_RUN), "run_agent",
             inputs={"ref": "agent:7", "task": "x"}, output="drafted", metadata={"discovered_ref": "agent:42"})

        assert meta_of(capability_rows(rows)[0])["ref"] == "agent:42"

    def test_a_typed_reference_that_is_no_reference_is_not_recorded(self, rows, outcomes):  # noqa: F811
        call(capability_callback.UsageCapabilityCallback(AGENT_RUN), "run_agent",
             inputs={"ref": "Robert'); DROP TABLE", "task": "x"}, error=Exception("That reference is not available."))

        assert "ref" not in meta_of(capability_rows(rows)[0])

    def test_other_tools_and_calls_inside_a_sub_agent_write_no_capability_row(self, rows, outcomes):  # noqa: F811
        callback = capability_callback.UsageCapabilityCallback(AGENT_RUN)

        call(callback, "get_issue")
        call(callback, "load_toolkit", inputs={"ref": "toolkit:7"}, metadata={"parent_agent_name": "Helper"})

        assert capability_rows(rows) == []

    def test_without_the_sdk_a_failure_is_an_error_and_a_success_is_ok(self):
        assert capability_callback.call_outcome("run_agent", "anything", True) == {"outcome": "error"}
        assert capability_callback.call_outcome("run_agent", "anything", False) == {"outcome": "ok"}


class TestParkedRuns:
    def test_each_parked_run_agent_call_is_one_dispatched_row_with_its_reference(self, rows):  # noqa: F811
        capability_callback.UsageCapabilityCallback(AGENT_RUN).record_parked_runs([
            {"name": "run_agent", "tool_call_id": "c1", "child_thread_id": "t:dispatch_9f2c:agent:42:c1"},
            {"name": "run_agent", "tool_call_id": "c2", "child_thread_id": "t:dispatch_9f2c:pipeline:51:c2"},
            {"name": "Reviewer", "tool_call_id": "c3", "child_thread_id": "t:dispatch_9f2c:Reviewer:c3"},
        ])

        assert [meta_of(row) for row in capability_rows(rows)] == [
            {"source": "run_agent", "outcome": "dispatched", "ref": "agent:42"},
            {"source": "run_agent", "outcome": "dispatched", "ref": "pipeline:51"},
        ]
        assert not any(row["is_error"] for row in rows)

    @pytest.mark.parametrize("path", ["methods/indexer_predict_agent.py", "methods/indexer_agent.py"])
    def test_both_agent_entry_points_record_a_park_before_returning_it(self, path):
        tree = ast.parse((PLUGIN_ROOT / path).read_text())
        parked = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                      and ast.unparse(node.test) == "_parked is not None")

        calls = [ast.unparse(node) for node in ast.walk(parked) if isinstance(node, ast.Call)]
        assert "usage_capability_callback.record_parked_runs(_parked['parallel_dispatch'])" in calls


class TestUnusedOffer:
    SUGGESTED = {"offered_by": "suggested", "offered": 3, "unused": 2, "refs": ["agent:42", "toolkit:7"]}

    def test_a_turn_s_unused_suggestions_are_one_row_naming_their_references(self, rows):  # noqa: F811
        capability_callback.UsageCapabilityCallback(AGENT_RUN).on_custom_event(
            "capability_unused", self.SUGGESTED, run_id=uuid.uuid4())

        (row,) = capability_rows(rows)
        assert meta_of(row) == {"source": "unused_offer", "outcome": "unused", "offered_by": "suggested", "offered": 3,
                                "unused": 2, "refs": ["agent:42", "toolkit:7"]}
        assert row["tool_name"] is None and row["is_error"] is False

    def test_the_row_is_written_once_per_run(self, rows):  # noqa: F811
        callback = capability_callback.UsageCapabilityCallback(AGENT_RUN)

        callback.on_custom_event("capability_unused", self.SUGGESTED, run_id=uuid.uuid4())
        callback.on_custom_event("capability_unused", self.SUGGESTED, run_id=uuid.uuid4())

        keys = {row["idempotency_key"] for row in capability_rows(rows)}
        assert keys == {"capability:run-1:unused_offer"}
        assert all("WHERE NOT EXISTS" in row["_sql"] for row in capability_rows(rows))

    def test_a_listed_turn_records_only_counts(self, rows):  # noqa: F811
        capability_callback.UsageCapabilityCallback(AGENT_RUN).on_custom_event(
            "capability_unused", {"offered_by": "listed", "offered": 60, "unused": 58,
                                  "refs": [f"agent:{index}" for index in range(1, 59)]}, run_id=uuid.uuid4())

        assert meta_of(capability_rows(rows)[0]) == {
            "source": "unused_offer", "outcome": "unused", "offered_by": "listed", "offered": 60, "unused": 58}

    def test_references_are_capped_and_anything_else_is_dropped(self, rows):  # noqa: F811
        refs = ["Release Drafter", *[f"agent:{index}" for index in range(1, 9)]]

        capability_callback.UsageCapabilityCallback(AGENT_RUN).on_custom_event(
            "capability_unused", {"offered_by": "suggested", "offered": 9, "unused": 9, "refs": refs},
            run_id=uuid.uuid4())

        assert meta_of(capability_rows(rows)[0])["refs"] == [f"agent:{index}" for index in range(1, 6)]

    @pytest.mark.parametrize("offer", [
        {"offered_by": "suggested", "offered": 2, "unused": 0, "refs": []},
        {"offered_by": "searched", "offered": 2, "unused": 1},
        {"offered_by": "listed", "offered": "60", "unused": 1},
        "not an offer",
    ], ids=["nothing-unused", "unknown-way", "count-not-a-number", "not-a-dict"])
    def test_an_offer_with_nothing_to_report_writes_nothing(self, rows, offer):  # noqa: F811
        capability_callback.UsageCapabilityCallback(AGENT_RUN).on_custom_event(
            "capability_unused", offer, run_id=uuid.uuid4())

        assert capability_rows(rows) == []

    def test_other_custom_events_write_nothing(self, rows):  # noqa: F811
        capability_callback.UsageCapabilityCallback(AGENT_RUN).on_custom_event(
            "thinking_step", self.SUGGESTED, run_id=uuid.uuid4())

        assert capability_rows(rows) == []


def _factory(usage_on):
    """``create_usage_capability_callback`` as written, over fakes for the usage switch and the callback."""
    tree = ast.parse((PLUGIN_ROOT / "utils/agent_execution_common.py").read_text())
    function = next(node for node in ast.walk(tree)
                    if isinstance(node, ast.FunctionDef) and node.name == "create_usage_capability_callback")
    namespace = {"Dict": dict, "Any": object, "usage_enabled": lambda config: usage_on,
                 "build_attribution": lambda kwargs, task_meta, task_id: {"task_id": task_id},
                 "UsageCapabilityCallback": lambda attribution: ("callback", attribution)}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "agent_execution_common", "exec"), namespace)  # pylint: disable=W0122
    return namespace["create_usage_capability_callback"]


class TestUsageSwitch:
    def test_a_discovery_turn_with_usage_on_gets_the_callback(self):
        assert _factory(True)({}, {"project_capabilities": {}}, {}, "t-1") == ("callback", {"task_id": "t-1"})

    def test_usage_off_writes_no_capability_row(self):
        assert _factory(False)({}, {"project_capabilities": {}}, {}, "t-1") is None

    def test_a_turn_without_a_registry_gets_no_callback(self):
        assert _factory(True)({}, {"project_skills": []}, {}, "t-1") is None

    @pytest.mark.parametrize("path", ["methods/indexer_predict_agent.py", "methods/indexer_agent.py"])
    def test_both_agent_entry_points_attach_it(self, path):
        source = (PLUGIN_ROOT / path).read_text()

        assert "callbacks.append(usage_capability_callback)" in source


class TestPersonalCredentialRows:
    def test_a_discovered_tool_on_the_user_s_personal_credential_says_so_and_nothing_more(self, rows):  # noqa: F811
        call(tool_callback_module.UsageToolCallback(AGENT_RUN), "get_issue", metadata={
            "toolkit_type": "github", "discovered_ref": "toolkit:135", "personal_credential": True,
            "credential_consent": "5f" * 32, "credential_title": "my github"})

        assert meta_of(rows[0]) == {"toolkit_type": "github", "discovered": True, "discovered_ref": "toolkit:135",
                                    "personal_credential": True}

    @pytest.mark.parametrize("mark", [False, "true", 1, None])
    def test_only_a_true_mark_is_recorded(self, rows, mark):  # noqa: F811
        call(tool_callback_module.UsageToolCallback(AGENT_RUN), "get_issue",
             metadata={"discovered_ref": "toolkit:135", "personal_credential": mark})

        assert meta_of(rows[0]) == {"discovered": True, "discovered_ref": "toolkit:135"}

    def test_an_attached_tool_is_never_marked(self, rows):  # noqa: F811
        call(tool_callback_module.UsageToolCallback(AGENT_RUN), "get_issue",
             metadata={"toolkit_type": "github", "personal_credential": True})

        assert meta_of(rows[0]) == {"toolkit_type": "github"}

    @pytest.mark.parametrize("source, ref", [("run_agent", "agent:42"), ("load_toolkit", "toolkit:135")])
    def test_a_discovery_call_on_the_personal_credential_is_marked_on_its_capability_row(
            self, rows, outcomes, source, ref):  # noqa: F811
        call(capability_callback.UsageCapabilityCallback(AGENT_RUN), source, inputs={"ref": ref},
             metadata={"personal_credential": True, "credential_consent": "5f" * 32})

        assert meta_of(capability_rows(rows)[0]) == {"source": source, "outcome": "ok", "ref": ref,
                                                     "personal_credential": True}

    def test_a_discovery_call_without_the_mark_keeps_its_row(self, rows, outcomes):  # noqa: F811
        call(capability_callback.UsageCapabilityCallback(AGENT_RUN), "load_toolkit", inputs={"ref": "toolkit:135"},
             metadata={"personal_credential": "yes"})

        assert meta_of(capability_rows(rows)[0]) == {"source": "load_toolkit", "outcome": "ok", "ref": "toolkit:135"}


def test_the_unused_capability_event_logs_no_missing_mapper_key(monkeypatch):
    """The event is for usage rows only; the chat callback must pass it by without an error line."""
    errors = []
    monkeypatch.setattr(agent_common.log, 'error', lambda msg, *a: errors.append(msg), raising=False)
    custom = agent_common.EliteACustomCallback(_NodeInterface())
    custom.on_custom_event('capability_unused', {'offered_by': 'suggested', 'offered': 1, 'unused': 1, 'refs': []},
                           run_id=uuid.uuid4(), metadata={})
    assert errors == []


class TestRankingRows:
    @pytest.mark.parametrize("scored, unscored, outcome", [(2, 0, "embeddings"), (0, 1, "keywords"), (1, 2, "mixed")])
    def test_each_ranking_is_one_row_saying_what_ranked_its_texts(self, rows, scored, unscored, outcome):  # noqa: F811
        callback = capability_callback.UsageCapabilityCallback(dict(AGENT_RUN))

        callback.record_ranking(scored, unscored)
        callback.on_chain_end({}, run_id=uuid.uuid4())

        [row] = capability_rows(rows)
        assert meta_of(row) == {"source": "ranking", "outcome": outcome, "scored": scored, "unscored": unscored}
        assert (row["tool_name"], row["is_error"]) == (None, False)

    def test_two_rankings_of_a_run_are_two_rows(self, rows):  # noqa: F811
        callback = capability_callback.UsageCapabilityCallback(dict(AGENT_RUN))

        callback.record_ranking(1, 0)
        callback.record_ranking(0, 1)
        callback.on_chain_end({}, run_id=uuid.uuid4())

        assert len({row["idempotency_key"] for row in capability_rows(rows)}) == 2

    def test_no_row_is_written_before_the_run_ends(self, rows):  # noqa: F811
        callback = capability_callback.UsageCapabilityCallback(dict(AGENT_RUN))

        callback.record_ranking(1, 0)
        callback.on_chain_end({}, run_id=uuid.uuid4(), parent_run_id=uuid.uuid4())
        assert capability_rows(rows) == []

        callback.on_chain_error(RuntimeError("stopped"), run_id=uuid.uuid4())
        assert [meta_of(row)["outcome"] for row in capability_rows(rows)] == ["embeddings"]

    def test_a_ranking_is_written_once_the_model_call_after_it_has_answered(self, rows):  # noqa: F811
        callback = capability_callback.UsageCapabilityCallback(dict(AGENT_RUN))
        callback.record_ranking(1, 0)

        callback.on_llm_end(object(), run_id=uuid.uuid4())

        assert [meta_of(row)["outcome"] for row in capability_rows(rows)] == ["embeddings"]

    def test_tasks_of_one_message_number_their_rankings_apart(self, rows):  # noqa: F811
        for task_id in ("task-1", "task-2"):
            callback = capability_callback.UsageCapabilityCallback({**AGENT_RUN, "task_id": task_id})
            callback.record_ranking(1, 0)
            callback.on_chain_end({}, run_id=uuid.uuid4())

        assert len({row["idempotency_key"] for row in capability_rows(rows)}) == 2

    def test_a_parked_run_writes_its_rankings_with_its_parked_calls(self, rows):  # noqa: F811
        callback = capability_callback.UsageCapabilityCallback(dict(AGENT_RUN))
        callback.record_ranking(0, 1)

        callback.record_parked_runs([])

        assert [meta_of(row)["outcome"] for row in capability_rows(rows)] == ["keywords"]

    def test_rankings_written_at_two_ends_keep_distinct_numbers(self, rows):  # noqa: F811
        callback = capability_callback.UsageCapabilityCallback(dict(AGENT_RUN))
        callback.record_ranking(1, 0)
        callback.record_parked_runs([])
        callback.record_ranking(0, 1)
        callback.on_chain_end({}, run_id=uuid.uuid4())

        assert len({row["idempotency_key"] for row in capability_rows(rows)}) == 2

    @pytest.mark.parametrize("scored, unscored", [(None, 1), (1, "many"), (-1, 0), (True, 0)])
    def test_counts_that_are_not_counts_write_nothing(self, rows, scored, unscored):  # noqa: F811
        callback = capability_callback.UsageCapabilityCallback(dict(AGENT_RUN))
        callback.record_ranking(scored, unscored)
        callback.on_chain_end({}, run_id=uuid.uuid4())

        assert capability_rows(rows) == []

    def test_the_chat_task_hands_the_ranker_its_recorder(self):
        source = (pathlib.Path(__file__).resolve().parents[1] / "methods/indexer_predict_agent.py").read_text()

        assert ('discovery_configuration["capability_ranker"].on_ranked = usage_capability_callback.record_ranking'
                in source)
