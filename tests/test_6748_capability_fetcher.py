"""#6748 - the discovery registry and the fetch callable in the run configuration (ADR rev. 4, D6, step 3).

The callable is exercised against a fake worker bus that records what it is asked, so the request the run makes and
the answers the SDK may see are checked as the contract of ``restricted_fetch_discovered_capability``.

Run: cd tests && PYTHONPATH=.. python -m pytest -q test_6748_capability_fetcher.py
"""
import ast
import contextlib
import copy
import pathlib
import pickle
import types
import typing

import pytest

import test_6677_evaluation_attribution  # noqa: F401  pylint: disable=W0611  # the shared SDK stubs, also run alone
from utils import capability_fetcher
from utils.context_guard import PREDICT_RUN_ID_KWARGS_KEY

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONTEXT_REF = "1f0e6c1a-9a59-4a8e-8d3c-2f4e5b6c7d8e"
TICKET = "fake-capability-ticket-7f3c9a2e"
MESSAGE_ID = "6f1c2b8e-3d4a-4f5b-9c7d-0e1f2a3b4c5d"
REGISTRY = {
    "entries": [{"ref": "toolkit:135", "kind": "toolkit", "id": 135, "project_id": 2, "name": "GitHub",
                 "description": "", "toolkit_type": "github", "tool_names": ["get_issue"]}],
    "settings": {"list_max_entries": 60}, "counts": {"run_agent": 0, "loaded_toolkits": 0}, "truncated": False,
}
TOOLKIT = {"id": 135, "type": "github", "name": "GitHub", "settings": {"repo": "a/b"}}
FOUND = {"ok": True, "kind": "toolkit", "entity": TOOLKIT}


class FakeBus:
    """The run's ``RunRpcNode`` with Main's fetch handler behind it."""

    def __init__(self, reply=FOUND):
        self.requests, self.timeouts = [], []
        self.reply = reply

    def proxy(self, timeout_s):
        self.timeouts.append(timeout_s)
        return types.SimpleNamespace(restricted_fetch_discovered_capability=self.fetch)

    def fetch(self, **request):
        self.requests.append(request)
        if isinstance(self.reply, BaseException):
            raise self.reply
        return self.reply


def run_kwargs(**over):
    return {"project_capabilities": REGISTRY, "project_skills": [], PREDICT_RUN_ID_KWARGS_KEY: "run-1",
            "execution_generation": "gen-1", "project_id": 99, **over}


def configuration(bus, kwargs=None, context_view=None, project_id=2):
    return capability_fetcher.capability_configuration(
        run_kwargs() if kwargs is None else kwargs, bus,
        {"context_ref": CONTEXT_REF} if context_view is None else context_view,
        task_name="indexer_predict_agent", project_id=project_id, message_id=MESSAGE_ID,
    )


class TestRunConfiguration:
    def test_the_registry_is_copied_unchanged_next_to_the_fetch_callable(self):
        kwargs = run_kwargs()

        configured = configuration(FakeBus(), kwargs)

        assert set(configured) == {"project_capabilities", "capability_fetcher"}
        assert configured["project_capabilities"] is kwargs["project_capabilities"]
        assert callable(configured["capability_fetcher"])

    @pytest.mark.parametrize("kwargs", [{}, {"project_skills": [{"name": "x"}]}], ids=["empty", "skills-only"])
    def test_without_the_registry_neither_key_is_set(self, kwargs):
        assert configuration(FakeBus(), kwargs) == {}

    def test_a_sub_agent_payload_carries_neither_key(self):
        [child] = _build_child_launch_payloads()(run_kwargs(llm={"kwargs": {}}), [{
            "application_id": 9, "child_thread_id": "child1", "input": {"task": "delegated"},
            "version_details": {"agent_type": "agent", "llm_settings": {"model_name": "m"}}}])

        assert "project_capabilities" not in child["child_payload"]
        assert configuration(FakeBus(), child["child_payload"]) == {}

    def test_the_reconcile_payload_carries_the_registry(self):
        payload = _build_parent_reconcile_payload()(run_kwargs(thread_id="t1"))

        assert payload["project_capabilities"] == REGISTRY
        assert configuration(FakeBus(), payload)["project_capabilities"] == REGISTRY

    @pytest.mark.parametrize("path, task_name, extra, handed_over", [
        ("methods/indexer_predict_agent.py", "indexer_predict_agent", {"client": "client"}, "discovery_configuration"),
        ("methods/indexer_agent.py", "indexer_agent", {}, None)])
    def test_both_agent_entry_points_hand_the_sdk_the_discovery_keys(self, path, task_name, extra, handed_over):
        tree = ast.parse((ROOT / path).read_text())
        [call] = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                  and ast.unparse(node.func) == "capability_configuration"]
        [update] = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                    and ast.unparse(node.func).replace('"', "'") == "invoke_config['configurable'].update"
                    and (call in node.args or [ast.unparse(arg) for arg in node.args] == [handed_over])]

        assert [ast.unparse(arg) for arg in call.args] == ["kwargs", "run_rpc", "context_view"]
        assert {kw.arg: ast.unparse(kw.value).replace('"', "'") for kw in call.keywords} == {
            "task_name": f"'{task_name}'", "project_id": "tasknode_task.meta.get('project_id')",
            "message_id": "message_id", **extra}
        assert update is not None

    def test_the_chat_task_builds_the_discovery_keys_before_the_rest_of_its_configuration(self):
        source = (ROOT / "methods/indexer_predict_agent.py").read_text()

        assert source.index("discovery_configuration = capability_configuration(") \
            < source.index("should_continue = kwargs.get('should_continue', False)") \
            < source.index('invoke_config["configurable"].update(discovery_configuration)')
        assert source.index("client = create_elitea_client(") < source.index("discovery_configuration = capability_configuration(")


class TestFetchRequest:
    def test_the_run_is_named_as_main_dispatched_it_and_the_reference_is_the_only_model_value(self):
        bus = FakeBus()

        reply = configuration(bus)["capability_fetcher"]("toolkit:135")

        assert reply == {"ok": True, "kind": "toolkit", "entity": TOOLKIT}
        assert bus.requests == [{
            "project_id": 2, "context_ref": CONTEXT_REF,
            "caller": {"kind": "indexer_worker", "task_name": "indexer_predict_agent", "run_id": "run-1"},
            "message_id": MESSAGE_ID, "execution_generation": "gen-1", "ref": "toolkit:135",
        }]
        assert bus.timeouts == [capability_fetcher.FETCH_TIMEOUT_S]

    def test_the_payload_project_is_the_fallback_of_the_task_meta(self):
        bus = FakeBus()

        configuration(bus, project_id=None)["capability_fetcher"]("toolkit:135")

        assert bus.requests[0]["project_id"] == 99

    @pytest.mark.parametrize("context_view", [None, {}], ids=["legacy-run", "no-context"])
    def test_a_run_without_an_admitted_context_is_not_available_without_asking(self, context_view):
        bus = FakeBus()
        fetcher = capability_fetcher.capability_configuration(
            run_kwargs(), bus, context_view, task_name="indexer_predict_agent", project_id=2, message_id=MESSAGE_ID,
        )["capability_fetcher"]

        assert fetcher("toolkit:135") == {"ok": False, "error": "not_available"}
        assert bus.requests == []


class TestReplies:
    @pytest.mark.parametrize("code", sorted(capability_fetcher.ERROR_CODES))
    def test_a_fixed_code_reaches_the_sdk(self, code):
        assert configuration(FakeBus({"ok": False, "error": code}))["capability_fetcher"]("agent:1") == {
            "ok": False, "error": code}

    @pytest.mark.parametrize("reply", [
        {"ok": False, "error": "Traceback: token=abc"}, {"ok": False, "reason_code": "STALE_CONTEXT", "message": "x"},
        {"ok": True, "kind": "skill", "entity": {}}, {"ok": True, "kind": "toolkit", "entity": "settings"},
        {"ok": "true", "kind": "toolkit", "entity": TOOLKIT}, None, "error text",
    ], ids=["free-text-code", "other-shape", "unknown-kind", "entity-not-a-dict", "ok-not-true", "none", "string"])
    def test_anything_else_is_not_available_and_no_text_of_it_passes(self, reply):
        assert configuration(FakeBus(reply))["capability_fetcher"]("agent:1") == {"ok": False, "error": "not_available"}

    def test_a_success_carries_only_the_kind_and_the_entity(self):
        reply = {"ok": True, "kind": "agent", "entity": {"id": 1}, "debug": "settings"}

        assert configuration(FakeBus(reply))["capability_fetcher"]("agent:1") == {
            "ok": True, "kind": "agent", "entity": {"id": 1}}

    def test_a_bus_failure_is_not_available_and_never_raises(self):
        fetcher = configuration(FakeBus(RuntimeError("bus down: token=abc")))["capability_fetcher"]

        assert fetcher("agent:1") == {"ok": False, "error": "not_available"}

    def test_the_callable_is_shared_by_copies_and_never_pickled(self):
        fetcher = configuration(FakeBus())["capability_fetcher"]

        assert copy.copy(fetcher) is fetcher and copy.deepcopy({"f": fetcher})["f"] is fetcher
        with pytest.raises(TypeError):
            pickle.dumps(fetcher)
        assert CONTEXT_REF not in repr(fetcher)


@contextlib.contextmanager
def task_with(kwargs):
    """The task's own scope, as the agent entry points open it: the ticket taken out of ``kwargs`` first."""
    marker = capability_fetcher.begin_capability_ticket(kwargs)
    try:
        yield kwargs
    finally:
        capability_fetcher.end_capability_ticket(marker)


def delivered(**over):
    return run_kwargs(**{capability_fetcher.TICKET_KWARG: TICKET, **over})


class TestTicketDelivery:
    def test_the_ticket_leaves_the_kwargs_before_anything_reads_them(self):
        with task_with(delivered()) as kwargs:
            assert capability_fetcher.TICKET_KWARG not in kwargs
            assert TICKET not in repr(kwargs)

    @pytest.mark.parametrize("ticket", ["", None, 7, {"ticket": TICKET}], ids=["empty", "none", "int", "dict"])
    def test_a_malformed_delivery_is_removed_and_is_no_ticket(self, ticket):
        bus = FakeBus()
        with task_with(delivered(**{capability_fetcher.TICKET_KWARG: ticket})) as kwargs:
            fetcher = configuration(bus, kwargs, context_view={})["capability_fetcher"]

            assert capability_fetcher.TICKET_KWARG not in kwargs
            assert fetcher("toolkit:135") == {"ok": False, "error": "not_available"}
        assert bus.requests == []

    def test_the_ticket_does_not_outlive_its_task(self):
        with task_with(delivered()):
            pass
        bus = FakeBus()

        assert configuration(bus, run_kwargs(), context_view={})["capability_fetcher"]("toolkit:135")["ok"] is False
        assert bus.requests == []

    @pytest.mark.parametrize("path", ["methods/indexer_predict_agent.py", "methods/indexer_agent.py"])
    def test_both_agent_entry_points_take_the_ticket_first_and_release_it_last(self, path):
        tree = ast.parse((ROOT / path).read_text())
        entry = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                     and node.name == pathlib.Path(path).stem)
        body = [ast.unparse(node) for node in entry.body]
        guarded = next(node for node in entry.body if isinstance(node, ast.Try))

        assert body.index("capability_ticket = begin_capability_ticket(kwargs)") < body.index(ast.unparse(guarded))
        assert not any("kwargs" in line for line in body[:body.index("capability_ticket = begin_capability_ticket(kwargs)")]
                       if not line.startswith(("run_token = begin_run_token", "'", '"', "log.debug")))
        assert ast.unparse(guarded.finalbody[0]) == "end_capability_ticket(capability_ticket)"

    def test_neither_the_reconcile_nor_a_child_payload_carries_the_ticket(self):
        parent = delivered(llm={"kwargs": {}}, thread_id="t1")

        reconcile = _build_parent_reconcile_payload()(parent)
        [child] = _build_child_launch_payloads()(parent, [{
            "application_id": 9, "child_thread_id": "child1", "input": {"task": "delegated"},
            "version_details": {"agent_type": "agent", "llm_settings": {"model_name": "m"}}}])

        assert TICKET not in repr(reconcile) and TICKET not in repr(child)


class TestTicketFetch:
    def test_without_a_context_the_run_presents_its_ticket_with_its_run_id_and_task_name(self):
        bus = FakeBus()
        with task_with(delivered()) as kwargs:
            reply = configuration(bus, kwargs, context_view={})["capability_fetcher"]("toolkit:135")

        assert reply == {"ok": True, "kind": "toolkit", "entity": TOOLKIT}
        assert bus.requests == [{
            "project_id": 2, "capability_ticket": TICKET,
            "caller": {"kind": "indexer_worker", "task_name": "indexer_predict_agent", "run_id": "run-1"},
            "message_id": MESSAGE_ID, "execution_generation": "gen-1", "ref": "toolkit:135",
        }]

    def test_a_governed_run_names_its_context_and_never_a_ticket(self):
        bus = FakeBus()
        with task_with(delivered()) as kwargs:
            configuration(bus, kwargs)["capability_fetcher"]("toolkit:135")

        assert bus.requests[0]["context_ref"] == CONTEXT_REF and "capability_ticket" not in bus.requests[0]

    def test_the_ticket_is_held_by_the_callable_only_and_never_shown(self):
        with task_with(delivered()) as kwargs:
            configured = configuration(FakeBus(), kwargs, context_view={})

        fetcher = configured["capability_fetcher"]
        assert TICKET not in repr(configured) and TICKET not in str(fetcher)
        assert TICKET not in [value for value in configured.values() if isinstance(value, str)]
        assert copy.deepcopy(fetcher) is fetcher
        with pytest.raises(TypeError):
            pickle.dumps(fetcher)


def _function(name):
    tree = ast.parse((ROOT / "utils" / "agent_execution_common.py").read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    scope = {
        "Dict": typing.Dict, "Any": typing.Any,
        "PREDICT_RUN_ID_KWARGS_KEY": PREDICT_RUN_ID_KWARGS_KEY, "ROOT_ENTITY_KWARGS_KEY": "_elitea_root_entity",
        "ENTITY_KWARGS_KEY": "_elitea_entity", "TRIGGER_SOURCE_KWARGS_KEY": "trigger_source",
        "ENVELOPE_KEY": "envelope", "entity_from_application": lambda application: None,
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]), name, "exec"), scope)  # noqa: S102  pylint: disable=W0122
    return scope[name]


def _build_parent_reconcile_payload():
    return _function("build_parent_reconcile_payload")


def _build_child_launch_payloads():
    return _function("build_child_launch_payloads")


FINGERPRINT = "5f" * 32


class TestConsentFingerprint:
    def test_the_consent_the_user_gave_travels_with_the_request_and_the_served_one_comes_back(self):
        bus = FakeBus({"ok": True, "kind": "toolkit", "entity": TOOLKIT, "consent_fingerprint": FINGERPRINT})

        reply = configuration(bus)["capability_fetcher"]("toolkit:135", consent_fingerprint=FINGERPRINT)

        assert bus.requests[0]["consent_fingerprint"] == FINGERPRINT
        assert reply == {"ok": True, "kind": "toolkit", "entity": TOOLKIT, "consent_fingerprint": FINGERPRINT}

    @pytest.mark.parametrize("fingerprint", [None, 7, {"fingerprint": FINGERPRINT}])
    def test_anything_but_a_text_fingerprint_is_not_sent(self, fingerprint):
        bus = FakeBus()

        configuration(bus)["capability_fetcher"]("toolkit:135", consent_fingerprint=fingerprint)

        assert "consent_fingerprint" not in bus.requests[0]

    def test_a_served_fingerprint_that_is_not_text_is_dropped(self):
        bus = FakeBus({"ok": True, "kind": "toolkit", "entity": TOOLKIT, "consent_fingerprint": {"settings": "x"}})

        assert configuration(bus)["capability_fetcher"]("toolkit:135") == {"ok": True, "kind": "toolkit", "entity": TOOLKIT}

    def test_a_missing_consent_reaches_the_sdk_as_its_own_code(self):
        bus = FakeBus({"ok": False, "error": "consent_required"})

        assert configuration(bus)["capability_fetcher"]("toolkit:135") == {"ok": False, "error": "consent_required"}
