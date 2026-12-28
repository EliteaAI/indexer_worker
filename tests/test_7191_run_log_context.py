"""#7191: every line a run logs carries its run, task and conversation ids; a line outside a run shows ``run_id=-``.

A run has its own forked process, so its context is process-wide there and reaches pools that do not copy context. In
a threaded pool only the ContextVar is used, so two runs never see each other's ids.
"""

import io
import logging
import pathlib
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from utils import run_log_context as rlc

PLUGIN_ROOT = pathlib.Path(__file__).resolve().parents[1]
RUN_KEY = "_elitea_predict_run_id"
PYLON_FORMAT = "%(asctime)s - %(levelname)8s - %(name)s - %(message)s"
HANDLERS = [
    ("methods/indexer_agent.py", "indexer_agent"),
    ("methods/indexer_predict_agent.py", "indexer_predict_agent"),
    ("methods/indexer_test_toolkit.py", "indexer_test_toolkit_tool"),
    ("methods/indexer_test_toolkit.py", "indexer_test_mcp_connection"),
]


class MaskingFormatter(logging.Formatter):
    """Same shape as centry_logging's SecretFormatter: a bound method and a secret set updated in place."""

    def __init__(self, fmt):
        super().__init__(fmt)
        self.secrets = set()
        self.formatter = self.replace

    def replace(self, text):
        for secret in self.secrets:
            text = text.replace(secret, "***")
        return text

    def format(self, record):
        return self.formatter(super().format(record))


@pytest.fixture
def root(monkeypatch):
    """A root logger with one stream handler; returns (handler, read lines)."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter(PYLON_FORMAT))
    monkeypatch.setattr(logging.root, "handlers", [handler])
    monkeypatch.setattr(logging.root, "level", logging.INFO)
    return handler, lambda: stream.getvalue().splitlines()


@pytest.fixture
def pool_mode(monkeypatch):
    def use(mode):
        task = types.SimpleNamespace(id="task-1", multiprocessing_context=mode)
        monkeypatch.setitem(sys.modules, "tasknode_task", task)
    return use


def handler_of(body):
    @rlc.with_run_log_context
    def handler(self, stream_id=None, message_id=None, *args, **kwargs):  # pylint: disable=W0613,W1113
        return body()
    return handler


def test_a_line_outside_a_run_shows_a_dash(root):
    rlc.install_run_log_fields()
    logging.info("idle")

    assert root[1]()[0].endswith(" - root - [run_id=- task_id=- conversation_id=-] idle")


@pytest.mark.parametrize("mode", ["fork", "threading"])
def test_every_line_of_a_run_carries_its_ids_until_it_ends(root, pool_mode, mode):
    pool_mode(mode)
    rlc.install_run_log_fields()

    handler_of(lambda: logging.getLogger("elitea_sdk.toolkits").info("loading"))(
        None, "stream-1", "m", **{RUN_KEY: "run-1", "conversation_id": "conversation-1"})
    logging.info("after")

    during, after = root[1]()
    assert "elitea_sdk.toolkits - [run_id=run-1 task_id=task-1 conversation_id=conversation-1] loading" in during
    assert "[run_id=- task_id=- conversation_id=-] after" in after


@pytest.mark.parametrize("mode", ["fork", "threading"])
def test_a_failed_run_leaves_no_id_behind(root, pool_mode, mode):
    pool_mode(mode)
    rlc.install_run_log_fields()

    def fail():
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        handler_of(fail)(None, **{RUN_KEY: "run-1"})
    logging.info("after")

    assert "[run_id=- task_id=- conversation_id=-] after" in root[1]()[0]


def test_the_stream_id_stands_in_for_a_missing_conversation_id(root, pool_mode):
    pool_mode("fork")
    rlc.install_run_log_fields()

    handler_of(lambda: logging.info("positional"))(None, "stream-1", **{RUN_KEY: "run-1"})
    handler_of(lambda: logging.info("keyword"))(None, stream_id="stream-2", **{RUN_KEY: "run-1"})

    positional, keyword = root[1]()
    assert "conversation_id=stream-1]" in positional and "conversation_id=stream-2]" in keyword


def test_a_database_row_id_is_not_logged_as_the_conversation(root, pool_mode):
    pool_mode("fork")
    rlc.install_run_log_fields()

    handler_of(lambda: logging.info("toolkit"))(None, "conversation-uuid", **{RUN_KEY: "run-1", "conversation_id": 42})

    assert "conversation_id=conversation-uuid]" in root[1]()[0]


def test_a_plain_thread_pool_of_a_forked_run_logs_the_run_id(root, pool_mode):
    pool_mode("fork")
    rlc.install_run_log_fields()

    def body():
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(logging.info, "parallel tool").result()

    handler_of(body)(None, **{RUN_KEY: "run-1"})

    assert "[run_id=run-1 task_id=task-1 conversation_id=-] parallel tool" in root[1]()[0]


def test_two_threaded_runs_never_mix_their_ids(root, pool_mode):
    pool_mode("threading")
    rlc.install_run_log_fields()
    both_started = Barrier(2, timeout=5)

    def run(name):
        def body():
            both_started.wait()
            logging.info("from %s", name)
            both_started.wait()
        handler_of(body)(None, **{RUN_KEY: name})

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(run, ["run-a", "run-b"]))

    lines = root[1]()
    assert len(lines) == 2
    for name in ("run-a", "run-b"):
        assert any(f"run_id={name} " in line and line.endswith(f"from {name}") for line in lines)


def test_a_threaded_run_never_lends_its_id_to_another_thread(root, pool_mode):
    pool_mode("threading")
    rlc.install_run_log_fields()

    def body():
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(logging.info, "someone else").result()

    handler_of(body)(None, **{RUN_KEY: "run-1"})

    assert "[run_id=- task_id=- conversation_id=-] someone else" in root[1]()[0]


def test_secret_masking_still_works_also_for_a_secret_added_later(root):
    formatter = MaskingFormatter(PYLON_FORMAT)
    root[0].setFormatter(formatter)
    rlc.install_run_log_fields()
    formatter.secrets.add("s3cret")
    logging.info("key s3cret")

    assert root[1]()[0].endswith("[run_id=- task_id=- conversation_id=-] key ***")


def test_the_tracing_fields_are_kept(root):
    root[0].setFormatter(logging.Formatter("[%(levelname)s] [trace_id=%(trace_id)s] %(message)s"))
    rlc.install_run_log_fields()
    logging.info("traced", extra={"trace_id": "t-1"})

    assert root[1]()[0] == "[INFO] [trace_id=t-1] [run_id=- task_id=- conversation_id=-] traced"


def test_installing_twice_adds_the_fields_once(root):
    rlc.install_run_log_fields()
    rlc.install_run_log_fields()
    logging.info("once")

    assert root[1]()[0].count("run_id=") == 1 and len(root[0].filters) == 1


def test_a_handler_without_a_known_format_is_left_alone(root):
    root[0].setFormatter(None)
    rlc.install_run_log_fields()
    logging.info("plain")

    assert root[1]() == ["plain"]


def test_a_caller_supplied_conversation_id_cannot_forge_a_line(root, pool_mode):
    pool_mode("fork")
    rlc.install_run_log_fields()

    handler_of(lambda: logging.info("real"))(
        None, **{RUN_KEY: "run-1", "conversation_id": "c\nforged run_id=run-2 " + "x" * 500})

    [line] = root[1]()
    assert line.count("run_id=") == 1 and len(line) < 300


def test_a_broken_context_never_fails_the_run(monkeypatch, pool_mode):
    pool_mode("fork")
    monkeypatch.setattr(rlc, "_clean", lambda value: 1 / 0)

    assert handler_of(lambda: "done")(None, **{RUN_KEY: "run-1"}) == "done"


@pytest.mark.parametrize("path, name", HANDLERS)
def test_every_run_handler_opens_the_context(path, name):
    source = (PLUGIN_ROOT / path).read_text()

    assert f"    @web.method()\n    @with_run_log_context\n    def {name}(" in source


def test_the_fields_are_installed_in_the_task_and_in_the_parent_process():
    task = (PLUGIN_ROOT / "methods" / "indexer_logging.py").read_text()
    module = (PLUGIN_ROOT / "module.py").read_text()

    assert task.index("log.init(") < task.index("install_run_log_fields()")
    ready = module[module.index("    def ready(self):"):module.index("    def _register_tracing_redactor(self):")]
    assert "install_run_log_fields()" in ready


@pytest.mark.parametrize("tool_name, attributed", [("index_data", True), ("search", False)])
def test_a_toolkit_run_sends_its_run_id_on_llm_requests(tool_name, attributed):
    source = (PLUGIN_ROOT / "methods" / "indexer_test_toolkit.py").read_text()
    start = source.index("            # Index runs are automated activity for usage analytics (#6881)")
    block = source[start:source.index("            # Initialize EliteAClient with proper authentication")]
    namespace = {
        "tool_name": tool_name, "INDEX_TOOL_NAME": "index_data", "project_id": 1, "kwargs": {RUN_KEY: "run-1"},
        "TRIGGER_SOURCE_KWARGS_KEY": "trigger", "ATTRIBUTION_HEADER": "X-Attribution",
        "attribution_header": lambda *a, **k: "signed", "attribution_signing_key": lambda: None,
        "PREDICT_RUN_ID_KWARGS_KEY": RUN_KEY, "PREDICT_RUN_ID_HEADER": "X-Elitea-Run-Id",
    }
    exec("if True:\n" + block, namespace)  # pylint: disable=W0122

    expected = {"X-Elitea-Run-Id": "run-1", **({"X-Attribution": "signed"} if attributed else {})}
    assert namespace["api_extra_headers"] == expected
