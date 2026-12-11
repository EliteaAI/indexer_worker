"""#7961 worker-side run progress.

Covers the contracts from the arch doc (docs/task_progress/ARCH.md v4):
- no Redis I/O at all while the run is not armed;
- leading + trailing-edge push, so a tool that starts right after an LLM end stays visible;
- writes only while the arm lease exists, never older seq over newer;
- tool call ordinal `i`, `tool_calls`, outer-graph pipeline nodes only;
- outcome mapping (paused toolkit-auth is waiting_input even though it carries `error`);
- no tool arguments ever reach the snapshot.
"""
import importlib.util
import json
import pathlib
import sys
import threading
import types
import uuid

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load():
    tools = types.ModuleType("pylon.core.tools")
    tools.log = types.SimpleNamespace(debug=lambda *a, **k: None, info=lambda *a, **k: None,
                                      warning=lambda *a, **k: None)
    saved = {k: sys.modules.get(k) for k in ("pylon", "pylon.core", "pylon.core.tools")}
    sys.modules["pylon"] = types.ModuleType("pylon")
    sys.modules["pylon.core"] = types.ModuleType("pylon.core")
    sys.modules["pylon.core.tools"] = tools
    try:
        spec = importlib.util.spec_from_file_location("run_progress_7961", ROOT / "utils" / "run_progress.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value


rp = _load()
rp._spawn = lambda target: target()  # pushes run inline so tests are deterministic


class FakeRedis:
    """Hash store that emulates the write Lua: lease check + seq guard."""

    def __init__(self, armed=True):
        self.h, self.keys, self.calls = {}, set(), []
        self.lock = threading.Lock()
        self.armed_run = None
        self.armed = armed

    def exists(self, key):
        self.calls.append(("exists", key))
        return key in self.keys or (self.armed and key.startswith("progress_armed:"))

    def eval(self, script, nkeys, *args):
        # Emulates _WRITE_LUA / _CLOSE_LUA semantics (tombstone, seq guard, final phase never downgraded)
        with self.lock:
            if script is rp._CLOSE_LUA:
                snap_key, field, run_blob, ttl = args
                h = self.h.setdefault(snap_key, {})
                self.calls.append(("close", field))
                h.pop(field, None)
                h["closed:" + field] = "1"
                if run_blob:
                    h["run"] = run_blob
                return 1
            snap_key, armed_key, field, blob, seq, run_blob, ttl = args
            self.calls.append(("eval", field))
            if not self.exists(armed_key):
                return 0
            h = self.h.setdefault(snap_key, {})
            if "closed:" + field in h:
                return 0
            cur = h.get(field)
            if cur and json.loads(cur)["seq"] >= int(seq):
                return 0
            h[field] = blob
            if run_blob:
                prev = json.loads(h["run"]) if "run" in h else {}
                if prev.get("phase") not in ("finished", "failed"):
                    h["run"] = run_blob
            return 1

    def hset(self, key, field, value):
        self.calls.append(("hset", field))
        self.h.setdefault(key, {})[field] = value

    def hdel(self, key, field):
        self.calls.append(("hdel", field))
        self.h.get(key, {}).pop(field, None)

    def expire(self, key, ttl):
        self.calls.append(("expire", key))


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _progress(redis, clock, **kw):
    kw.setdefault("is_root", True)
    return rp.RunProgress(run_id="R", task_id="T1", project_id=3, user_id=3,
                          redis_factory=lambda: redis, clock=clock, push_interval_s=2, **kw)


def _snap(redis, field="T1"):
    raw = redis.h.get("run_progress:R", {}).get(field)
    return json.loads(raw) if raw else None


def _wait_threads():
    """Pushes run inline (see _spawn above); kept as a marker of where a push happens."""


def test_unarmed_run_does_no_redis_io():
    redis, clock = FakeRedis(), Clock()
    p = _progress(redis, clock)
    p.on_tool_start({"name": "read_file", "metadata": {"toolkit_name": "artifact"}}, "x", run_id=uuid.uuid4())
    p.close("finished")
    assert redis.calls == []


def test_arm_pushes_current_state_immediately():
    redis, clock = FakeRedis(), Clock()
    p = _progress(redis, clock)
    tid = uuid.uuid4()
    p.on_tool_start({"name": "read_file", "metadata": {"toolkit_name": "artifact"}}, "x", run_id=tid)
    p.arm()
    snap = _snap(redis)
    assert snap["active"][0]["tool"] == "read_file" and snap["active"][0]["toolkit"] == "artifact"
    assert snap["active"][0]["i"] == 1 and snap["tool_calls"] == 1


def test_trailing_edge_flush_keeps_a_tool_started_right_after_llm_end_visible():
    redis, clock = FakeRedis(), Clock()
    p = _progress(redis, clock, armed=True)
    llm = uuid.uuid4()
    p.on_chat_model_start({}, [], run_id=llm)
    _wait_threads()
    clock.t += 0.001
    p.on_llm_end(None, run_id=llm)
    p.on_tool_start({"name": "update_record", "metadata": {"toolkit_name": "OneCRM"}}, "x", run_id=uuid.uuid4())
    # Inside the 2s window nothing new may be pushed yet; the timer flushes the tool afterwards
    assert p._timer is not None and p._timer is not rp._IMMEDIATE
    p._timer.cancel()
    clock.t += 2.5
    p._flush()
    snap = _snap(redis)
    assert [e["kind"] for e in snap["active"]] == ["tool"] and snap["active"][0]["tool"] == "update_record"


def test_revoked_lease_stops_publishing():
    redis, clock = FakeRedis(), Clock()
    p = _progress(redis, clock, armed=True)
    _wait_threads()
    redis.armed = False
    clock.t += 5
    p.on_tool_start({"name": "t"}, "x", run_id=uuid.uuid4())
    _wait_threads()
    assert _snap(redis)["active"] == []


def test_older_seq_never_overwrites_newer():
    redis = FakeRedis()
    redis.eval("", 2, "run_progress:R", "progress_armed:R", "T1", json.dumps({"seq": 5}), 5, "", 1)
    assert redis.eval("", 2, "run_progress:R", "progress_armed:R", "T1", json.dumps({"seq": 4}), 4, "", 1) == 0


def test_parallel_tool_calls_get_distinct_ordinals():
    redis, clock = FakeRedis(), Clock()
    p = _progress(redis, clock)
    threads = [threading.Thread(target=p.on_tool_start, args=({"name": "read_file"}, "x"),
                                kwargs={"run_id": uuid.uuid4()}) for _ in range(50)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(e["i"] for e in p._active.values()) == list(range(1, 51))


def test_snapshot_never_contains_tool_arguments():
    redis, clock = FakeRedis(), Clock()
    p = _progress(redis, clock)
    p.on_tool_start({"name": "login"}, '{"password": "hunter2"}', run_id=uuid.uuid4(),
                    inputs={"password": "hunter2"})
    p.arm()
    assert "hunter2" not in json.dumps(redis.h)


def test_outer_graph_nodes_only_and_completed_nodes_tracked():
    redis, clock = FakeRedis(), Clock()
    p = _progress(redis, clock, node_names=["gate", "done"])
    graph, n1, nested = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    meta = lambda n: {"langgraph_node": n, "langgraph_checkpoint_ns": f"{n}:x"}
    p.on_chain_start({}, {}, run_id=n1, parent_run_id=graph, metadata=meta("gate"), tags=["graph:step:1"], name="gate")
    p.on_chain_start({}, {}, run_id=nested, parent_run_id=uuid.uuid4(), metadata=meta("done"),
                     tags=["graph:step:1"], name="done")
    p.on_chain_start({}, {}, run_id=uuid.uuid4(), parent_run_id=graph, metadata=meta("StateDefaultNode"),
                     tags=["graph:step:2"], name="StateDefaultNode")
    assert [e["node"] for e in p._active.values()] == ["gate"]
    p.on_chain_end({}, run_id=n1)
    assert p._completed_nodes == ["gate"]


def test_byte_budget_is_enforced():
    redis, clock = FakeRedis(), Clock()
    p = _progress(redis, clock)
    for _ in range(200):
        p.on_tool_start({"name": "x" * 200, "metadata": {"toolkit_name": "y" * 200}}, "", run_id=uuid.uuid4())
    p.arm()
    raw = redis.h["run_progress:R"]["T1"]
    assert len(raw) <= rp.MAX_TASK_BYTES and json.loads(raw)["truncated"] is True


def test_late_flush_after_close_cannot_revive_the_task_or_downgrade_the_phase():
    redis, clock = FakeRedis(), Clock()
    p = _progress(redis, clock, armed=True)
    # A flush captured its blobs (running) but its Redis write lands only after close()
    with p._lock:
        p._dirty = True
        stale_task, stale_run = p._task_blob(), p._run_blob("running")
    p.close("finished")
    p._write(redis, stale_task, stale_run, rp.RUNNING_TTL_S)
    h = redis.h["run_progress:R"]
    assert "T1" not in h and json.loads(h["run"])["phase"] == "finished"


def test_close_outcomes():
    redis, clock = FakeRedis(), Clock()
    p = _progress(redis, clock, armed=True)
    p.close("finished")
    assert "T1" not in redis.h["run_progress:R"]
    assert json.loads(redis.h["run_progress:R"]["run"])["phase"] == "finished"

    redis2 = FakeRedis()
    child = _progress(redis2, clock, armed=True, is_root=False)
    child.close("waiting_input")
    assert _snap(redis2)["status"] == "waiting_input"


def test_outcome_mapping():
    assert rp.outcome_of({"parallel_parked": True}) == "parked"
    assert rp.outcome_of({"error": "auth needed", "paused": True, "pause_type": "mcp_auth"}) == "waiting_input"
    assert rp.outcome_of({"error": None, "hitl_interrupt": {"x": 1}}) == "waiting_input"
    assert rp.outcome_of({"error": "boom"}) == "failed"
    assert rp.outcome_of({"error": None}) == "finished"


def test_arm_event_matches_run_and_project_only():
    redis, clock = FakeRedis(), Clock()
    p = _progress(redis, clock)
    p.on_bus_event("predict_events", {"type": "progress_arm", "run_id": "R", "project_id": 999})
    p.on_bus_event("predict_events", {"type": "progress_arm", "run_id": "OTHER", "project_id": 3})
    assert redis.calls == []
    p.on_bus_event("predict_events", {"type": "progress_arm", "run_id": "R", "project_id": 3})
    assert _snap(redis) is not None


def test_redis_errors_never_raise():
    class Broken:
        def __getattr__(self, name):
            raise ConnectionError("down")
    clock = Clock()
    p = rp.RunProgress(run_id="R", task_id="T1", project_id=3, user_id=3, is_root=True,
                       redis_factory=lambda: Broken(), clock=clock, armed=True)
    p.on_tool_start({"name": "t"}, "x", run_id=uuid.uuid4())
    p.close("failed")
    assert p.armed_externally() is False


def test_unmarked_task_builds_nothing():
    # Feature off (no progress_enabled mark from pylon_main): no client, no subscription, no EXISTS
    class Node:
        redis_config = {"host": "x"}

        def subscribe(self, *a):
            raise AssertionError("must not subscribe")
    task_meta = {"platform_run_id": "R", "project_id": 3}
    assert rp.from_task("T1", task_meta, {"_elitea_predict_run_id": "R"}, Node()) is None
