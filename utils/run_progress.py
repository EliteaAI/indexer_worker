"""Run progress of one task (#7961): in-memory until the run is armed, then pushed to Redis; never fails a run."""

import json
import os
import threading
import time
from typing import Any, Dict, Optional

from langchain_core.callbacks import BaseCallbackHandler
from pylon.core.tools import log  # pylint: disable=E0611,E0401

ARM_EVENT_CHANNEL = "predict_events"
ARM_EVENT_TYPE = "progress_arm"
SNAPSHOT_KEY = "run_progress:{}"
ARMED_KEY = "progress_armed:{}"
RUN_FIELD = "run"
MAX_ACTIVE = 20
MAX_COMPLETED_NODES = 20
MAX_NAME_CHARS = 64
MAX_TASK_BYTES = 4096
RUNNING_TTL_S = 24 * 3600
FINISHED_TTL_S = 3600
PAUSED_TTL_S = 24 * 3600
DEFAULT_PUSH_INTERVAL_S = 2.0

# Writes only while the run is still armed and never replace a newer snapshot of the same task
_WRITE_LUA = """
if redis.call('EXISTS', KEYS[2]) == 0 then return 0 end
if redis.call('HEXISTS', KEYS[1], 'closed:' .. ARGV[1]) == 1 then return 0 end
local cur = redis.call('HGET', KEYS[1], ARGV[1])
if cur then
  local ok, prev = pcall(cjson.decode, cur)
  if ok and prev and prev['seq'] and tonumber(prev['seq']) >= tonumber(ARGV[3]) then return 0 end
end
redis.call('HSET', KEYS[1], ARGV[1], ARGV[2])
if ARGV[4] ~= '' then
  local run = redis.call('HGET', KEYS[1], 'run')
  local ok, prev = pcall(cjson.decode, run or '')
  if not (ok and prev and (prev['phase'] == 'finished' or prev['phase'] == 'failed')) then
    redis.call('HSET', KEYS[1], 'run', ARGV[4])
  end
end
redis.call('EXPIRE', KEYS[1], tonumber(ARGV[5]))
return 1
"""

# Task end: tombstone the task so a late in-flight flush cannot recreate it; a final phase is never downgraded
_CLOSE_LUA = """
redis.call('HDEL', KEYS[1], ARGV[1])
redis.call('HSET', KEYS[1], 'closed:' .. ARGV[1], '1')
if ARGV[2] ~= '' then redis.call('HSET', KEYS[1], 'run', ARGV[2]) end
redis.call('EXPIRE', KEYS[1], tonumber(ARGV[3]))
return 1
"""


def _short(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value)
    return text if len(text) <= MAX_NAME_CHARS else text[:MAX_NAME_CHARS - 1] + "…"


_IMMEDIATE = object()


def _spawn(target) -> None:
    threading.Thread(target=target, daemon=True).start()


class RunProgress(BaseCallbackHandler):
    """LangChain callback that keeps what one task runs right now; pushes only while armed."""

    raise_error = False

    def __init__(self, *, run_id: str, task_id: str, project_id, user_id, is_root: bool,
                 root: Optional[dict] = None, redis_factory=None, armed: bool = False,
                 push_interval_s: float = DEFAULT_PUSH_INTERVAL_S, node_names=None, clock=time.time):
        super().__init__()
        self.run_id, self.task_id = str(run_id), str(task_id)
        self.project_id, self.user_id, self.is_root = project_id, user_id, is_root
        self.root = root or {}
        self._redis_factory = redis_factory
        self._redis, self._redis_pid = None, None
        self._push_interval = max(float(push_interval_s or DEFAULT_PUSH_INTERVAL_S), 0.1)
        self._node_names = set(node_names or ())
        self._clock = clock
        self._lock = threading.RLock()
        self._active: Dict[str, dict] = {}
        self._completed_nodes = []
        self._tool_calls = 0
        self._seq = 0
        self._status = "running"
        self._armed = False
        self._closed = False
        self._dirty = False
        self._last_push = 0.0
        self._timer: Optional[threading.Timer] = None
        self._graph_run_id = None
        if armed:
            self.arm()

    # LangChain callbacks: in-memory only

    def on_tool_start(self, serialized, input_str, *, run_id, parent_run_id=None, metadata=None, **kwargs):
        meta = {**((serialized or {}).get("metadata") or {}), **(metadata or {})}
        name = (serialized or {}).get("name") or kwargs.get("name")
        with self._lock:
            self._tool_calls += 1
            self._add(run_id, parent_run_id, {
                "kind": "code" if meta.get("code_mode") else "tool",
                "toolkit": _short(meta.get("toolkit_name") or meta.get("toolkit_type")),
                "tool": _short(name), "i": self._tool_calls,
            })

    def on_tool_end(self, output, *, run_id, **kwargs):
        self._remove(run_id)

    def on_tool_error(self, error, *, run_id, **kwargs):
        self._remove(run_id)

    def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None, **kwargs):
        with self._lock:
            self._add(run_id, parent_run_id, {"kind": "llm"})

    def on_llm_start(self, serialized, prompts, *, run_id, parent_run_id=None, **kwargs):
        with self._lock:
            self._add(run_id, parent_run_id, {"kind": "llm"})

    def on_llm_end(self, response, *, run_id, **kwargs):
        self._remove(run_id)

    def on_llm_error(self, error, *, run_id, **kwargs):
        self._remove(run_id)

    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, metadata=None, tags=None,
                       name=None, **kwargs):
        node = (metadata or {}).get("langgraph_node")
        ns = str((metadata or {}).get("langgraph_checkpoint_ns") or "")
        step = any(str(t).startswith("graph:step:") for t in (tags or ()))
        if not node or node != name or not step or "|" in ns:
            return
        if self._node_names and node not in self._node_names:
            return
        with self._lock:
            # Outer graph only: the first node pins the graph run, nested graphs are skipped
            if self._graph_run_id is None:
                self._graph_run_id = str(parent_run_id)
            if str(parent_run_id) != self._graph_run_id:
                return
            self._add(run_id, None, {"kind": "node", "node": _short(node)})

    def on_chain_end(self, outputs, *, run_id, **kwargs):
        self._remove(run_id, completed_node=True)

    def on_chain_error(self, error, *, run_id, **kwargs):
        self._remove(run_id)

    # Arming / lifecycle

    def arm(self) -> None:
        with self._lock:
            if self._armed or self._closed:
                return
            self._armed = True
            self._dirty = True
        self._flush()

    def armed_externally(self) -> bool:
        """Recheck after subscribing: closes the race of an arm sent before the subscription existed."""
        client = self._client()
        try:
            return bool(client and client.exists(ARMED_KEY.format(self.run_id)))
        except Exception:  # pylint: disable=W0703
            return False

    def on_bus_event(self, event, payload, *args) -> None:
        if not isinstance(payload, dict) or payload.get("type") != ARM_EVENT_TYPE:
            return
        if str(payload.get("run_id")) != self.run_id or str(payload.get("project_id")) != str(self.project_id):
            return
        self.arm()

    def close(self, outcome: str) -> None:
        """outcome: finished | failed | waiting_input | parked"""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._timer is not None and self._timer is not _IMMEDIATE:
                self._timer.cancel()
            armed = self._armed
            self._status = "waiting_input" if outcome == "waiting_input" else outcome
            self._active.clear()
        if not armed:
            return
        client = self._client()
        if client is None:
            return
        key = SNAPSHOT_KEY.format(self.run_id)
        try:
            if outcome == "waiting_input":
                with self._lock:
                    blob = self._task_blob()
                self._write(client, blob, self._run_blob("waiting_input"), PAUSED_TTL_S)
            else:
                final = self.is_root and outcome in ("finished", "failed")
                client.eval(_CLOSE_LUA, 1, key, self.task_id, self._run_blob(outcome) if final else "",
                            FINISHED_TTL_S if final else RUNNING_TTL_S)
        except Exception as exc:  # pylint: disable=W0703
            log.debug("run_progress: close write skipped (%s)", type(exc).__name__)

    # Internals

    def _add(self, run_id, parent_run_id, entry: dict) -> None:
        if self._closed:
            return
        entry = {k: v for k, v in entry.items() if v is not None}
        entry.update({"id": str(run_id), "parent_id": str(parent_run_id) if parent_run_id else None,
                      "started_at": round(self._clock(), 3)})
        self._active[str(run_id)] = entry
        self._mark_dirty()

    def _remove(self, run_id, completed_node: bool = False) -> None:
        with self._lock:
            entry = self._active.pop(str(run_id), None)
            if entry is None:
                return
            if completed_node and entry.get("kind") == "node":
                self._completed_nodes.append(entry.get("node"))
                del self._completed_nodes[:-MAX_COMPLETED_NODES]
            self._mark_dirty()

    def _mark_dirty(self) -> None:
        # Caller holds the lock. Leading edge pushes now; otherwise one timer flushes the trailing edge
        self._dirty = True
        if not self._armed or self._closed:
            return
        wait = self._last_push + self._push_interval - self._clock()
        if wait <= 0 and self._timer is None:
            # Off the callback thread: a Redis round-trip must never sit inside a tool or LLM callback
            self._timer = _IMMEDIATE
            _spawn(self._flush)
        elif self._timer is None:
            self._timer = threading.Timer(wait, self._flush)
            self._timer.daemon = True
            self._timer.start()

    def _flush(self) -> None:
        with self._lock:
            self._timer = None
            if not self._armed or self._closed or not self._dirty:
                return
            self._dirty = False
            self._last_push = self._clock()
            task_blob = self._task_blob()
            run_blob = self._run_blob("waiting_input" if self._status == "waiting_input" else "running") \
                if self.is_root else None
        client = self._client()
        if client is None:
            return
        try:
            self._write(client, task_blob, run_blob, RUNNING_TTL_S)
        except Exception as exc:  # pylint: disable=W0703
            log.debug("run_progress: push skipped (%s)", type(exc).__name__)

    def _write(self, client, task_blob: str, run_blob: Optional[str], ttl: int) -> None:
        client.eval(_WRITE_LUA, 2, SNAPSHOT_KEY.format(self.run_id), ARMED_KEY.format(self.run_id),
                    self.task_id, task_blob, json.loads(task_blob)["seq"], run_blob or "", ttl)

    def _task_blob(self) -> str:
        # Caller holds the lock
        self._seq += 1
        active = sorted(self._active.values(), key=lambda e: e.get("started_at") or 0)
        truncated = len(active) > MAX_ACTIVE
        snapshot = {
            "role": "root" if self.is_root else "child", "status": self._status, "seq": self._seq,
            "updated_at": round(self._clock(), 3), "active": active[-MAX_ACTIVE:],
            "tool_calls": self._tool_calls, "completed_nodes": list(self._completed_nodes),
            "truncated": truncated,
        }
        blob = json.dumps(snapshot, default=str)
        while len(blob) > MAX_TASK_BYTES and snapshot["active"]:
            snapshot["active"] = snapshot["active"][1:]
            snapshot["truncated"] = True
            blob = json.dumps(snapshot, default=str)
        return blob

    def _run_blob(self, phase: str) -> str:
        return json.dumps({"run_id": self.run_id, "phase": phase, "project_id": self.project_id,
                           "user_id": self.user_id, "root": self.root, "updated_at": round(self._clock(), 3)},
                          default=str)

    def _client(self):
        # Pid-bound: a forked task must never reuse the parent's sockets
        if self._redis_factory is None:
            return None
        pid = os.getpid()
        if self._redis is None or self._redis_pid != pid:
            try:
                self._redis, self._redis_pid = self._redis_factory(), pid
            except Exception:  # pylint: disable=W0703
                self._redis = None
        return self._redis


_SUBSCRIBED_PID = None
_LIVE: Dict[str, RunProgress] = {}
_LIVE_LOCK = threading.Lock()


def _route(event, payload, *args) -> None:
    with _LIVE_LOCK:
        targets = list(_LIVE.values())
    for progress in targets:
        progress.on_bus_event(event, payload)


def attach(progress: RunProgress, event_node) -> None:
    """Subscribe once per process (after fork), register the task, then recheck the arm key."""
    global _SUBSCRIBED_PID  # pylint: disable=W0603
    with _LIVE_LOCK:
        _LIVE[progress.task_id] = progress
        if _SUBSCRIBED_PID != os.getpid() and event_node is not None:
            try:
                event_node.subscribe(ARM_EVENT_CHANNEL, _route)
                _SUBSCRIBED_PID = os.getpid()
            except Exception as exc:  # pylint: disable=W0703
                log.debug("run_progress: subscribe failed (%s)", type(exc).__name__)
    if progress.armed_externally():
        progress.arm()


def detach(progress: RunProgress) -> None:
    with _LIVE_LOCK:
        _LIVE.pop(progress.task_id, None)


def redis_factory_from_event_node(event_node):
    """Same server and DB as the event node, so pylon_main and the worker always see the same keys."""
    config = getattr(event_node, "redis_config", None)
    if not config:
        return None

    def _build():
        from .mcp_discovery_cache import build_redis_client  # pylint: disable=C0415
        return build_redis_client(config)
    return _build


def from_task(task_id, task_meta: dict, payload: dict, event_node) -> Optional[RunProgress]:
    """Build and attach progress for an agent/pipeline task; None if the run has no id."""
    meta = task_meta if isinstance(task_meta, dict) else {}
    run_id = (payload or {}).get("_elitea_predict_run_id") or meta.get("platform_run_id")
    # pylon_main marks tasks only while the feature is on: otherwise no Redis, no subscription
    if not run_id or not meta.get("progress_enabled"):
        return None
    from .parallel_dispatch_contract import is_fanout_child  # pylint: disable=C0415
    from .pipeline_trace import pipeline_node_types  # pylint: disable=C0415
    application = (payload or {}).get("application") or {}
    version = application.get("version_details") or {}
    progress = RunProgress(
        run_id=run_id, task_id=task_id,
        project_id=meta.get("chat_project_id") or meta.get("project_id"),
        user_id=(meta.get("user_context") or {}).get("user_id"),
        is_root=not is_fanout_child(meta),
        root={"entity_type": version.get("agent_type"), "entity_id": application.get("id"),
              "version_id": version.get("id"), "name": _short(application.get("name"))},
        redis_factory=redis_factory_from_event_node(event_node),
        armed=bool(meta.get("progress_armed")),
        push_interval_s=meta.get("progress_push_interval_s") or DEFAULT_PUSH_INTERVAL_S,
        node_names=pipeline_node_types(version).keys() if version.get("agent_type") == "pipeline" else None,
    )
    attach(progress, event_node)
    return progress


def outcome_of(result) -> str:
    """Map a task result to the progress outcome written at task end."""
    if not isinstance(result, dict):
        return "finished"
    if result.get("parallel_parked"):
        return "parked"
    if result.get("paused") or result.get("hitl_interrupt") or result.get("hitl_interrupts"):
        return "waiting_input"
    return "failed" if result.get("error") else "finished"


class TaskProgress:
    """Owns one task's progress across the outer wrapper and the inner body; finish() never raises."""

    def __init__(self):
        self.progress: Optional[RunProgress] = None

    def start(self, tasknode_task, payload, event_node) -> Optional[RunProgress]:
        try:
            self.progress = from_task(tasknode_task.id, tasknode_task.meta, payload, event_node)
        except Exception as exc:  # pylint: disable=W0703
            log.debug("run_progress: disabled for this task (%s)", type(exc).__name__)
            self.progress = None
        return self.progress

    def finish(self, result) -> None:
        if self.progress is None:
            return
        try:
            self.progress.close(outcome_of(result) if result is not None else "failed")
        except Exception as exc:  # pylint: disable=W0703
            log.debug("run_progress: finish skipped (%s)", type(exc).__name__)
        finally:
            detach(self.progress)
