"""Mid-run access token of a stored login (#7916): the SDK asks, Main refreshes; the worker holds only the grant."""

import contextvars
import hashlib
import threading
import time

from .context_guard import PREDICT_RUN_ID_KWARGS_KEY, _log_info

GRANT_KWARG = "stored_login_grant"
# Main's worst case: lock wait 5 + provider 10 + rotation save 5 (elitea_core stored_login_refresh); a margin over it
TIMEOUT_S = 30
FAILURE_MEMORY_S = 5   # a refused or failed ask is not repeated by every waiting sub-agent
SUCCESS_MEMORY_S = 300   # shorter than any token life; a long run asks again instead of reusing an expired one


def token_fp(token):
    return hashlib.sha256((token or "").encode()).hexdigest()[:16]


class StoredLoginRefresher:
    """`refresher(configuration_uuid, rejected_token) -> str | None`; None means keep the 401."""

    def __init__(self, rpc, *, run_id, grant, task_name):
        self._rpc, self._run_id, self._grant, self._task_name = rpc, run_id, grant, task_name
        # One Main call per (credential, rejected token): parallel sub-agents wait for it; other credentials do not
        self._guard, self._locks, self._answers = threading.Lock(), {}, {}

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        raise TypeError("StoredLoginRefresher must not be pickled")

    def __repr__(self):
        return f"StoredLoginRefresher(task={self._task_name})"

    def __call__(self, configuration_uuid, rejected_token=None, sharepoint_host=None):
        key = (configuration_uuid, token_fp(rejected_token), sharepoint_host)
        with self._guard:
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:
            answer = self._answers.get(key)
            if answer is not None and time.monotonic() - answer[1] < (SUCCESS_MEMORY_S if answer[0] else FAILURE_MEMORY_S):
                return answer[0]
            token = self._ask(configuration_uuid, rejected_token, sharepoint_host)
            with self._guard:
                self._answers[key] = (token, time.monotonic())
            return token

    def _ask(self, configuration_uuid, rejected_token, sharepoint_host=None):
        extra = {"sharepoint_host": sharepoint_host} if sharepoint_host else {}
        try:
            reply = self._rpc.proxy(TIMEOUT_S).stored_login_access_token(**extra,
                run_id=self._run_id, grant=self._grant, configuration_uuid=configuration_uuid,
                rejected_token_fp=token_fp(rejected_token),
                caller={"kind": "indexer_worker", "task_name": self._task_name, "run_id": self._run_id})
        except Exception as exc:  # pylint: disable=W0718  # includes queue.Empty (proxy timeout)
            _log_info(f"stored-login refresh unavailable: {type(exc).__name__}")
            return None
        if not isinstance(reply, dict) or reply.get("ok") is not True:
            _log_info(f"stored-login refresh refused: {(reply or {}).get('reason_code') if isinstance(reply, dict) else 'bad reply'}")
            return None
        token = reply.get("access_token")
        return token if isinstance(token, str) and token else None


_CURRENT = contextvars.ContextVar("stored_login_grant", default=None)


def begin_stored_login_grant(kwargs):
    """Take the grant out of `kwargs` before anything reads or copies them (child payloads never carry it)."""
    grant = kwargs.pop(GRANT_KWARG, None) if isinstance(kwargs, dict) else None
    return _CURRENT.set(grant if isinstance(grant, str) and grant else None)


def end_stored_login_grant(marker):
    _CURRENT.reset(marker)


def attach_stored_login_refresher(client, kwargs, *, task_name, rpc):
    """Give the run's client a refresher over the run's shared bus node; None when Main granted nothing."""
    grant, run_id = _CURRENT.get(), (kwargs or {}).get(PREDICT_RUN_ID_KWARGS_KEY)
    if grant is None or not isinstance(run_id, str) or rpc is None or client is None:
        return None
    client.stored_login_refresher = StoredLoginRefresher(rpc, run_id=run_id, grant=grant, task_name=task_name)
    return client.stored_login_refresher
