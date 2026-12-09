"""#7916: the worker side of the mid-run stored-login refresh.

Main puts a grant secret on the run's kwargs. The worker takes it off before anything copies the kwargs (child payloads
and traces must never carry it), and hangs a refresher on the run's client. The refresher sends only the grant, the
run id, the configuration uuid and a fingerprint of the rejected token; it returns the access token or None.
"""

import copy
import pickle

import pytest

from utils import stored_login_refresher as slr
from utils.context_guard import PREDICT_RUN_ID_KWARGS_KEY


class Bus:
    def __init__(self, reply=None, error=None):
        self.calls, self.reply, self.error = [], reply, error

    def proxy(self, timeout_s):
        bus = self

        class Proxy:
            def stored_login_access_token(self, **kwargs):
                bus.calls.append((timeout_s, kwargs))
                if bus.error:
                    raise bus.error
                return bus.reply
        return Proxy()


class Client:
    pass


def attached(kwargs, bus):
    marker = slr.begin_stored_login_grant(kwargs)
    try:
        client = Client()
        slr.attach_stored_login_refresher(client, kwargs, task_name="indexer_agent", rpc=bus)
        return client
    finally:
        slr.end_stored_login_grant(marker)


def test_the_grant_leaves_the_kwargs_and_the_refresher_asks_main():
    kwargs = {slr.GRANT_KWARG: "grant-secret", PREDICT_RUN_ID_KWARGS_KEY: "run-1"}
    bus = Bus({"ok": True, "access_token": "fresh"})
    client = attached(kwargs, bus)
    assert slr.GRANT_KWARG not in kwargs
    assert client.stored_login_refresher("uuid-j", "old-token") == "fresh"
    [(timeout, sent)] = bus.calls
    assert timeout == slr.TIMEOUT_S
    assert sent == {"run_id": "run-1", "grant": "grant-secret", "configuration_uuid": "uuid-j",
                    "rejected_token_fp": slr.token_fp("old-token"),
                    "caller": {"kind": "indexer_worker", "task_name": "indexer_agent", "run_id": "run-1"}}
    assert "old-token" not in repr(sent)   # only a fingerprint of the rejected token goes out


@pytest.mark.parametrize("kwargs", [
    {PREDICT_RUN_ID_KWARGS_KEY: "run-1"},                       # Main granted nothing
    {slr.GRANT_KWARG: "", PREDICT_RUN_ID_KWARGS_KEY: "run-1"},
    {slr.GRANT_KWARG: "g"},                                     # no run id
])
def test_no_grant_no_refresher(kwargs):
    assert not hasattr(attached(kwargs, Bus()), "stored_login_refresher")


@pytest.mark.parametrize("bus", [
    Bus({"ok": False, "reason_code": "NO_GRANT"}), Bus("nonsense"), Bus({"ok": True}), Bus(error=TimeoutError()),
])
def test_a_refusal_or_bus_failure_keeps_the_401(bus):
    client = attached({slr.GRANT_KWARG: "g", PREDICT_RUN_ID_KWARGS_KEY: "run-1"}, bus)
    assert client.stored_login_refresher("uuid-j", "old") is None


def test_the_refresher_is_never_copied_into_a_payload_or_pickled():
    client = attached({slr.GRANT_KWARG: "grant-secret", PREDICT_RUN_ID_KWARGS_KEY: "run-1"}, Bus())
    refresher = client.stored_login_refresher
    assert copy.deepcopy(refresher) is refresher
    assert "grant-secret" not in repr(refresher)
    with pytest.raises(TypeError):
        pickle.dumps(refresher)


def test_the_grant_is_gone_after_the_task():
    kwargs = {slr.GRANT_KWARG: "g", PREDICT_RUN_ID_KWARGS_KEY: "run-1"}
    attached(kwargs, Bus())
    late = Client()
    assert slr.attach_stored_login_refresher(late, {PREDICT_RUN_ID_KWARGS_KEY: "run-1"},
                                             task_name="indexer_agent", rpc=Bus()) is None


def test_parallel_sub_agents_with_the_same_rejected_token_make_one_main_call():
    """In-process parallel sub-agents share the run's client: all get a 401 for the same token at once."""
    import threading
    bus = Bus({"ok": True, "access_token": "fresh"})
    client = attached({slr.GRANT_KWARG: "g", PREDICT_RUN_ID_KWARGS_KEY: "run-1"}, bus)
    results = []
    threads = [threading.Thread(target=lambda: results.append(client.stored_login_refresher("uuid-j", "old")))
               for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert results == ["fresh"] * 8 and len(bus.calls) == 1
    # a later 401 for the new token is a new renewal
    client.stored_login_refresher("uuid-j", "fresh")
    assert len(bus.calls) == 2


def test_a_task_that_takes_no_grant_drops_it_at_the_envelope_check():
    """Review finding: e.g. indexer_mcp_sync_tools never takes the grant; it must not linger in its kwargs."""
    from utils.envelope_guard import enforce_envelope
    kwargs = {slr.GRANT_KWARG: "g"}
    try:
        enforce_envelope(kwargs)
    except Exception:  # pylint: disable=W0718  # a missing envelope is refused; the grant is gone either way
        pass
    assert slr.GRANT_KWARG not in kwargs
