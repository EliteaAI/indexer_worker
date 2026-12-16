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


class SlowBus(Bus):
    """Main answering after a delay, per credential: shows whether one credential waits for another."""

    def __init__(self, delay, reply=None, error=None):
        super().__init__(reply, error)
        self.delay = delay

    def proxy(self, timeout_s):
        inner = super().proxy(timeout_s)
        delay = self.delay

        class Proxy:
            def stored_login_access_token(self, **kwargs):
                import time as _t
                _t.sleep(delay)
                return inner.stored_login_access_token(**kwargs)
        return Proxy()


def test_two_credentials_renew_at_the_same_time():
    """Review finding: Jira and Confluence must not wait for each other's renewal."""
    import threading
    import time
    bus = SlowBus(0.3, {"ok": True, "access_token": "fresh"})
    client = attached({slr.GRANT_KWARG: "g", PREDICT_RUN_ID_KWARGS_KEY: "run-1"}, bus)
    started = time.monotonic()
    threads = [threading.Thread(target=client.stored_login_refresher, args=(uuid_, "old"))
               for uuid_ in ("uuid-jira", "uuid-confluence")]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert time.monotonic() - started < 0.55 and len(bus.calls) == 2


def test_a_failed_renewal_is_not_repeated_by_every_waiting_sub_agent():
    """Review finding: with Main down, 8 parallel sub-agents must not each wait a full timeout in turn."""
    import threading
    bus = SlowBus(0.1, error=TimeoutError())
    client = attached({slr.GRANT_KWARG: "g", PREDICT_RUN_ID_KWARGS_KEY: "run-1"}, bus)
    results = []
    threads = [threading.Thread(target=lambda: results.append(client.stored_login_refresher("uuid-j", "old")))
               for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert results == [None] * 8 and len(bus.calls) == 1


def test_a_failure_is_forgotten_after_a_few_seconds(monkeypatch):
    bus = Bus(error=TimeoutError())
    client = attached({slr.GRANT_KWARG: "g", PREDICT_RUN_ID_KWARGS_KEY: "run-1"}, bus)
    now = [100.0]
    monkeypatch.setattr(slr.time, "monotonic", lambda: now[0])
    client.stored_login_refresher("uuid-j", "old")
    client.stored_login_refresher("uuid-j", "old")
    now[0] += slr.FAILURE_MEMORY_S + 1
    client.stored_login_refresher("uuid-j", "old")
    assert len(bus.calls) == 2


def test_the_fingerprint_matches_main():
    """Review finding: Main compares this value with its own copy (elitea_core stored_login_grant.token_fp)."""
    assert slr.token_fp("known-token") == "49e2e40e591e6135"


def test_only_the_three_agent_tasks_keep_the_grant():
    """Review finding: pins which tasks take the grant before enforce_envelope; any other task drops it there.

    A new task that should refresh stored logins must call begin_stored_login_grant before enforce_envelope and be
    added here on purpose.
    """
    import pathlib
    methods = pathlib.Path(__file__).resolve().parents[1] / "methods"
    takers = sorted(p.name for p in methods.glob("*.py") if "begin_stored_login_grant(kwargs)" in p.read_text())
    assert takers == ["indexer_agent.py", "indexer_predict_agent.py", "indexer_test_toolkit.py"]
    for name in takers:
        text = (methods / name).read_text()
        assert text.index("begin_stored_login_grant(kwargs)") < text.index("enforce_envelope(kwargs)")


def test_the_worker_waits_longer_than_main_can_take():
    """Review finding: a worker giving up first keeps the 401 although Main rotated the login successfully.
    Main's worst case = lock wait (5) + provider call (10) + rotation save RPC (5)."""
    assert slr.TIMEOUT_S >= 5 + 10 + 5 + 5


def test_a_sharepoint_host_token_is_asked_for_and_kept_apart_from_the_graph_token():
    # #7918: SharePoint site navigation needs a SharePoint REST token of the site's host
    kwargs = {slr.GRANT_KWARG: "grant-secret", PREDICT_RUN_ID_KWARGS_KEY: "run-1"}
    bus = Bus({"ok": True, "access_token": "fresh"})
    client = attached(kwargs, bus)
    client.stored_login_refresher("uuid-s", None)
    client.stored_login_refresher("uuid-s", None, sharepoint_host="contoso.sharepoint.com")
    assert "sharepoint_host" not in bus.calls[0][1]
    assert bus.calls[1][1]["sharepoint_host"] == "contoso.sharepoint.com"
