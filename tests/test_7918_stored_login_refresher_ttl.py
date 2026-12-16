import utils.stored_login_refresher as slr
from utils.context_guard import PREDICT_RUN_ID_KWARGS_KEY
from test_7916_stored_login_refresher import Bus, attached


def test_a_token_is_asked_for_again_once_its_memory_expires(monkeypatch):
    # #7918: a SharePoint host token is asked with no rejected token, so the key never changes in a long run
    bus = Bus({"ok": True, "access_token": "fresh"})
    client = attached({slr.GRANT_KWARG: "g", PREDICT_RUN_ID_KWARGS_KEY: "run-1"}, bus)
    now = [100.0]
    monkeypatch.setattr(slr.time, "monotonic", lambda: now[0])
    client.stored_login_refresher("uuid-s", None, sharepoint_host="contoso.sharepoint.com")
    client.stored_login_refresher("uuid-s", None, sharepoint_host="contoso.sharepoint.com")
    assert len(bus.calls) == 1
    now[0] += slr.SUCCESS_MEMORY_S + 1
    client.stored_login_refresher("uuid-s", None, sharepoint_host="contoso.sharepoint.com")
    assert len(bus.calls) == 2
