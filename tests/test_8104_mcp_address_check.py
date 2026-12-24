"""#8104: Main can limit the connection to public addresses, and no secret of the connection is logged or returned."""
import ast
import logging
import sys
from pathlib import Path

from test_6691_sync_tools_configured_pat import (  # pylint: disable=W0611
    PKG_NAME, URL, _call, boundary, sync_tools,
)

MODULE = Path(__file__).resolve().parents[1] / "module.py"


def test_the_allowed_hosts_reach_the_sdk_and_an_empty_list_counts(sync_tools, boundary):
    _call(sync_tools, internal_hosts=[])
    assert boundary.discover_mcp_tools.call_args.kwargs["internal_hosts"] == []


def test_a_call_without_them_is_as_before(sync_tools, boundary):
    _call(sync_tools)
    assert "internal_hosts" not in boundary.discover_mcp_tools.call_args.kwargs


def test_an_sdk_without_the_check_does_not_connect(sync_tools, boundary):
    boundary.discover_mcp_tools.side_effect = TypeError("unexpected keyword argument 'internal_hosts'")
    assert _call(sync_tools, internal_hosts=[])["success"] is False
    boundary.discover_mcp_tools.assert_called_once()


def test_a_failure_shows_no_header_token_or_url_secret(sync_tools, boundary):
    boundary.has_configured_authorization.return_value = True
    boundary.merge_oauth_authorization.return_value = (
        {"Authorization": "Bearer sekret-token", "X-Api-Key": "key-123456"}, False)
    boundary.discover_mcp_tools.side_effect = ValueError(
        "Illegal header value b'Bearer sekret-token' or key-123456, sekret-token "
        "for https://me:pw123@mcp.example.test/mcp?key=abc#x")

    result = _call(sync_tools, url="https://me:pw123@mcp.example.test/mcp?key=abc")

    log = sys.modules["pylon.core.tools"].log
    logged = " ".join(str(call.args[0]) for name in ("debug", "info", "warning", "error")
                      for call in getattr(log, name).call_args_list)
    for secret in ("sekret", "key-123456", "pw123", "key=abc"):
        assert secret not in result["error"]
        assert secret not in logged
    assert "https://mcp.example.test/mcp" in result["error"]


def test_short_header_values_are_masked_as_whole_words(sync_tools, boundary):
    boundary.merge_oauth_authorization.return_value = ({"X-Api-Key": "k3y-99", "X-Mode": "on"}, False)
    boundary.discover_mcp_tools.side_effect = ValueError("bad key 'k3y-99' on connection")
    assert _call(sync_tools)["error"].endswith("bad key '***' *** connection")


def test_a_missing_url_is_an_error_result(sync_tools, boundary):
    boundary.discover_mcp_tools.side_effect = ValueError("no url")
    assert _call(sync_tools, url=None)["success"] is False


def test_the_http_libraries_do_not_log_urls_in_the_tasks_own_process(sync_tools, monkeypatch):
    levels = {name: logging.getLogger(name).level for name in ("httpx", "httpcore", "mcp")}
    monkeypatch.setattr(sys.modules["tasknode_task"], "multiprocessing_context", "fork")
    try:
        _call(sync_tools)   # the Load Tools button
        assert {logging.getLogger(name).level for name in levels} == {logging.WARNING}
    finally:
        for name, level in levels.items():
            logging.getLogger(name).setLevel(level)


def test_both_task_names_are_registered_and_removed():
    calls = [(node.func.attr, node.args[1].value) for node in ast.walk(ast.parse(MODULE.read_text()))
             if isinstance(node, ast.Call) and getattr(node.func, "attr", "") in ("register_task", "unregister_task")
             and len(node.args) > 1 and isinstance(node.args[1], ast.Constant)]
    for name in ("indexer_mcp_sync_tools", "indexer_mcp_load_toolkit_tools"):
        assert ("register_task", name) in calls and ("unregister_task", name) in calls
