"""The sign-in result of a toolkit test run carries the data the sign-in dialog needs.

The task answers `requires_authorization: true` when a toolkit needs the user's own sign-in. The
dialog needs the endpoints and the app settings to open, and the answer used to hold none of them,
so a caller that only has this answer had to ask a second time. The answer now carries an
`auth_metadata` copy that holds only what the dialog reads: no client secret (only the fact that
the platform holds one), and none of the identity fields of the socket event. Re-breaks if the
result loses the field, lets a client secret through at the top level or inside `resource_metadata`,
carries the event-only keys, changes the socket event, adds the field to a failed run, or adds
the field when nothing is left to show.

The real `methods/indexer_test_toolkit.py` and its `utils` siblings load under a synthetic
package, with the pylon runtime and the SDK boundary stubbed (`tests/test_6691_sync_tools_configured_pat.py`
does the same for the Load Tools method).
"""

import importlib.util
import json
import re
import sys
import types
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import pytest

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
PKG_NAME = "indexer_worker_pkg_sign_in_result"

SERVER_URL = "https://contoso.example/mcp"
AUTHORIZATION_ENDPOINT = "https://login.example/oauth2/v2.0/authorize"
TOKEN_ENDPOINT = "https://login.example/oauth2/v2.0/token"
MASKED_SHAREPOINT_SECRET = "************wxyz"
RAW_MCP_SECRET = "raw-secret-value-9876"

ALLOWED_TOP_LEVEL = {
    "server_url", "resource_metadata_url", "resource_metadata", "authorization_servers", "provided_settings",
}
ALLOWED_SETTINGS = {
    "mcp_client_id", "scopes", "oauth_app_id", "credential_type", "has_mcp_client_secret", "has_pat",
}
OLD_RESULT_KEYS = {"success", "error", "toolkit_config", "tool_name", "requires_authorization"}


class McpAuthorizationRequired(Exception):
    """Stands in for the SDK class; `to_dict` returns the payload the test chose."""

    def __init__(self, message, payload=None):
        super().__init__(message)
        self.payload = payload or {}

    def to_dict(self):
        return deepcopy(self.payload)


def sharepoint_payload():
    """The shape the SharePoint configuration raises: the masked client secret sits in `resource_metadata`."""
    return {
        "message": "Sign in required",
        "server_url": SERVER_URL,
        "resource_metadata_url": f"{SERVER_URL}/.well-known/oauth-protected-resource",
        "www_authenticate": 'Bearer resource_metadata="x"',
        "status": 401,
        "toolkit_type": "sharepoint",
        "resource_metadata": {
            "authorization_servers": ["https://login.example/tenant/v2.0"],
            "oauth_authorization_server": {
                "issuer": "https://login.example/tenant/v2.0",
                "authorization_endpoint": AUTHORIZATION_ENDPOINT,
                "token_endpoint": TOKEN_ENDPOINT,
            },
            "scopes_supported": ["Sites.Read.All"],
            "configuration_uuid": "11111111-2222-3333-4444-555555555555",
            "provided_settings": {
                "mcp_client_id": "app-client-id",
                "mcp_client_secret": MASKED_SHAREPOINT_SECRET,
                "scopes": ["Sites.Read.All"],
            },
        },
    }


class FakeEventNode:
    """Records what the task sends on the event bus."""

    def __init__(self):
        self.sent = []

    def emit(self, name, payload):
        self.sent.append((name, payload))

    def of_type(self, event_type):
        return [payload for _, payload in self.sent if isinstance(payload, dict) and payload.get("type") == event_type]


class _Noop:
    def __init__(self, *args, **kwargs):
        pass


def _stub_package(monkeypatch, name):
    package = types.ModuleType(name)
    package.__path__ = []
    monkeypatch.setitem(sys.modules, name, package)
    return package


def _install_stubs(monkeypatch, event_node, client_state):
    monkeypatch.delenv("ELITEA_SDK_DEV_RELOAD", raising=False)

    pylon_tools = types.ModuleType("pylon.core.tools")
    pylon_tools.log = types.SimpleNamespace(
        info=Mock(), warning=Mock(), error=Mock(), exception=Mock(), debug=Mock(),
    )
    pylon_tools.web = types.SimpleNamespace(method=lambda *_args: (lambda func: func))
    monkeypatch.setitem(sys.modules, "pylon", types.ModuleType("pylon"))
    monkeypatch.setitem(sys.modules, "pylon.core", types.ModuleType("pylon.core"))
    monkeypatch.setitem(sys.modules, "pylon.core.tools", pylon_tools)

    tools_module = types.ModuleType("tools")
    tools_module.worker_core = types.SimpleNamespace(event_node=event_node)
    monkeypatch.setitem(sys.modules, "tools", tools_module)

    tasknode_task = types.ModuleType("tasknode_task")
    tasknode_task.multiprocessing_context = "thread"
    tasknode_task.meta = {"chat_project_id": 7, "project_id": 5}
    tasknode_task.id = "task-1"
    monkeypatch.setitem(sys.modules, "tasknode_task", tasknode_task)

    for name in (
        "elitea_sdk", "elitea_sdk.runtime", "elitea_sdk.runtime.utils", "elitea_sdk.runtime.clients",
        "elitea_sdk.tools", "elitea_sdk.tools.utils",
    ):
        _stub_package(monkeypatch, name)

    sdk_utils = types.ModuleType("elitea_sdk.runtime.utils.utils")
    sdk_utils.PREDICT_RUN_ID_KWARGS_KEY = "predict_run_id"
    sdk_utils.PREDICT_RUN_ID_HEADER = "X-Elitea-Run-Id"
    monkeypatch.setitem(sys.modules, sdk_utils.__name__, sdk_utils)

    serialization = types.ModuleType("elitea_sdk.tools.utils.serialization")
    serialization.NON_FINITE = re.compile(r"\b(?:NaN|-?Infinity)\b")
    serialization.make_json_safe = lambda data: data
    serialization.to_json_primitive = str
    monkeypatch.setitem(sys.modules, serialization.__name__, serialization)

    oauth = types.ModuleType("elitea_sdk.runtime.utils.mcp_oauth")
    oauth.McpAuthorizationRequired = McpAuthorizationRequired
    oauth.extract_user_friendly_mcp_error = lambda exc, headers=None: str(exc)
    oauth.infer_authorization_servers_from_realm = lambda *args, **kwargs: []
    oauth.build_mcp_auth_decision_result = lambda *args, **kwargs: {}
    monkeypatch.setitem(sys.modules, oauth.__name__, oauth)

    class EliteAClient:
        def __init__(self, *args, **kwargs):
            pass

        def test_toolkit_tool(self, **kwargs):
            raise client_state["error"]

    client_module = types.ModuleType("elitea_sdk.runtime.clients.client")
    client_module.EliteAClient = EliteAClient
    monkeypatch.setitem(sys.modules, client_module.__name__, client_module)


def _load(monkeypatch, modname, path):
    spec = importlib.util.spec_from_file_location(modname, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, modname, module)
    spec.loader.exec_module(module)
    return module


# dependency order: each module imports only the ones before it
REAL_UTILS = (
    "constants", "funcs", "mcp_auth_tools", "node_interface", "task_envelope", "credential_slots_support",
    "security_metrics_client", "envelope_guard", "context_guard", "internal_run_token", "stored_login_refresher",
    "credential_resolver", "usage_tool_events",
)


def _load_toolkit_module(monkeypatch):
    for suffix, folder in (("", PLUGIN_ROOT), (".utils", PLUGIN_ROOT / "utils"), (".methods", PLUGIN_ROOT / "methods")):
        package = types.ModuleType(PKG_NAME + suffix)
        package.__path__ = [str(folder)]
        monkeypatch.setitem(sys.modules, PKG_NAME + suffix, package)

    for name in REAL_UTILS:
        _load(monkeypatch, f"{PKG_NAME}.utils.{name}", PLUGIN_ROOT / "utils" / f"{name}.py")

    # the shared agent modules cascade into the rest of the plugin; the task needs only these names from them
    agent_common = types.ModuleType(f"{PKG_NAME}.methods.agent_common")
    agent_common.BUDGET_EXCEEDED_MESSAGES = {}
    agent_common.EVENTNODE_EVENT_NAME = "application_stream_response"
    agent_common.EVENTNODE_FULL_RESPONSE_NAME = "application_full_response"
    agent_common.EVENTNODE_PARTIAL_RESPONSE_NAME = "application_partial_response"
    agent_common.EliteACallback = _Noop
    agent_common.EliteACustomCallback = _Noop
    monkeypatch.setitem(sys.modules, agent_common.__name__, agent_common)

    execution_common = types.ModuleType(f"{PKG_NAME}.utils.agent_execution_common")
    execution_common.create_usage_tool_callback = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, execution_common.__name__, execution_common)

    return _load(
        monkeypatch, f"{PKG_NAME}.methods.indexer_test_toolkit", PLUGIN_ROOT / "methods" / "indexer_test_toolkit.py",
    )


class Harness:
    def __init__(self, module, event_node, client_state):
        self.module = module
        self.event_node = event_node
        self._client_state = client_state

    def run(self, toolkit_config, error):
        """Run the task with a client whose tool call raises `error`; returns the task result."""
        self._client_state["error"] = error
        method = self.module.Method.__new__(self.module.Method)
        method.descriptor = types.SimpleNamespace(config={})
        context_guard = sys.modules[f"{PKG_NAME}.utils.context_guard"]
        return method._indexer_test_toolkit_tool_task(
            stream_id="stream-1",
            message_id="msg-1",
            toolkit_config=toolkit_config,
            tool_name="index_data",
            tool_params={},
            project_id=5,
            **{context_guard.UNADMITTED_KWARG: True},
        )

    def sign_in(self, toolkit_config, payload):
        return self.run(toolkit_config, McpAuthorizationRequired("Sign in required", payload))


@pytest.fixture
def harness(monkeypatch):
    event_node = FakeEventNode()
    client_state = {"error": None}
    _install_stubs(monkeypatch, event_node, client_state)
    return Harness(_load_toolkit_module(monkeypatch), event_node, client_state)


SHAREPOINT_CONFIG = {"type": "sharepoint", "id": 1, "settings": {"site_url": "https://contoso.example/sites/team"}}
MCP_CONFIG = {
    "type": "mcp_example", "id": 2,
    "settings": {"client_id": "cid", "client_secret": RAW_MCP_SECRET},
}


def test_a_sign_in_result_carries_the_dialog_metadata(harness):
    result = harness.sign_in(deepcopy(SHAREPOINT_CONFIG), sharepoint_payload())

    metadata = result["auth_metadata"]
    assert metadata["server_url"] == SERVER_URL
    assert metadata["resource_metadata"]["authorization_servers"] == ["https://login.example/tenant/v2.0"]
    server = metadata["resource_metadata"]["oauth_authorization_server"]
    assert server["authorization_endpoint"] == AUTHORIZATION_ENDPOINT
    assert server["token_endpoint"] == TOKEN_ENDPOINT
    assert metadata["resource_metadata"]["provided_settings"]["mcp_client_id"] == "app-client-id"


def test_a_sign_in_result_holds_no_client_secret(harness):
    sharepoint = harness.sign_in(deepcopy(SHAREPOINT_CONFIG), sharepoint_payload())
    mcp = harness.sign_in(deepcopy(MCP_CONFIG), {"server_url": SERVER_URL, "message": "Sign in required"})

    # the quoted key: `has_mcp_client_secret` is allowed and holds the plain fact that a secret exists
    sent = json.dumps(sharepoint)
    assert '"mcp_client_secret"' not in sent and "wxyz" not in sent
    assert sharepoint["auth_metadata"]["resource_metadata"]["provided_settings"]["has_mcp_client_secret"] is True

    sent = json.dumps(mcp)
    assert '"mcp_client_secret"' not in sent and "raw-secret-value" not in sent and "9876" not in sent
    assert mcp["auth_metadata"]["provided_settings"]["has_mcp_client_secret"] is True
    assert mcp["auth_metadata"]["provided_settings"]["mcp_client_id"] == "cid"


def test_the_sign_in_event_still_sends_the_full_metadata(harness):
    harness.sign_in(deepcopy(SHAREPOINT_CONFIG), sharepoint_payload())

    events = harness.event_node.of_type("mcp_authorization_required")
    assert len(events) == 1
    metadata = events[0]["response_metadata"]
    assert metadata["chat_project_id"] == 7
    assert metadata["toolkit_type"] == "sharepoint"
    assert metadata["resource_metadata"]["provided_settings"]["mcp_client_secret"] == MASKED_SHAREPOINT_SECRET


def test_a_failed_tool_result_has_no_auth_metadata(harness):
    result = harness.run(deepcopy(SHAREPOINT_CONFIG), RuntimeError("boom"))

    assert result["success"] is False
    assert "auth_metadata" not in result
    assert "requires_authorization" not in result


def test_the_sign_in_result_keeps_its_other_keys(harness):
    result = harness.sign_in(deepcopy(SHAREPOINT_CONFIG), sharepoint_payload())

    assert set(result) == OLD_RESULT_KEYS | {"auth_metadata"}
    assert result["success"] is False
    assert result["requires_authorization"] is True
    assert result["error"] == "Sign in required"
    assert result["tool_name"] == "index_data"
    assert result["toolkit_config"]["type"] == "sharepoint"


def test_the_result_metadata_keeps_only_the_allowed_keys(harness):
    raw = {
        "server_url": SERVER_URL,
        "resource_metadata_url": None,
        "message": "m",
        "www_authenticate": "Bearer",
        "status": 401,
        "tool_name": "t",
        "toolkit_name": "n",
        "toolkit_type": "sharepoint",
        "toolkit_id": 3,
        "chat_project_id": 7,
        "authorization_servers": ["https://login.example/tenant/v2.0"],
        "resource_metadata": {
            "scopes_supported": ["a"],
            "provided_settings": {
                "mcp_client_id": "cid", "mcp_client_secret": "****abcd", "access_token": "tok", "scopes": ["a"],
                "oauth_app_id": None, "credential_type": "oauth", "has_pat": True, "has_mcp_client_secret": False,
            },
        },
        "provided_settings": {"mcp_client_secret": "****abcd", "client_secret": "raw", "mcp_client_id": "cid"},
    }

    kept = harness.module.sign_in_auth_metadata(raw)

    assert set(kept) <= ALLOWED_TOP_LEVEL
    assert "resource_metadata_url" not in kept
    assert set(kept["provided_settings"]) <= ALLOWED_SETTINGS
    assert kept["provided_settings"] == {"mcp_client_id": "cid", "has_mcp_client_secret": True}
    nested = kept["resource_metadata"]["provided_settings"]
    assert set(nested) <= ALLOWED_SETTINGS
    assert nested["has_mcp_client_secret"] is True and "oauth_app_id" not in nested
    assert nested["credential_type"] == "oauth" and nested["has_pat"] is True and nested["scopes"] == ["a"]
    assert kept["resource_metadata"]["scopes_supported"] == ["a"]
    assert "tok" not in json.dumps(kept) and "abcd" not in json.dumps(kept)


def test_the_result_metadata_drops_empty_and_unusable_input(harness):
    sign_in_auth_metadata = harness.module.sign_in_auth_metadata

    assert sign_in_auth_metadata({"provided_settings": {"mcp_client_secret": ""}, "server_url": None}) == {}
    assert sign_in_auth_metadata({"provided_settings": {"other": "x"}}) == {}
    assert sign_in_auth_metadata({"resource_metadata": "not an object", "provided_settings": ["x"]}) == {}
    emptied = sign_in_auth_metadata({"resource_metadata": {"issuer": "i", "provided_settings": {"x": 1}}})
    assert emptied == {}
    for not_a_dict in (None, [], "text", 0, ()):
        assert sign_in_auth_metadata(not_a_dict) == {}
    assert sign_in_auth_metadata({}) == {}


def test_resource_metadata_keeps_only_the_keys_the_dialog_reads(harness):
    raw = sharepoint_payload()
    raw["resource_metadata"]["client_secret"] = "raw-client-secret"
    raw["resource_metadata"]["api_key"] = "raw-api-key"

    kept = harness.module.sign_in_auth_metadata(raw)["resource_metadata"]

    assert set(kept) == {
        "authorization_servers", "oauth_authorization_server", "scopes_supported", "provided_settings",
    }
    assert kept["authorization_servers"] == ["https://login.example/tenant/v2.0"]
    assert kept["scopes_supported"] == ["Sites.Read.All"]
    dumped = json.dumps(kept)
    assert "raw-client-secret" not in dumped and "raw-api-key" not in dumped


def test_the_authorization_server_keeps_only_its_discovery_keys(harness):
    raw = sharepoint_payload()
    raw["resource_metadata"]["oauth_authorization_server"]["client_secret"] = "raw-client-secret"
    raw["resource_metadata"]["oauth_authorization_server"]["grant_types_supported"] = ["authorization_code"]

    kept = harness.module.sign_in_auth_metadata(raw)["resource_metadata"]["oauth_authorization_server"]

    assert kept == {
        "issuer": "https://login.example/tenant/v2.0",
        "authorization_endpoint": AUTHORIZATION_ENDPOINT,
        "token_endpoint": TOKEN_ENDPOINT,
        "grant_types_supported": ["authorization_code"],
    }


def test_an_authorization_server_that_is_not_an_object_is_dropped(harness):
    raw = sharepoint_payload()
    raw["resource_metadata"]["oauth_authorization_server"] = "https://login.example/tenant/v2.0"

    kept = harness.module.sign_in_auth_metadata(raw)["resource_metadata"]

    assert "oauth_authorization_server" not in kept
    assert kept["authorization_servers"] == ["https://login.example/tenant/v2.0"]


def test_a_top_level_value_that_is_not_plain_is_dropped(harness):
    raw = sharepoint_payload()
    raw["server_url"] = {"url": SERVER_URL, "token": "raw-token"}
    raw["authorization_servers"] = [{"issuer": "x", "token": "raw-token"}]

    kept = harness.module.sign_in_auth_metadata(raw)

    assert "server_url" not in kept
    assert "authorization_servers" not in kept
    assert "raw-token" not in json.dumps(kept)
    assert kept["resource_metadata_url"] == f"{SERVER_URL}/.well-known/oauth-protected-resource"


def test_a_settings_value_that_is_not_plain_is_dropped(harness):
    raw = sharepoint_payload()
    raw["provided_settings"] = {"mcp_client_id": "cid", "scopes": {"read": True, "password": "raw-password"}}
    raw["resource_metadata"]["provided_settings"]["scopes"] = {"read": True, "password": "raw-password"}

    kept = harness.module.sign_in_auth_metadata(raw)

    assert kept["provided_settings"] == {"mcp_client_id": "cid"}
    assert "scopes" not in kept["resource_metadata"]["provided_settings"]
    assert kept["resource_metadata"]["provided_settings"]["mcp_client_id"] == "app-client-id"
    assert "raw-password" not in json.dumps(kept)


def test_a_platform_held_secret_flag_is_kept(harness):
    raw = {
        "provided_settings": {"has_mcp_client_secret": True, "mcp_client_id": "cid"},
        "resource_metadata": {"provided_settings": {"has_mcp_client_secret": True}},
    }

    kept = harness.module.sign_in_auth_metadata(raw)

    assert kept["provided_settings"] == {"mcp_client_id": "cid", "has_mcp_client_secret": True}
    assert kept["resource_metadata"]["provided_settings"] == {"has_mcp_client_secret": True}


def test_the_result_metadata_does_not_change_its_input(harness):
    raw = {
        "server_url": SERVER_URL,
        "chat_project_id": 7,
        "resource_metadata": sharepoint_payload()["resource_metadata"],
        "provided_settings": {"mcp_client_secret": "****abcd", "mcp_client_id": "cid"},
    }
    before = deepcopy(raw)

    kept = harness.module.sign_in_auth_metadata(raw)
    kept["resource_metadata"]["scopes_supported"].append("added")
    kept["resource_metadata"]["oauth_authorization_server"]["issuer"] = "changed"

    assert raw == before


def test_a_sign_in_result_without_metadata_has_no_auth_metadata_key(harness):
    result = harness.sign_in(deepcopy(SHAREPOINT_CONFIG), {"message": "Sign in required", "status": 401})

    assert set(result) == OLD_RESULT_KEYS
    assert result["requires_authorization"] is True
