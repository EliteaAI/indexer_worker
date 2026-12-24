#!/usr/bin/python3
# coding=utf-8

#   Copyright 2024 EPAM Systems
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.

""" Method for Testing Toolkit Tools """
from copy import deepcopy as copy
import json
import traceback
from typing import Optional, Any
from uuid import uuid4

from pylon.core.tools import log  # pylint: disable=E0611,E0401
from elitea_sdk.tools.utils.serialization import NON_FINITE, make_json_safe, to_json_primitive
from pylon.core.tools import web  # pylint: disable=E0611,E0401

from tools import worker_core  # pylint: disable=E0401

from elitea_sdk.runtime.utils.mcp_oauth import McpAuthorizationRequired, extract_user_friendly_mcp_error
from elitea_sdk.runtime.utils.utils import PREDICT_RUN_ID_HEADER, PREDICT_RUN_ID_KWARGS_KEY

from ..utils.context_guard import (
    ContextRejected, RunRpcNode, enforce_execution_context, refusal_text, rejection_message, takes_unadmitted_read,
)
from ..utils.credential_resolver import attach_credential_resolver, governed_credential_code
from ..utils.envelope_guard import enforce_envelope
from ..utils.run_log_context import with_run_log_context
from ..utils.stored_login_refresher import (
    attach_stored_login_refresher, begin_stored_login_grant, end_stored_login_grant,
)
from ..utils.internal_run_token import attach_run_token, begin_run_token, end_run_token
from ..utils.funcs import (
    normalize_mcp_auth_metadata_urls,
    backfill_mcp_auth_metadata,
    budget_exceeded_error_code,
)
from ..utils.mcp_auth_tools import build_provided_settings_from_mcp_settings
from ..utils.node_interface import NodeEventInterface, EventTypes, NodeEvent, InitiatorType

# Import shared components from the agent common module
from .agent_common import (
    BUDGET_EXCEEDED_MESSAGES,
    EVENTNODE_EVENT_NAME,
    EVENTNODE_FULL_RESPONSE_NAME,
    EVENTNODE_PARTIAL_RESPONSE_NAME,
    EliteACallback,
    EliteACustomCallback,
)
from ..utils.agent_execution_common import create_usage_tool_callback
from ..utils.usage_tool_events import (
    ATTRIBUTION_HEADER,
    TRIGGER_SOURCE_KWARGS_KEY,
    attribution_header,
    attribution_signing_key,
    tool_spend_signer,
)

INDEX_TOOL_NAME = 'index_data'

def build_mcp_auth_metadata(
    exception: 'McpAuthorizationRequired',
    toolkit_config: dict,
    chat_project_id: Optional[int] = None
) -> dict:
    """
    Build authorization metadata for MCP authorization required events.

    This function centralizes the logic for building auth_metadata that includes
    provided_settings information for pre-built MCP toolkits.

    Args:
        exception: The McpAuthorizationRequired exception
        toolkit_config: Toolkit configuration dict
        chat_project_id: Optional chat project ID to include in metadata

    Returns:
        Dictionary containing authorization metadata with provided_settings if applicable
    """
    auth_metadata = normalize_mcp_auth_metadata_urls(exception.to_dict()) or {}
    backfill_mcp_auth_metadata(auth_metadata, toolkit_config)

    if chat_project_id is not None:
        auth_metadata['chat_project_id'] = chat_project_id

    # For all MCP toolkits, add provided_settings info
    toolkit_type = toolkit_config.get('type', '')
    if toolkit_type == 'mcp' or toolkit_type.startswith('mcp_') or toolkit_config.get('settings', {}).get('server_name'):
        settings = toolkit_config.get('settings', {})
        provided_settings = build_provided_settings_from_mcp_settings(settings)
        if provided_settings:
            auth_metadata['provided_settings'] = provided_settings

    return auth_metadata


# The sign-in result crosses to the browser through the app frame, so it carries only what the sign-in dialog reads.
SIGN_IN_METADATA_KEYS = (
    'server_url', 'resource_metadata_url', 'resource_metadata', 'authorization_servers', 'provided_settings',
)
SIGN_IN_SETTINGS_KEYS = (
    'mcp_client_id', 'scopes', 'oauth_app_id', 'credential_type', 'has_mcp_client_secret', 'has_pat',
)
SIGN_IN_RESOURCE_KEYS = ('authorization_servers', 'scopes_supported', 'resource')
SIGN_IN_DISCOVERY_KEYS = (
    'issuer', 'authorization_endpoint', 'token_endpoint', 'registration_endpoint', 'revocation_endpoint',
    'userinfo_endpoint', 'grant_types_supported', 'code_challenge_methods_supported',
    'token_endpoint_auth_methods_supported', 'scopes_supported',
)


def _is_plain_value(value: Any) -> bool:
    """A string, a number, a bool, or a list of strings: a value that cannot carry a nested key out."""
    if isinstance(value, (str, int, float, bool)):
        return True
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _pick_plain(source: Any, allowed_keys: tuple) -> dict:
    """The allowed keys of a dict whose value is plain. Everything else is dropped, so a new key never leaks."""
    if not isinstance(source, dict):
        return {}
    return {key: copy(source[key]) for key in allowed_keys if _is_plain_value(source.get(key))}


def _sign_in_provided_settings(settings: Any) -> dict:
    """The dialog's view of provided_settings: the allowed keys, and the fact that a client secret exists, never its value."""
    kept = _pick_plain(settings, SIGN_IN_SETTINGS_KEYS)
    if isinstance(settings, dict) and settings.get('mcp_client_secret'):
        kept['has_mcp_client_secret'] = True
    return kept


def _sign_in_resource_metadata(resource_metadata: Any) -> dict:
    """The keys of the protected resource metadata the dialog reads, plus its filtered provided_settings."""
    if not isinstance(resource_metadata, dict):
        return {}
    kept = _pick_plain(resource_metadata, SIGN_IN_RESOURCE_KEYS)
    server = _pick_plain(resource_metadata.get('oauth_authorization_server'), SIGN_IN_DISCOVERY_KEYS)
    if server:
        kept['oauth_authorization_server'] = server
    settings = _sign_in_provided_settings(resource_metadata.get('provided_settings'))
    if settings:
        kept['provided_settings'] = settings
    return kept


def sign_in_auth_metadata(auth_metadata: Any) -> dict:
    """Copy of build_mcp_auth_metadata output that is safe to return in the sign-in result.

    Keeps only allowed keys with plain values (a string, a number, a bool or a list of strings) at each level:
    the top level, resource_metadata, its oauth_authorization_server and both provided_settings (a SharePoint
    credential puts its masked client secret in the nested one, which becomes a flag). The input is not changed:
    the socket event still sends it whole. A value that is not a dict gives {}.
    """
    if not isinstance(auth_metadata, dict):
        return {}
    kept = {}
    for key in SIGN_IN_METADATA_KEYS:
        value = auth_metadata.get(key)
        if key == 'provided_settings':
            value = _sign_in_provided_settings(value)
        elif key == 'resource_metadata':
            value = _sign_in_resource_metadata(value)
        elif _is_plain_value(value):
            value = copy(value)
        else:
            value = None
        if value is not None and value != {}:
            kept[key] = value
    return kept


def safe_json_dumps(data: Any, indent: int = 2, fallback_prefix: str = "Serialization failed: ") -> str:
    """
    Safely serialize data to JSON string with fallback to str() if JSON serialization fails.

    Args:
        data: Data to serialize
        indent: JSON indentation
        fallback_prefix: Prefix to add when falling back to str()

    Returns:
        JSON string or string representation if JSON fails
    """
    try:
        rendered = json.dumps(data, indent=indent, ensure_ascii=False, default=to_json_primitive)
        if NON_FINITE.search(rendered):
            # json.dumps writes NaN and Infinity bare, which JSON.parse rejects --
            # and the UI parses before it renders a result as JSON, so one missing
            # value in a pandas-backed result would blank the whole panel.
            rendered = json.dumps(
                make_json_safe(data), indent=indent, ensure_ascii=False, default=to_json_primitive,
            )
        return rendered
    except (TypeError, ValueError, RecursionError) as e:
        log.warning(f"JSON serialization failed: {e}, falling back to str()")
        return f"{fallback_prefix}{str(data)}"


def clean_for_json_serialization(data: Any, fallback_message: str = "Could not serialize data",
                                 _seen: frozenset = frozenset()) -> Any:
    """
    Clean data to ensure JSON serializability by filtering out non-serializable objects recursively.

    Args:
        data: Data to clean (can be dict, list, or any other type)
        fallback_message: Message to return in case of serialization errors

    Returns:
        Data containing only JSON-serializable values
    """
    try:
        if isinstance(data, (dict, list)):
            # A self-referential result recursed ~1000 deep and then failed to
            # serialize, degrading the whole payload to a repr.
            if id(data) in _seen:
                return "<circular reference>"
            _seen = _seen | {id(data)}
        if isinstance(data, dict):
            cleaned = {}
            for k, v in data.items():
                # events_dispatched is always internal SDK bookkeeping: summarize it instead
                # of dropping/serializing it verbatim, regardless of its value type.
                if isinstance(k, str) and k.lower() == 'events_dispatched':
                    cleaned[k] = f"<{len(v)} events (cleaned for serialization)>" if isinstance(v, list) \
                        else "<events (cleaned for serialization)>"
                    continue

                key_is_suspect = isinstance(k, str) and any(keyword in k.lower() for keyword in [
                    'client', 'instance', 'callback', 'llm_instance'
                ])
                # Only drop the entry based on its *key name* when the value itself is not
                # already a plain, JSON-safe type (str/int/float/bool/None/dict/list). Real
                # tool results frequently contain legitimately serializable fields whose
                # names happen to contain these substrings (e.g. "client_id", "instances",
                # "clientMutationId"); blanket-dropping those by key name alone was silently
                # emptying otherwise-successful results, which then fell back to the
                # misleading "Tool executed successfully" placeholder (EL-6421).
                if key_is_suspect and not isinstance(v, (str, int, float, bool, type(None), dict, list)):
                    continue

                # Recursively clean both key and value. A None VALUE is real data --
                # gitlab's `author` is null for an unassigned issue -- so it must
                # survive; only a value cleaning rejected is dropped.
                if isinstance(k, (str, int, float, bool, type(None))):
                    cleaned[k] = clean_for_json_serialization(v, fallback_message, _seen)
            return cleaned
        elif isinstance(data, list):
            return [clean_for_json_serialization(item, fallback_message, _seen) for item in data]
        elif isinstance(data, (str, int, float, bool, type(None))):
            return data
        else:
            # For non-serializable objects, check if it's a known problematic type
            obj_type_name = type(data).__name__
            if any(keyword in obj_type_name.lower() for keyword in ['client', 'callback', 'handler', 'instance']):
                return f"<{obj_type_name} object (not serializable)>"
            # The same conversion the model's copy of this result gets, so the
            # panel and the trace agree: ISO datetimes, no memory addresses. Clean
            # the result too: to_json_primitive expands a dataclass or model into a
            # dict whose own values may still be unserializable, and json.dumps
            # would then reject the WHOLE payload into a repr. This terminates
            # because an unknown object converts to a str.
            converted = to_json_primitive(data)
            if converted is data or isinstance(converted, str):
                return converted
            return clean_for_json_serialization(converted, fallback_message, _seen)
    except (Exception, RecursionError):
        # A self-referential structure recurses until the stack gives out; the
        # message is a better panel result than an escaped error.
        return fallback_message


_SECRET_KEY_PARTS = ('token', 'password', 'secret', 'api_key', 'apikey', 'private_key', 'connection_string',
                     'access_key', 'credential', 'authorization', 'cookie')


def mask_toolkit_config(data: Any) -> Any:
    """Copy safe for the browser: expanded credentials collapse to their reference, secret-named keys masked."""
    if isinstance(data, dict):
        if 'configuration_uuid' in data or 'configuration_type' in data:
            return {k: data[k] for k in ('elitea_title', 'configuration_type', 'configuration_uuid') if k in data}
        return {
            k: ('***' if isinstance(k, str) and v and any(p in k.lower() for p in _SECRET_KEY_PARTS)
                and not isinstance(v, (dict, list, bool)) else mask_toolkit_config(v))
            for k, v in data.items()
        }
    if isinstance(data, list):
        return [mask_toolkit_config(item) for item in data]
    return data


def clean_toolkit_config_for_events(toolkit_config: Any, fallback_message: str) -> Any:
    return mask_toolkit_config(clean_for_json_serialization(toolkit_config, fallback_message))


def test_error(
        node_interface: NodeEventInterface, toolkit_config: dict, tool_name: str,
        error_message: str, message_id: str, tasknode_task_meta: dict,
        execution_generation: Optional[str] = None,
        budget_error_code: Optional[str] = None,
        refusal_code: Optional[str] = None,
) -> dict:
    """Handle test execution errors with proper event emission

    budget_error_code carries the budget scope that blocked the call, so the UI can show
    its own wording and a usage link instead of the raw provider payload.

    refusal_code (C-1009, #7229): a governed refusal. The message is the readable `{code, error}` the chat renders
    as its refusal card, and no stack trace is shown or stored: a refusal is not a failure to debug.
    """
    exception_uid = str(uuid4())
    error = str(traceback.format_exc())
    if refusal_code:
        # the trace stays in the server log under the support reference the card shows (#6756)
        log.warning(f"governed refusal {refusal_code} ref={exception_uid}\n{error}")
        error_message = refusal_text(refusal_code, error_message, ref=exception_uid)
        error = error_message

    # Clean toolkit_config to ensure JSON serializability
    clean_toolkit_config = clean_toolkit_config_for_events(
        toolkit_config,
        "Could not serialize toolkit_config"
    )

    # The stacktrace is surfaced as a synthetic tool call so it can be inspected, but for a
    # budget block it is noise: the trace is already reachable from the error frame's
    # "Error debugging info" expander, and rendering it as tool output puts a wall of
    # provider internals above the one sentence the user needs.
    if not budget_error_code and not refusal_code:
        node_interface.emit(
            type=EventTypes.agent_tool_start,
            response_metadata={
                "tool_name": "Toolkit Test Exception",
                "tool_run_id": exception_uid,
                "tool_meta": {"toolkit_config": clean_toolkit_config, "tool_name": tool_name},
                "tool_inputs": ''
            }
        )
        node_interface.emit(
            type=EventTypes.agent_tool_end,
            response_metadata={
                "tool_name": "Toolkit Test Exception",
                "tool_run_id": exception_uid,
                'finish_reason': 'error'
            },
            content=error
        )

    # The scope rides the exception event too: surfaces reading the live stream never see
    # full_message, which only reaches persisted conversations
    exception_meta = {"budget_error_code": budget_error_code} if budget_error_code else {}
    #
    # For a budget block the headline comes from the scope code, so the exception content is
    # free to carry the stacktrace -- which is what the error frame's expander shows. That
    # keeps the provider detail available for diagnosis without putting it above the one
    # sentence the user needs. Other failures keep the message here and their trace in the
    # synthetic tool call above.
    node_interface.emit(
        type=EventTypes.agent_exception,
        content=error if budget_error_code else error_message,
        response_metadata=exception_meta,
    )

    # Clean the additional kwargs to avoid serialization issues
    clean_additional_kwargs = clean_for_json_serialization(
        node_interface.payload_additional_kwargs,
        "Could not serialize payload_additional_kwargs"
    )

    error_response_metadata = {
        'project_id': tasknode_task_meta.get("project_id"),
        'chat_project_id': tasknode_task_meta.get("chat_project_id"),
        'toolkit_config': clean_toolkit_config,
        'tool_name': tool_name,
        'is_error': True,
        # Persisted so the error frame's expander still has the trace after a reload, as it
        # does live. Chat's execution_error already stores it here.
        'error': error,
    }
    if execution_generation:
        error_response_metadata['execution_generation'] = execution_generation

    # additional_response_meta is the supported way onto the persisted message meta; a bare
    # response_metadata key is dropped by elitea_core's whitelist, and the UI needs this
    # after a reload, not just on the live socket update
    if budget_error_code:
        error_response_metadata['additional_response_meta'] = {
            "budget_error_code": budget_error_code,
        }

    msg_event_node = NodeEvent(
        type=EventTypes.full_message,
        stream_id=node_interface.stream_id,
        message_id=message_id,
        response_metadata=error_response_metadata,
        content=error_message,
        **clean_additional_kwargs
    ).model_dump_json()
    msg_event_node = json.loads(msg_event_node)
    node_interface.event_node.emit(EVENTNODE_FULL_RESPONSE_NAME, msg_event_node)

    result = {
        'success': False,
        'error': error_message,
        'toolkit_config': clean_toolkit_config,
        'tool_name': tool_name
    }
    if refusal_code:
        result['reason_code'] = refusal_code
    return result


def check_missing_index_data_status_event(
        node_interface: NodeEventInterface,
        tool_name: str,
        tool_params: dict,
        toolkit_config: dict,
        index_status_callback,
        tasknode_task_meta: dict,
        tasknode_task_id: str,
        error_message: str
):
    """
    Check if index_data status event was missed and emit it if needed.

    This handles cases where index_data tool fails but SDK doesn't emit
    the status event (e.g., early validation failures, SDK bugs, etc.).

    Args:
        node_interface: Interface for emitting events
        tool_name: Name of the tool that was executed
        tool_params: Parameters passed to the tool
        toolkit_config: Toolkit configuration
        index_status_callback: Callback that tracks index statuses
        tasknode_task_meta: Task metadata
        tasknode_task_id: Current task ID
        error_message: Error message from the failure
    """
    # Only handle index_data tool
    if tool_name != 'index_data':
        return

    # Check if SDK already recorded a failed status via EliteACustomCallback
    index_statuses = getattr(index_status_callback, 'index_statuses', [])
    if any(s.get('state') == 'failed' for s in index_statuses):
        # SDK already emitted the failure status event, nothing to do
        return

    log.warning(
        f"index_data tool failed but no status event was emitted by SDK. "
        f"Manually emitting event for task_id={tasknode_task_id}"
    )

    # Emit the missing index_data failure event
    node_interface.emit(
        type=EventTypes.agent_index_data_status,
        response_metadata={
            'task_id': tasknode_task_id,
            'index_name': tool_params.get('index_name'),
            'state': 'failed',
            'error': error_message,
            'toolkit_config': clean_toolkit_config_for_events(
                toolkit_config,
                "Could not serialize toolkit_config"
            ),
            'tool_params': clean_for_json_serialization(
                tool_params,
                "Could not serialize tool_params"
            ),
            'indexed': 0,
            'updated': 0,
            'toolkit_id': toolkit_config.get('id'),
            'initiator': str(tasknode_task_meta.get("initiator", InitiatorType.user)),
            'project_id': tasknode_task_meta.get("project_id"),
            'user_id': tasknode_task_meta.get("user_context", {}).get("user_id"),
        }
    )


def detect_content_type(content: Any) -> tuple[str, Any]:
    """
    Detect the content type for toolkit testing page formatting and prepare content for UI.

    This is specifically for the toolkit testing UI to determine how to display
    tool results. Returns a tuple of (content_type, formatted_content).

    The formatted_content is prepared based on the detected type:
    - For JSON: Returns the raw dict/list (UI will wrap in ```json block)
    - For markdown/text: Returns the string as-is

    Args:
        content: The content to analyze (can be string, dict, list, etc.)

    Returns:
        Tuple of (content_type, formatted_content) where:
        - content_type: 'markdown', 'json', or 'text'
        - formatted_content: Content prepared for UI consumption
    """
    # If content is already a dict or list, it's JSON - return raw for UI to format
    if isinstance(content, (dict, list)):
        return ('json', content)

    # Convert to string for analysis
    content_str = str(content) if not isinstance(content, str) else content

    # Early return for empty or very short content
    if not content_str or len(content_str.strip()) < 10:
        return ('text', content_str)

    # Try to parse as JSON first (pure JSON strings)
    try:
        parsed_json = json.loads(content_str)
        return ('json', parsed_json)  # Return parsed object for UI to format
    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    # Check for explicit markdown patterns
    markdown_indicators = [
        content_str.startswith('#'),  # Headers at start
        '\n#' in content_str,  # Headers in content
        '\n## ' in content_str,  # Level 2 headers
        '\n### ' in content_str,  # Level 3 headers
        '\n- ' in content_str,  # Unordered lists
        '\n* ' in content_str,  # Alternative unordered lists
        '\n+ ' in content_str,  # Another list variant
        '\n```' in content_str,  # Code blocks
        '**' in content_str and content_str.count('**') >= 2,  # Bold text
        '__' in content_str and content_str.count('__') >= 2,  # Alternative bold
        '*' in content_str and content_str.count('*') >= 2,  # Emphasis
        '`' in content_str and content_str.count('`') >= 2,  # Inline code
        '\n>' in content_str,  # Blockquotes
        '[' in content_str and '](' in content_str,  # Links
        '|' in content_str and '\n|' in content_str,  # Tables
    ]

    # Check for numbered lists with more variations
    numbered_list_patterns = [
        '\n1. ' in content_str,
        '\n2. ' in content_str,
        '\n3. ' in content_str,
        '\n1) ' in content_str,
        '\n2) ' in content_str,
    ]

    if any(markdown_indicators) or any(numbered_list_patterns):
        return ('markdown', content_str)

    # Heuristic: Content with multiple line breaks is likely prose/narrative
    # This catches LLM-generated summaries and explanations
    line_breaks = content_str.count('\n')
    if line_breaks >= 3:
        # Check if it looks like structured prose (multiple sentences)
        sentences = content_str.count('. ') + content_str.count('.\n')
        if sentences >= 3:
            return ('markdown', content_str)

        # Check for paragraph breaks (double newlines)
        if '\n\n' in content_str:
            return ('markdown', content_str)

    # Check for specific tool output patterns
    if content_str.strip().startswith(('Found ', 'No documents found')):
        # search_index/stepback_search_index pattern: "Found X documents..."
        # Check if it's followed by JSON-like content
        if '[' in content_str and ']' in content_str:
            return ('text', content_str)  # Mixed format, keep as plain text

    # Long single-paragraph text (>200 chars with few line breaks)
    # is likely narrative prose from an LLM
    if len(content_str) > 200 and line_breaks < 3:
        # Check if it's sentence-like (has punctuation)
        if '. ' in content_str or '! ' in content_str or '? ' in content_str:
            return ('markdown', content_str)

    # Default to text for everything else
    return ('text', content_str)


class Method:  # pylint: disable=E1101,R0903,W0201
    """
        Method Resource for Testing Toolkit Tools

        self is pointing to current Module instance

        web.method decorator takes zero or one argument: method name
        Note: web.method decorator must be the last decorator (at top)
    """

    @web.method()
    @with_run_log_context
    def indexer_test_toolkit_tool(  # pylint: disable=R0914,W1113
            self,
            stream_id: Optional[str] = None,
            message_id: Optional[str] = None,
            *args,
            **kwargs,
    ):
        """ Test a single toolkit tool """
        self.indexer_enable_logging()
        #
        log.debug(f'indexer_test_toolkit_tool start stream_id={stream_id}, message_id={message_id}')
        # #7214/#7229: an admitted toolkit run's token, out of the kwargs before anything reads or copies them
        run_token = begin_run_token(kwargs)
        slr_grant = begin_stored_login_grant(kwargs)  # #7916: same, for the stored-login refresh grant
        #
        try:
            enforce_envelope(kwargs)
            return self._indexer_test_toolkit_tool_task(
                *args,
                stream_id=stream_id,
                message_id=message_id,
                **kwargs,
            )
        except:  # pylint: disable=W0702
            log.exception("indexer_test_toolkit_tool failed to start")
            raise
        finally:
            end_run_token(run_token)
            end_stored_login_grant(slr_grant)

    @web.method()
    def _indexer_test_toolkit_tool_task(  # pylint: disable=R0914,R0915
            self,
            *args,
            stream_id: Optional[str] = None,
            message_id: Optional[str] = None,
            **kwargs,
    ):
        """ Internal task for testing toolkit tool """
        _ = args
        #
        #
        import tasknode_task  # pylint: disable=E0401,C0415
        #
        if tasknode_task.multiprocessing_context == "fork":
            local_event_node = worker_core.event_node.clone()
            local_event_node.start()
        else:
            local_event_node = worker_core.event_node
        #
        # Must round-trip so is_current_execution matches msg_group.meta and core
        # persists what this task streams: the callback-emitted partial_message
        # events carrying tool_calls/thinking_steps, and the final tool response.
        execution_generation = kwargs.get("execution_generation")
        #
        node_interface = NodeEventInterface(
            event_node=local_event_node,
            node_event_name=EVENTNODE_EVENT_NAME,
            stream_id=stream_id,
            message_id=message_id,
            sio_event=tasknode_task.meta.get("sio_event"),
            question_id=tasknode_task.meta.get("question_id"),
            execution_generation=execution_generation
        )
        #
        node_interface.emit(
            type=EventTypes.agent_start
        )
        #
        # Extract required parameters
        toolkit_config = kwargs.get("toolkit_config", {})
        tool_name = kwargs.get("tool_name", "")
        tool_params = kwargs.get("tool_params", {})
        runtime_config = kwargs.get("runtime_config", {})
        llm_model = kwargs.get("llm_model")
        if not llm_model:
            llm_model = kwargs.get("llm_settings", {}).get("model_name")
        llm_settings = kwargs.get("llm_settings", {})
        project_id = kwargs.get("project_id")
        project_auth_token = kwargs.get("project_auth_token")
        auth_session = kwargs.get("auth_session")
        session_cookie_name = kwargs.get("session_cookie_name")
        deployment_url = kwargs.get("deployment_url")
        mcp_tokens = kwargs.get("mcp_tokens")

        # Clean toolkit_config to ensure JSON serializability
        clean_toolkit_config = clean_toolkit_config_for_events(
            toolkit_config,
            "Could not serialize toolkit_config"
        )

        # Clean other configs for safety
        clean_runtime_config = clean_for_json_serialization(
            runtime_config,
            "Could not serialize runtime_config"
        )
        clean_llm_settings = clean_for_json_serialization(
            llm_settings,
            "Could not serialize llm_settings"
        )

        if not toolkit_config:
            error_msg = "toolkit_config is required"
            log.error(error_msg)
            return test_error(
                node_interface, clean_toolkit_config, tool_name, error_msg,
                message_id, tasknode_task.meta, execution_generation
            )

        if not tool_name:
            error_msg = "tool_name is required"
            log.error(error_msg)
            return test_error(
                node_interface, clean_toolkit_config, tool_name, error_msg,
                message_id, tasknode_task.meta, execution_generation
            )

        # Resolve MCP credentials from pylon config if toolkit is MCP type and credentials are missing
        from ..utils.funcs import resolve_mcp_credentials
        toolkit_config = resolve_mcp_credentials(toolkit_config)
        # Update clean_toolkit_config after credential resolution
        clean_toolkit_config = clean_toolkit_config_for_events(
            toolkit_config,
            "Could not serialize toolkit_config after credential resolution"
        )

        # #7229: a governed toolkit run is validated with Main before any tool work (a governed envelope without a
        # context is refused); its credentials are slots the trusted resolver releases. Only the platform's own
        # attachment read, which Main marks as not admitted after proving it carries no credential, runs as before
        run_rpc, context_view, credential_resolver = None, None, None
        if not takes_unadmitted_read(kwargs):
            run_rpc = RunRpcNode()
            run_rpc.bind(local_event_node)
            try:
                context_view = enforce_execution_context(
                    kwargs, local_event_node, task_name="indexer_test_toolkit_tool",
                    project_id=tasknode_task.meta.get("project_id"), rpc=run_rpc,
                )
            except ContextRejected as rejected:
                # the refusal is emitted first: a forked node drops what is sent after it stopped
                result = test_error(
                    node_interface, clean_toolkit_config, tool_name, rejection_message(rejected.reason_code),
                    message_id, tasknode_task.meta, execution_generation, refusal_code=rejected.reason_code,
                )
                run_rpc.close()
                if tasknode_task.multiprocessing_context == "fork":
                    local_event_node.stop()
                return result

        try:
            # Create EliteAClient with authentication
            from ..utils.funcs import dev_reload_sdk
            dev_reload_sdk('elitea_sdk.runtime.clients')
            from elitea_sdk.runtime.clients.client import EliteAClient  # pylint: disable=E0401,C0415

            # Index runs are automated activity for usage analytics (#6881)
            usage_kwargs = None
            api_extra_headers = {}
            run_id = kwargs.get(PREDICT_RUN_ID_KWARGS_KEY)
            if run_id:
                api_extra_headers[PREDICT_RUN_ID_HEADER] = run_id
            if tool_name == INDEX_TOOL_NAME:
                usage_kwargs = {**kwargs, TRIGGER_SOURCE_KWARGS_KEY: "index"}
                attribution = attribution_header(
                    usage_kwargs, project_id=project_id, key=attribution_signing_key(),
                )
                if attribution:
                    api_extra_headers[ATTRIBUTION_HEADER] = attribution

            # Initialize EliteAClient with proper authentication
            client = EliteAClient(
                project_id=project_id,
                auth_token=project_auth_token,
                base_url=deployment_url,
                public_url=kwargs.get("public_url"),
                auth_session=auth_session,
                session_cookie_name=session_cookie_name,
                api_extra_headers=api_extra_headers,
                tool_spend_signer=tool_spend_signer(),
            )
            # #7214/#7229: an admitted run's internal Elitea MCP toolkits authenticate with the run token, and its
            # credential slots are released through Main (a legacy client is untouched)
            attach_run_token(client)
            credential_resolver = attach_credential_resolver(
                client, context_view, kwargs, local_event_node,
                task_name="indexer_test_toolkit_tool", project_id=tasknode_task.meta.get("project_id"), rpc=run_rpc,
            )
            # #7916: a stored-login token rejected mid-run is renewed through Main (only with a grant)
            attach_stored_login_refresher(client, kwargs, task_name="indexer_test_toolkit_tool", rpc=run_rpc)
            # Seems like not used
            # Generate persistent tool_run_id for this execution
            # tool_run_id = str(uuid4())

            # # Clean tool_params to ensure JSON serializability
            # clean_tool_params = clean_for_json_serialization(
            #     tool_params,
            #     "Could not serialize tool_params"
            # )
            thread_id = kwargs.get("thread_id")
            # Ensure thread_id is never None for consistent checkpointer behavior
            if thread_id is None:
                import uuid
                thread_id = str(uuid.uuid4())
                log.info(f"[THREAD_ID] Generated unique thread_id for toolkit test: {thread_id}")
            # EliteACallback and EliteACustomCallback are imported from agent_common at module level
            elitea_callback = EliteACallback(
                node_interface,
                debug=kwargs.get("debug", False),
                thread_id=thread_id,
                message_id=message_id,
                project_id=tasknode_task.meta.get("project_id"),
                chat_project_id=tasknode_task.meta.get("chat_project_id"),
                toolkit_metadata=clean_toolkit_config,
                defer_root_tool_end=True,
            )
            elitea_custom_callback = EliteACustomCallback(
                node_interface,
                debug=kwargs.get("debug", False),
                message_id=message_id,
                project_id=tasknode_task.meta.get("project_id"),
                chat_project_id=tasknode_task.meta.get("chat_project_id"),
                user_id=tasknode_task.meta.get("user_context", {}).get("user_id"),
                initiator=tasknode_task.meta.get("initiator", InitiatorType.user),
                task_id=tasknode_task.id,
                toolkit_metadata={
                    'toolkit_config': clean_toolkit_config,
                    'tool_params': clean_for_json_serialization(tool_params, "Could not serialize tool_params"),
                    'toolkit_id': toolkit_config.get('id')
                },
            )
            callbacks = [elitea_callback, elitea_custom_callback]
            if usage_kwargs is not None:
                usage_tool_callback = create_usage_tool_callback(
                    self.descriptor.config, usage_kwargs, tasknode_task.meta, tasknode_task.id,
                )
                if usage_tool_callback:
                    callbacks.append(usage_tool_callback)

            # Add callbacks to params
            runtime_config.update({"callbacks": callbacks})

            # Thread the initiator (user/llm/schedule) into runtime_config.metadata so the
            # SDK's BaseIndexerToolkit can detect scheduler-triggered runs and promote a
            # successful completion history state from 'completed' to 'scheduled_reindex'.
            initiator_value = str(tasknode_task.meta.get("initiator", InitiatorType.user))
            existing_metadata = runtime_config.get("metadata") if isinstance(runtime_config.get("metadata"), dict) else {}
            existing_metadata = {**existing_metadata, "initiator": initiator_value}
            runtime_config["metadata"] = existing_metadata

            # Call the test_toolkit_tool method
            # Note: agent_tool_start/end events are automatically emitted by EliteACallback
            test_result = client.test_toolkit_tool(
                toolkit_config=copy(toolkit_config),  # Use original config for the actual call
                tool_name=tool_name,
                tool_params=copy(tool_params),
                runtime_config=runtime_config,  # Use original config for the actual call
                llm_model=llm_model,
                llm_config=copy(llm_settings),  # Use original config for the actual call
                mcp_tokens=mcp_tokens
            )

            log.debug(f"Test result: {test_result}")

            # Clean the test_result to remove any non-serializable objects (including EliteAClient references)
            clean_test_result = clean_for_json_serialization(
                test_result,
                "Could not serialize test_result"
            )
            clean_test_result.pop("toolkit_config", None)

            # Extract values from the cleaned result (use SDK response as source of truth)
            success = clean_test_result.get("success", False)
            tool_result = clean_test_result.get("result")
            error_message = clean_test_result.get("error", "")
            debug_error = clean_test_result.get("debug_error", error_message)
            execution_time = clean_test_result.get("execution_time_seconds", 0.0)
            log.debug(f"Tool clean result: {clean_test_result}")
            tool_produced_a_payload = tool_result is not None
            final_result = tool_result if tool_produced_a_payload else error_message
            log.debug(f"Tool result (success - '{success}'): {final_result}")
            # Detect content type and prepare formatted content for UI
            content_type, formatted_content = detect_content_type(final_result)

            # For JSON content, serialize it to a JSON string so it can be transmitted via Socket.IO
            # The frontend will parse it back when content_type === 'json'.
            # A falsy-but-valid result (e.g. [] or {}) must still be serialized and shown to the
            # user, not replaced by the placeholder message - only a genuinely absent result (None)
            # falls back to it (EL-6421).
            if content_type == 'json':
                formatted_content = safe_json_dumps(formatted_content) if formatted_content is not None else "Tool executed successfully"
            elif not formatted_content:
                formatted_content = "Tool executed successfully"

            # The only agent_tool_end for the tested tool: EliteACallback was told to hold its
            # own back (defer_root_tool_end) so the output crosses the socket once. The
            # deferred payload supplies the tool_run_id the UI matches on, and its trace-capped
            # output is what the tool action shows; the full result reaches the panel through
            # agent_response. A failure keeps formatted_content, which the panel renders as the
            # run's error body. Without a deferred end the tool raised (EliteACallback already
            # emitted agent_tool_error) and this event only carries that failure body.
            deferred_end = elitea_callback.deferred_tool_end
            tool_end_metadata = {
                'tool_name': tool_name,
                'finish_reason': 'stop' if success else 'error',
                'execution_time_seconds': execution_time,
                'content_type': content_type  # For toolkit testing page formatting
            }
            if deferred_end is not None:
                tool_end_metadata.update(deferred_end.model_dump(include={
                    'tool_run_id', 'tool_meta', 'metadata', 'timestamp_start', 'timestamp_finish',
                }))
            node_interface.emit(
                type=EventTypes.agent_tool_end,
                content=deferred_end.tool_output if deferred_end is not None and success else formatted_content,
                response_metadata=tool_end_metadata,
            )

            # Emit response event
            if success:
                node_interface.emit(
                    type=EventTypes.agent_response,
                    content=formatted_content,
                    response_metadata={
                        'finish_reason': 'stop',
                        'execution_time_seconds': execution_time,
                        'content_type': content_type  # For toolkit testing page formatting
                    }
                )
            else:
                # A budget rejection reaches the except branch below as a raised
                # BudgetExceededError, so anything arriving here as a returned error is a
                # genuine tool failure and keeps its own message
                node_interface.emit(
                    type=EventTypes.agent_exception,
                    content=debug_error
                )

                if not tool_produced_a_payload:
                    check_missing_index_data_status_event(
                        node_interface=node_interface,
                        tool_name=tool_name,
                        tool_params=tool_params,
                        toolkit_config=toolkit_config,
                        index_status_callback=elitea_custom_callback,
                        tasknode_task_meta=tasknode_task.meta,
                        tasknode_task_id=tasknode_task.id,
                        error_message=error_message
                    )

            # Create full message event using data from SDK (avoid duplication)
            # Clean the additional kwargs to avoid serialization issues
            clean_additional_kwargs = clean_for_json_serialization(
                node_interface.payload_additional_kwargs,
                "Could not serialize payload_additional_kwargs"
            )

            full_message_response_metadata = {
                'project_id': tasknode_task.meta.get("project_id"),
                'chat_project_id': tasknode_task.meta.get("chat_project_id"),
                'toolkit_config': clean_toolkit_config,
                'tool_name': tool_name,
                # Use cleaned SDK result directly instead of duplicating data
                'test_result': clean_test_result,
                'execution_time_seconds': execution_time,
                'is_error': not success,
                'error': '' if success else error_message,
                'content_type': content_type  # For toolkit testing page formatting
            }
            if execution_generation:
                full_message_response_metadata['execution_generation'] = execution_generation

            msg_event_node = NodeEvent(
                type=EventTypes.full_message,
                stream_id=node_interface.stream_id,
                message_id=message_id,
                response_metadata=full_message_response_metadata,
                # Use formatted content (already serialized for JSON types)
                content=formatted_content,
                **clean_additional_kwargs
            ).model_dump_json()
            msg_event_node = json.loads(msg_event_node)
            node_interface.event_node.emit(EVENTNODE_FULL_RESPONSE_NAME, msg_event_node)

            log.info("Test toolkit tool task completed successfully")
            return clean_test_result

        except McpAuthorizationRequired as e:
            log.info(f"MCP authorization required for toolkit test: {str(e)}")
            # Build authorization metadata using shared helper function
            auth_metadata = build_mcp_auth_metadata(
                exception=e,
                toolkit_config=toolkit_config,
                chat_project_id=tasknode_task.meta.get('chat_project_id')
            )
            log.debug(f"Pre-built MCP toolkit provided_settings [test_toolkit_tool_task]: keys={list(auth_metadata.keys()) if auth_metadata else []}")

            node_interface.emit(
                type=EventTypes.mcp_authorization_required,
                content=str(e),
                response_metadata=auth_metadata,
            )
            # Return a response indicating authorization is needed
            sign_in_result = {
                'success': False,
                'error': str(e),
                'toolkit_config': clean_toolkit_config,
                'tool_name': tool_name,
                'requires_authorization': True
            }
            # The caller of a synchronous run has only this answer, so the sign-in dialog data rides along
            sign_in_metadata = sign_in_auth_metadata(auth_metadata)
            if sign_in_metadata:
                sign_in_result['auth_metadata'] = sign_in_metadata
            return sign_in_result

        except Exception as e:
            # A budget block is an expected policy outcome, not a toolkit failure. Both the
            # persisted index error below and the message the user reads are replaced with
            # the platform's own wording, or they would show the raw provider payload.
            budget_code = budget_exceeded_error_code(e)
            budget_message = BUDGET_EXCEEDED_MESSAGES[budget_code] if budget_code else None
            #
            # For index_data tool, emit special event for metadata handling
            # Only emit if SDK didn't already record a failed status via EliteACustomCallback
            _sdk_recorded_failure = any(
                s.get('state') == 'failed'
                for s in getattr(elitea_custom_callback, 'index_statuses', [])
            )
            if tool_name == 'index_data' and not _sdk_recorded_failure:
                # Emit index_data failure event with all required fields matching indexer_agent.py format
                node_interface.emit(
                    type=EventTypes.agent_index_data_status,
                    response_metadata={
                        'task_id': tasknode_task.id,
                        'index_name': tool_params.get('index_name'),
                        'state': 'failed',
                        'error': budget_message or f"Failed to execute index_data tool: {str(e)}",
                        'toolkit_config': clean_toolkit_config,
                        'tool_params': clean_for_json_serialization(tool_params, "Could not serialize tool_params"),
                        'indexed': 0,
                        'updated': 0,
                        'toolkit_id': toolkit_config.get('id'),
                        'initiator': str(tasknode_task.meta.get("initiator", InitiatorType.user)),
                        'project_id': tasknode_task.meta.get("project_id"),
                        'user_id': tasknode_task.meta.get("user_context", {}).get("user_id"),
                    }
                )

            # For all exceptions (including index_data after emitting event), handle as errors
            error_msg = budget_message or f"Failed to test toolkit tool: {str(e)}"
            governed_code = None if budget_message else governed_credential_code(e)
            if governed_code:   # a governed credential refusal reads as its reason (#7229)
                error_msg = rejection_message(governed_code)
            log.exception("Failed to test toolkit tool: %s", e)
            return test_error(
                node_interface, clean_toolkit_config, tool_name, error_msg,
                message_id, tasknode_task.meta, execution_generation,
                budget_error_code=budget_code, refusal_code=governed_code,
            )
        finally:
            if credential_resolver is not None:
                credential_resolver.close()
            if run_rpc is not None:
                run_rpc.close()
            # Stop event node if forked (following indexer_agent.py pattern)
            if tasknode_task.multiprocessing_context == "fork":
                local_event_node.stop()

    @web.method()
    @with_run_log_context
    def indexer_test_mcp_connection(  # pylint: disable=R0914,W1113
            self,
            stream_id: Optional[str] = None,
            message_id: Optional[str] = None,
            *args,
            **kwargs,
    ):
        """
        Test MCP server connection using protocol-level list_tools.

        This method verifies MCP server connectivity and authentication by calling
        the protocol-level tools/list JSON-RPC method (NOT executing a tool).
        This is ideal for auth checks as it validates the connection without
        requiring any tool execution.
        """
        self.indexer_enable_logging()
        #
        log.debug(f'indexer_test_mcp_connection start stream_id={stream_id}, message_id={message_id}')
        #
        try:
            enforce_envelope(kwargs)
            return self._indexer_test_mcp_connection_task(
                *args,
                stream_id=stream_id,
                message_id=message_id,
                **kwargs,
            )
        except:  # pylint: disable=W0702
            log.exception("indexer_test_mcp_connection failed to start")
            raise

    @web.method()
    def _indexer_test_mcp_connection_task(  # pylint: disable=R0914,R0915
            self,
            *args,
            stream_id: Optional[str] = None,
            message_id: Optional[str] = None,
            **kwargs,
    ):
        """ Internal task for testing MCP connection """
        _ = args
        import tasknode_task  # pylint: disable=E0401,C0415
        #
        if tasknode_task.multiprocessing_context == "fork":
            local_event_node = worker_core.event_node.clone()
            local_event_node.start()
        else:
            local_event_node = worker_core.event_node
        #
        node_interface = NodeEventInterface(
            event_node=local_event_node,
            node_event_name=EVENTNODE_EVENT_NAME,
            stream_id=stream_id,
            message_id=message_id,
            sio_event=tasknode_task.meta.get("sio_event"),
            question_id=tasknode_task.meta.get("question_id")
        )
        #
        node_interface.emit(
            type=EventTypes.agent_start
        )
        #
        # Extract required parameters
        toolkit_config = kwargs.get("toolkit_config", {})
        project_id = kwargs.get("project_id")
        project_auth_token = kwargs.get("project_auth_token")
        auth_session = kwargs.get("auth_session")
        session_cookie_name = kwargs.get("session_cookie_name")
        deployment_url = kwargs.get("deployment_url")
        mcp_tokens = kwargs.get("mcp_tokens")

        # Clean toolkit_config to ensure JSON serializability
        clean_toolkit_config = clean_toolkit_config_for_events(
            toolkit_config,
            "Could not serialize toolkit_config"
        )

        if not toolkit_config:
            error_msg = "toolkit_config is required"
            log.error(error_msg)
            return mcp_connection_error(
                node_interface, clean_toolkit_config, error_msg,
                message_id, tasknode_task.meta, local_event_node, tasknode_task
            )

        # Verify this is an MCP toolkit
        toolkit_type = toolkit_config.get('type')
        if toolkit_type != 'mcp' and not toolkit_type.startswith('mcp_'):
            error_msg = f"test_mcp_connection only works with MCP toolkits, got type: {toolkit_type}"
            log.error(error_msg)
            return mcp_connection_error(
                node_interface, clean_toolkit_config, error_msg,
                message_id, tasknode_task.meta, local_event_node, tasknode_task
            )

        # Resolve MCP credentials from pylon config if not in settings
        from ..utils.funcs import resolve_mcp_credentials
        toolkit_config = resolve_mcp_credentials(toolkit_config)
        # Update clean_toolkit_config after credential resolution
        clean_toolkit_config = clean_toolkit_config_for_events(
            toolkit_config,
            "Could not serialize toolkit_config after credential resolution"
        )

        try:
            # Create EliteAClient with authentication
            from ..utils.funcs import dev_reload_sdk
            dev_reload_sdk('elitea_sdk.runtime.clients')
            from elitea_sdk.runtime.clients.client import EliteAClient  # pylint: disable=E0401,C0415

            # Initialize EliteAClient with proper authentication
            client = EliteAClient(
                project_id=project_id,
                auth_token=project_auth_token,
                base_url=deployment_url,
                auth_session=auth_session,
                session_cookie_name=session_cookie_name
            )

            # Call the test_mcp_connection method (uses protocol-level list_tools)
            test_result = client.test_mcp_connection(
                toolkit_config=toolkit_config,
                mcp_tokens=mcp_tokens
            )

            log.info(f"MCP connection test result: {test_result}")

            # Clean the test_result to remove any non-serializable objects
            clean_test_result = clean_for_json_serialization(
                test_result,
                "Could not serialize test_result"
            )

            success = clean_test_result.get("success", False)
            tools = clean_test_result.get("tools", [])
            tools_count = clean_test_result.get("tools_count", 0)
            error_message = clean_test_result.get("error", "")
            execution_time = clean_test_result.get("execution_time_seconds", 0.0)

            if success:
                # Emit success response
                content = f"MCP connection successful. Found {tools_count} tools: {', '.join(tools[:10])}"
                if tools_count > 10:
                    content += f"... and {tools_count - 10} more"

                node_interface.emit(
                    type=EventTypes.agent_response,
                    content=content,
                    response_metadata={
                        'finish_reason': 'stop',
                        'execution_time_seconds': execution_time,
                        'tools_count': tools_count,
                        'tools': tools
                    }
                )
            else:
                toolkit_settings = toolkit_config.get('settings', {})
                mcp_headers = toolkit_settings.get('headers', {})
                friendly_error = extract_user_friendly_mcp_error(Exception(error_message), mcp_headers)
                node_interface.emit(
                    type=EventTypes.agent_exception,
                    content=friendly_error
                )

            # Clean the additional kwargs to avoid serialization issues
            clean_additional_kwargs = clean_for_json_serialization(
                node_interface.payload_additional_kwargs,
                "Could not serialize payload_additional_kwargs"
            )

            msg_event_node = NodeEvent(
                type=EventTypes.full_message,
                stream_id=node_interface.stream_id,
                message_id=message_id,
                response_metadata={
                    'project_id': tasknode_task.meta.get("project_id"),
                    'chat_project_id': tasknode_task.meta.get("chat_project_id"),
                    'toolkit_config': clean_toolkit_config,
                    'test_result': clean_test_result,
                    'execution_time_seconds': execution_time,
                    'is_error': not success
                },
                content=content if success else error_message,
                **clean_additional_kwargs
            ).model_dump_json()
            msg_event_node = json.loads(msg_event_node)
            node_interface.event_node.emit(EVENTNODE_FULL_RESPONSE_NAME, msg_event_node)

            log.info("Test MCP connection task completed successfully")
            return clean_test_result

        except McpAuthorizationRequired as e:
            log.info(f"MCP authorization required for connection test: {str(e)}")
            # Build authorization metadata using shared helper function
            auth_metadata = build_mcp_auth_metadata(
                exception=e,
                toolkit_config=toolkit_config,
                chat_project_id=tasknode_task.meta.get('chat_project_id')
            )
            log.debug(f"Pre-built MCP toolkit provided_settings [test_mcp_connection]: keys={list(auth_metadata.keys()) if auth_metadata else []}")
            node_interface.emit(
                type=EventTypes.mcp_authorization_required,
                content=str(e),
                response_metadata=auth_metadata,
            )
            # Return a response indicating authorization is needed
            return {
                'success': False,
                'error': str(e),
                'toolkit_config': clean_toolkit_config,
                'requires_authorization': True,
                'tools': [],
                'tools_count': 0
            }

        except Exception as e:
            # Extract toolkit headers to check for auth token
            toolkit_settings = toolkit_config.get('settings', {})
            headers = toolkit_settings.get('headers', {})

            # Use shared SDK utility to extract user-friendly error message
            user_error_message = extract_user_friendly_mcp_error(e, headers)
            error_msg = f"Failed to test MCP connection: {user_error_message}"

            log.exception(f"[MCP Connection] {error_msg}")
            return mcp_connection_error(
                node_interface, clean_toolkit_config, error_msg,
                message_id, tasknode_task.meta, local_event_node, tasknode_task
            )
        finally:
            # Stop event node if forked (following indexer_agent.py pattern)
            if tasknode_task.multiprocessing_context == "fork":
                local_event_node.stop()


def mcp_connection_error(
        node_interface: NodeEventInterface, toolkit_config: dict,
        error_message: str, message_id: str, tasknode_task_meta: dict,
        local_event_node, tasknode_task
) -> dict:
    """Handle MCP connection test errors with proper event emission"""
    node_interface.emit(
        type=EventTypes.agent_exception,
        content=error_message
    )

    # Clean the additional kwargs to avoid serialization issues
    clean_additional_kwargs = clean_for_json_serialization(
        node_interface.payload_additional_kwargs,
        "Could not serialize payload_additional_kwargs"
    )

    msg_event_node = NodeEvent(
        type=EventTypes.full_message,
        stream_id=node_interface.stream_id,
        message_id=message_id,
        response_metadata={
            'project_id': tasknode_task_meta.get("project_id"),
            'chat_project_id': tasknode_task_meta.get("chat_project_id"),
            'toolkit_config': mask_toolkit_config(toolkit_config),
            'is_error': True
        },
        content=error_message,
        **clean_additional_kwargs
    ).model_dump_json()
    msg_event_node = json.loads(msg_event_node)
    node_interface.event_node.emit(EVENTNODE_FULL_RESPONSE_NAME, msg_event_node)

    # Stop event node if forked
    if tasknode_task.multiprocessing_context == "fork":
        local_event_node.stop()

    return {
        'success': False,
        'error': error_message,
        'toolkit_config': mask_toolkit_config(toolkit_config),
        'tools': [],
        'tools_count': 0
    }
