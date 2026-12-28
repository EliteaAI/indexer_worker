# Based on https://github.com/openai/openai-cookbook/blob/main/examples/How_to_count_tokens_with_tiktoken.ipynb (MIT license)
import os
import re
import sys
from typing import List, Optional, Dict, Any, Union
from urllib.parse import urlparse

from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.outputs import LLMResult

from pylon.core.tools import log

from .constants import VISION_SYSTEM_MESSAGE, ATTACHMENT_SYSTEM_MESSAGE_TEMPLATE
from elitea_sdk.runtime.utils.mcp_oauth import (
    McpAuthorizationRequired,
    infer_authorization_servers_from_realm,
)


# Development mode flag - set via environment variable or config
_DEV_MODE_RELOAD = None


# The discovery-cache registry is process state pushed in by the parent at init, not code to
# hot-reload: dropping it would silently disable Load Tools invalidation. Restart pylon to iterate on it.
KEPT_ACROSS_DEV_RELOAD = ('elitea_sdk.runtime.utils.mcp_discovery_cache',)


def is_dev_reload_enabled() -> bool:
    """Check if development mode SDK reload is enabled."""
    global _DEV_MODE_RELOAD
    if _DEV_MODE_RELOAD is None:
        _DEV_MODE_RELOAD = os.environ.get("ELITEA_SDK_DEV_RELOAD", "").lower() in ("1", "true", "yes")
    return _DEV_MODE_RELOAD


def set_dev_reload_enabled(enabled: bool) -> None:
    """Enable or disable development mode SDK reload."""
    global _DEV_MODE_RELOAD
    _DEV_MODE_RELOAD = enabled


def clear_sdk_modules(target_module: str = None) -> int:
    """
    Remove elitea_sdk modules from sys.modules cache to force fresh imports.

    This is useful during development to pick up SDK code changes without
    restarting the worker process.

    Args:
        target_module: If specified, only clear this module and its submodules.
                      If None, clears all elitea_sdk modules (may cause circular import issues).

    Returns:
        Number of modules cleared from cache.

    Usage:
        # Clear specific module tree (safer)
        clear_sdk_modules('elitea_sdk.runtime.clients')
        from elitea_sdk.runtime.clients.client import EliteAClient

        # Clear all (may cause issues with complex dependencies)
        clear_sdk_modules()
    """
    if not is_dev_reload_enabled():
        return 0

    if target_module:
        # Clear only the target module and its submodules
        sdk_modules = [
            key for key in list(sys.modules.keys())
            if key == target_module or key.startswith(target_module + '.')
        ]
    else:
        # Clear all SDK modules
        sdk_modules = [key for key in list(sys.modules.keys()) if key.startswith('elitea_sdk')]
    sdk_modules = [key for key in sdk_modules if key not in KEPT_ACROSS_DEV_RELOAD]

    count = len(sdk_modules)

    for mod_name in sdk_modules:
        del sys.modules[mod_name]

    if count > 0:
        log.debug(f"[DEV_RELOAD] Cleared {count} elitea_sdk modules from cache")

    return count


def dev_reload_sdk(target_module: str = None):
    """
    Convenience function to clear SDK modules if dev mode is enabled.

    Call this before importing SDK modules in method functions to enable
    live code reloading during development.

    Args:
        target_module: Optional specific module path to reload (e.g., 'elitea_sdk.runtime.clients').
                      If None, clears all SDK modules.

    Example:
        def my_method(self):
            # Safer - only reload client module tree
            dev_reload_sdk('elitea_sdk.runtime.clients')
            from elitea_sdk.runtime.clients.client import EliteAClient

            # Or reload all (may have circular import issues)
            dev_reload_sdk()
    """
    clear_sdk_modules(target_module)


def extract_token_usage(response: LLMResult) -> Optional[Dict[str, int]]:
    """Extract token usage from LLMResult trying multiple possible locations.
    
    Returns dict with 'prompt_tokens' and 'completion_tokens' if found, None otherwise.
    Wrapped in try/except to prevent any exceptions from causing regressions.
    """
    try:
        # Method 1: Check llm_output (traditional location old models)
        if response.llm_output and 'token_usage' in response.llm_output:
            token_usage = response.llm_output['token_usage']
            return {
                'prompt_tokens': token_usage.get('prompt_tokens', token_usage.get('input_tokens', 0)),
                'completion_tokens': token_usage.get('completion_tokens', token_usage.get('output_tokens', 0))
            }
        
        # Method 2: Check message.usage_metadata (modern models)
        if response.generations:
            for generation_list in response.generations:
                for gen in generation_list:
                    if hasattr(gen, 'message') and hasattr(gen.message, 'usage_metadata'):
                        usage_meta = gen.message.usage_metadata
                        if usage_meta:
                            return {
                                'prompt_tokens': usage_meta.get('input_tokens', usage_meta.get('prompt_tokens', 0)),
                                'completion_tokens': usage_meta.get('output_tokens', usage_meta.get('completion_tokens', 0))
                            }
        
        return None
    except Exception as e:
        log.debug(f"Failed to extract token usage from API response: {e}")
        return None


# Mapping of provider-specific stop reasons to normalized 'length' value
LENGTH_STOP_REASONS = {
    'length',
    'max_tokens',
    'max_output_tokens',
    'STOP_REASON_MAX_TOKENS',
}


def extract_finish_reason(response: LLMResult, generation_chunk: Dict = None) -> Optional[str]:
    """Extract finish/stop reason from LLMResult trying multiple possible locations.

    Different LLM providers return stop reasons in different formats:
    - OpenAI: generation_info.finish_reason = 'stop' | 'length' | 'tool_calls'
    - Anthropic: message.response_metadata.stop_reason = 'end_turn' | 'max_tokens' | 'tool_use'
    - Gemini: message.response_metadata.finish_reason = 'STOP' | 'STOP_REASON_MAX_TOKENS'

    Args:
        response: LLMResult object from LangChain callback
        generation_chunk: Optional pre-extracted generation chunk dict

    Returns:
        Normalized finish reason string or None if not found.
        Returns 'length' for any max token limit stop reason across providers.
    """
    try:
        finish_reason = None

        # Method 1: Check generation_chunk if provided (from thinking_steps)
        if generation_chunk:
            # OpenAI format: generation_info.finish_reason
            generation_info = generation_chunk.get('generation_info')
            if isinstance(generation_info, dict):
                finish_reason = generation_info.get('finish_reason')

            # Anthropic/modern format: message.response_metadata.stop_reason
            if not finish_reason:
                message = generation_chunk.get('message', {})
                if isinstance(message, dict):
                    response_metadata = message.get('response_metadata', {})
                    if isinstance(response_metadata, dict):
                        # Try stop_reason (Anthropic) then finish_reason (others)
                        finish_reason = response_metadata.get('stop_reason') or response_metadata.get('finish_reason')
                        if not finish_reason and response_metadata.get('status') == 'incomplete':
                            incomplete_details = response_metadata.get('incomplete_details') or {}
                            if isinstance(incomplete_details, dict):
                                finish_reason = incomplete_details.get('reason')

        # Method 2: Check response.generations directly
        if not finish_reason and response and response.generations:
            for generation_list in response.generations:
                for gen in generation_list:
                    # Check generation_info (OpenAI style)
                    if hasattr(gen, 'generation_info') and gen.generation_info:
                        finish_reason = gen.generation_info.get('finish_reason')
                        if finish_reason:
                            break

                    # Check message.response_metadata (Anthropic/modern style)
                    if not finish_reason and hasattr(gen, 'message'):
                        msg = gen.message
                        if hasattr(msg, 'response_metadata') and msg.response_metadata:
                            resp_meta = msg.response_metadata
                            if isinstance(resp_meta, dict):
                                finish_reason = resp_meta.get('stop_reason') or resp_meta.get('finish_reason')
                                if not finish_reason and resp_meta.get('status') == 'incomplete':
                                    incomplete_details = resp_meta.get('incomplete_details') or {}
                                    if isinstance(incomplete_details, dict):
                                        finish_reason = incomplete_details.get('reason')
                                if finish_reason:
                                    break
                if finish_reason:
                    break

        # Method 3: Check llm_output (legacy format)
        if not finish_reason and response and response.llm_output:
            finish_reason = response.llm_output.get('stop_reason') or response.llm_output.get('finish_reason')
            if not finish_reason and response.llm_output.get('status') == 'incomplete':
                incomplete_details = response.llm_output.get('incomplete_details') or {}
                if isinstance(incomplete_details, dict):
                    finish_reason = incomplete_details.get('reason')

        # Normalize length-related stop reasons
        if finish_reason and finish_reason in LENGTH_STOP_REASONS:
            return 'length'

        return finish_reason

    except Exception as e:
        log.debug(f"Failed to extract finish reason from API response: {e}")
        return None


def should_emit_output_limit_confirmation(
    finish_reason: Optional[str],
    hierarchy_metadata: Optional[Dict[str, Any]],
) -> bool:
    """Only a standalone top-level response may request root-level Continue."""
    if finish_reason != 'length':
        return False
    metadata = hierarchy_metadata or {}
    return not bool(
        metadata.get('langgraph_node')
        or metadata.get('parent_agent_path')
        or metadata.get('parent_agent_name')
        or metadata.get('child_thread_id')
    )


def build_output_continuation_error(exc: Exception) -> Optional[Dict[str, Any]]:
    """Return the structured UI contract for an SDK continuation exhaustion.

    Class-name detection is intentional: development hot reload can leave the
    worker holding a different class object than the freshly reloaded SDK.
    """
    if type(exc).__name__ != 'OutputContinuationExhausted':
        return None
    message = getattr(exc, 'user_message', None) or (
        "Automatic continuation failed. The model response is incomplete."
    )
    stop_reason = getattr(exc, 'stop_reason', None)
    return {
        'code': 'output_continuation_exhausted',
        'user_message': str(message),
        'partial_output': str(getattr(exc, 'partial_output', '') or '').rstrip(),
        'attempts': getattr(exc, 'attempts', None),
        'failure_reason': str(getattr(exc, 'failure_reason', 'continuation_failed')),
        'stop_reason': str(stop_reason) if stop_reason is not None else None,
    }


INPUT_GUARDRAIL_BLOCKED_CODE = 'input_guardrail_blocked'
_INPUT_GUARDRAIL_CATEGORY_LABELS = {
    'credentials': 'a credential',
    'personal_data': 'personal data',
}


def build_input_guardrail_error(exc: Exception) -> Optional[Dict[str, Any]]:
    """Return the structured contract for an SDK input-guardrail block (#6886).

    Class-name detection for the same hot-reload reason as above. Carries rule
    ids only: the exception never holds the detected value, and neither does this.
    """
    if type(exc).__name__ != 'InputGuardrailBlocked':
        return None
    categories = [str(c) for c in (getattr(exc, 'categories', None) or [])]
    segments = [str(s) for s in (getattr(exc, 'segments', None) or [])]
    labels = [_INPUT_GUARDRAIL_CATEGORY_LABELS.get(c, c) for c in categories]
    if categories and categories != ['error'] and segments == ['instructions']:
        # The user cannot fix this by editing their message; the agent owner can
        message = (
            f"This agent's instructions appear to contain {' and '.join(labels)}, so the turn was not sent "
            "to the model. Ask the agent's owner to remove it or store it as a project secret."
        )
        message_key = "input_guardrail.blocked.instructions"
    elif categories and categories != ['error']:
        message = (
            f"Your message appears to contain {' and '.join(labels)}. It was not sent to the model. "
            "Remove it, or store it as a project secret and reference it instead."
        )
        # A key per category set, not the first category: a mixed block names both (#7346)
        message_key = f"input_guardrail.blocked.{'_and_'.join(sorted(categories))}"
    else:
        # fail_closed on a detector error: nothing was detected, the check could not run
        message = "Your message could not be checked by the input guardrail, so it was not sent to the model."
        message_key = "input_guardrail.blocked.error"
    return {
        'code': INPUT_GUARDRAIL_BLOCKED_CODE,
        'action': 'block',
        'user_message': message,
        'message_key': message_key,
        'categories': categories,
        'rules': [str(r) for r in (getattr(exc, 'rules', None) or [])],
        'segments': segments,
    }


def build_parallel_terminal_error(
    error_message: str,
    human_readable: Optional[str] = None,
    budget_error_code: Optional[str] = None,
    continuation_error: Optional[Dict[str, Any]] = None,
    input_guardrail: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the bounded error result supplied to a parallel parent."""
    if input_guardrail:
        return {
            'code': INPUT_GUARDRAIL_BLOCKED_CODE,
            'user_message': input_guardrail.get('user_message') or 'Input blocked by the input guardrail.',
            'categories': input_guardrail.get('categories') or [],
        }
    if continuation_error:
        return {
            'code': continuation_error.get('code') or 'output_continuation_exhausted',
            'user_message': continuation_error.get('user_message') or 'Parallel child execution failed.',
            'attempts': continuation_error.get('attempts'),
            'failure_reason': continuation_error.get('failure_reason'),
            'stop_reason': continuation_error.get('stop_reason'),
            'partial_output_available': bool(continuation_error.get('partial_output')),
        }
    return {
        'code': budget_error_code or 'parallel_child_failed',
        'user_message': str(human_readable or error_message or 'Parallel child execution failed.')[:1000],
    }


def num_tokens_from_messages(messages: List[BaseMessage] | List[str], model="gpt-3.5-turbo-0613", is_chunk=False):
    """Return the number of tokens used by a list of messages.
    
    Args:
        messages: List of BaseMessage objects or strings
        model: Model name for encoding
        is_chunk: If True, only count content tokens without message overhead (for streaming chunks)
    """
    import tiktoken
    #
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding = tiktoken.get_encoding("o200k_base")
    #
    if not is_chunk:
        if model in {
            "gpt-3.5-turbo-0125",
            "gpt-4-0314",
            "gpt-4-32k-0314",
            "gpt-4-0613",
            "gpt-4-32k-0613",
            "gpt-4o-mini-2024-07-18",
            "gpt-4o-2024-08-06",
        }:
            tokens_per_message = 3
            tokens_per_name = 1
        elif "gpt-3.5-turbo" in model:
            log.debug("Warning: gpt-3.5-turbo may update over time. Returning num tokens assuming gpt-3.5-turbo-0125.")
            return num_tokens_from_messages(messages, model="gpt-3.5-turbo-0125", is_chunk=is_chunk)
        elif "gpt-4o-mini" in model:
            log.debug("Warning: gpt-4o-mini may update over time. Returning num tokens assuming gpt-4o-mini-2024-07-18.")
            return num_tokens_from_messages(messages, model="gpt-4o-mini-2024-07-18", is_chunk=is_chunk)
        elif "gpt-4o" in model:
            log.debug("Warning: gpt-4o and gpt-4o-mini may update over time. Returning num tokens assuming gpt-4o-2024-08-06.")
            return num_tokens_from_messages(messages, model="gpt-4o-2024-08-06", is_chunk=is_chunk)
        elif "gpt-4" in model:
            log.debug("Warning: gpt-4 may update over time. Returning num tokens assuming gpt-4-0613.")
            return num_tokens_from_messages(messages, model="gpt-4-0613", is_chunk=is_chunk)
        else:
            log.debug("num_tokens_from_messages() is not implemented for model %s.", model)
            tokens_per_message = 3
            tokens_per_name = 1
            # ^ dummy values
    else:
        # For chunks, don't add overhead
        tokens_per_message = 0
        tokens_per_name = 0
    #
    num_tokens = 0
    for message_item in messages:
        num_tokens += tokens_per_message

        if isinstance(message_item, str):
            num_tokens += len(encoding.encode(str(message_item)))
        else:
            # Handle ChatGenerationChunk and similar wrapper objects
            if hasattr(message_item, 'message'):
                message_item = message_item.message
            
            # For BaseMessage objects, only count fields that are sent to the API
            # Don't use .dict() iteration as it includes metadata fields not sent to OpenAI
            message = message_item.dict()
            
            if not is_chunk:
                # Count role field (from message type)
                role = message.get('type', 'user')
                num_tokens += len(encoding.encode(role))
            
            # Handle content field
            content = message.get('content', message.get('text', ''))
            if isinstance(content, list):
                # Extract text from content blocks like [{'type': 'text', 'text': 'hi'}]
                # Image blocks like {'type': 'image_url', 'image_url': {...}} are ignored for token counting
                text_parts = []
                for block in content:
                    if isinstance(block, dict) and 'text' in block:
                        text_parts.append(str(block['text']))
                content_text = ''.join(text_parts)
            else:
                content_text = str(content)
            
            num_tokens += len(encoding.encode(content_text))
            
            if not is_chunk:
                # Count the name field separately if it exists
                if message.get('name'):
                    num_tokens += len(encoding.encode(str(message['name'])))
                    num_tokens += tokens_per_name

    if not is_chunk:
        num_tokens += 3  # every reply is primed with <|start|>assistant<|message|>
    return num_tokens


def prepend_vision_system_message(
    chat_history: List[Union[Dict[str, Any], Any]]
) -> List[Union[Dict[str, Any], Any]]:
    """
    Prepend VISION_SYSTEM_MESSAGE to chat_history, ensuring only one system message.
    
    Anthropic models require the system message to be FIRST and don't support
    multiple consecutive system messages. This function:
    - If chat_history starts with a system message (dict or LangChain), merges vision content into it
    - Otherwise, prepends a new system message
    
    Args:
        chat_history: List of messages (dicts with 'role'/'content' or LangChain message objects)
        
    Returns:
        Modified chat_history with vision system message prepended/merged
    """
    if not chat_history:
        return [{'role': 'system', 'content': VISION_SYSTEM_MESSAGE}]
    
    first_msg = chat_history[0]
    
    # Check if first message is a system message (dict format)
    if isinstance(first_msg, dict) and first_msg.get('role') == 'system':
        first_msg['content'] = VISION_SYSTEM_MESSAGE + '\n\n' + first_msg.get('content', '')
        return chat_history
    
    # Check if first message is a LangChain SystemMessage
    if isinstance(first_msg, SystemMessage):
        first_msg.content = VISION_SYSTEM_MESSAGE + '\n\n' + first_msg.content
        return chat_history
    
    # No existing system message - prepend new one (dict format for compatibility)
    return [{'role': 'system', 'content': VISION_SYSTEM_MESSAGE}] + chat_history


def prepend_attachment_system_message(
    chat_history: List[Union[Dict[str, Any], Any]],
    conversation_id: str,
    routing_projection: bool = False,
) -> List[Union[Dict[str, Any], Any]]:
    """
    Prepend attachment system message to chat_history describing file storage location.
    
    This helps the LLM understand where conversation attachments are stored and how
    to use the listFiles tool with the correct folder parameter.
    
    Anthropic models require the system message to be FIRST and don't support
    multiple consecutive system messages. This function:
    - If chat_history starts with a system message (dict or LangChain), merges attachment content into it
    - Otherwise, prepends a new system message
    
    Args:
        chat_history: List of messages (dicts with 'role'/'content' or LangChain message objects)
        conversation_id: The conversation ID to use as folder path for attachments
        
    Returns:
        Modified chat_history with attachment system message prepended/merged
    """
    attachment_msg = ATTACHMENT_SYSTEM_MESSAGE_TEMPLATE.format(conversation_id=conversation_id)
    
    if not chat_history:
        return [{'role': 'system', 'content': attachment_msg,
                 **({'additional_kwargs': {'elitea_routing_content': ''}} if routing_projection else {})}]
    
    first_msg = chat_history[0]
    
    # Check if first message is a system message (dict format)
    if isinstance(first_msg, dict) and first_msg.get('role') == 'system':
        if routing_projection:
            first_msg.setdefault('additional_kwargs', {}).setdefault('elitea_routing_content', first_msg.get('content', ''))
        first_msg['content'] = attachment_msg + '\n\n' + first_msg.get('content', '')
        return chat_history
    
    # Check if first message is a LangChain SystemMessage
    if isinstance(first_msg, SystemMessage):
        if routing_projection:
            first_msg.additional_kwargs.setdefault('elitea_routing_content', first_msg.content)
        first_msg.content = attachment_msg + '\n\n' + first_msg.content
        return chat_history
    
    # No existing system message - prepend new one (dict format for compatibility)
    return [{'role': 'system', 'content': attachment_msg,
             **({'additional_kwargs': {'elitea_routing_content': ''}} if routing_projection else {})}] + chat_history

def normalize_mcp_toolkit_name(name: str) -> str:
    """
    Normalize MCP toolkit name/type for case-insensitive matching.

    Converts to lowercase, removes/normalizes whitespace, and removes the 'mcp_' prefix
    to handle variations in toolkit naming (e.g., "mcp_epam_presales" -> "epam_presales",
    "Epam Presales" -> "epam_presales").

    Args:
        name: The toolkit name or type to normalize

    Returns:
        Normalized name (lowercase, spaces converted to underscores, 'mcp_' prefix removed)
    """
    if not name:
        return ""
    # Convert to lowercase, replace spaces with underscores, strip
    normalized = name.lower().replace(" ", "_").strip()
    # Remove 'mcp_' prefix if present
    if normalized.startswith("mcp_"):
        normalized = normalized[4:]
    return normalized


# ---------------------------------------------------------------------------
# URL utility helpers
# ---------------------------------------------------------------------------

def _is_http_url(value: Optional[str]) -> bool:
    """Return True if value is a valid HTTP or HTTPS URL."""
    if not isinstance(value, str):
        return False
    parsed = urlparse(value.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


# ---------------------------------------------------------------------------
# MCP URL normalisation
#
# Mapping structures are used instead of hardcoded if/elif chains so that
# adding support for a new provider requires only a dict entry.
# ---------------------------------------------------------------------------

# Deprecated → current path migrations per hostname.
# To add a new migration, insert a new hostname entry — no logic changes needed.
_MCP_URL_MIGRATIONS: Dict[str, Dict[str, str]] = {
    "mcp.atlassian.com": {
        "/v1/sse": "/v1/mcp/authv2",
    },
}

# Bidirectional path alternates per hostname (for token-key compatibility lookups).
_MCP_URL_ALTERNATES: Dict[str, Dict[str, str]] = {
    "mcp.atlassian.com": {
        "/v1/mcp/authv2": "/v1/sse",
        "/v1/sse": "/v1/mcp/authv2",
    },
}


def normalize_mcp_server_url(url: Optional[str]) -> Optional[str]:
    """Normalize MCP server URL values, including deprecated provider endpoints."""
    if not isinstance(url, str):
        return url

    normalized = url.strip()
    parsed = urlparse(normalized)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return normalized

    host = parsed.netloc.lower()
    path_map = _MCP_URL_MIGRATIONS.get(host)
    if path_map:
        new_path = path_map.get(parsed.path.rstrip("/"))
        if new_path:
            return f"{parsed.scheme}://{parsed.netloc}{new_path}"

    return normalized


_URL_QUERY = re.compile(r"(https?://[^\s?#'\"<>]+)[?#][^\s'\"<>)]*")
_URL_USER = re.compile(r"(https?://)[^\s/@'\"<>]+@")


def without_mcp_secrets(text: Optional[str], headers: Optional[Dict[str, Any]] = None) -> str:
    """`text` without the header values it repeats and without what may carry a token in a URL (query, user)."""
    text = text or ""
    for value in (headers or {}).values():
        for secret in (str(value).strip(), *str(value).split()[-1:]):
            if len(secret) >= 8:
                text = text.replace(secret, "***")
            elif secret:   # only as a whole word: a short value may be a part of ordinary words
                text = re.sub(rf"(?<!\w){re.escape(secret)}(?!\w)", "***", text)
    return _URL_USER.sub(r"\1", _URL_QUERY.sub(r"\1", text))


def normalize_mcp_auth_metadata_urls(auth_metadata: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Normalize MCP auth metadata URL fields for consistent login behavior."""
    if not isinstance(auth_metadata, dict):
        return auth_metadata

    metadata = dict(auth_metadata)
    metadata["server_url"] = normalize_mcp_server_url(metadata.get("server_url"))
    metadata["resource_metadata_url"] = normalize_mcp_server_url(metadata.get("resource_metadata_url"))

    auth_servers = metadata.get("authorization_servers")
    if isinstance(auth_servers, list):
        metadata["authorization_servers"] = [
            normalize_mcp_server_url(url) if isinstance(url, str) else url
            for url in auth_servers
        ]

    resource_metadata = metadata.get("resource_metadata")
    if isinstance(resource_metadata, dict):
        resource_metadata = dict(resource_metadata)
        resource_auth_servers = resource_metadata.get("authorization_servers")
        if isinstance(resource_auth_servers, list):
            resource_metadata["authorization_servers"] = [
                normalize_mcp_server_url(url) if isinstance(url, str) else url
                for url in resource_auth_servers
            ]

        oauth_auth_server = resource_metadata.get("oauth_authorization_server")
        if isinstance(oauth_auth_server, dict):
            oauth_auth_server = dict(oauth_auth_server)
            for key in ("issuer", "authorization_endpoint", "token_endpoint", "registration_endpoint"):
                oauth_auth_server[key] = normalize_mcp_server_url(oauth_auth_server.get(key))
            resource_metadata["oauth_authorization_server"] = oauth_auth_server

        metadata["resource_metadata"] = resource_metadata

    return metadata


def _mcp_alternate_url(url: Optional[str]) -> Optional[str]:
    """Return alternate MCP URL for token-key compatibility, or None if not in the mapping."""
    if not isinstance(url, str):
        return None

    normalized = normalize_mcp_server_url(url)
    parsed = urlparse(normalized)
    if parsed.scheme not in {"http", "https"}:
        return None

    host = parsed.netloc.lower()
    path_map = _MCP_URL_ALTERNATES.get(host)
    if not path_map:
        return None

    alt_path = path_map.get(parsed.path.rstrip("/"))
    if alt_path:
        return f"{parsed.scheme}://{parsed.netloc}{alt_path}"
    return None


# ---------------------------------------------------------------------------
# MCP exception helpers
# ---------------------------------------------------------------------------

def normalize_mcp_toolkit_type(tool_type: str, server_name: str = "") -> str:
    """Convert a generic MCP type (``mcp`` / ``mcp_config``) to a prebuilt type name.

    Mirrors ``_normalize_mcp_toolkit_type`` in the SDK so that ``indexer_worker``
    can resolve toolkit identity without importing from the SDK directly.
    """
    normalized_type = str(tool_type or "").strip()
    normalized_server = str(server_name or "").strip()
    if normalized_type.startswith("mcp_") and normalized_type != "mcp_config":
        return normalized_type
    if normalized_type in {"mcp", "mcp_config"} and normalized_server:
        safe_server = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in normalized_server)
        safe_server = safe_server.strip("_").lower()
        if safe_server:
            return f"mcp_{safe_server}"
    return normalized_type or "mcp"


def _is_unresolved_mcp_type(toolkit_type: Any) -> bool:
    """Return True when toolkit_type is absent or a generic placeholder that should be promoted."""
    if not toolkit_type:
        return True
    return str(toolkit_type).strip() in {"mcp", "mcp_config"}


def backfill_mcp_auth_metadata(metadata: dict, source: dict) -> None:
    """Backfill missing MCP auth identity fields in-place from a fallback source dict.

    Fills ``toolkit_name``, ``toolkit_type``, and ``tool_name`` when absent or
    holding a raw URL value.  ``source`` may be kwargs, a toolkit_config dict,
    or any other mapping that carries these keys.

    Mutates ``metadata`` directly so callers do not need to reassign.
    """
    if not metadata.get("toolkit_name"):
        name = source.get("toolkit_name") or source.get("name") or source.get("tool_name")
        if name:
            metadata["toolkit_name"] = name

    if _is_unresolved_mcp_type(metadata.get("toolkit_type")):
        tt = source.get("toolkit_type") or source.get("type")
        if tt:
            metadata["toolkit_type"] = tt

    toolkit_name = metadata.get("toolkit_name")
    tool_name = metadata.get("tool_name")
    if toolkit_name and (not tool_name or str(tool_name).startswith("http")):
        metadata["tool_name"] = toolkit_name


def _is_mcp_authorization_required_error(exc: Exception) -> bool:
    """Return True for McpAuthorizationRequired, including reloaded class instances.

    In dev-reload mode, SDK modules may be re-imported and class identity checks
    can fail across boundaries even when the exception shape is the same.
    """
    if isinstance(exc, McpAuthorizationRequired):
        return True
    return (
        getattr(exc.__class__, "__name__", "") == "McpAuthorizationRequired"
        and hasattr(exc, "server_url")
    )


def is_mcp_authorization_required_error(exc: Exception) -> bool:
    """Public wrapper for reload-safe MCP auth-required exception detection."""
    return _is_mcp_authorization_required_error(exc)


# Raised by langgraph's add_messages when another run rewrote the thread mid-turn
_STATE_CONFLICT_PREFIX = "Attempting to delete a message with an ID that doesn't exist"
STATE_CONFLICT_MESSAGE = "This run was interrupted by a conflicting update to the conversation. Please retry."


def is_state_conflict_error(exc: Exception) -> bool:
    """True for a LangGraph state-reducer conflict, which is not a configuration error."""
    return isinstance(exc, ValueError) and str(exc).startswith(_STATE_CONFLICT_PREFIX)


# Scope codes the LLM proxy sets on a budget rejection; the UI maps them to its own
# wording and usage links
BUDGET_ERROR_CODES = ("project_budget_exceeded", "member_budget_exceeded")


def budget_exceeded_error_code(exc: Exception) -> Optional[str]:
    """Budget scope code if this exception is a budget rejection, else None.

    Two shapes reach us. The SDK raises its own BudgetExceededError, which carries the
    scope directly. A raw provider error instead carries a structured body, and is keyed
    off that rather than its class because it arrives as a plain 400 - far too broad to
    branch on. The OpenAI SDK strips the "error" wrapper and the Anthropic one does not,
    so read through both shapes.
    """
    scope = getattr(exc, "scope", None)
    #
    if isinstance(scope, str) and scope in BUDGET_ERROR_CODES:
        return scope
    #
    body = getattr(exc, "body", None)
    #
    if not isinstance(body, dict):
        return None
    #
    detail = body.get("error") if isinstance(body.get("error"), dict) else body
    #
    if detail.get("type") != "budget_exceeded":
        return None
    #
    code = detail.get("code")
    #
    return code if code in BUDGET_ERROR_CODES else BUDGET_ERROR_CODES[0]


def _normalize_authorization_servers(value: Any) -> Optional[list]:
    """Normalize a single URL string or list of URLs for MCP authorization_servers fields."""
    if isinstance(value, str):
        candidates = [value]
    elif isinstance(value, list):
        candidates = value
    else:
        return None
    normalized = [
        normalize_mcp_server_url(v)
        for v in candidates
        if isinstance(v, str) and _is_http_url(v)
    ]
    return normalized or None


def _is_mcp_toolkit_type(toolkit_type) -> bool:
    """True only for MCP toolkits, whose ``tool_name`` is the invoked tool rather than the toolkit (#7469)."""
    return str(toolkit_type or "").strip().lower() in {"mcp", "mcp_config"}


def _mcp_auth_error_to_metadata(exc: Exception) -> dict:
    """Build stable metadata dict for MCP auth required events."""
    def _resolve_toolkit_name(metadata: dict) -> Optional[str]:
        toolkit_name = metadata.get("toolkit_name")
        if isinstance(toolkit_name, str) and toolkit_name.strip():
            return toolkit_name

        resource_metadata = metadata.get("resource_metadata")
        if isinstance(resource_metadata, dict):
            resource_name = resource_metadata.get("resource_name")
            if isinstance(resource_name, str) and resource_name.strip():
                return resource_name

        # For MCP tool calls, tool_name is the invoked tool, not the toolkit (#7469).
        # Non-MCP toolkits (dataverse, teams, outlook, ms_graph, sharepoint) rely on it.
        if _is_mcp_toolkit_type(metadata.get("toolkit_type")):
            return None
        tool_name = metadata.get("tool_name")
        if isinstance(tool_name, str) and tool_name.strip() and not _is_http_url(tool_name):
            return tool_name

        return None

    if hasattr(exc, "to_dict") and callable(exc.to_dict):
        try:
            metadata = exc.to_dict()
            metadata = normalize_mcp_auth_metadata_urls(metadata) or metadata
            server_url = metadata.get("server_url")
            authorization_servers = _normalize_authorization_servers(
                metadata.get("authorization_servers")
            )
            resource_metadata = metadata.get("resource_metadata")

            if authorization_servers:
                metadata["authorization_servers"] = authorization_servers
            else:
                metadata.pop("authorization_servers", None)

            if isinstance(resource_metadata, dict):
                resource_auth_servers = _normalize_authorization_servers(
                    resource_metadata.get("authorization_servers")
                )
                if resource_auth_servers:
                    resource_metadata = {
                        **resource_metadata,
                        "authorization_servers": resource_auth_servers,
                    }
                elif "authorization_servers" in resource_metadata:
                    resource_metadata = {
                        key: value
                        for key, value in resource_metadata.items()
                        if key != "authorization_servers"
                    }
                metadata["resource_metadata"] = resource_metadata

            if not authorization_servers and isinstance(resource_metadata, dict):
                authorization_servers = _normalize_authorization_servers(
                    resource_metadata.get("authorization_servers")
                )

            if not authorization_servers and _is_http_url(metadata.get("server_url")):
                inferred_servers = infer_authorization_servers_from_realm(
                    metadata.get("www_authenticate"),
                    metadata.get("server_url"),
                ) or [normalize_mcp_server_url(metadata.get("server_url"))]
                inferred_servers = _normalize_authorization_servers(inferred_servers)
                if not inferred_servers:
                    return metadata
                authorization_servers = inferred_servers
                if not isinstance(resource_metadata, dict):
                    metadata["resource_metadata"] = {
                        "authorization_servers": inferred_servers,
                    }
                elif not resource_metadata.get("authorization_servers"):
                    metadata["resource_metadata"] = {
                        **resource_metadata,
                        "authorization_servers": inferred_servers,
                    }

            if authorization_servers:
                metadata["authorization_servers"] = authorization_servers

            toolkit_name = _resolve_toolkit_name(metadata)
            if toolkit_name:
                metadata["toolkit_name"] = toolkit_name
                tool_name = metadata.get("tool_name")
                if not tool_name or _is_http_url(tool_name):
                    metadata["tool_name"] = toolkit_name
            return metadata
        except Exception:
            pass
    resource_metadata = getattr(exc, "resource_metadata", None)
    authorization_servers = None
    if isinstance(resource_metadata, dict):
        authorization_servers = _normalize_authorization_servers(
            resource_metadata.get("authorization_servers")
        )
    server_url = getattr(exc, "server_url", None)
    server_url = normalize_mcp_server_url(server_url)
    www_authenticate = getattr(exc, "www_authenticate", None)
    if not authorization_servers and _is_http_url(server_url):
        authorization_servers = (
            infer_authorization_servers_from_realm(www_authenticate, server_url)
            or [server_url]
        )
        authorization_servers = _normalize_authorization_servers(authorization_servers)
    if authorization_servers:
        if not isinstance(resource_metadata, dict):
            resource_metadata = {
                "authorization_servers": authorization_servers,
            }
        elif not resource_metadata.get("authorization_servers"):
            resource_metadata = {
                **resource_metadata,
                "authorization_servers": authorization_servers,
            }
    toolkit_name = getattr(exc, "toolkit_name", None)
    tool_name = getattr(exc, "tool_name", None)
    if not toolkit_name and isinstance(resource_metadata, dict):
        resource_name = resource_metadata.get("resource_name")
        if isinstance(resource_name, str) and resource_name:
            toolkit_name = resource_name
    if (
        not toolkit_name
        and isinstance(tool_name, str)
        and tool_name
        and not _is_http_url(tool_name)
        and not _is_mcp_toolkit_type(getattr(exc, "toolkit_type", None))
    ):
        toolkit_name = tool_name
    if toolkit_name and (not tool_name or _is_http_url(tool_name)):
        tool_name = toolkit_name
    return {
        "message": str(exc),
        "server_url": server_url,
        "resource_metadata_url": getattr(exc, "resource_metadata_url", None),
        "www_authenticate": www_authenticate,
        "resource_metadata": resource_metadata,
        "authorization_servers": authorization_servers,
        "status": getattr(exc, "status", None),
        "tool_name": tool_name,
        "toolkit_name": toolkit_name,
        "toolkit_type": getattr(exc, "toolkit_type", None),
        "toolkit_id": getattr(exc, "toolkit_id", None),
    }


# ---------------------------------------------------------------------------
# MCP server URL extraction
# ---------------------------------------------------------------------------

def _extract_mcp_server_url(settings: Optional[dict]) -> Optional[str]:
    """Extract and normalise the MCP server URL from a toolkit settings dict.

    Tries common key names in order of specificity, then falls back to scanning
    list-typed keys, and finally to bare URLs embedded in args/command_args.
    """
    if not isinstance(settings, dict):
        return None

    for key in ("url", "server_url", "base_url", "authorization_server_url", "auth_url"):
        value = settings.get(key)
        if _is_http_url(value):
            return normalize_mcp_server_url(value)

    for key in ("authorization_servers", "auth_urls", "urls", "alternative_urls"):
        values = settings.get(key)
        if isinstance(values, list):
            for value in values:
                if _is_http_url(value):
                    return normalize_mcp_server_url(value)
        elif _is_http_url(values):
            return normalize_mcp_server_url(values)

    # Support args-based MCP configs (for example mcp-remote <url> patterns).
    for key in ("args", "command_args"):
        values = settings.get(key)
        if isinstance(values, list):
            for value in values:
                if not isinstance(value, str):
                    continue
                if _is_http_url(value):
                    return normalize_mcp_server_url(value)
                match = re.search(r"https?://[^\s\"']+", value)
                if match and _is_http_url(match.group(0)):
                    return normalize_mcp_server_url(match.group(0))

    return None


def expand_mcp_token_aliases(mcp_tokens: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Expand MCP token map with provider-specific key aliases used by runtime lookups."""
    if not isinstance(mcp_tokens, dict):
        return mcp_tokens

    expanded = dict(mcp_tokens)
    added_aliases: list[tuple[str, str]] = []
    for key, value in list(mcp_tokens.items()):
        if not isinstance(key, str):
            continue

        normalized_key = normalize_mcp_server_url(key)
        if isinstance(normalized_key, str) and normalized_key not in expanded:
            expanded[normalized_key] = value
            added_aliases.append((key, normalized_key))

        alternate_key = _mcp_alternate_url(normalized_key)
        if isinstance(alternate_key, str) and alternate_key not in expanded:
            expanded[alternate_key] = value
            added_aliases.append((normalized_key, alternate_key))

    return expanded


def get_mcp_server_settings(toolkit_name: str) -> Optional[Dict[str, Any]]:
    """
    Get all configuration settings for a remote MCP server from pylon configuration.

    Reads the `mcp_servers` section from pylon.yml configuration and returns
    all settings for the specified toolkit using normalized case-insensitive matching.
    This includes credentials (client_id, client_secret) and any other configuration
    parameters defined for the MCP server.

    Example pylon.yml:
        mcp_servers:
          Example Server:
            client_id: "<client-id>"
            client_secret: "<client-secret>"
            timeout: 30
            base_url: "https://api.example.com"
            custom_param: "value"

    Args:
        toolkit_name: The name of the MCP toolkit (e.g., "Epam Presales")

    Returns:
        Dict with all configuration settings if found, None otherwise.
        Always includes at least 'client_id' and 'client_secret' if the server is found.
    """
    try:
        log.info(f"Getting MCP server configuration for '{toolkit_name}'")
        from tools import this  # pylint: disable=E0401,C0415

        # Access pylon configuration through module descriptor
        module = this.module  # Get current indexer_worker module
        if not hasattr(module, 'descriptor') or not hasattr(module.descriptor, 'config'):
            log.debug("Cannot access pylon configuration - descriptor not available")
            return None

        config = module.descriptor.config
        mcp_servers = config.get('mcp_servers', {})
        log.info(f"Found {len(mcp_servers)} MCP server(s): {list(mcp_servers.keys())}")

        if not mcp_servers:
            log.debug("No mcp_servers configuration found in pylon.yml")
            return None

        # Normalize the search name
        normalized_search = normalize_mcp_toolkit_name(toolkit_name)

        # Search for matching server config with normalized matching
        for server_name, server_config in mcp_servers.items():
            log.info(f"Checking MCP server '{server_name}' against search '{toolkit_name}' (normalized: '{normalized_search}')")
            if normalize_mcp_toolkit_name(server_name) == normalized_search:
                if not server_config or not isinstance(server_config, dict):
                    log.debug(f"MCP server '{server_name}' found but has invalid configuration")
                    return None

                log.debug(f"Found MCP configuration for '{toolkit_name}' in pylon config with {len(server_config)} settings")
                return dict(server_config)

        log.debug(f"No MCP server configuration found for '{toolkit_name}' in pylon config")
        return None

    except Exception as e:
        log.warning(f"Failed to get MCP server configuration from pylon config: {e}")
        return None


def resolve_mcp_credentials(toolkit_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Resolve MCP toolkit configuration with fallback to pylon configuration.

    This function processes:
    1. Pre-built MCP toolkits (where type starts with 'mcp_') - uses toolkit_type for lookup
    2. Generic 'mcp' toolkits with server_name in settings - uses server_name for lookup

    Priority order for each setting:
    1. If toolkit settings already have a value - use it (no override)
    2. Otherwise, try to get from pylon configuration's mcp_servers section
    3. If not found, return toolkit_config unchanged

    This allows centralized configuration management in pylon.yml for remote MCP
    toolkits (including credentials, timeouts, URLs, etc.) while still supporting
    per-toolkit customization in settings.

    Args:
        toolkit_config: Toolkit configuration dict with 'type', 'toolkit_name', 'settings', etc.
            For pre-built MCP: {'type': 'mcp_epam_presales', 'settings': {...}}
            For generic MCP with server_name: {'type': 'mcp', 'settings': {'server_name': 'pre_built_toolkit', ...}}

    Returns:
        Updated toolkit_config with settings injected from pylon config where missing
    """
    try:
        toolkit_type = toolkit_config.get('type', '')
        settings = toolkit_config.get('settings', {})
        server_name = settings.get('server_name') if settings else None

        log.info(f"Resolving MCP configuration for toolkit type '{toolkit_type}', server_name='{server_name}'")

        # Determine what to use for config lookup:
        # 1. If server_name is provided in settings, use it (for pre-built MCP via generic 'mcp' type)
        # 2. Otherwise, if toolkit_type starts with 'mcp_', use toolkit_type
        # 3. If neither, skip processing
        if server_name:
            config_lookup_key = server_name
            log.debug(f"Using server_name '{server_name}' for MCP config lookup")
        elif toolkit_type and toolkit_type.startswith('mcp_'):
            config_lookup_key = toolkit_type
            log.debug(f"Using toolkit_type '{toolkit_type}' for MCP config lookup")
        else:
            log.debug(f"Skipping MCP config resolution - toolkit type '{toolkit_type}' is not a pre-built MCP toolkit and no server_name provided")
            return toolkit_config

        # Look up configuration using the determined key
        pylon_config = get_mcp_server_settings(config_lookup_key)
        log.info(f"Resolving MCP configuration for '{config_lookup_key}' - found pylon config: {bool(pylon_config)}")
        if not pylon_config:
            # No pylon config found, return unchanged
            return toolkit_config

        # Merge settings: pylon config values as defaults, toolkit settings take priority
        # Start with pylon config as base, then overlay existing toolkit settings
        merged_settings = dict(pylon_config)  # Copy pylon config as defaults

        # Overlay existing toolkit settings (they take priority over pylon config)
        if settings:
            for key, value in settings.items():
                if value:  # Only override if value is truthy
                    merged_settings[key] = value

        # Track what was injected from pylon config
        injected_settings = [key for key in pylon_config.keys() if key not in settings or not settings.get(key)]

        if injected_settings:
            log.debug(f"Injected {len(injected_settings)} setting(s) for MCP config '{config_lookup_key}' from pylon config: {', '.join(injected_settings)}")
        else:
            log.debug(f"MCP config '{config_lookup_key}' already has all settings, no injection needed")

        # Explicitly set the merged settings on toolkit_config
        toolkit_config['settings'] = merged_settings

        return toolkit_config

    except Exception as e:
        log.warning(f"Failed to resolve MCP configuration: {e}")
        return toolkit_config

def mask_secret(secret: str, visible_chars: int = 4) -> str:
    """
    Mask a secret string, showing only the last N characters.

    Args:
        secret: The secret string to mask
        visible_chars: Number of characters to show at the end (default: 4)

    Returns:
        Masked string like '****abcd' or fully masked if shorter than visible_chars
    """
    if not secret:
        return ""
    if len(secret) >= visible_chars:
        return '*' * (len(secret) - visible_chars) + secret[-visible_chars:]
    return '*' * len(secret)
