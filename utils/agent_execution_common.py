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

"""
Common infrastructure for agent execution.

This module provides shared utilities for both indexer_agent.py and indexer_predict_agent.py
to reduce code duplication and ensure consistent behavior.
"""

import json
import re
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List, Tuple

from elitea_sdk.runtime.utils.utils import PREDICT_RUN_ID_KWARGS_KEY

from langchain_core.messages import HumanMessage, AIMessage

try:
    from elitea_sdk.runtime.langchain.constants import (
        LOAD_SKILL_ALREADY_ACTIVE_RE,
        LOADED_SKILL_PREFIX_RE,
    )
except ImportError:
    # Shim for SDKs predating the shared patterns; such an SDK says "is already
    # active for this turn", hence the alternation.
    LOADED_SKILL_PREFIX_RE = re.compile(r'^Skill "([^"]+)" is now active')
    LOAD_SKILL_ALREADY_ACTIVE_RE = re.compile(r'^Skill "([^"]+)" is already (?:loaded|active)')

from pylon.core.tools import log

from tools import worker_core

from .constants import DEFAULT_MEMORY_CONFIG
from .task_envelope import ENVELOPE_KEY
from .funcs import prepend_vision_system_message, prepend_attachment_system_message
from .image_helpers import (
    strip_image_chunks_from_assistant_messages,
    strip_stale_filepath_image_chunks,
)
from .node_interface import NodeEventInterface, NoOpNodeEventInterface, EventTypes, NodeEvent, InitiatorType
from .langfuse_callback import _get_audit_callback, create_langfuse_callback, flush_langfuse_callback, langfuse_trace_context
from .parallel_dispatch_contract import (
    durable_dispatch_allowed,
    is_fanout_child,
    normalize_hitl_pause,
    split_mcp_auth_interrupts,
)
from .usage_skill_callback import UsageSkillCallback, collect_disclosed_skills, subagent_skill_registries
from .usage_skill_events import fresh_dispatch_mentions
from .usage_capability_callback import UsageCapabilityCallback
from .usage_tool_callback import UsageToolCallback
from .usage_tool_events import (
    build_attribution,
    enabled as usage_enabled,
    entity_from_application,
    ENTITY_KWARGS_KEY,
    ROOT_ENTITY_KWARGS_KEY,
    TRIGGER_SOURCE_KWARGS_KEY,
)

from ..methods.agent_common import (
    build_execution_evidence,
    execution_error,
    EliteACallback,
    EliteACustomCallback,
    EVENTNODE_EVENT_NAME,
    EVENTNODE_FULL_RESPONSE_NAME,
    _fetch_pgvector_connstr_with_retry,
    temp_elitea_client,
    fetch_langfuse_config,
)


# =============================================================================
# Summarization Callbacks
# =============================================================================

def _merge_usage_by_model(callbacks) -> Dict[str, dict]:
    """Per-model token usage across the run's callbacks (#6898)."""
    merged: Dict[str, dict] = {}
    for cb in callbacks:
        for model, usage in (getattr(cb, 'usage_by_model', None) or {}).items():
            bucket = merged.setdefault(model, {})
            for key, value in usage.items():
                bucket[key] = bucket.get(key, 0) + (value or 0)
    return merged


def create_summarization_callbacks(node_interface: NodeEventInterface) -> dict:
    """Create callbacks for summarization middleware to emit progress events."""
    def on_started(data):
        node_interface.emit(
            type=EventTypes.summarization_started,
            content=data
        )

    def on_summarized(data):
        node_interface.emit(
            type=EventTypes.summarization_finished,
            content=data
        )

    return {'started': on_started, 'summarized': on_summarized}


# =============================================================================
# Response Parsing
# =============================================================================

def normalize_response_content(content: Any) -> str:
    """
    Normalize response content to a string, handling various formats.

    This handles:
    - Plain strings (pass through)
    - Claude's list format: [{'type': 'text', 'text': '...'}]
    - Mixed list format with strings and dicts
    - None values
    - Other types (JSON serialized)

    Args:
        content: The response content in any format

    Returns:
        Normalized string content
    """
    if content is None:
        return ''

    if isinstance(content, str):
        # Check if string is JSON that contains tool_use blocks (shouldn't be shown to user)
        stripped = content.strip()
        if stripped.startswith('[') and 'tool_use' in stripped:
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    # Recursively handle the parsed list
                    return normalize_response_content(parsed)
            except json.JSONDecodeError:
                pass  # Not valid JSON, return as-is
        return content

    if isinstance(content, list):
        # Handle Claude's list format: [{'type': 'text', 'text': '...'}]
        text_parts = []
        for block in content:
            if isinstance(block, dict):
                # Standard Claude format with type='text'
                if block.get('type') in ('text', 'output_text'):
                    text_value = block.get('text')
                    if isinstance(text_value, str) and text_value:
                        text_parts.append(text_value)
                # Alternative format with just 'text' key
                elif 'text' in block and 'type' not in block:
                    text_value = block.get('text')
                    if isinstance(text_value, str) and text_value:
                        text_parts.append(text_value)
                # Content blocks might have other types we should skip
                elif block.get('type') in ('tool_use', 'tool_result', 'thinking', 'reasoning'):
                    continue
                else:
                    # Unknown/non-text block: skip it to avoid leaking JSON artifacts like '{}'.
                    log.warning('normalize_response_content: skipping unknown dict block type=%r', block.get('type'))
            elif isinstance(block, str):
                if block:
                    text_parts.append(block)
            else:
                # Unknown non-string item in list: skip it.
                continue

        # If list had no user-visible text blocks, return empty string.
        if not text_parts:
            return ''
        return ''.join(text_parts)

    # For any other type, JSON serialize
    return json.dumps(content, ensure_ascii=False)


def _is_user_message(message: Any) -> bool:
    if isinstance(message, dict):
        return message.get('type') == 'human' or message.get('role') == 'user'
    return getattr(message, 'type', None) == 'human'


def _replies(response: Dict[str, Any]) -> list:
    """The messages of a response without the user's own, in order; empty when there is no messages list."""
    messages = response.get('messages')
    return [m for m in messages if not _is_user_message(m)] if isinstance(messages, list) else []


def extract_response_content(response: Dict[str, Any], response_format: str = 'messages') -> str:
    """
    Extract and normalize content from agent response.

    All SDK agent types (LangGraphAgentRunnable, SwarmResultAdapter, Application)
    now return a standardized format with 'output' key always present.

    Args:
        response: The raw response from agent invocation
        response_format: Either 'messages' (for predict_agent) or 'output' (for application agent)
                        Note: Both formats now support 'output' key as primary source.

    Returns:
        Normalized string content
    """
    # Primary extraction: use 'output' key (always present in standardized SDK responses)
    content = response.get("output", "")

    # Fallback for legacy responses that may only have 'messages' key.
    # User messages are skipped: an SDK run that finished without an answer returns
    # output '' and messages ending in the user's input, which must not become the reply.
    if not content and "messages" in response:
        replies = _replies(response)
        if replies:
            last_message = replies[-1]
            if hasattr(last_message, 'content'):
                content = last_message.content
            elif isinstance(last_message, dict):
                content = last_message.get('content', '')
            else:
                content = str(last_message)

    return normalize_response_content(content)


def build_output_message(content: str) -> Dict[str, Any]:
    """
    Build a standardized output message dict.

    Args:
        content: The normalized response content

    Returns:
        Dict with content and role='assistant'
    """
    output = AIMessage(content=content).dict()
    output['role'] = 'assistant'
    return output


# =============================================================================
# Memory Setup
# =============================================================================

def setup_memory(descriptor_config: Dict[str, Any], pgvector_connstr: Optional[str] = None):
    """
    Configure memory (checkpointer) based on config.

    Args:
        descriptor_config: The plugin descriptor config
        pgvector_connstr: Optional pgvector connection string from secrets

    Returns:
        Tuple of (memory_type, memory_config)
    """
    memory_config = descriptor_config.get("agent_memory_config", None)

    if memory_config is None:
        memory_config = DEFAULT_MEMORY_CONFIG

    # If pgvector_connstr is available and memory_config is postgres type,
    # always use pgvector_connstr (project secret takes precedence over local config)
    if pgvector_connstr and memory_config.get("type") == "postgres":
        memory_config = {
            **memory_config,
            "connection_string": pgvector_connstr.replace("postgresql+psycopg://", "postgresql://")
        }
        log.debug("Using pgvector_project_connstr for postgres memory")

    memory_type = memory_config.get("type", "memory")
    return memory_type, memory_config


def create_memory_saver(memory_type: str, memory_config: Dict[str, Any]):
    """
    Create the appropriate memory saver based on type.

    Args:
        memory_type: 'sqlite', 'postgres', or 'memory'
        memory_config: Configuration dict for the memory type

    Returns:
        Context manager that yields (memory_saver, cleanup_func)
    """
    if memory_type == "sqlite":
        import sqlite3
        from langgraph.checkpoint.sqlite import SqliteSaver

        connection = sqlite3.connect(
            memory_config["path"],
            check_same_thread=False,
        )
        memory = SqliteSaver(connection)
        return memory, lambda: connection.close()

    if memory_type == "postgres":
        from psycopg import Connection
        from langgraph.checkpoint.postgres import PostgresSaver

        connection = Connection.connect(
            memory_config["connection_string"],
            **memory_config.get("connection_kwargs", {}),
        )
        memory = PostgresSaver(connection)
        memory.setup()
        return memory, lambda: connection.close()

    # Default: no persistence
    return None, lambda: None


# =============================================================================
# Client and Event Node Setup
# =============================================================================

def setup_event_node(multiprocessing_context: str):
    """
    Setup the event node based on multiprocessing context.

    Args:
        multiprocessing_context: The tasknode multiprocessing context ('fork' or other)

    Returns:
        Configured event node
    """
    if multiprocessing_context == "fork":
        local_event_node = worker_core.event_node.clone()
        local_event_node.start()
    else:
        local_event_node = worker_core.event_node
    return local_event_node


def create_elitea_client(client_args: Dict[str, Any], api_token: str, api_extra_headers: Dict[str, str]):
    """
    Create EliteAClient after fork to avoid pickling RLock objects.

    Args:
        client_args: Client configuration arguments
        api_token: API authentication token
        api_extra_headers: Additional API headers

    Returns:
        Configured EliteAClient instance
    """
    from ..utils.funcs import dev_reload_sdk
    dev_reload_sdk('elitea_sdk.runtime.langchain')
    dev_reload_sdk('elitea_sdk.runtime.clients')
    dev_reload_sdk('elitea_sdk.runtime.toolkits')
    dev_reload_sdk('elitea_sdk.runtime.tools')
    from elitea_sdk.runtime.clients.client import EliteAClient
    from .usage_tool_events import tool_spend_signer

    return EliteAClient(
        base_url=client_args.get("deployment", client_args.get("base_url", None)),
        public_url=client_args.get("public_url"),
        project_id=client_args.get("project_id"),
        auth_token=api_token,
        api_extra_headers=api_extra_headers,
        auth_session=client_args.get("auth_session"),
        session_cookie_name=client_args.get("session_cookie_name"),
        tool_spend_signer=tool_spend_signer(),
    )


def install_routing_context_signer(client, local_event_node, principal):
    """Use the existing Worker/Main bus with the authenticated server principal."""
    principal = dict(principal or {})
    if principal.get("user_id") is not None:
        def sign_routing_context(**payload):
            # The parent's RPC response listener does not survive fork.
            # Reuse the already-started Worker/Main transport in this execution.
            from arbiter.rpcnode import RpcNode
            node = RpcNode(local_event_node, id_prefix="indexer_", proxy_timeout=10)
            node.start()
            try:
                return node.proxy.restricted_sign_routing_context(
                    **payload, project_id=principal["project_id"], user_id=principal["user_id"])
            finally:
                node.stop()
        client._routing_context_signer = sign_routing_context


def create_node_interface(
    local_event_node,
    stream_id: Optional[str],
    message_id: Optional[str],
    task_meta: Dict[str, Any],
    batch_config: Optional[Dict[str, Any]] = None,
    execution_generation: Optional[str] = None,
) -> NodeEventInterface:
    """
    Create NodeEventInterface for emitting events.

    Args:
        local_event_node: The event node to use
        stream_id: Stream identifier
        message_id: Message identifier
        task_meta: Task metadata containing sio_event and question_id
        batch_config: Optional llm_chunk_batching config (enabled/max_chars/max_interval_ms).
            Missing keys fall back to NodeEventInterface defaults.

    Returns:
        Configured NodeEventInterface. For non-interactive flows
        (``task_meta["non_interactive"]`` truthy) a NoOpNodeEventInterface is
        returned, which suppresses live-UI events and keeps only state-bearing
        ones. See NoOpNodeEventInterface for the allowlist.
    """
    batch_config = batch_config or {}
    batch_kwargs = {}
    if "enabled" in batch_config:
        batch_kwargs["batch_enabled"] = batch_config["enabled"]
    if "max_chars" in batch_config:
        batch_kwargs["batch_max_chars"] = batch_config["max_chars"]
    if "max_interval_ms" in batch_config:
        batch_kwargs["batch_max_interval_ms"] = batch_config["max_interval_ms"]

    interface_cls = (
        NoOpNodeEventInterface
        if task_meta.get("non_interactive")
        else NodeEventInterface
    )
    return interface_cls(
        event_node=local_event_node,
        node_event_name=EVENTNODE_EVENT_NAME,
        stream_id=stream_id,
        message_id=message_id,
        sio_event=task_meta.get("sio_event"),
        question_id=task_meta.get("question_id"),
        event_metadata_overlay=_child_event_metadata_overlay(task_meta),
        execution_generation=execution_generation,
        **batch_kwargs,
    )


def _child_event_metadata_overlay(task_meta: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Attribution to stamp onto every event when this task is a fan-out child.

    A parked-fan-out child (#4993 Track 2) is a standalone ``indexer_agent`` that
    streams onto the PARENT's message, so — unlike the in-process gather path —
    its events carry no ``parent_agent_name``/``checkpoint_ns`` and the UI cannot
    attribute its live chips + HITL card to a sub-agent accordion. pylon_main puts
    the child's identity in the task meta (``parallel_dispatch_launch_children``);
    we surface it as a metadata overlay merged into every event's
    ``response_metadata.metadata`` so the existing UI bucketing (which keys on
    ``parent_agent_name`` / ``thread_id``) groups the child unchanged.

    Returns None for an ordinary (non-child) task, leaving event metadata as-is.
    """
    if not isinstance(task_meta, dict):
        return None
    child_thread_id = task_meta.get("child_thread_id")
    if not (child_thread_id and task_meta.get("parent_thread_id")):
        return None
    subagent_name = task_meta.get("subagent_name") or ""
    overlay = {
        "parent_agent_name": subagent_name,
        "child_thread_id": child_thread_id,
        "thread_id": child_thread_id,
        "sibling_ordinal": task_meta.get("sibling_ordinal"),
    }
    tool_call_id = task_meta.get("tool_call_id")
    if tool_call_id:
        overlay["tool_call_id"] = tool_call_id
    parent_agent_call_id = task_meta.get("parent_agent_call_id") or tool_call_id
    if parent_agent_call_id:
        overlay["parent_agent_call_id"] = parent_agent_call_id
    # Ancestry chain (#5778): mirror the SDK's in-process `parent_agent_path`
    # (a list of {name, call_id} per hop, Application._run) on the Track-2
    # parked-child path so the UI breadcrumb renders identically whether a
    # sub-agent ran in-process (gather) or as a durable dispatched child. Extend
    # the inherited chain (pylon_main forwards it on the child's meta once it
    # tracks depth-2+ dispatch) with THIS child's hop; fall back to a
    # single-element chain for a direct tier-2 child so a depth-1 consumer is
    # unaffected (chain length 1 renders as today — no breadcrumb).
    inherited_path = task_meta.get("parent_agent_path")
    chain = list(inherited_path) if isinstance(inherited_path, list) else []
    if subagent_name and not (
        chain
        and isinstance(chain[-1], dict)
        and chain[-1].get("call_id") == parent_agent_call_id
    ):
        chain.append({
            "name": subagent_name,
            "call_id": parent_agent_call_id or None,
            "sibling_ordinal": task_meta.get("sibling_ordinal"),
        })
    if chain:
        overlay["parent_agent_path"] = chain
    return overlay


# =============================================================================
# Thread ID Management
# =============================================================================

def ensure_thread_id(thread_id: Optional[str], conversation_id: Optional[Any]) -> str:
    """
    Ensure thread_id is never None to prevent checkpointer state sharing.

    Args:
        thread_id: Provided thread ID (may be None)
        conversation_id: Fallback conversation ID

    Returns:
        Valid thread ID string
    """
    if thread_id is not None:
        return thread_id

    if conversation_id:
        return str(conversation_id)

    import uuid
    new_thread_id = str(uuid.uuid4())
    log.debug(f"Generated unique thread_id (no conversation_id): {new_thread_id}")
    return new_thread_id


# =============================================================================
# Callback Setup
# =============================================================================

def create_callbacks(
    node_interface: NodeEventInterface,
    thread_id: str,
    message_id: Optional[str],
    task_meta: Dict[str, Any],
    task_id: str,
    debug: bool = False
) -> Tuple[EliteACallback, EliteACustomCallback]:
    """
    Create EliteA callback handlers.

    Args:
        node_interface: Event interface for emitting events
        thread_id: Thread identifier
        message_id: Message identifier
        task_meta: Task metadata
        task_id: Task identifier
        debug: Enable debug mode

    Returns:
        Tuple of (EliteACallback, EliteACustomCallback)
    """
    elitea_callback = EliteACallback(
        node_interface,
        debug=debug,
        thread_id=thread_id,
        message_id=message_id,
        project_id=task_meta.get("project_id"),
        chat_project_id=task_meta.get("chat_project_id"),
        # Durable fan-out child (#4993 Track 2): present only when this run is a
        # parked sub-agent (set in parallel_dispatch_launch_children). Lets the
        # callback tag the child's steps with its own name so they group under its
        # sub-agent accordion in the parent's thinking view on history replay.
        subagent_name=task_meta.get("subagent_name"),
    )

    elitea_custom_callback = EliteACustomCallback(
        node_interface,
        debug=debug,
        message_id=message_id,
        project_id=task_meta.get("project_id"),
        chat_project_id=task_meta.get("chat_project_id"),
        user_id=task_meta.get("user_context", {}).get("user_id"),
        initiator=task_meta.get("initiator", InitiatorType.llm),
        task_id=task_id,
    )

    # Tool lifecycle events and SDK custom events are handled by different
    # callback instances.  Share one run-local state so a durable nested auth
    # interrupt observed by EliteACustomCallback suppresses the later legacy
    # exception fallback built from EliteACallback.
    parallel_hitl_run_state: Dict[str, Any] = {}
    elitea_callback.parallel_hitl_run_state = parallel_hitl_run_state
    elitea_custom_callback.parallel_hitl_run_state = parallel_hitl_run_state

    return elitea_callback, elitea_custom_callback


def create_usage_tool_callback(
    plugin_config: Dict[str, Any],
    kwargs: Dict[str, Any],
    task_meta: Dict[str, Any],
    task_id: str,
):
    """UsageToolCallback when usage metering is on, else None (#6572).

    Separate from create_callbacks because attribution needs the run payload
    (application identity, conversation_id, run id), not just task_meta.
    """
    if not usage_enabled(plugin_config):
        return None
    return UsageToolCallback(build_attribution(kwargs, task_meta, task_id))


def create_usage_skill_callback(
    plugin_config: Dict[str, Any],
    kwargs: Dict[str, Any],
    task_meta: Dict[str, Any],
    task_id: str,
):
    """Attached even without skills on the root: a sub-agent can still load its own."""
    if not usage_enabled(plugin_config):
        return None
    return UsageSkillCallback(
        build_attribution(kwargs, task_meta, task_id),
        collect_disclosed_skills(kwargs),
        subagent_skill_registries(kwargs.get('application')),
        fresh_dispatch_mentions(kwargs),
    )


def create_usage_capability_callback(
    plugin_config: Dict[str, Any],
    kwargs: Dict[str, Any],
    task_meta: Dict[str, Any],
    task_id: str,
):
    """UsageCapabilityCallback for a turn that carries a discovery registry while usage metering is on (#6748)."""
    if not usage_enabled(plugin_config) or 'project_capabilities' not in (kwargs or {}):
        return None
    return UsageCapabilityCallback(build_attribution(kwargs, task_meta, task_id))


def create_langfuse_callback_with_metadata(
    langfuse_config: Optional[Dict[str, Any]],
    application_name: str,
    thread_id: str,
    message_id: Optional[str],
    task_meta: Dict[str, Any]
) -> Tuple[Any, Any, Any]:
    """
    Create Langfuse callback for tracing.

    Args:
        langfuse_config: Langfuse configuration
        application_name: Name of the application/agent
        thread_id: Thread identifier
        message_id: Message identifier
        task_meta: Task metadata

    Returns:
        Tuple of (langfuse_client, langfuse_callback, langfuse_trace_attrs)
    """
    langfuse_user_id = str(task_meta.get("user_context", {}).get("user_id")) \
        if task_meta.get("user_context", {}).get("user_id") else None

    langfuse_metadata = {
        "project_id": str(task_meta.get("project_id", "")),
        "chat_project_id": str(task_meta.get("chat_project_id", "")),
        "application": application_name,
        "message_id": str(message_id or ""),
    }

    project_id = task_meta.get("project_id")
    langfuse_environment = f"project-{project_id}" if project_id else None

    return create_langfuse_callback(
        langfuse_config,
        trace_name=application_name,
        session_id=thread_id,
        user_id=langfuse_user_id,
        metadata=langfuse_metadata,
        environment=langfuse_environment,
    )


def create_suggestion_audit_callback(task_meta: Dict[str, Any]):
    """Create metadata-only LLM telemetry for next-input suggestions."""
    user_context = task_meta.get("user_context", {}) if isinstance(task_meta, dict) else {}
    return _get_audit_callback(
        user_id=user_context.get("user_id"),
        user_email=user_context.get("user_email"),
        project_id=task_meta.get("project_id") if isinstance(task_meta, dict) else None,
    )


# =============================================================================
# Checkpoint Resume
# =============================================================================

def configure_checkpoint_resume(
    agent_executor,
    thread_id: str,
    checkpoint_id: Optional[str],
    invoke_input: Dict[str, Any],
    invoke_config: Dict[str, Any],
    user_input: Optional[str] = None,
    user_declined_mcp_servers: Optional[List[Dict[str, Any]]] = None,
    mcp_tokens: Optional[Dict[str, Any]] = None,
    truncated_content: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Configure checkpoint resume if needed.

    Args:
        agent_executor: The agent executor with state history
        thread_id: Thread identifier
        checkpoint_id: Optional specific checkpoint to resume from
        invoke_input: Current invoke input dict
        invoke_config: Current invoke config dict
        user_input: Original user question (used to build continuation message)
        user_declined_mcp_servers: List of MCP servers the user skipped auth for.
            When non-empty AND no new tokens were provided, a skip continuation
            message is generated so the LLM knows auth was declined.
        mcp_tokens: Dict of newly-authorized MCP server tokens for this resume.
            When non-empty it means the user just authorized at least one server,
            so the "authorization completed" message is used even if
            user_declined_mcp_servers also contains other servers that were skipped.

    Returns:
        Tuple of (modified_invoke_input, modified_invoke_config)
    """
    try:
        # If no checkpoint_id provided, get the last checkpoint from state history
        if not checkpoint_id:
            states = list(agent_executor.get_state_history({
                'configurable': {'thread_id': thread_id}
            }))
            if states:
                last_state = states[0]
                # Only resume if the pipeline is actually paused (has pending nodes to execute).
                # A completed run has next=() — resuming from its final checkpoint would
                # incorrectly re-enter the graph with a stale state (e.g., when MCP auth
                # fails during init before any execution, the previous completed run's
                # checkpoints would be found here and must not be used).
                if last_state.next:
                    checkpoint_id = last_state.config['configurable']['checkpoint_id']
                else:
                    log.warning(
                        'Last checkpoint for thread %s is from a completed run '
                        '(next=%s), will start fresh instead of resuming',
                        thread_id, last_state.next
                    )

        if checkpoint_id:
            declined = user_declined_mcp_servers or []
            authorized = bool(mcp_tokens)  # True if the user just authorized at least one server

            if declined and not authorized:
                # User clicked Skip for all servers — tell the LLM auth was declined.
                # This prevents "auth completed" confusion and allows the LLM to
                # acknowledge the skip and answer without MCP tools.
                skip_details = []
                for s in declined:
                    if not isinstance(s, dict):
                        continue
                    reason = (s.get("skip_reason") or s.get("denial_reason") or "").strip()
                    server = (s.get("server_url") or "").strip()
                    if reason and server:
                        skip_details.append(f"{server}: {reason}")
                    elif reason:
                        skip_details.append(reason)
                if skip_details:
                    reason_text = "; ".join(skip_details)
                    continuation_message = (
                        f"The user declined MCP authorization for this session. "
                        f"Reason: {reason_text}. "
                        f"Please proceed with the original request without using the unavailable MCP tools, "
                        f"or explain that you cannot complete it without them: {user_input}"
                        if user_input else
                        f"The user declined MCP authorization for this session. "
                        f"Reason: {reason_text}. "
                        f"Please proceed with the original request without using the unavailable MCP tools, "
                        f"or explain that you cannot complete it without them."
                    )
                else:
                    continuation_message = (
                        f"The user chose to skip MCP authorization for this session. "
                        f"Please proceed with the original request without using the unavailable MCP tools, "
                        f"or explain that you cannot complete it without them: {user_input}"
                        if user_input else
                        "The user chose to skip MCP authorization for this session. "
                        "Please proceed with the original request without using the unavailable MCP tools, "
                        "or explain that you cannot complete it without them."
                    )
            else:
                # User completed authorization for at least one server — proceed with the tools.
                # Repeating the original user question avoids the LLM treating
                # the stale "auth initiated" checkpoint messages as still pending.
                # If some other servers were also declined in this session, mention it
                # so the LLM knows those specific tools are still unavailable.
                declined_note = ""
                if declined:
                    skip_details = []
                    for s in declined:
                        if not isinstance(s, dict):
                            continue
                        server = (s.get("server_url") or "").strip()
                        if server:
                            skip_details.append(server)
                    if skip_details:
                        declined_note = (
                            f" Note: authorization for the following servers was declined and those tools "
                            f"remain unavailable: {', '.join(skip_details)}."
                        )
                if user_input:
                    continuation_message = (
                        f"The required authorization has been completed.{declined_note} "
                        f"Please proceed with the original request: {user_input}"
                    )
                else:
                    continuation_message = (
                        f"The required authorization has been completed.{declined_note} "
                        "Please proceed with the original request using the newly available tools."
                    )
            invoke_input = {'input': continuation_message}
            invoke_config['configurable']['checkpoint_id'] = checkpoint_id
            invoke_config['should_continue'] = True
            log.debug(f'Resuming execution from checkpoint: {checkpoint_id}')
        else:
            if truncated_content and truncated_content.strip():
                # Token-limit truncation: no real LangGraph checkpoint to resume.
                # The continuation context (tail + instruction) is already baked
                # into invoke_input by pylon_main. Start a fresh run — do NOT set
                # should_continue, which would make the SDK try to resume from a
                # stale completed checkpoint and produce no output.
                log.info(
                    'No resumable checkpoint for thread %s; starting fresh run '
                    'with token-limit continuation input',
                    thread_id,
                )
            else:
                log.warning('No checkpoint available to resume from, will start fresh')
    except Exception as e:
        log.error(f'Checkpoint configuration failed: {e}')

    return invoke_input, invoke_config


# =============================================================================
# Response Events
# =============================================================================

def _collect_applied_skills(applied_skills, attached_skills, tool_calls):
    """Every skill in effect this turn, without the instruction bodies.

    Turn-scoped, not root-agent-scoped: sub-agents' loads count. ``applied_skills``
    is the dispatch-time set; on-demand loads are only knowable here, from the
    load_skill outputs — an "already loaded" answer counts too.
    """
    applied = []
    seen = set()
    for skill in (applied_skills or []):
        if not isinstance(skill, dict) or not skill.get('name'):
            continue
        key = skill['name'].strip().lower()
        if key in seen:
            continue
        seen.add(key)
        applied.append({
            'skill_id': skill.get('skill_id'),
            'name': skill.get('name'),
            'icon_meta': skill.get('icon_meta'),
        })
    # A load_skill output carries only the name; the registry supplies id and icon.
    by_name = {
        (s.get('name') or '').strip().lower(): s
        for s in (attached_skills or [])
        if isinstance(s, dict) and s.get('name')
    }
    for tool_call in (tool_calls or {}).values():
        if getattr(tool_call, 'tool_name', '') != 'load_skill':
            continue
        tool_output = getattr(tool_call, 'tool_output', '') or ''
        match = LOADED_SKILL_PREFIX_RE.match(tool_output) or LOAD_SKILL_ALREADY_ACTIVE_RE.match(tool_output)
        if not match:
            continue
        name = match.group(1)
        key = name.strip().lower()
        if key not in seen:
            seen.add(key)
            registered = by_name.get(key) or {}
            applied.append({
                'skill_id': registered.get('skill_id'),
                'name': name,
                'icon_meta': registered.get('icon_meta'),
            })
    return applied


_TOOL_NAME_MAX_LEN = 60
# Control characters, plus zero-width and direction-changing characters that could hide or reorder text for a reader
_CONTROL_CHARS = re.compile(r'[\x00-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202e\u2060-\u2069\ufeff]+')
# Only a name is allowed into the sentence a person reads: the reason is raw tool or provider output (class names,
# paths, URLs with credentials) and stays in the worker log
_PLAIN_NAME = re.compile(r'[^\w .\-]+')

try:
    from elitea_sdk.runtime.tool_outcome import run_error_flag  # noqa: F401 -- re-exported to the agent methods
except ImportError:  # older SDK: runs behave as before, no tool error is reported
    log.warning('The installed elitea_sdk has no run_error_flag: a failed tool does not fail a scheduled run')

    @contextmanager
    def run_error_flag():
        yield {}

try:
    from elitea_sdk.runtime.tool_outcome import RUN_FAILURE_NOTICE_KEY
except ImportError:  # older SDK: its failure notices carry no tag, so a reply cannot be told from a notice
    RUN_FAILURE_NOTICE_KEY = None
    log.warning('The installed elitea_sdk does not tag failure notices: a failed tool always fails a scheduled run')


def _plain_name(value: Any) -> str:
    cleaned = _PLAIN_NAME.sub(' ', _CONTROL_CHARS.sub(' ', str(value or '')))
    return ' '.join(cleaned.split())[:_TOOL_NAME_MAX_LEN]


def tool_error_text(tool_error: Optional[Dict[str, Any]]) -> Optional[str]:
    """A plain sentence for the person who owns the run, or None when no tool failed.

    It names the toolkit and the tool and nothing else. The technical reason goes to the worker log, because it
    shows internals to a reader who cannot act on it.
    """
    # The holder keeps the first failure under its "error" key; it stays empty until then.
    tool_error = (tool_error or {}).get('error')
    if not tool_error:
        return None
    log.warning('A tool call failed during the run: toolkit=%r tool=%r reason=%r',
                tool_error.get('toolkit'), tool_error.get('tool'), tool_error.get('reason'))
    # A failure without a tool name is still a failure: the run must not look successful
    step = _step_label(tool_error)
    return f"{step} could not be completed. Open the run log or ask an administrator for details."


def _step_label(entry: Dict[str, Any]) -> str:
    """The cleaned name of the failed step and its toolkit, as far as the run-error entry knows them."""
    toolkit, tool = _plain_name(entry.get('toolkit')), _plain_name(entry.get('tool'))
    return f"The step '{tool}' of {toolkit}" if tool and toolkit else f"The step '{tool}'" if tool else 'A step'


def credential_rejected_text(tool_error: Optional[Dict[str, Any]]) -> Optional[str]:
    """A plain sentence telling the run owner a credential was rejected, or None when none was."""
    rejection = (tool_error or {}).get('credential_rejected')
    if not rejection:
        return None
    log.warning('A credential was rejected during the run: toolkit=%r tool=%r',
                rejection.get('toolkit'), rejection.get('tool'))
    return (f"{_step_label(rejection)} was refused: a credential it uses was rejected. "
            "Update the credential, or ask a project admin to, then run again.")


OWNER_ABSENT_TRIGGERS = frozenset({'scheduled', 'schedule_manual', 'webhook'})


def owner_absent_trigger(trigger_source: Optional[str]) -> bool:
    """True when the run was started with nobody there to read its reply."""
    return trigger_source in OWNER_ABSENT_TRIGGERS


def _kind_and_text(message: Any) -> tuple:
    if isinstance(message, dict):
        kind, content = message.get('type') or message.get('role'), message.get('content')
    else:
        kind, content = getattr(message, 'type', None), getattr(message, 'content', None)
    return kind, normalize_response_content(content).strip()


def _reply_metadata(message: Any) -> Dict[str, Any]:
    get = message.get if isinstance(message, dict) else lambda key: getattr(message, key, None)
    meta = get('response_metadata')
    return meta if isinstance(meta, dict) else {}


def _is_model_error_reply(message: Any) -> bool:
    """True when an ai message is the notice of a failed model call.

    The SDK writes one failure tag (RUN_FAILURE_NOTICE_KEY) on every failure notice. A model error also carries
    the exception type under llm_node_exception_type. An SDK without the tag key only knows the old
    llm_node_error name, so that name is the fallback and nothing else reads it.
    """
    meta = _reply_metadata(message)
    if RUN_FAILURE_NOTICE_KEY is None:
        return bool(meta.get('llm_node_error'))
    return bool(meta.get(RUN_FAILURE_NOTICE_KEY)) and 'llm_node_exception_type' in meta


def _is_unfinished_reply(message: Any) -> bool:
    """True when an ai message is a tagged failure notice or still asks for a tool call that did not run.

    The SDK tags the AI message of every failure notice with RUN_FAILURE_NOTICE_KEY: a model error, a failed
    node, a blocked or stopped pipeline, a step limit.
    """
    get = message.get if isinstance(message, dict) else lambda key: getattr(message, key, None)
    meta = _reply_metadata(message)
    if _is_model_error_reply(message) or (RUN_FAILURE_NOTICE_KEY and meta.get(RUN_FAILURE_NOTICE_KEY)):
        return True
    # invalid_tool_calls holds a call the model made with arguments that did not parse: it never ran
    if get('tool_calls') or get('invalid_tool_calls'):
        return True
    content = get('content')
    return isinstance(content, list) and any(
        isinstance(b, dict) and b.get('type') in ('tool_use', 'tool_call') for b in content)


def _content_is_plain_text(content: Any) -> bool:
    """True when the worker and the SDK read this message content as the same text.

    A string, or a list of strings and typed text blocks. Records, untyped blocks and other types are
    normalized differently by the SDK (JSON text) and by the worker (joined or empty text).
    """
    if isinstance(content, str):
        return True
    return isinstance(content, list) and all(
        isinstance(b, str) or (isinstance(b, dict) and b.get('type') == 'text' and isinstance(b.get('text'), str))
        for b in content)


def _hit_step_limit(response: Dict[str, Any]) -> bool:
    """True when the run stopped at the graph step limit or at the LLM node's tool-loop cap.

    A plain agent runs its tool loop inside one LLM node, so it stops at the node's cap: the last reply is
    the SDK's tagged "Maximum tool execution iterations (N) reached" notice and the graph flag is not set.
    """
    if response.get('tool_execution_limit_reached'):
        return True
    replies = _replies(response)
    if not replies or not RUN_FAILURE_NOTICE_KEY or not _reply_metadata(replies[-1]).get(RUN_FAILURE_NOTICE_KEY):
        return False
    return _kind_and_text(replies[-1])[1].startswith('Maximum tool execution iterations (')


def _has_final_answer(response: Dict[str, Any], output: Dict[str, Any]) -> bool:
    """True only when the run ended on a clean reply of the agent that is also the run output.

    It fails closed: a doubt means no answer, so the failed tool keeps the run failed. A model error that the
    agent recovers from does not fail the run: a clean reply after the notice is the answer. The reply is the last
    non-user message and must be an ai or assistant message with plain text, with no failure tag
    (see _is_unfinished_reply) and no tool call that did not run. The output must equal that text. A pipeline
    can fill output from a declared variable that holds the error of a later failed node, and a clean reply
    before it must not hide that. A run that ended on a tool message, on a message without text, on a blocked
    pipeline or at the tool step limit has no answer. An SDK that cannot tag failure notices gives no answer.
    """
    if RUN_FAILURE_NOTICE_KEY is None:
        return False
    if response.get('tool_execution_limit_reached') or response.get('_pipeline_blocked'):
        return False
    messages = _replies(response)
    if not messages:
        return False
    last = messages[-1]
    kind, text = _kind_and_text(last)
    if kind not in ('ai', 'assistant') or _is_unfinished_reply(last):
        return False
    content = last.get('content') if isinstance(last, dict) else getattr(last, 'content', None)
    if not text or not _content_is_plain_text(content):
        return False
    return str(output.get('content') or '').strip() == text


def emit_response_events(
    node_interface: NodeEventInterface,
    response: Dict[str, Any],
    output: Dict[str, Any],
    thread_id: str,
    message_id: Optional[str],
    elitea_callback: EliteACallback,
    elitea_custom_callback: EliteACustomCallback,
    task_meta: Dict[str, Any],
    application_details: Dict[str, Any],
    chat_history: List[Dict[str, Any]],
    user_message: HumanMessage,
    should_continue: bool = False,
    hitl_resume: bool = False,
    hitl_action: Optional[str] = None,
    hitl_value: str = '',
    image_thumbnails: Optional[Dict[str, str]] = None,
    context_info: Optional[Dict[str, Any]] = None,
    applied_skills: Optional[List[Dict[str, Any]]] = None,
    attached_skills: Optional[List[Dict[str, Any]]] = None,
    parallel_reconcile: Optional[Any] = None,
    tool_error: Optional[Dict[str, Any]] = None,
    trigger_source: Optional[str] = None,
    owner_absent: bool = False,
):
    """
    Emit all response-related events.

    Args:
        node_interface: Event interface
        response: Raw agent response
        output: Normalized output dict
        thread_id: Thread identifier
        message_id: Message identifier
        elitea_callback: Main callback handler
        elitea_custom_callback: Custom callback handler
        task_meta: Task metadata
        application_details: Application configuration
        chat_history: Chat history list
        user_message: The user's message
        should_continue: Whether this was a continuation
        context_info: Context info with message/token counts and summarization details if summarization occurred
        tool_error: Holder yielded by run_error_flag; a tool failure marks the run as failed only when the agent
            gives no final answer
        trigger_source: What started the run; a schedule or webhook run has no owner reading the reply
        owner_absent: The run resumes a schedule or webhook run whose owner is not reading the reply
    """
    thread_id_response = response.get('thread_id', thread_id)

    # Parked fan-out child (#4993 Track 2): this standalone indexer_agent streams
    # onto the PARENT's message. Its live events (chunks, tool chips) flow so the
    # UI animates the child's accordion, and its HITL pause MUST surface its card
    # — but its TERMINAL/final-answer events are suppressed: the real answer is
    # emitted by the reconciled parent (which reads each child's checkpoint), so
    # a child emitting agent_response/full_message/pipeline_finish here would
    # prematurely end the parent message and overwrite it with one child's output.
    is_fanout_child_task = is_fanout_child(task_meta)

    # Emit a dedicated event when execution paused at a HITL node.
    hitl_interrupt = response.get('hitl_interrupt')
    # Parallel sub-agent fan-out (#4993): the SDK aggregates one entry per
    # paused child into hitl_interrupts (plural). Forward the full list so the
    # UI can render N stacked approval cards; fall back to the single interrupt
    # for the ordinary one-pause case.
    auth_interrupts, hitl_interrupt, hitl_interrupts = split_mcp_auth_interrupts(
        hitl_interrupt, response.get('hitl_interrupts'),
    )
    for auth_interrupt in auth_interrupts:
        auth_metadata = {
            **auth_interrupt,
            'tool_run_id': (
                auth_interrupt.get('interrupt_id')
                or auth_interrupt.get('tool_call_id')
            ),
            'chat_project_id': task_meta.get('chat_project_id'),
            'root_thread_id': thread_id_response,
            'resume_strategy': (
                'aggregate_child' if is_fanout_child_task else 'root'
            ),
        }
        node_interface.emit(
            type=EventTypes.mcp_authorization_required,
            content=auth_interrupt.get('message', 'Toolkit authorization required'),
            response_metadata=auth_metadata,
        )
    if hitl_interrupt:
        node_interface.emit(
            type=EventTypes.agent_hitl_interrupt,
            content=hitl_interrupt.get('message', 'Awaiting human review...'),
            response_metadata={
                'thread_id': thread_id_response,
                # Tenant the chat lives in. Carried so pylon_main's pause handler
                # can open the correct DB session and PERSIST this interrupt into
                # the message-group meta (#4823) — without it the interrupt is
                # live-only and the Approve/Edit/Reject buttons vanish on reload.
                # Mirrors the mcp_authorization_required pause payload.
                'chat_project_id': task_meta.get('chat_project_id'),
                'message': hitl_interrupt.get('message', 'Awaiting human review...'),
                'interaction_type': hitl_interrupt.get('interaction_type'),
                'history_contract_version': hitl_interrupt.get('history_contract_version'),
                'interrupt_id': hitl_interrupt.get('interrupt_id'),
                'hitl_interrupt': hitl_interrupt,
                'hitl_interrupts': hitl_interrupts,
                # A nested SDK Application may carry its own child_thread_id,
                # but only a standalone worker fan-out child has a Redis-backed
                # durable resume route. Publish that ownership explicitly so
                # Core and the UI never infer it from the nested leaf payload.
                'resume_strategy': (
                    'aggregate_child' if is_fanout_child_task else 'root'
                ),
                'node_name': hitl_interrupt.get('node_name'),
                'available_actions': hitl_interrupt.get('available_actions', []),
                'routes': hitl_interrupt.get('routes', {}),
                'edit_state_key': hitl_interrupt.get('edit_state_key'),
            }
        )

    # Emit pipeline_finish if execution completed. Suppressed for a fan-out child
    # (it must not signal END on the parent's stream — only the reconciled parent
    # does that once every child has settled).
    if response.get('execution_finished') and not is_fanout_child_task:
        node_interface.emit(
            type=EventTypes.pipeline_finish,
            content=output['content'],
            response_metadata={
                'finish_reason': 'finished',
                'next_step': 'END',
                'thread_id': thread_id_response
            }
        )

    # Calculate tokens
    elitea_callbacks = [elitea_callback, elitea_custom_callback]
    total_tokens_in = sum(map(lambda cb: cb.tokens_in, elitea_callbacks))
    total_tokens_out = sum(map(lambda cb: cb.tokens_out, elitea_callbacks))

    # Skip normal message events for HITL pauses. The frontend renders the
    # pause state from the dedicated interrupt event and should not receive a
    # duplicate assistant message or a synthetic chat history turn.
    # Also skip for a fan-out child: its final answer must NOT land on the
    # parent's message — the reconciled parent emits the real answer after
    # reading each child's checkpoint (#4993 Track 2).
    if not hitl_interrupt and not auth_interrupts and not is_fanout_child_task:
        node_interface.emit(
            type=EventTypes.agent_response,
            content=output['content'],
            response_metadata={
                'finish_reason': 'stop',
                'thread_id': thread_id_response
            }
        )

        full_message_metadata = {
            'project_id': task_meta.get("project_id"),
            'chat_project_id': task_meta.get("chat_project_id"),
            'application_details': application_details,
            'thread_id': thread_id_response,
            # tool_calls/thinking_steps omitted: already delta-synced into message_trace_step
            # via on_tool_end/on_llm_end's partial_message events during streaming
            'llm_start_timestamp': elitea_callback.llm_start_timestamp,
            'additional_response_meta': {
                **elitea_custom_callback.additional_response_meta,
                **(
                    {'created_entities': elitea_callback.created_entities}
                    if elitea_callback.created_entities
                    else {}
                ),
            },
            'files_modified': elitea_custom_callback.modified_files,
            'image_thumbnails': image_thumbnails or {},
            'index_statuses': elitea_custom_callback.index_statuses,
            'chat_history_tokens_input': total_tokens_in,
            'llm_response_tokens_output': total_tokens_out,
            'usage_by_model': _merge_usage_by_model(elitea_callbacks),
            'usage_run_id': getattr(elitea_callback, 'usage_run_id', None),
            'should_continue': should_continue,
            # Both mark a run resuming an existing turn, so the meta writer keeps the
            # earlier round's skills. build_parent_reconcile_payload forces the other
            # flags off, making this the reconcile run's only signal.
            'hitl_resume': hitl_resume,
            'parallel_reconcile': bool(parallel_reconcile),
            'context_info': context_info,
            'invoked_skills': _collect_applied_skills(
                applied_skills, attached_skills, elitea_callback.tool_calls
            ),
        }

        # A tool error the agent recovered from leaves the run successful only when the last message
        # is a clean ai text and the run output is that same text. Otherwise the run must be marked
        # failed in history, whether it was started by a person or a schedule.
        # The holder lives inside one executor call. A parked fan-out parent and the run after a
        # human decision start with an empty holder, so an error from before that point is not seen.
        owner_absent = owner_absent or owner_absent_trigger(trigger_source)
        credential_line = credential_rejected_text(tool_error) if owner_absent else None
        tool_error_line = tool_error_text(tool_error)
        failed_without_answer = tool_error_line and not _has_final_answer(response, output)
        if credential_line or failed_without_answer:
            full_message_metadata['is_error'] = True
            full_message_metadata['error'] = credential_line or tool_error_line
            # A step-limit run stays scoreable in evaluation as step_limit_hit, not an error (EL-6809);
            # a rejected credential still fails it.
            if credential_line or not _hit_step_limit(response):
                elitea_callback.run_failed = credential_line or tool_error_line

        msg_event_node = NodeEvent(
            type=EventTypes.full_message,
            stream_id=node_interface.stream_id,
            message_id=message_id,
            response_metadata=full_message_metadata,
            content=output['content'],
            **node_interface.payload_additional_kwargs
        ).model_dump_json()
        msg_event_node = json.loads(msg_event_node)
        node_interface.event_node.emit(EVENTNODE_FULL_RESPONSE_NAME, msg_event_node)

        if hitl_resume:
            if hitl_action == 'edit':
                chat_history.append({'role': 'user', 'content': hitl_value})
        else:
            chat_history.append({'role': 'user', 'content': user_message.content})

        chat_history.append(output)

    return total_tokens_in, total_tokens_out, thread_id_response


# =============================================================================
# Next-Input Suggestion (best-effort, ephemeral — never persisted, never
# allowed to affect the primary response)
# =============================================================================

_EN_NEXT_INPUT_SUGGESTION_READY = "next_input_suggestion_ready"

_NEXT_INPUT_SUGGESTION_PROMPT = (
    "You suggest 3 likely next user messages in a chat, based on the "
    "assistant's latest reply. Reply with ONLY a JSON array of 3 strings, "
    "or the array [\"NONE\"] if the reply doesn't make follow-ups obvious "
    "(e.g. a greeting, a simple acknowledgement, or a final answer). "
    "Keep each suggestion short — one sentence, written as if the user typed it. "
    "Vary the suggestions (different angles: deeper dive, practical application, related topic).\n\n"
    "Examples:\n"
    "Assistant: Hi! How can I help you today?\n"
    "Suggestions: [\"NONE\"]\n\n"
    "Assistant: I've fixed the bug. Want me to also add a test for it?\n"
    "Suggestions: [\"Yes, please add a test.\", \"How long does it take?\", \"Can I see the fix?\"]\n\n"
    "Assistant: The capital of France is Paris. It's known for the Eiffel Tower.\n"
    "Suggestions: [\"What are the must-see attractions?\", \"How do I get there?\", \"When is the best time to visit?\"]\n\n"
    "Assistant reply:\n{reply}\n\nSuggestions (JSON array of 3 strings):"
)


def _invoke_low_tier_bounded(llm, prompt, timeout, label, telemetry_callback=None, on_complete=None):
    """Run llm.invoke in a thread with a timeout; None on timeout or error."""
    from contextvars import copy_context
    result_container = []
    invocation_context = copy_context()

    def _run():
        try:
            config = {"callbacks": [telemetry_callback]} if telemetry_callback else None
            result_container.append(invocation_context.run(llm.invoke, prompt, config=config))
        except Exception as exc:  # pylint: disable=W0703
            log.warning(f"{label} generation failed: {exc}")
        finally:
            if on_complete:
                on_complete()

    thread = threading.Thread(target=_run)
    thread.start()
    thread.join(timeout=timeout)
    if thread.is_alive():
        log.debug(f"{label}: skipped (generation timed out)")
        # Still wait it out: a forked task exits on return and would drop the audit span
        thread.join()
        return None
    return result_container[0] if result_container else None


def maybe_emit_next_input_suggestion(
    local_event_node,
    client,
    cfg: Dict[str, Any],
    output_text: str,
    stream_id: Optional[str],
    message_id: Optional[str],
    telemetry_callback=None,
    on_telemetry_complete=None,
) -> None:
    """Best-effort: generate and emit a suggested next user input.

    Must run strictly AFTER emit_response_events so the primary response is
    already on the wire before this call's bounded latency (up to
    cfg['timeout_seconds']) can add any delay. Never raises.
    """
    try:
        sid = cfg.get("sid")
        if not cfg.get("enabled") or not sid:
            log.debug("next_input_suggestion: skipped (disabled or no sid)")
            return
        min_chars = cfg.get("min_response_chars", 150)
        if len(output_text or "") < min_chars:
            log.debug(f"next_input_suggestion: skipped (reply below min_chars={min_chars})")
            return

        llm = client.get_low_tier_llm(max_tokens=200)
        if llm is None:
            log.debug("next_input_suggestion: skipped (no low-tier model available)")
            return

        prompt = _NEXT_INPUT_SUGGESTION_PROMPT.format(reply=output_text)
        result = _invoke_low_tier_bounded(
            llm, prompt, cfg.get("timeout_seconds", 15), "next_input_suggestion",
            telemetry_callback=telemetry_callback, on_complete=on_telemetry_complete,
        )
        if result is None:
            return

        suggestions_text = getattr(result, "content", result)
        suggestions_text = str(suggestions_text or "").strip()
        if not suggestions_text:
            log.debug("next_input_suggestion: skipped (model returned empty)")
            return

        try:
            suggestions = json.loads(suggestions_text)
            if not isinstance(suggestions, list):
                return
        except (json.JSONDecodeError, ValueError):
            log.debug("next_input_suggestion: skipped (model returned invalid JSON)")
            return

        # Filter out NONE markers and empty strings
        suggestions = [
            s for s in suggestions
            if isinstance(s, str) and s.strip() and s.upper() != "NONE"
        ]

        if not suggestions:
            log.debug("next_input_suggestion: skipped (no valid suggestions after filtering)")
            return

        log.info(f"next_input_suggestion: emitting {len(suggestions)} suggestions for stream_id={stream_id}")
        local_event_node.emit(_EN_NEXT_INPUT_SUGGESTION_READY, {
            "sid": sid,
            "stream_id": stream_id,
            "message_id": message_id,
            "suggestions": suggestions[:3],  # Cap at 3
        })
    except Exception as exc:  # pylint: disable=W0703
        log.warning(f"maybe_emit_next_input_suggestion failed: {exc}")


_EN_CHAT_RECAP_READY = "chat_recap_ready"
_RECAP_INPUT_CHARS = 4000

_CHAT_RECAP_PROMPT = (
    "You maintain a short running recap of a chat so a reader can catch up at a glance. "
    "Update the previous recap with the exchanges since it was written.\n"
    "Return ONLY the recap: 2-4 short sentences, plain text, no headings or lists, at most {max_chars} characters.\n"
    "Write in the same language as the conversation. Keep names, IDs, numbers and code exactly as written.\n"
    "Cover: the user's goal, key decisions or results so far, and what is still open.\n"
    "If nothing meaningful changed, return the previous recap unchanged.\n\n"
    "Previous recap:\n{previous}\n\n"
    "Earlier messages since the previous recap:\n{since}\n\n"
    "Latest user message:\n{user}\n\n"
    "Latest assistant reply:\n{reply}\n\n"
    "Recap:"
)


def _recent_messages(chat_history, count: int) -> str:
    """Last `count` history messages as plain lines, each cut to stay within the prompt budget."""
    lines = []
    for msg in (chat_history or [])[-count:] if count > 0 else []:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, list):
            content = " ".join(str(c.get("text", "")) for c in content if isinstance(c, dict))
        if content:
            lines.append(f"{msg.get('role', 'user')}: {str(content)[:800]}")
    return "\n".join(lines) or "(none)"


def maybe_emit_chat_recap(
    local_event_node,
    client,
    cfg: Dict[str, Any],
    user_input,
    output_text: str,
    chat_history=None,
    message_id: Optional[str] = None,
    telemetry_callback=None,
) -> None:
    """Best-effort rolling recap; runs after the response is delivered. Never raises."""
    try:
        if not cfg.get("enabled") or not cfg.get("conversation_id") or not (output_text or "").strip():
            return
        llm = client.get_low_tier_llm(max_tokens=300)
        if llm is None:
            log.debug("chat_recap: skipped (no low-tier model available)")
            return
        max_chars = int(cfg.get("max_chars", 600))
        user_text = user_input if isinstance(user_input, str) else json.dumps(user_input, default=str)
        prompt = _CHAT_RECAP_PROMPT.format(
            max_chars=max_chars,
            previous=(cfg.get("previous_recap") or "(none yet)")[:_RECAP_INPUT_CHARS],
            # Turns between refreshes (or before the first recap) would otherwise never be seen
            since=_recent_messages(chat_history, 2 * (int(cfg.get("every_n_turns", 3)) - 1)
                                   if cfg.get("previous_recap") else 6)[:_RECAP_INPUT_CHARS],
            user=str(user_text or "")[:_RECAP_INPUT_CHARS],
            reply=output_text[:_RECAP_INPUT_CHARS],
        )
        result = _invoke_low_tier_bounded(
            llm, prompt, cfg.get("timeout_seconds", 15), "chat_recap", telemetry_callback=telemetry_callback,
        )
        if result is None:
            return
        text = str(getattr(result, "content", result) or "").strip()
        if not text:
            return
        local_event_node.emit(_EN_CHAT_RECAP_READY, {
            "project_id": cfg.get("project_id"),
            "conversation_id": cfg.get("conversation_id"),
            "recap": text[:max_chars],
            "max_chars": max_chars,
            "turn": cfg.get("turn"),
            "message_id": message_id,
        })
        log.info(f"chat_recap: emitted for conversation={cfg.get('conversation_id')} turn={cfg.get('turn')}")
    except Exception as exc:  # pylint: disable=W0703
        log.warning(f"maybe_emit_chat_recap failed: {exc}")


def run_post_reply_generations(*calls) -> None:
    """Run best-effort post-reply generations side by side; each is bounded by its own timeout."""
    threads = [threading.Thread(target=fn, kwargs=kw, daemon=True) for fn, kw in calls]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


# =============================================================================
# Tracing Context
# =============================================================================

def with_tracing_span(
    traceparent: Optional[str],
    span_name: str,
    trace_stream_id: Optional[str],
    trace_message_id: Optional[str],
    project_id: str,
    func,
    *args,
    **kwargs
):
    """
    Execute function with optional OpenTelemetry tracing span.

    Args:
        traceparent: Traceparent header from parent context
        span_name: Name for the span
        trace_stream_id: Stream identifier (for tracing attributes)
        trace_message_id: Message identifier (for tracing attributes)
        project_id: Project identifier
        func: Function to execute
        *args, **kwargs: Arguments to pass to function

    Returns:
        Result of func execution
    """
    if traceparent:
        try:
            from opentelemetry import trace
            from opentelemetry.trace import SpanKind
            from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

            tracer = trace.get_tracer('pylon-indexer', '1.0.0')
            propagator = TraceContextTextMapPropagator()
            ctx = propagator.extract(carrier={'traceparent': traceparent})

            with tracer.start_as_current_span(
                span_name,
                context=ctx,
                kind=SpanKind.CONSUMER,
                attributes={
                    'task.name': span_name,
                    'stream.id': trace_stream_id or '',
                    'message.id': trace_message_id or '',
                    'project.id': str(project_id),
                }
            ):
                return func(*args, **kwargs)
        except Exception as e:
            log.debug(f"Tracing setup failed, continuing without trace: {e}")

    return func(*args, **kwargs)


# =============================================================================
# Result Building
# =============================================================================

def build_success_result(
    chat_history: List[Dict[str, Any]],
    elitea_callback: EliteACallback,
    tokens_in: int,
    tokens_out: int,
    context_info: Optional[Dict[str, Any]] = None,
    return_chat_history: bool = False,
    hitl_interrupt: Optional[Dict[str, Any]] = None,
    hitl_interrupts: Optional[List[Dict[str, Any]]] = None,
    output_text: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build successful execution result dict.

    Args:
        chat_history: Updated chat history
        output_text: Final assistant answer, text only (images and other non-text blocks excluded)
        elitea_callback: Callback with thinking steps and tool calls
        tokens_in: Input token count
        tokens_out: Output token count
        context_info: Optional context info with message/token counts and summarization details
        return_chat_history: Include chat_history in result (only needed for blocking API callers
            that call join_task(); socket-based flows never read this field so it defaults to False
            to avoid serializing potentially large base64 payloads into the task store).
        hitl_interrupt: Set when the run PAUSED at a HITL node (not a completed answer).
            A parked fan-out child (#4993 Track 2) fires the arbiter ``stopped`` event on
            a HITL pause just like a completion, so the reconcile gate
            (parallel_dispatch_on_child_terminal) MUST be able to tell the two apart:
            a paused child is NOT terminal and must not advance the gate. Surfacing the
            interrupt in the task result is how the gate detects "still open".
        hitl_interrupts: The FULL list of paused-child interrupts when a run paused on a
            parallel/nested aggregate (#5778). ``build_success_result`` previously carried only
            the singular ``hitl_interrupt`` into the task result, so a Track-2 reconcile reader
            (which reads the task-result dict, not the live SIO event) saw at most ONE interrupt
            even when a container paused on multiple leaves at once — the rest were lost. Carry
            both: the singular (unchanged) keeps ``parallel_dispatch_on_child_terminal``'s truthy
            "still open" gate working; the plural preserves every pending card for reconcile/UI.

    Returns:
        Result dict
    """
    hitl_interrupt, hitl_interrupts = normalize_hitl_pause(
        hitl_interrupt, hitl_interrupts,
    )
    result = {
        'error': None,
        'output_text': output_text or '',
        **build_execution_evidence(elitea_callback, tokens_in, tokens_out),
    }
    # The run ended on a failed step with no final answer. The reply still arrives as an answer, so a
    # caller that only reads this dict (agent evaluation) must not take it for one (#7943).
    run_failed = getattr(elitea_callback, 'run_failed', None)
    if run_failed:
        result['run_failed'] = run_failed
    if return_chat_history:
        result['chat_history'] = chat_history
    if context_info:
        result['context_info'] = context_info
    if hitl_interrupt:
        result['hitl_interrupt'] = hitl_interrupt
    # Carry the FULL paused-child list too (#5778). Prefer the explicit plural;
    # otherwise wrap the singular so a reconcile reader always sees a list when
    # the run paused. Keeps the singular key intact for the existing gate check.
    if hitl_interrupts:
        result['hitl_interrupts'] = hitl_interrupts
    elif hitl_interrupt:
        result['hitl_interrupts'] = [hitl_interrupt]
    if hitl_interrupt or hitl_interrupts:
        result['paused'] = True
        result['pause_type'] = 'hitl'
    return result


# =============================================================================
# Parallel sub-agent dispatch (Track 2, issue #4993)
# =============================================================================

# A forked agent process cannot safely call start_task (shared-Redis-socket
# hazard), so the SDK's child_dispatcher is a pure presence-sentinel: the SDK
# only checks `is not None` to choose park-by-returning (Track 2) over the
# in-process asyncio.gather fan-out (Track 1). pylon_main owns the real child
# launch. We hand the SDK a module-level marker — never called, only injected.
_PARALLEL_DISPATCH_SENTINEL = object()


def get_child_dispatcher(
    descriptor_config: Dict[str, Any],
    *,
    task_meta: Optional[Dict[str, Any]] = None,
    agent_type: Optional[str] = None,
) -> Optional[Any]:
    """Return a non-None sentinel to enable Track 2 park-mode, else None.

    Gated on the indexer config flag ``parallel_subagent_dispatch`` so Track 1
    (in-process gather) stays the default until an operator opts in. A durable fan-out child and
    a pipeline parent must always gather in-process: recursive durable dispatch is not supported,
    and pipelines are tier-transparent parents. The SDK only presence-checks the value.
    """
    if durable_dispatch_allowed(
        descriptor_config.get('parallel_subagent_dispatch', False),
        is_fanout_child(task_meta or {}),
        agent_type,
    ):
        return _PARALLEL_DISPATCH_SENTINEL
    return None


def detect_parked_dispatch(response: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Detect the SDK park-by-returning sentinel in an agent response.

    When the parent LLMNode fans out to 2+ Application sub-agents with a
    child_dispatcher present, the SDK writes child specs to the parallel_tasks
    channel and returns a parked shape instead of running them. Returns the
    dispatch payload (specs + parent thread_id) for pylon_main to read via
    get_task_result, or None for an ordinary run.
    """
    if not isinstance(response, dict) or not response.get('parallel_parked'):
        return None
    return {
        'parallel_parked': True,
        'dispatch_epoch': response.get('dispatch_epoch'),
        'parallel_dispatch': response.get('parallel_dispatch') or [],
        'thread_id': response.get('thread_id'),
    }


def build_parked_result(
    parked: Dict[str, Any],
    stream_id: Optional[str] = None,
    message_id: Optional[str] = None,
    elitea_callback: Optional[EliteACallback] = None,
) -> Dict[str, Any]:
    """Build the task-result payload for a parked parent.

    Carries the child dispatch specs (plus the parent's own reconcile re-invoke
    payload) out to pylon_main (read via get_task_result) without the normal
    agent_response/full_message events. The parent task then goes terminal
    (``stopped``); pylon_main's stopped-handler launches one durable
    indexer_agent per child and, once all settle, re-invokes the parent with
    parallel_reconcile using the carried reconcile_payload.

    ``stream_id``/``message_id`` are the parent's own — carried so pylon_main
    re-invokes the reconcile on the SAME stream/message and the final answer
    lands on the original user message.

    ``elitea_callback`` carries the parent's pre-park steps and token usage.
    """
    return {
        'error': None,
        'parallel_parked': True,
        'dispatch_epoch': parked.get('dispatch_epoch'),
        'parallel_dispatch': parked.get('parallel_dispatch') or [],
        'reconcile_payload': parked.get('reconcile_payload'),
        'parent_stream_id': stream_id,
        'parent_message_id': message_id,
        'thread_id': parked.get('thread_id'),
        **build_execution_evidence(elitea_callback),
    }


def build_child_launch_payloads(
    parent_kwargs: Dict[str, Any],
    parked_dispatch: list,
) -> list:
    """Turn parked dispatch specs into self-contained child indexer_agent payloads.

    A forked agent cannot call start_task and pylon_main cannot safely mint a
    fresh predict token outside request scope, so the launch payload is built
    HERE — the parent indexer task holds a valid token/base_url/headers in its
    own ``llm.kwargs`` (same project + user as the child). Each child is a saved
    Application: its identity (id/version_id) and already-fetched
    ``version_details`` (carrying its own llm_settings + tools) ride in the SDK
    spec, so the child re-resolves its model/tools without any extra round-trip.

    Inherited from the parent: transport credentials (base_url, api_key,
    api_extra_headers, project_id), conversation_id, mcp_tokens,
    ignored_mcp_servers, persona, supports_vision, debug. Child-specific: model
    (the sub-agent's own, falling back to the parent's), thread_id, user_input
    (the tool-call ``task``), variables, and a fresh/empty chat_history.

    pylon_main reads the returned specs from the parked task result and calls
    start_task("indexer_agent", kwargs=spec["child_payload"], ...) verbatim.
    """
    parent_llm_kwargs = (parent_kwargs.get('llm') or {}).get('kwargs') or {}
    enriched = []
    for spec in parked_dispatch or []:
        version_details = spec.get('version_details') or {}
        llm_settings = version_details.get('llm_settings') or {}

        # Child uses its OWN configured model; embedded sub-agents with null
        # llm_settings inherit the parent's model. Token/base_url/headers are
        # always the parent's (valid for the same project + user).
        child_llm_kwargs = dict(parent_llm_kwargs)
        child_selection = llm_settings.get('selection') or {}
        child_auto = child_selection.get('mode') == 'auto'
        if not child_auto and not llm_settings.get('model_name') and (parent_llm_kwargs.get('selection') or {}).get('mode') == 'auto':
            from elitea_sdk.runtime.exceptions import AutoRoutingChildModelRequired
            raise AutoRoutingChildModelRequired()
        if child_auto and version_details.get('agent_type') == 'pipeline':
            raise ValueError('Auto is not available for Pipelines')
        if child_auto:
            child_llm_kwargs['model'] = None
            from copy import deepcopy
            child_llm_kwargs['selection'] = deepcopy(child_selection)
            child_llm_kwargs['routing_surface'] = 'agent'
        else:
            child_llm_kwargs['model'] = llm_settings.get('model_name') or parent_llm_kwargs.get('model')
            if llm_settings.get('model_name'):
                child_llm_kwargs.pop('selection', None)
        # The parent's model-row capabilities describe the parent's model only (#6819)
        if child_auto or llm_settings.get('model_name'):
            for capability in ('thinking_type', 'supported_efforts', 'default_effort'):
                child_llm_kwargs.pop(capability, None)
        for parameter in ('model_project_id', 'max_tokens', 'max_output_tokens', 'temperature', 'reasoning_effort'):
            if parameter in llm_settings:
                child_llm_kwargs[parameter] = llm_settings[parameter]
        child_llm_kwargs['openai_compatible'] = llm_settings.get(
            'openai_compatible', parent_llm_kwargs.get('openai_compatible', False)
        )

        # Variables: defaults overlaid with any non-task inputs from the call.
        task_input = spec.get('input') if isinstance(spec.get('input'), dict) else {}
        variables = dict(spec.get('variable_defaults') or {})
        for key, value in task_input.items():
            if key not in ('task', 'chat_history') and value is not None:
                variables[key] = value
        payload_variables = (
            {k: {'name': k, 'value': v} for k, v in variables.items()} or None
        )

        child_payload = {
            'routing_principal': dict(parent_kwargs.get('routing_principal') or {}),
            'llm': {'kwargs': child_llm_kwargs},
            'chat_history': [],
            'user_input': task_input.get('task') or '',
            'thread_id': spec.get('child_thread_id'),
            'conversation_id': parent_kwargs.get('conversation_id'),
            'skill_scratch': parent_kwargs.get('skill_scratch'),
            'mcp_tokens': parent_kwargs.get('mcp_tokens') or {},
            'ignored_mcp_servers': parent_kwargs.get('ignored_mcp_servers') or [],
            'context_settings': {},
            'supports_vision': parent_kwargs.get('supports_vision', True),
            'debug': parent_kwargs.get('debug', False),
            'persona': parent_kwargs.get('persona', 'generic'),
            'should_continue': False,
            'hitl_resume': False,
            'is_regenerate': False,
            'execution_generation': parent_kwargs.get('execution_generation'),
            'meta': version_details.get('meta', {}),
            # Moved, not copied. Otherwise every skill body is written to the
            # checkpoint and sent over both RPC hops twice: once here, and once
            # more inside version_details.
            # This is safe because _jsonsafe_spec deep-copies each spec, so two
            # parallel calls to one sub-agent hold separate dicts.
            'attached_skills': version_details.pop('attached_skills', None) or [],
            'application': {
                'id': spec.get('application_id'),
                'name': spec.get('name'),
                'version_id': spec.get('application_version_id'),
                'variables': payload_variables,
                'version_details': version_details,
            },
        }
        if parent_kwargs.get(PREDICT_RUN_ID_KWARGS_KEY):
            child_payload[PREDICT_RUN_ID_KWARGS_KEY] = parent_kwargs[PREDICT_RUN_ID_KWARGS_KEY]
        # Literal key: tests exec this function in a minimal namespace (== task_envelope.ENVELOPE_KEY)
        if parent_kwargs.get('envelope'):
            child_payload['envelope'] = parent_kwargs['envelope']
        # Children of a scheduled/webhook/index parent are that automated run, not manual ones (#7201)
        # Literal key, as above (== usage_tool_events.TRIGGER_SOURCE_KWARGS_KEY)
        if parent_kwargs.get('trigger_source'):
            child_payload['trigger_source'] = parent_kwargs['trigger_source']

        # Usage attribution (#6572): the child's own 'application' above becomes its
        # entity_*, so root_* would be lost without an explicit carry. Falling back to
        # the parent's identity is what makes a first-level child's root the parent;
        # deeper levels pass the already-resolved root through unchanged.
        root_entity = (
            parent_kwargs.get(ROOT_ENTITY_KWARGS_KEY)
            or entity_from_application(parent_kwargs.get('application'))
        )
        if root_entity:
            child_payload[ROOT_ENTITY_KWARGS_KEY] = root_entity

        # Keep the spec light for the task result: version_details now lives
        # inside child_payload, no need to carry it twice across the RPC.
        new_spec = {k: v for k, v in spec.items() if k != 'version_details'}
        new_spec['child_payload'] = child_payload
        enriched.append(new_spec)
    return enriched


def build_parent_reconcile_payload(parent_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Build the self-contained payload to re-invoke a parked parent for reconcile.

    Once every child task is terminal, pylon_main re-invokes the parked parent
    as a FRESH ``indexer_agent`` task (not a checkpoint resume) so the SDK can
    read each child's own checkpoint, append one ToolMessage per child, and
    finish the tool loop. The re-invoke must land on the SAME thread_id with the
    SAME agent identity and a valid token. The parent's own ``llm.kwargs`` token
    is a long-lived user/system API token (no near-term expiry), so it survives
    the human-think-time between park and reconcile — we carry the parent's
    launch fields verbatim and only flip control flags.

    Built HERE (not in pylon_main) for the same reason as the child payloads:
    pylon_main cannot safely mint a predict token outside request scope, but the
    parent indexer task already holds a valid one. pylon_main stashes this
    payload (transiently, keyed by parent_thread_id+epoch) and replays it with
    ``parallel_reconcile`` stamped in once the reconcile gate opens.

    Only JSON-safe launch fields are carried; transient resume/HITL flags are
    forced off so the re-invoke is a clean reconcile, not a continuation.
    """
    carry_keys = (
        'llm', 'application', 'thread_id', 'conversation_id', 'skill_scratch', 'user_input',
        'chat_history', 'tools', 'internal_tools', 'mcp_tokens',
        'ignored_mcp_servers', 'persona', 'supports_vision', 'debug',
        'debug_mode', 'steps_limit', 'meta', 'context_settings',
        'auto_approve_sensitive_actions',
        'return_chat_history',
        'execution_generation',
        'attached_skills', 'project_skills', 'invoked_skills', 'project_context', 'builder',
        # The re-invoked parent keeps the discovery registry of its turn (#6748)
        'project_capabilities',
        # A parked parent emits no full_message, so the reconcile re-invoke is what
        # persists the turn. Never fed to the model.
        'applied_skills',
        PREDICT_RUN_ID_KWARGS_KEY,
        ROOT_ENTITY_KWARGS_KEY,
        # The resumed parent's spend stays labelled as the evaluation (or schedule)
        # that launched it, not as a plain application run (#7015)
        ENTITY_KWARGS_KEY,
        TRIGGER_SOURCE_KWARGS_KEY,
        'owner_absent',
        # Re-dispatch keeps the parent's envelope, never one re-derived from the current flag (#6940)
        ENVELOPE_KEY,
    )
    payload = {k: parent_kwargs[k] for k in carry_keys if k in parent_kwargs}
    # context_settings is mutated in place at task entry to attach live
    # summarization-callback closures (create_summarization_callbacks.<locals>.*),
    # which are NOT picklable — and the parked result is pickled to the arbiter
    # tasknode .bin. Drop the callbacks: the reconcile re-invoke rebuilds its own
    # fresh from node_interface, exactly as the original invoke does, so this is a
    # clean shallow copy, not a loss of configuration.
    if isinstance(payload.get('context_settings'), dict):
        payload['context_settings'] = {
            k: v for k, v in payload['context_settings'].items() if k != 'callbacks'
        }
    # Force a clean reconcile invocation: not a HITL/continue/regenerate resume.
    payload['should_continue'] = False
    payload['hitl_resume'] = False
    payload['is_regenerate'] = False
    return payload


def apply_parallel_reconcile(invoke_input: Dict[str, Any], kwargs: Dict[str, Any]) -> Optional[Any]:
    """Thread the reconcile epoch from task kwargs into the SDK invoke input.

    pylon_main re-invokes the parked parent with ``parallel_reconcile=<epoch>``
    once every child task is terminal. The SDK runnable consumes
    ``invoke_input['parallel_reconcile']`` to switch into reconcile-assembly
    (read each child's own checkpoint, append one ToolMessage per child, resume
    the agent node). Returns the epoch when present, else None.
    """
    epoch = kwargs.get('parallel_reconcile')
    if epoch:
        invoke_input['parallel_reconcile'] = epoch
    return epoch


# =============================================================================
# Invoke Input Preparation
# =============================================================================

def _strip_all_image_chunks(messages: list) -> None:
    """Remove all image_url chunks from messages in-place (non-vision models)."""
    for message in messages:
        if isinstance(message, dict):
            content = message.get('content')
        else:
            content = getattr(message, 'content', None)
        if not isinstance(content, list):
            continue
        filtered = [c for c in content if not (isinstance(c, dict) and c.get('type') == 'image_url')]
        if len(filtered) != len(content):
            new_content = filtered if filtered else '[Image content removed - model does not support vision]'
            if isinstance(message, dict):
                message['content'] = new_content
            else:
                message.content = new_content


def has_images_in_messages(
    chat_history: List[Dict[str, Any]],
    user_message: HumanMessage
) -> bool:
    """
    Check if any message in chat_history or user_message contains image_url chunks.

    Args:
        chat_history: Chat history messages
        user_message: Current user message

    Returns:
        True if at least one image_url chunk is found, False otherwise
    """
    for message in chat_history + [user_message]:
        content = message.get('content') if isinstance(message, dict) else getattr(message, 'content', None)

        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get('type') == 'image_url':
                    return True

    return False


def prepare_invoke_input(
    chat_history: List[Dict[str, Any]],
    user_message: HumanMessage,
    conversation_id: Optional[str] = None,
    include_attachment_system_message: bool = True,
    model_name: Optional[str] = None,
    supports_vision: bool = True,
    routing_projection: Optional[dict] = None,
) -> Dict[str, Any]:
    """Prepare unified invoke input using messages format.

    Strips stale ``filepath:`` image chunks from *chat_history* before
    building the messages list, then removes all ``image_url`` chunks from
    assistant-role messages unconditionally — see
    ``image_helpers.strip_image_chunks_from_assistant_messages`` for why no
    provider's replay contract is relied on here.
    """
    if routing_projection is not None and 'history' in routing_projection:
        from copy import deepcopy
        projected = routing_projection['history']
        if len(projected) != len(chat_history):
            raise ValueError('Routing history no longer matches the server history')
        chat_history = deepcopy(chat_history)
        for message, routing_message in zip(chat_history, projected):
            if message.get('role') != routing_message.get('role'):
                raise ValueError('Routing history role does not match the server history')
            if message.get('role') == 'user':
                message.setdefault('additional_kwargs', {})['elitea_routing_content'] = routing_message['content']

    # Remove unresolved filepath: image refs from older turns
    strip_stale_filepath_image_chunks(chat_history)

    # No provider documents support for image blocks in assistant-role replay
    # history; strip them while preserving (rewritten) sibling text chunks.
    strip_image_chunks_from_assistant_messages(chat_history)

    # Strip all image_url chunks when model does not support vision — must run
    # before has_images_in_messages() to avoid prepending a vision system prompt.
    if not supports_vision:
        _strip_all_image_chunks(chat_history)
        if isinstance(user_message.content, list):
            filtered = [c for c in user_message.content if not (isinstance(c, dict) and c.get('type') == 'image_url')]
            user_message = HumanMessage(content=filtered if filtered else '[Image content removed - model does not support vision]')

    # Start with original chat history
    invoke_messages = list(chat_history)

    # Prepend attachment system message only when the attachment toolkit is
    # actually present in this invocation — avoids polluting the LLM context
    # with bucket names that have no corresponding tool.
    # Skip when chat_history is empty: in token-limit continuation turns the
    # history is [] and adding [ATTACHMENTS] as the sole context message causes
    # the model to echo it instead of continuing the response.
    if conversation_id and include_attachment_system_message and invoke_messages:
        invoke_messages = prepend_attachment_system_message(
            invoke_messages, str(conversation_id), routing_projection=routing_projection is not None)
    
    # Prepend vision system message if images are present
    if has_images_in_messages(chat_history, user_message):
        invoke_messages = prepend_vision_system_message(invoke_messages)
    
    # Add user message
    invoke_messages = invoke_messages + [user_message]

    return {"messages": invoke_messages}


# Backwards compatibility alias
prepare_invoke_input_messages = prepare_invoke_input
