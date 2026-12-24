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

""" Method for Application Agent """
from copy import deepcopy
from typing import Any, Dict, Optional
from langchain_core.messages import BaseMessage, HumanMessage

from pylon.core.tools import log
from pylon.core.tools import web

from ..utils.context_guard import ContextRejected, RunRpcNode, enforce_execution_context, rejection_message
from ..utils.credential_resolver import attach_credential_resolver, governed_credential_code, governed_text
from ..utils.capability_fetcher import begin_capability_ticket, capability_configuration, end_capability_ticket
from ..utils.stored_login_refresher import (
    attach_stored_login_refresher, begin_stored_login_grant, end_stored_login_grant,
)
from ..utils.internal_run_token import attach_run_token, begin_run_token, end_run_token, platform_bearer
from ..utils.envelope_guard import enforce_envelope
from ..utils.run_log_context import with_run_log_context
from ..utils.exceptions import InternalSDKError, PipelineConfigurationError
from ..utils.pipeline_trace import attach_pipeline_trace
from ..utils.node_interface import EventTypes

# Import shared components
from .agent_common import (
    execution_error,
    budget_exceeded_error_code,
    BUDGET_EXCEEDED_MESSAGES,
    resolve_pgvector_connstr,
    fetch_langfuse_config,
    is_mcp_authorization_required_error,
    build_mcp_auth_pause_result,
    build_mcp_auth_required_result,
    unsecret_mcp_tools,
)
from ..utils.checkpoint_utils import (
    compute_pipeline_state_hash,
    reset_checkpoint_if_state_changed,
    delete_checkpoints_by_thread_ids,
)
from ..utils.agent_execution_common import (
    setup_memory,
    create_memory_saver,
    setup_event_node,
    create_elitea_client,
    install_routing_context_signer,
    create_node_interface,
    ensure_thread_id,
    create_callbacks,
    create_usage_capability_callback,
    create_usage_skill_callback,
    create_usage_tool_callback,
    create_langfuse_callback_with_metadata,
    create_suggestion_audit_callback,
    configure_checkpoint_resume,
    emit_response_events,
    _is_model_error_reply,
    run_error_flag,
    with_tracing_span,
    build_success_result,
    prepare_invoke_input,
    extract_response_content,
    build_output_message,
    create_summarization_callbacks,
    get_child_dispatcher,
    detect_parked_dispatch,
    build_parked_result,
    build_child_launch_payloads,
    build_parent_reconcile_payload,
    apply_parallel_reconcile,
    maybe_emit_next_input_suggestion,
)
from ..utils.langfuse_callback import (
    create_run_audit_callback,
    flush_langfuse_callback,
    langfuse_trace_context,
)
from ..utils.image_helpers import resolve_filepath_images, resolve_generated_image_thumbnails
from ..utils.input_guardrail import INSPECTED_CONFIG_KEY, audit_blocked, inspected_segments
from ..utils.funcs import STATE_CONFLICT_MESSAGE, build_input_guardrail_error, is_state_conflict_error, build_output_continuation_error, expand_mcp_token_aliases
from ..utils.parallel_dispatch_contract import has_mcp_auth_interrupt, normalize_hitl_pause
from ..utils.usage_tool_events import (
    ATTRIBUTION_HEADER, attribution_header, attribution_signing_key, entity_from_application,
)
from ..utils import parallel_hitl_router, predict_router, run_progress
from ..utils.usage_skill_callback import collect_disclosed_skills
from ..utils.mcp_auth_tools import (
    _has_mcp_toolkits,
    _build_mcp_server_alias_map,
    backfill_mcp_provided_settings,
)

from pydantic import ValidationError
from elitea_sdk.runtime.utils.mcp_oauth import McpAuthorizationRequired
from elitea_sdk.runtime.utils.utils import PREDICT_RUN_ID_KWARGS_KEY, PREDICT_RUN_ID_HEADER
from openai import InternalServerError

# Collect LLM authentication/authorization error types
_LLM_AUTH_ERRORS_APP = []
try:
    from anthropic import AuthenticationError as AnthropicAuthError
    _LLM_AUTH_ERRORS_APP.append(AnthropicAuthError)
except ImportError:
    pass
try:
    from openai import AuthenticationError as OpenAIAuthError
    _LLM_AUTH_ERRORS_APP.append(OpenAIAuthError)
except ImportError:
    pass
LLM_AUTH_ERRORS_APP = tuple(_LLM_AUTH_ERRORS_APP) if _LLM_AUTH_ERRORS_APP else None


class Method:  # pylint: disable=E1101,R0903,W0201
    """
        Method Resource for Application Agent

        self is pointing to current Module instance

        web.method decorator takes zero or one argument: method name
        Note: web.method decorator must be the last decorator (at top)
    """

    @web.method()
    @with_run_log_context
    def indexer_agent(  # pylint: disable=R0914,W1113
            self,
            stream_id: Optional[str] = None,
            message_id: Optional[str] = None,
            *args,
            **kwargs,
    ):
        """ Run task target """
        self.indexer_enable_logging()
        #
        log.debug(f'indexer_agent start stream_id={stream_id}, message_id={message_id}')
        #
        # #7214: the run token leaves the kwargs before anything reads or copies them
        run_token = begin_run_token(kwargs)
        capability_ticket = begin_capability_ticket(kwargs)
        slr_grant = begin_stored_login_grant(kwargs)  # #7916: same, for the stored-login refresh grant
        try:
            enforce_envelope(kwargs)
            # Extract client args - will be used to create EliteAClient after fork
            client_args = kwargs.get("llm", {}).get("kwargs", {})
            api_token = kwargs.get("api_token", client_args.get("api_key", None))
            api_extra_headers = kwargs.get("api_extra_headers", client_args.get("api_extra_headers", {}))
            run_id = kwargs.get(PREDICT_RUN_ID_KWARGS_KEY)
            if run_id:
                api_extra_headers = {**api_extra_headers, PREDICT_RUN_ID_HEADER: run_id}

            # Conversation and entity for the llm rows the interface writes; stripped there
            # Signed for the project the interface will bill, i.e. the X-Project-Id we send
            attribution = attribution_header(
                kwargs,
                project_id=api_extra_headers.get("X-Project-Id") or client_args.get("project_id"),
                key=attribution_signing_key(),
            )
            if attribution:
                api_extra_headers = {**api_extra_headers, ATTRIBUTION_HEADER: attribution}

            # No-op unless memory is postgres; prefers the parent-resolved value (#6245)
            pgvector_connstr = resolve_pgvector_connstr(
                self.descriptor.config, client_args, platform_bearer(api_token, client_args), api_extra_headers,
                task_kwargs=kwargs,
            )

            # Setup memory configuration
            memory_type, memory_config = setup_memory(
                self.descriptor.config,
                pgvector_connstr
            )

            # Create memory saver and execute task
            memory, cleanup = create_memory_saver(memory_type, memory_config)
            try:
                return self._indexer_agent_task(
                    memory,
                    memory_config,
                    client_args,
                    api_token,
                    api_extra_headers,
                    *args,
                    stream_id=stream_id,
                    message_id=message_id,
                    **kwargs,
                )
            finally:
                cleanup()
        #
        except:  # pylint: disable=W0702
            log.exception("indexer_agent failed to start")
            raise
        finally:
            end_capability_ticket(capability_ticket)
            end_run_token(run_token)
            end_stored_login_grant(slr_grant)

    @web.method()
    def _indexer_agent_task(  # pylint: disable=R0914,R0915
            self,
            memory,
            memory_config,
            client_args,
            api_token,
            api_extra_headers,
            *args,
            stream_id: Optional[str] = None,
            message_id: Optional[str] = None,
            **kwargs,
    ):
        _ = args
        import tasknode_task  # pylint: disable=E0401,C0415

        # Extract traceparent for distributed tracing
        traceparent = tasknode_task.meta.get('traceparent') if tasknode_task.meta else None

        # Execute with optional tracing span
        # The run's one bus node: closed on every exit of the task, whatever the inner body does
        run_rpc = RunRpcNode()
        progress = run_progress.TaskProgress()
        result = None
        try:
            result = with_tracing_span(
                traceparent,
                'indexer_agent',
                stream_id,
                message_id,
                str(tasknode_task.meta.get('project_id', '')),
                self._indexer_agent_task_inner,
                memory, memory_config, client_args, api_token, api_extra_headers,
                stream_id=stream_id, message_id=message_id, run_rpc=run_rpc,
                run_progress_holder=progress, **kwargs
            )
            return result
        finally:
            progress.finish(result)
            run_rpc.close()

    @web.method()
    def _indexer_agent_task_inner(
            self,
            memory,
            memory_config,
            client_args,
            api_token,
            api_extra_headers,
            stream_id: Optional[str] = None,
            message_id: Optional[str] = None,
            run_rpc: Optional[RunRpcNode] = None,
            run_progress_holder=None,
            **kwargs,
    ):
        """Inner agent task execution (separated for tracing)."""
        import tasknode_task  # pylint: disable=E0401,C0415
        from datetime import datetime, timezone

        # Setup event node
        local_event_node = setup_event_node(tasknode_task.multiprocessing_context)
        run_progress_cb = run_progress_holder.start(tasknode_task, kwargs, local_event_node) \
            if run_progress_holder is not None else None
        # One bus node per governed run, shared by validate and release; started on first use (a legacy run makes none).
        # The caller owns it and closes it on every exit; the closes below only keep the order before the event node stops.
        run_rpc = run_rpc if run_rpc is not None else RunRpcNode()
        run_rpc.bind(local_event_node)

        # #6756: a governed run is validated with Main before any LLM or tool work (legacy: no-op)
        try:
            context_view = enforce_execution_context(
                kwargs, local_event_node, task_name="indexer_agent",
                project_id=tasknode_task.meta.get("project_id"), rpc=run_rpc,
            )
        except ContextRejected as rejected:
            # Readable {reason_code, message} to the user instead of a generic task failure
            node_interface = None
            try:
                node_interface = create_node_interface(
                    local_event_node, stream_id, message_id, tasknode_task.meta,
                    execution_generation=kwargs.get('execution_generation'),
                )
                result = execution_error(
                    node_interface, kwargs.get("user_input"), kwargs.get("chat_history", []),
                    f"ContextRejected: {rejected.reason_code}",
                    ensure_thread_id(kwargs.get("thread_id"), kwargs.get("conversation_id")),
                    message_id, tasknode_task.meta,
                    human_readable=rejection_message(rejected.reason_code),
                    refusal_code=rejected.reason_code,
                )
                result["reason_code"] = rejected.reason_code
                return result
            finally:
                if node_interface is not None:
                    node_interface.flush()
                run_rpc.close()
                if tasknode_task.multiprocessing_context == "fork":
                    local_event_node.stop()

        # Create EliteAClient AFTER fork
        client = create_elitea_client(client_args, api_token, api_extra_headers)
        # #7214: a governed run's internal Elitea MCP toolkits authenticate with the run token (legacy: none)
        attach_run_token(client)
        install_routing_context_signer(client, local_event_node, kwargs.get("routing_principal"))
        # #6913: pre-expanded sub-agents from pylon_main; the SDK falls back to PATCH on a miss
        client.prefetched_version_details = (kwargs.get("application") or {}).get("subagent_version_details") or {}
        # #6946: a governed run resolves its credential slots through Main; a legacy client is untouched
        credential_resolver = attach_credential_resolver(
            client, context_view, kwargs, local_event_node,
            task_name="indexer_agent", project_id=tasknode_task.meta.get("project_id"),
            rpc=run_rpc,
        )
        # #7916: a stored-login token rejected mid-run is renewed through Main (only with a grant)
        attach_stored_login_refresher(client, kwargs, task_name="indexer_agent", rpc=run_rpc)

        should_continue = kwargs.get('should_continue', False)
        hitl_resume = kwargs.get('hitl_resume', False)
        hitl_action = kwargs.get('hitl_action', 'approve')
        hitl_value = kwargs.get('hitl_value', '')
        # Parallel sub-agent fan-out (#4993): per-child decisions for resuming
        # multiple paused sub-agents in one turn (keyed by tool_call_id).
        hitl_decisions = kwargs.get('hitl_decisions') or None
        mcp_auth_resume = kwargs.get('mcp_auth_resume', False)
        mcp_auth_action = kwargs.get('mcp_auth_action', 'skip')
        mcp_auth_decisions = kwargs.get('mcp_auth_decisions') or None
        # Parallel sub-agent reconcile (#4993 Track 2): pylon_main re-invokes the
        # parked parent with this epoch once all children settle. It is a resume
        # of the existing parent checkpoint — treat like should_continue so the
        # checkpoint-reset logic does not wipe the parked state we must read back.
        parallel_reconcile = kwargs.get('parallel_reconcile') or None
        # Set when THIS run paused at a HITL node. Surfaced in the task result so a
        # parked fan-out child's HITL pause is distinguishable from a completion —
        # the reconcile gate must NOT treat a paused child as terminal (#4993).
        paused_hitl_interrupt = None
        paused_hitl_interrupts = None

        # Fetch Langfuse config for tracing
        langfuse_config = fetch_langfuse_config(client)
        langfuse_client = None
        langfuse_callback = None
        langfuse_trace_attrs = None

        # Create node interface
        node_interface = create_node_interface(
            local_event_node,
            stream_id,
            message_id,
            tasknode_task.meta,
            execution_generation=kwargs.get('execution_generation'),
        )

        # Message-invoked skills produce no tool call, so this is their only live
        # signal. Never added to invoke_config: it must not reach the model.
        applied_skills = kwargs.get('applied_skills') or []
        node_interface.emit(
            type=EventTypes.agent_start,
            response_metadata={'invoked_skills': applied_skills},
        )

        execution_start_time = datetime.now(tz=timezone.utc)

        # Extract common parameters
        chat_history = kwargs.get("chat_history", [])
        user_input = kwargs.get("user_input")
        thread_id = kwargs.get("thread_id")
        conversation_id = kwargs.get("conversation_id")
        supports_vision = kwargs.get("supports_vision", True)

        # Ensure thread_id is valid
        thread_id = ensure_thread_id(thread_id, conversation_id)

        # Accept mid-turn user input injections, then tell the UI we are listening.
        try:
            predict_router.register(
                local_event_node, thread_id, node_interface,
                task_meta=tasknode_task.meta,
            )
            parallel_hitl_router.register(
                local_event_node, thread_id, node_interface,
                task_meta=tasknode_task.meta,
            )
        except Exception as _inj_exc:
            log.warning(f"predict_router.register failed for thread {thread_id}: {_inj_exc}")

        elitea_callback = None  # guard: McpAuthorizationRequired may be raised before create_callbacks
        elitea_custom_callback = None
        try:
            version_details = kwargs.get("application", {}).get('version_details', {})
            # version details is missed for requests from API endpoint
            meta = version_details.get('meta', {}) if version_details else kwargs.get("meta", {})
            is_regenerate = kwargs.get('is_regenerate', False)

            # Reset stale LangGraph checkpoint when pipeline state defaults have changed.
            # Skip during HITL/continue flows to avoid disrupting an in-progress run.
            current_state_hash = None
            if not hitl_resume and not mcp_auth_resume and not should_continue and not parallel_reconcile:
                current_state_hash = compute_pipeline_state_hash(version_details)
                if is_regenerate and current_state_hash is not None:
                    # On user-initiated regenerate: unconditionally clear the pipeline checkpoint
                    # so LangGraph restarts from scratch instead of resuming from interruption.
                    delete_checkpoints_by_thread_ids(memory_config, [thread_id])
                else:
                    reset_checkpoint_if_state_changed(
                        memory, thread_id, current_state_hash, memory_config
                    )

            # Prepare context_settings with summarization callbacks
            context_settings = kwargs.get("context_settings", {})
            context_settings['callbacks'] = create_summarization_callbacks(node_interface)

            # Forward the browser's current token map on every turn. The SDK adds
            # mcp_auth_control only when toolkit loading actually receives an OAuth
            # challenge. Injecting it unconditionally exposes an authorization tool
            # even when the real MCP tools loaded successfully, which can make the
            # model request a redundant login for an authenticated toolkit.
            user_declined = kwargs.get('user_declined_mcp_servers') or []
            raw_mcp_tokens = kwargs.get("mcp_tokens", None)
            mcp_tokens = expand_mcp_token_aliases(raw_mcp_tokens)

            # Resolve {{secret.xxx}} placeholders in MCP tool settings before passing to SDK
            # A governed run has nothing to resolve here: free-form secrets are refused upstream (#6946)
            if credential_resolver is None and version_details and isinstance(version_details.get("tools"), list):
                version_details["tools"] = unsecret_mcp_tools(version_details["tools"], client)

            # Create application agent
            # Track-2 dispatcher, EXCEPT for a fan-out child (#5778 Option B).
            # A tier-2 container launched as a parked child must NOT park AGAIN
            # for its own tier-3 leaves: pylon_main's task_status_changed branches
            # mutually-exclusively on `reconcile_epoch`, so a dual-role task (a
            # child of tier-1 that is also a parent of tier-3) would take the
            # child-settle branch, never launch its tier-3 children, and silently
            # hang the run. Suppressing the dispatcher forces this child to run
            # its OWN fan-out in-process (Track 1 gather) — from tier-1's view it
            # stays a single opaque task that completes or pauses, exactly like a
            # single-level Track-2 child does today.
            _child_dispatcher = get_child_dispatcher(
                self.descriptor.config,
                task_meta=tasknode_task.meta,
                agent_type=version_details.get("agent_type"),
            )
            agent_executor = client.application(
                application_id=kwargs.get("application", {})["id"],
                application_version_id=kwargs.get("application", {})["version_id"],
                memory=memory,
                application_variables=kwargs.get("application", {}).get('variables'),
                version_details=deepcopy(version_details),
                mcp_tokens=mcp_tokens,
                conversation_id=conversation_id,
                ignored_mcp_servers=kwargs.get("ignored_mcp_servers", None),
                user_declined_mcp_servers=user_declined,
                context_settings=context_settings,
                auto_approve_sensitive_actions=kwargs.get("auto_approve_sensitive_actions", False),
                openai_compatible=client_args.get('openai_compatible', False),
                # Parallel sub-agent dispatch seam (#4993 Track 2): non-None when
                # the operator enabled parallel_subagent_dispatch — switches the
                # SDK from in-process gather to park-by-returning. None = Track 1.
                child_dispatcher=_child_dispatcher,
                independent_parallel_hitl=(
                    _child_dispatcher is None
                    and self.descriptor.config.get(
                        "independent_parallel_hitl", True,
                    )
                ),
                parallel_hitl_max_concurrency=self.descriptor.config.get(
                    "parallel_hitl_max_concurrency", 8,
                ),
                project_context=kwargs.get("project_context"),
                builder=kwargs.get("builder"),
                routing_instructions=(kwargs.get("routing_projection") or {}).get("instructions"),
            )

            # Create callbacks
            elitea_callback, elitea_custom_callback = create_callbacks(
                node_interface,
                thread_id,
                message_id,
                tasknode_task.meta,
                tasknode_task.id,
                debug=kwargs.get("debug", False)
            )
            # Names the agent on the input-guardrail audit rows (#6886)
            elitea_custom_callback.audit_entity = entity_from_application(kwargs.get('application'))
            # Node spans for the result envelope of an evaluation run, their only reader (#7015)
            attach_pipeline_trace(elitea_callback, version_details, kwargs)

            # Stop and HITL pause end a run with no terminal event; partial saves
            # are the only chance to persist which skills applied.
            _tool_configs = version_details.get("tools") or []
            _alias_url_map_run, _alias_meta_map_run = _build_mcp_server_alias_map(_tool_configs)
            elitea_callback.mcp_alias_url_map = _alias_url_map_run
            elitea_callback.mcp_alias_meta_map = _alias_meta_map_run
            elitea_custom_callback.mcp_alias_url_map = _alias_url_map_run
            elitea_custom_callback.mcp_alias_meta_map = _alias_meta_map_run
            elitea_callback.applied_skills = applied_skills
            elitea_callback.skills_by_name = {
                (s.get('name') or '').strip().lower(): s
                for s in collect_disclosed_skills(kwargs)
            }

            # Durable fan-out child (#4993 Track 2): give the callback this child's
            # REAL kind (pipeline vs agent) from its own version_details so a
            # pipeline child's self-named chips render the pipeline (flow) icon
            # instead of the model-provider-derived application icon. Only set for
            # a parked sub-agent; harmless (None) for an ordinary run.
            if tasknode_task.meta.get("subagent_name"):
                elitea_callback.subagent_agent_type = version_details.get("agent_type")

            # Create Langfuse callback
            application_name = kwargs.get("application", {}).get("name", "agent")
            langfuse_client, langfuse_callback, langfuse_trace_attrs = create_langfuse_callback_with_metadata(
                langfuse_config,
                application_name,
                thread_id,
                message_id,
                tasknode_task.meta
            )

            callbacks = [elitea_callback, elitea_custom_callback]
            if langfuse_callback:
                callbacks.append(langfuse_callback)
            if run_progress_cb is not None:
                callbacks.append(run_progress_cb)

            # Audit trail does not depend on Langfuse (#6945).
            run_audit_callback = create_run_audit_callback(tasknode_task.meta)
            if run_audit_callback:
                callbacks.append(run_audit_callback)

            # Tool usage rows (#6572): gated by usage.mode only, so they are written
            # with tracing disabled.
            usage_tool_callback = create_usage_tool_callback(
                self.descriptor.config, kwargs, tasknode_task.meta, tasknode_task.id,
            )
            if usage_tool_callback:
                callbacks.append(usage_tool_callback)
            usage_skill_callback = create_usage_skill_callback(
                self.descriptor.config, kwargs, tasknode_task.meta, tasknode_task.id,
            )
            if usage_skill_callback:
                callbacks.append(usage_skill_callback)
            usage_capability_callback = create_usage_capability_callback(
                self.descriptor.config, kwargs, tasknode_task.meta, tasknode_task.id,
            )
            if usage_capability_callback:
                callbacks.append(usage_capability_callback)

            # Resolve filepath: image URLs in current turn — single S3 read per image
            user_input, image_thumbnails = resolve_filepath_images(user_input, client)

            # Extract pipeline attachment filepaths from user_input chunks before LLM invocation.
            # The 'attachment_filepath' key is a structural marker set by pipeline_process() in
            # pylon_main attachments.py. Strip it here so clean {type, text} dicts reach the
            # model API, then inject filepaths into the pipeline graph state as input_attachments.
            attachment_filepaths = []
            if isinstance(user_input, list):
                for chunk in user_input:
                    if isinstance(chunk, dict) and 'attachment_filepath' in chunk:
                        attachment_filepaths.append(chunk.pop('attachment_filepath'))

            user_message_content = hitl_value if hitl_resume and hitl_action == 'edit' else user_input
            user_message = HumanMessage(content=user_message_content or '')
            projection = kwargs.get('routing_projection')
            if projection is not None and not hitl_resume:
                user_message.additional_kwargs['elitea_routing_content'] = projection['task']
            log.debug(f'invoke payload thread_id={thread_id}')

            # Safe nested access - handle None values at each level
            application = kwargs.get('application') or {}
            version_details = application.get('version_details') or {}
            _all_tools = kwargs.get('tools') or version_details.get('tools') or []
            attachments_toolkit = next((t for t in _all_tools if t.get('name') == 'Attachments'), None)
            invoke_input = prepare_invoke_input(
                chat_history,
                user_message,
                conversation_id,
                include_attachment_system_message=attachments_toolkit is not None,
                model_name=client_args.get('model', ''),
                supports_vision=supports_vision,
                routing_projection=projection if (client_args.get('selection') or {}).get('mode') == 'auto' else None,
            )

            if attachment_filepaths:
                invoke_input['input_attachments'] = attachment_filepaths
                
            invoke_config = {
                'callbacks': callbacks,
                'configurable': {
                    'thread_id': thread_id,
                    'elitea_routing_run_id': kwargs.get(PREDICT_RUN_ID_KWARGS_KEY),
                    # Applications derive nested checkpoint thread ids. Keep
                    # the worker-owned mailbox address stable across every
                    # boundary for live supervised decisions.
                    '__parallel_hitl_root_thread_id__': thread_id,
                },
                'recursion_limit': meta.get("step_limit", 25),
                'metadata': (
                    {'pipeline_state_defaults_hash': current_state_hash}
                    if not hitl_resume and not mcp_auth_resume and not should_continue and current_state_hash
                    else {}
                ),
            }
            invoke_config['configurable']['invoked_skills'] = kwargs.get('invoked_skills') or []
            invoke_config['configurable']['attached_skills'] = kwargs.get('attached_skills') or []
            invoke_config['configurable']['project_skills'] = kwargs.get('project_skills') or []
            invoke_config['configurable'].update(capability_configuration(
                kwargs, run_rpc, context_view, task_name='indexer_agent',
                project_id=tasknode_task.meta.get('project_id'), message_id=message_id,
            ))
            invoke_config['configurable']['attachment_bucket'] = ((attachments_toolkit or {}).get('settings') or {}).get('bucket')
            invoke_config['configurable']['conversation_id'] = conversation_id
            invoke_config['configurable']['skill_scratch'] = kwargs.get('skill_scratch')
            # Segments the platform's input guardrail already inspected this turn (#6886)
            invoke_config['configurable'][INSPECTED_CONFIG_KEY] = inspected_segments(kwargs)

            # HITL resume takes precedence over generic checkpoint continuation.
            if mcp_auth_resume:
                invoke_input['mcp_auth_resume'] = True
                invoke_input['mcp_auth_action'] = mcp_auth_action
                if mcp_auth_decisions:
                    invoke_input['mcp_auth_decisions'] = mcp_auth_decisions
                log.info(f'[MCP_AUTH] Resume action: {mcp_auth_action}')
            elif hitl_resume:
                invoke_input['hitl_resume'] = True
                invoke_input['hitl_action'] = hitl_action
                invoke_input['hitl_value'] = hitl_value
                # Parallel multi-interrupt resume (#4993): the SDK routes each
                # decision to its paused sub-agent by tool_call_id.
                if hitl_decisions:
                    invoke_input['hitl_decisions'] = hitl_decisions
                    log.info(f'[HITL] Resume with {len(hitl_decisions)} parallel decision(s)')
                log.info(f'[HITL] Resume action: {invoke_input["hitl_action"]}')
            elif should_continue:
                invoke_input, invoke_config = configure_checkpoint_resume(
                    agent_executor,
                    thread_id,
                    kwargs.get('checkpoint_id'),
                    invoke_input,
                    invoke_config,
                    user_input=user_input,
                    user_declined_mcp_servers=kwargs.get('user_declined_mcp_servers') or [],
                    mcp_tokens=mcp_tokens,
                    truncated_content=kwargs.get('truncated_content', ''),
                )

            # Parallel sub-agent reconcile (#4993 Track 2): pylon_main re-invokes
            # the parked parent with this epoch once every child task is
            # terminal. The SDK reads each child's own checkpoint, appends one
            # ToolMessage per child, and resumes the agent node to synthesize the
            # final answer. Independent of hitl_resume/should_continue.
            apply_parallel_reconcile(invoke_input, kwargs)

            # Invoke the agent executor with Langfuse trace context
            with run_error_flag() as tool_error, \
                    langfuse_trace_context(langfuse_trace_attrs, langfuse_client):
                response = agent_executor.invoke(invoke_input, invoke_config)

            # Callback-path MCP auth interruption: pause immediately and do not
            # emit regular response completion events for this run.
            pause_result = None
            if not has_mcp_auth_interrupt(response):
                pause_result = build_mcp_auth_pause_result(
                    elitea_callback, chat_history, node_interface=node_interface,
                )
            if pause_result:
                return pause_result

            # Parallel sub-agent park (#4993 Track 2): the parent fanned out to
            # 2+ sub-agents and returned parked (specs written, children NOT run
            # in-process). Surface the dispatch specs in the task result so
            # pylon_main's stopped-handler can launch one durable child per spec;
            # skip the normal response events (no final answer exists yet).
            _parked = detect_parked_dispatch(response)
            if _parked is not None:
                # Enrich each spec with a self-contained child launch payload
                # (inherits this parent's valid token/base_url; child model +
                # tools come from the sub-agent's own version_details). Also
                # carry the parent's own reconcile re-invoke payload so pylon_main
                # can replay this same parent (same token, same thread) once the
                # children settle.
                _parked['parallel_dispatch'] = build_child_launch_payloads(
                    kwargs, _parked['parallel_dispatch']
                )
                _parked['reconcile_payload'] = build_parent_reconcile_payload(kwargs)
                if usage_capability_callback:
                    usage_capability_callback.record_parked_runs(_parked['parallel_dispatch'])
                log.info(
                    f'[PARALLEL] parent parked, dispatching '
                    f'{len(_parked["parallel_dispatch"])} child(ren) thread_id={thread_id}'
                )
                # The finally block flushes Langfuse and stops the fork-pool
                # event node on this return — no manual cleanup needed here.
                return build_parked_result(_parked, stream_id, message_id, elitea_callback=elitea_callback)

            # Extract and normalize response content using unified parsing
            response_content = extract_response_content(response, response_format='output')
            output = build_output_message(response_content)

            # Durable fan-out child (#4993 Track 2): emit the PARENT's bare
            # sub-agent invocation chip — the one the parked orchestrator never
            # produced because it returned specs instead of running the sub-agent
            # tool in-process. In the sequential path this chip is born from the
            # parent's on_tool_end and carries the task AND the sub-agent's final
            # answer (group 568). Reproduce it here from THIS child's end-of-run
            # state, now that `output` (the final answer) exists. Only on genuine
            # completion: skip while paused at HITL (no final answer yet) — the
            # reconcile re-run will emit it once the child truly finishes.
            if (
                tasknode_task.meta.get("subagent_name")
                and not response.get("hitl_interrupt")
            ):
                _task_text = user_input if isinstance(user_input, str) else None
                # Detect terminal LLM error from the response messages: the
                # last message of the run carries the failure tag. This is more
                # reliable than elitea_callback.llm_error, which never clears
                # and would falsely flag a recovered run.
                _model_error_msg = None
                for _m in reversed(response.get('messages', [])):
                    if isinstance(_m, HumanMessage):
                        break
                    if isinstance(_m, BaseMessage):
                        if _is_model_error_reply(_m):
                            _model_error_msg = _m.content
                        break
                _chip_finish_reason = "error" if _model_error_msg else "stop"
                _chip_error = str(_model_error_msg) if _model_error_msg else None
                elitea_callback.emit_subagent_invocation_chip(
                    task_text=_task_text,
                    response=response,
                    agent_type=version_details.get("agent_type"),
                    finish_reason=_chip_finish_reason,
                    error=_chip_error,
                )

            # Extract context info (includes summarization details when summarization occurred)
            context_info = response.get('context_info')

            # Resolve thumbnails for tool-generated images and merge with user-upload thumbnails
            resolve_generated_image_thumbnails(elitea_custom_callback, image_thumbnails, client)

            # Emit response events
            application_details = kwargs.get("application", {})
            total_tokens_in, total_tokens_out, thread_id_response = emit_response_events(
                node_interface,
                response,
                output,
                thread_id,
                message_id,
                elitea_callback,
                elitea_custom_callback,
                tasknode_task.meta,
                application_details,
                chat_history,
                user_message,
                should_continue,
                hitl_resume=hitl_resume,
                hitl_action=hitl_action,
                hitl_value=hitl_value,
                image_thumbnails=image_thumbnails,
                context_info=context_info,
                applied_skills=applied_skills,
                attached_skills=collect_disclosed_skills(kwargs),
                parallel_reconcile=parallel_reconcile,
                tool_error=tool_error,
                trigger_source=kwargs.get('trigger_source'),
                owner_absent=bool(kwargs.get('owner_absent')),
            )

            # Best-effort, ephemeral suggestion for the user's likely next
            # message. Runs strictly after emit_response_events above so its
            # bounded latency never delays the primary response.
            if not tasknode_task.meta.get("non_interactive"):
                on_suggestion_telemetry_complete = (
                    (lambda: flush_langfuse_callback(langfuse_client, None))
                    if langfuse_client
                    else None
                )
                maybe_emit_next_input_suggestion(
                    local_event_node,
                    client,
                    kwargs.get("next_input_suggestion") or {},
                    output['content'],
                    stream_id,
                    message_id,
                    telemetry_callback=create_suggestion_audit_callback(tasknode_task.meta),
                    on_telemetry_complete=on_suggestion_telemetry_complete,
                )

            # Capture a HITL pause so the final task result carries it: the
            # reconcile gate keys off this to keep a paused child OPEN (#4993).
            # Also capture the FULL list (#5778): a container child can pause on
            # multiple leaves at once (a parallel_sensitive_tools aggregate), and
            # the singular only carries one — the plural preserves every pending
            # card for the Track-2 reconcile reader / UI.
            paused_hitl_interrupt, paused_hitl_interrupts = normalize_hitl_pause(
                response.get('hitl_interrupt'), response.get('hitl_interrupts'),
            )

        except InternalSDKError as e:
            # A budget block is an expected policy outcome, not an SDK failure
            budget_code = getattr(e, 'budget_error_code', None)
            #
            return execution_error(
                node_interface, user_input, chat_history,
                f"InternalSDKError on user input",
                thread_id, message_id, tasknode_task.meta,
                human_readable=(
                    BUDGET_EXCEEDED_MESSAGES[budget_code] if budget_code
                    else f"Internal SDK error occurred while processing your request, {e}"
                ),
                execution_start_time=execution_start_time,
                budget_error_code=budget_code,
                elitea_callback=elitea_callback,
            )
        except ValidationError:
            return execution_error(
                node_interface, user_input, chat_history, f"ValidationError on user input: {user_input}",
                thread_id, message_id, tasknode_task.meta,
                human_readable="A validation error occurred while processing your request",
                execution_start_time=execution_start_time,
                elitea_callback=elitea_callback,
            )
        except AssertionError:
            return execution_error(
                node_interface, user_input, chat_history, f"AssertionError on user input: {user_input}",
                thread_id, message_id, tasknode_task.meta,
                human_readable="Assertion error occurred while processing your request",
                execution_start_time=execution_start_time,
                elitea_callback=elitea_callback,
            )
        except PipelineConfigurationError as e:
            return execution_error(
                node_interface, user_input, chat_history,
                f"PipelineConfigurationError: {e}",
                thread_id, message_id, tasknode_task.meta,
                human_readable=str(e),
                execution_start_time=execution_start_time,
                elitea_callback=elitea_callback,
            )
        except ValueError as e:
            if is_state_conflict_error(e):
                return execution_error(
                    node_interface, user_input, chat_history,
                    f"Conversation state conflict on user input: {user_input}: {e}",
                    thread_id, message_id, tasknode_task.meta,
                    human_readable=STATE_CONFLICT_MESSAGE,
                    execution_start_time=execution_start_time,
                    elitea_callback=elitea_callback,
                )
            return execution_error(
                node_interface, user_input, chat_history,
                f"Seems like your agent is missconfigured on user input: {user_input}",
                thread_id, message_id, tasknode_task.meta,
                human_readable="Seems like your agent is configured incorrectly",
                execution_start_time=execution_start_time,
                elitea_callback=elitea_callback,
            )
        except McpAuthorizationRequired as e:
            if elitea_callback is not None:
                _alias_url_map = getattr(elitea_callback, 'mcp_alias_url_map', None)
                _alias_meta_map = getattr(elitea_callback, 'mcp_alias_meta_map', None)
            else:
                _alias_url_map, _alias_meta_map = _build_mcp_server_alias_map(version_details.get("tools") or [])
            backfill_mcp_provided_settings(e, _alias_url_map, _alias_meta_map)
            pause_result = build_mcp_auth_pause_result(
                elitea_callback, chat_history, fallback_error=str(e),
                node_interface=node_interface,
            )
            if pause_result:
                return pause_result
            return build_mcp_auth_required_result(
                node_interface,
                e,
                tasknode_task.meta.get('chat_project_id'),
                chat_history,
                elitea_callback=elitea_callback,
            )
        except InternalServerError:
            return execution_error(
                node_interface, user_input, chat_history,
                f"OpenAI Responded with Internal Server Error on User Input: {user_input}",
                thread_id, message_id, tasknode_task.meta,
                human_readable="The AI service is currently experiencing issues",
                execution_start_time=execution_start_time,
                elitea_callback=elitea_callback,
            )
        except Exception as e:
            # #6946: a governed credential slot that could not be resolved ends the run readably
            governed_code = governed_credential_code(e)
            if governed_code:
                result = execution_error(
                    node_interface, user_input, chat_history,
                    f"GovernedCredentialError: {governed_code}",
                    thread_id, message_id, tasknode_task.meta,
                    human_readable=governed_text(e, governed_code),
                    execution_start_time=execution_start_time,
                    elitea_callback=elitea_callback,
                    refusal_code=governed_code,
                )
                result["reason_code"] = governed_code
                return result
            # An input-guardrail block (#6886) is a policy outcome: no stacktrace pin,
            # and nothing in the error echoes the input it stopped
            input_guardrail = build_input_guardrail_error(e)
            if input_guardrail:
                # A sub-agent's event may not reach this run's callback; audit from the block
                audit_blocked(
                    e,
                    getattr(elitea_custom_callback, 'input_guardrail_audited', set()),
                    user_id=tasknode_task.meta.get('user_context', {}).get('user_id'),
                    project_id=tasknode_task.meta.get('project_id'),
                    entity=entity_from_application(kwargs.get('application')),
                )
                return execution_error(
                    node_interface, user_input, chat_history,
                    "Input blocked by the input guardrail",
                    thread_id, message_id, tasknode_task.meta,
                    human_readable=input_guardrail['user_message'],
                    execution_start_time=execution_start_time,
                    input_guardrail=input_guardrail,
                    elitea_callback=elitea_callback,
                )
            continuation_error = build_output_continuation_error(e)
            if continuation_error:
                return execution_error(
                    node_interface, user_input, chat_history,
                    "OutputContinuationExhausted on user input",
                    thread_id, message_id, tasknode_task.meta,
                    human_readable=continuation_error['user_message'],
                    execution_start_time=execution_start_time,
                    continuation_error=continuation_error,
                    elitea_callback=elitea_callback,
                )
            # Dev-reload-safe fallback: class identity can differ across reloaded SDK modules.
            if is_mcp_authorization_required_error(e):
                if elitea_callback is not None:
                    _alias_url_map = getattr(elitea_callback, 'mcp_alias_url_map', None)
                    _alias_meta_map = getattr(elitea_callback, 'mcp_alias_meta_map', None)
                else:
                    _alias_url_map, _alias_meta_map = _build_mcp_server_alias_map(version_details.get("tools") or [])
                backfill_mcp_provided_settings(e, _alias_url_map, _alias_meta_map)
                return build_mcp_auth_required_result(
                    node_interface,
                    e,
                    tasknode_task.meta.get('chat_project_id'),
                    chat_history,
                    elitea_callback=elitea_callback,
                )

            # A budget rejection is an expected policy outcome, not a platform failure,
            # so it must not surface as a raw SDK error. Checked before the branches
            # below because it arrives as a plain 400.
            budget_code = budget_exceeded_error_code(e)
            if budget_code:
                return execution_error(
                    node_interface, user_input, chat_history,
                    f"Budget exceeded on user input: {budget_code}",
                    thread_id, message_id, tasknode_task.meta,
                    human_readable=BUDGET_EXCEEDED_MESSAGES[budget_code],
                    execution_start_time=execution_start_time,
                    budget_error_code=budget_code,
                    elitea_callback=elitea_callback,
                )

            # Check for LLM authentication/authorization errors (model access denied, invalid keys, etc.)
            if LLM_AUTH_ERRORS_APP and isinstance(e, LLM_AUTH_ERRORS_APP):
                error_body = getattr(e, 'body', {}) or {}
                error_detail = error_body.get('error', {}) if isinstance(error_body, dict) else {}
                error_type = error_detail.get('type', '') if isinstance(error_detail, dict) else ''
                if error_type == 'team_model_access_denied':
                    human_msg = (
                        f"The selected model is not available for your team. "
                        f"Please choose a different model in the chat settings. "
                        f"Details: {error_detail.get('message', str(e))}"
                    )
                else:
                    human_msg = (
                        f"Authentication error with the AI provider: {e}. "
                        f"Please check your model configuration and API credentials."
                    )
                return execution_error(
                    node_interface, user_input, chat_history,
                    f"LLM AuthenticationError on user input",
                    thread_id, message_id, tasknode_task.meta,
                    human_readable=human_msg,
                    execution_start_time=execution_start_time,
                    elitea_callback=elitea_callback,
                )
            return execution_error(
                node_interface, user_input, chat_history, f"Error on user input: {user_input}",
                thread_id, message_id, tasknode_task.meta,
                human_readable="An unexpected error occurred while processing your request",
                execution_start_time=execution_start_time,
                elitea_callback=elitea_callback,
            )
        finally:
            # Flush any buffered streamed text before tearing down the event node.
            # NodeEventInterface coalesces agent_llm_chunk token-deltas into a
            # buffer that only empties on flush(); stopping the node without this
            # drops the last partial tokens — especially on the early parked-parent
            # return path (#4993). Mirrors indexer_predict_agent's teardown.
            node_interface.flush()

            # Report which injections this turn actually folded in, then stop
            # accepting them. Must precede unregister(), which clears the state.
            try:
                predict_router.report_consumed(node_interface, thread_id)
            except Exception as _inj_exc:
                log.warning(f"predict_router.report_consumed failed for {thread_id}: {_inj_exc}")
            try:
                predict_router.unregister(thread_id)
                parallel_hitl_router.unregister(thread_id)
            except Exception:
                pass

            # Flush Langfuse traces
            flush_langfuse_callback(langfuse_client, langfuse_callback)

            if credential_resolver is not None:
                credential_resolver.close()
            run_rpc.close()

            if tasknode_task.multiprocessing_context == "fork":
                local_event_node.stop()

        return_chat_history = kwargs.get('return_chat_history', False)
        return build_success_result(chat_history, elitea_callback, total_tokens_in, total_tokens_out, context_info, return_chat_history=return_chat_history, hitl_interrupt=paused_hitl_interrupt, hitl_interrupts=paused_hitl_interrupts, output_text=output['content'])
