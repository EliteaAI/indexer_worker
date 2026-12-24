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

""" Method for Predict Agent """
from typing import Optional

from langchain_core.messages import HumanMessage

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
from ..utils.funcs import STATE_CONFLICT_MESSAGE, is_state_conflict_error
from ..utils.node_interface import EventTypes

# Import shared components
from .agent_common import (
    execution_error,
    budget_exceeded_error_code,
    BUDGET_EXCEEDED_MESSAGES,
    EVENTNODE_EVENT_NAME,
    resolve_pgvector_connstr,
    fetch_langfuse_config,
    unsecret_mcp_tools,
    is_mcp_authorization_required_error,
    build_mcp_auth_pause_result,
    build_mcp_auth_required_result,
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
    run_error_flag,
    with_tracing_span,
    build_success_result,
    prepare_invoke_input,
    extract_response_content,
    build_output_message,
    maybe_emit_next_input_suggestion,
    maybe_emit_chat_recap,
    run_post_reply_generations,
    create_summarization_callbacks,
    get_child_dispatcher,
    detect_parked_dispatch,
    build_parked_result,
    build_child_launch_payloads,
    build_parent_reconcile_payload,
    apply_parallel_reconcile,
)
from ..utils.langfuse_callback import (
    create_run_audit_callback,
    flush_langfuse_callback,
    langfuse_trace_context,
)
from ..utils.image_helpers import resolve_filepath_images, resolve_generated_image_thumbnails
from ..utils.input_guardrail import INSPECTED_CONFIG_KEY, audit_blocked, inspected_segments
from ..utils.funcs import build_input_guardrail_error, build_output_continuation_error, expand_mcp_token_aliases
from ..utils.parallel_dispatch_contract import has_mcp_auth_interrupt, normalize_hitl_pause
from ..utils.usage_tool_events import (
    ATTRIBUTION_HEADER, attribution_header, attribution_signing_key, entity_from_application,
)
from ..utils import parallel_hitl_router, predict_router, run_progress
from ..utils.usage_skill_callback import collect_disclosed_skills

from pydantic import ValidationError
from elitea_sdk.runtime.utils.mcp_oauth import McpAuthorizationRequired
from elitea_sdk.runtime.utils.utils import PREDICT_RUN_ID_KWARGS_KEY, PREDICT_RUN_ID_HEADER

# Collect LLM authentication/authorization error types
_LLM_AUTH_ERRORS = []
try:
    from anthropic import AuthenticationError as AnthropicAuthError
    _LLM_AUTH_ERRORS.append(AnthropicAuthError)
except ImportError:
    pass
try:
    from openai import AuthenticationError as OpenAIAuthError
    _LLM_AUTH_ERRORS.append(OpenAIAuthError)
except ImportError:
    pass
LLM_AUTH_ERRORS = tuple(_LLM_AUTH_ERRORS) if _LLM_AUTH_ERRORS else None

# Collect LLM rate limit error types
_LLM_RATE_LIMIT_ERRORS = []
try:
    from anthropic import RateLimitError as AnthropicRateLimitError
    _LLM_RATE_LIMIT_ERRORS.append(AnthropicRateLimitError)
except ImportError:
    pass
try:
    from openai import RateLimitError as OpenAIRateLimitError
    _LLM_RATE_LIMIT_ERRORS.append(OpenAIRateLimitError)
except ImportError:
    pass
LLM_RATE_LIMIT_ERRORS = tuple(_LLM_RATE_LIMIT_ERRORS) if _LLM_RATE_LIMIT_ERRORS else None


class Method:  # pylint: disable=E1101,R0903,W0201
    """
        Method Resource for Predict Agent

        self is pointing to current Module instance

        web.method decorator takes zero or one argument: method name
        Note: web.method decorator must be the last decorator (at top)
    """

    @web.method()
    @with_run_log_context
    def indexer_predict_agent(  # pylint: disable=R0914,W1113
            self,
            stream_id: Optional[str] = None,
            message_id: Optional[str] = None,
            *args,
            **kwargs,
    ):
        """ Run predict agent target """
        self.indexer_enable_logging()
        #
        log.debug(f'indexer_predict_agent start stream_id={stream_id}, message_id={message_id}')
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
                return self._indexer_predict_agent_task(
                    memory,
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
            log.exception("indexer_predict_agent failed to start")
            raise
        finally:
            end_capability_ticket(capability_ticket)
            end_run_token(run_token)
            end_stored_login_grant(slr_grant)

    @web.method()
    def _indexer_predict_agent_task(  # pylint: disable=R0914,R0915
            self,
            memory,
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
        if traceparent:
            log.debug(f"Received traceparent from pylon_main: {traceparent}")

        # Execute with optional tracing span
        # The run's one bus node: closed on every exit of the task, whatever the inner body does
        run_rpc = RunRpcNode()
        progress = run_progress.TaskProgress()
        result = None
        try:
            result = with_tracing_span(
                traceparent,
                'indexer_predict_agent',
                stream_id,
                message_id,
                str(tasknode_task.meta.get('project_id', '')),
                self._indexer_predict_agent_task_inner,
                memory, client_args, api_token, api_extra_headers,
                stream_id=stream_id, message_id=message_id, run_rpc=run_rpc,
                run_progress_holder=progress, **kwargs
            )
            return result
        finally:
            progress.finish(result)
            run_rpc.close()

    @web.method()
    def _indexer_predict_agent_task_inner(  # pylint: disable=R0914,R0915
            self,
            memory,
            client_args,
            api_token,
            api_extra_headers,
            stream_id: Optional[str] = None,
            message_id: Optional[str] = None,
            run_rpc: Optional[RunRpcNode] = None,
            run_progress_holder=None,
            **kwargs,
    ):
        """Inner predict agent task execution (separated for tracing)."""
        import tasknode_task  # pylint: disable=E0401,C0415
        from openai import InternalServerError  # pylint: disable=C0415,E0401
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
                kwargs, local_event_node, task_name="indexer_predict_agent",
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
            task_name="indexer_predict_agent", project_id=tasknode_task.meta.get("project_id"),
            rpc=run_rpc,
        )
        # #7916: a stored-login token rejected mid-run is renewed through Main (only with a grant)
        attach_stored_login_refresher(client, kwargs, task_name="indexer_predict_agent", rpc=run_rpc)

        # Built here, not with the rest of the configuration: the embedding of the user's request for discovery
        # runs while the run is set up (#6748)
        discovery_configuration = capability_configuration(
            kwargs, run_rpc, context_view, task_name="indexer_predict_agent",
            project_id=tasknode_task.meta.get("project_id"), message_id=message_id, client=client,
        )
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
        # Set when THIS run paused at a HITL node; surfaced in the task result so a
        # parked fan-out child's HITL pause is not mistaken for a completion by the
        # reconcile gate (#4993).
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
            batch_config=self.descriptor.config.get("llm_chunk_batching", {}),
            execution_generation=kwargs.get('execution_generation'),
        )

        # Message-invoked skills produce no tool call, so this is their only live
        # signal. Never added to invoke_config: it must not reach the model.
        applied_skills = kwargs.get("applied_skills") or []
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

        # Accept mid-turn user input injections for this turn.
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

        # Get tools and internal_tools - SDK handles internal_tools processing now
        adhoc_tools = kwargs.get("tools", [])
        # Resolve {{secret.xxx}} placeholders in MCP tool settings at indexer level
        if credential_resolver is None:  # governed: nothing to resolve here, refused upstream (#6946)
            adhoc_tools = unsecret_mcp_tools(adhoc_tools, client)
        internal_tools = kwargs.get("internal_tools", [])
        lazy_tools_mode = 'lazy_tools_mode' in internal_tools
        code_mode = 'code_mode' in internal_tools

        log.debug(f'adhoc_tools count={len(adhoc_tools)}, internal_tools "{internal_tools}"')

        elitea_callback = None  # guard: McpAuthorizationRequired may be raised before create_callbacks
        elitea_custom_callback = None
        try:
            client_args = kwargs.get("llm").get("kwargs", {})
            application_data = kwargs.get("application", {})

            # Create LLM
            llm = client.get_llm(
                model_name=client_args.get("model"),
                model_config={
                    **({"routing_instructions": kwargs["routing_projection"]["instructions"]}
                       if "instructions" in (kwargs.get("routing_projection") or {}) else {}),
                    "selection": client_args.get("selection"),
                    "routing_surface": client_args.get("routing_surface", "chat"),
                    "model_project_id": client_args.get("model_project_id"),
                    "max_tokens": client_args.get("max_tokens"),
                    "max_output_tokens": client_args.get("max_output_tokens"),
                    "reasoning_effort": client_args.get("reasoning_effort"),
                    "thinking_type": client_args.get("thinking_type"),
                    "supported_efforts": client_args.get("supported_efforts"),
                    "default_effort": client_args.get("default_effort"),
                    "temperature": client_args.get("temperature"),
                    "streaming": client_args.get("stream", True),
                    "openai_compatible": client_args.get("openai_compatible", False),
                }
            )

            # Prepare context_settings with summarization callbacks
            context_settings = kwargs.get("context_settings", {})
            context_settings['callbacks'] = create_summarization_callbacks(node_interface)

            # Create predict agent
            steps_limit = kwargs.get("steps_limit")
            raw_mcp_tokens = kwargs.get("mcp_tokens", None)
            mcp_tokens = expand_mcp_token_aliases(raw_mcp_tokens)
            agent_executor = client.predict_agent(
                llm=llm,
                instructions=application_data.get('instructions', 'You are a helpful assistant.'),
                tools=adhoc_tools,
                chat_history=chat_history,
                memory=memory,
                debug_mode=kwargs.get("debug_mode", True),
                mcp_tokens=mcp_tokens,
                conversation_id=conversation_id,
                ignored_mcp_servers=kwargs.get("ignored_mcp_servers", None),
                persona=kwargs.get("persona", "generic"),
                lazy_tools_mode=lazy_tools_mode,
                code_mode=code_mode,
                internal_tools=internal_tools,
                context_settings=context_settings,
                step_limit=steps_limit,
                auto_approve_sensitive_actions=kwargs.get("auto_approve_sensitive_actions", False),
                user_declined_mcp_servers=kwargs.get("user_declined_mcp_servers") or [],
                # Parallel sub-agent dispatch seam (#4993 Track 2): non-None when
                # parallel_subagent_dispatch is enabled — an ad-hoc predict parent
                # whose agent has Application tools also fans out and must park.
                child_dispatcher=get_child_dispatcher(
                    self.descriptor.config,
                    task_meta=tasknode_task.meta,
                    agent_type=(application_data.get('version_details') or {}).get('agent_type'),
                ),
                independent_parallel_hitl=(
                    not self.descriptor.config.get(
                        "parallel_subagent_dispatch", False,
                    )
                    and self.descriptor.config.get(
                        "independent_parallel_hitl", True,
                    )
                ),
                parallel_hitl_max_concurrency=self.descriptor.config.get(
                    "parallel_hitl_max_concurrency", 8,
                ),
                project_context=kwargs.get("project_context"),
                builder=kwargs.get("builder"),
                # EL-7679: AI-assist drafts get one structured answer instead of an agent run
                output_schema=kwargs.get("output_schema"),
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
            attach_pipeline_trace(elitea_callback, application_data.get('version_details'), kwargs)

            # Stop and HITL pause end a run with no terminal event; partial saves
            # are the only chance to persist which skills applied.
            elitea_callback.applied_skills = applied_skills
            elitea_callback.skills_by_name = {
                (s.get('name') or '').strip().lower(): s
                for s in collect_disclosed_skills(kwargs)
            }

            # Create Langfuse callback
            application_name = application_data.get("name", "predict-agent")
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
                if "capability_ranker" in discovery_configuration:
                    discovery_configuration["capability_ranker"].on_ranked = usage_capability_callback.record_ranking

            # Resolve filepath: image URLs in current turn — single S3 read per image
            user_input, image_thumbnails = resolve_filepath_images(user_input, client)

            user_message_content = hitl_value if hitl_resume and hitl_action == 'edit' else user_input
            user_message = HumanMessage(content=user_message_content or '')
            projection = kwargs.get('routing_projection')
            if projection is not None and not hitl_resume:
                user_message.additional_kwargs['elitea_routing_content'] = projection['task']
            log.debug(f'invoke payload thread_id={thread_id}')

            invoke_input = prepare_invoke_input(
                chat_history,
                user_message,
                conversation_id,
                include_attachment_system_message=any(
                    t.get('name') == 'Attachments' for t in (adhoc_tools or [])
                ),
                model_name=client_args.get('model', ''),
                supports_vision=supports_vision,
                routing_projection=projection if (client_args.get('selection') or {}).get('mode') == 'auto' else None,
            )
            invoke_config = {
                "callbacks": callbacks,
                "configurable": {
                    "thread_id": thread_id,
                    "elitea_routing_run_id": kwargs.get(PREDICT_RUN_ID_KWARGS_KEY),
                    # Applications derive nested checkpoint thread ids. Keep
                    # the worker-owned mailbox address stable across every
                    # boundary for live supervised decisions.
                    "__parallel_hitl_root_thread_id__": thread_id,
                },
            }

            invoke_config["configurable"]["invoked_skills"] = kwargs.get("invoked_skills") or []
            invoke_config["configurable"]["attached_skills"] = kwargs.get("attached_skills") or []
            invoke_config["configurable"]["project_skills"] = kwargs.get("project_skills") or []
            invoke_config["configurable"].update(discovery_configuration)
            invoke_config["configurable"]["skill_scratch"] = kwargs.get("skill_scratch")
            # Segments the platform's input guardrail already inspected this turn (#6886)
            invoke_config["configurable"][INSPECTED_CONFIG_KEY] = inspected_segments(kwargs)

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
            # the parked parent with this epoch once every child task is terminal.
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

            # A structured run (EL-7679) can recover from a rejected call that set llm_error
            if elitea_callback.llm_error and not response.get("structured_ok"):
                raise elitea_callback.llm_error

            # Parallel sub-agent park (#4993 Track 2): the parent fanned out to
            # 2+ sub-agents and returned parked. Surface the dispatch specs in the
            # task result for pylon_main's stopped-handler; skip response events
            # (no final answer yet). The finally block flushes/stops on return.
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
                    f'[PARALLEL] predict parent parked, dispatching '
                    f'{len(_parked["parallel_dispatch"])} child(ren) thread_id={thread_id}'
                )
                return build_parked_result(_parked, stream_id, message_id, elitea_callback=elitea_callback)

            # Extract and normalize response content using unified parsing
            response_content = extract_response_content(response, response_format='messages')
            output = build_output_message(response_content)

            # Extract context info (includes summarization details when summarization occurred)
            context_info = response.get('context_info')

            # Resolve thumbnails for tool-generated images and merge with user-upload thumbnails
            resolve_generated_image_thumbnails(elitea_custom_callback, image_thumbnails, client)

            # Emit response events
            total_tokens_in, total_tokens_out, thread_id_response = emit_response_events(
                node_interface,
                response,
                output,
                thread_id,
                message_id,
                elitea_callback,
                elitea_custom_callback,
                tasknode_task.meta,
                application_data,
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
                parallel_reconcile=kwargs.get("parallel_reconcile"),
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
                # Concurrent so the extra wait is the longest timeout, not their sum
                run_post_reply_generations(
                    (maybe_emit_next_input_suggestion, dict(
                        local_event_node=local_event_node, client=client,
                        cfg=kwargs.get("next_input_suggestion") or {}, output_text=output['content'],
                        stream_id=stream_id, message_id=message_id,
                        telemetry_callback=create_suggestion_audit_callback(tasknode_task.meta),
                        on_telemetry_complete=on_suggestion_telemetry_complete,
                    )),
                    (maybe_emit_chat_recap, dict(
                        local_event_node=local_event_node, client=client, cfg=kwargs.get("chat_recap") or {},
                        user_input=user_input, output_text=output['content'],
                        chat_history=kwargs.get("chat_history"), message_id=message_id,
                        telemetry_callback=create_suggestion_audit_callback(tasknode_task.meta),
                    )),
                )

            # Capture a HITL pause for the final task result so the reconcile gate
            # keeps a paused child OPEN instead of marking it terminal (#4993).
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
        except McpAuthorizationRequired as e:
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
                f"Seems like your predict agent is missconfigured on user input: {user_input}",
                thread_id, message_id, tasknode_task.meta,
                human_readable="Seems like your agent is configured incorrectly",
                execution_start_time=execution_start_time,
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
            if is_mcp_authorization_required_error(e):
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
            # Check for LLM rate limit errors
            if LLM_RATE_LIMIT_ERRORS and isinstance(e, LLM_RATE_LIMIT_ERRORS):
                return execution_error(
                    node_interface, user_input, chat_history,
                    f"LLM RateLimitError on user input",
                    thread_id, message_id, tasknode_task.meta,
                    human_readable="The AI service rate limit was exceeded. Please try again in a moment.",
                    execution_start_time=execution_start_time,
                    elitea_callback=elitea_callback,
                )
            # Check for LLM authentication/authorization errors (model access denied, invalid keys, etc.)
            if LLM_AUTH_ERRORS and isinstance(e, LLM_AUTH_ERRORS):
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
        return build_success_result(
            chat_history, elitea_callback, total_tokens_in, total_tokens_out, context_info,
            return_chat_history=return_chat_history,
            hitl_interrupt=paused_hitl_interrupt,
            hitl_interrupts=paused_hitl_interrupts,
            output_text=output['content'],
        )
