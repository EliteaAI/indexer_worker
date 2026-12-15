"""#7943: a run that ended on a failed step with no answer says so in the task result.

The failed model call comes back as the agent's reply, so a caller that reads only the task result
(agent evaluation) took the error text for an answer and scored it. The socket message was already
marked failed; ``run_failed`` carries the same line in the result. Loads the real functions by AST,
like ``test_tool_error_run_status``, so the suite runs without the pylon runtime.
"""
import ast
import json
import pathlib
import types
import typing

from langchain_core.messages import AIMessage, HumanMessage

import test_tool_error_run_status as run_status

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_build_success_result():
    tree = ast.parse((ROOT / 'utils' / 'agent_execution_common.py').read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'build_success_result']
    namespace = {
        'Optional': typing.Optional, 'Dict': typing.Dict, 'Any': typing.Any, 'List': typing.List,
        'EliteACallback': object, 'json': json,
        'build_execution_evidence': lambda *_a, **_k: {'thinking_steps': []},
        'normalize_hitl_pause': lambda single, plural: (single, plural),
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<builders>', 'exec'), namespace)  # noqa: S102
    return namespace['build_success_result']


build_success_result = _load_build_success_result()

MODEL_ERROR = {'error': {'toolkit': 'LLM', 'tool': 'model call', 'reason': '401'}}
NOTICE = "Error: Error code: 401 - litellm.AuthenticationError"


def _callback():
    return types.SimpleNamespace(tokens_in=1, tokens_out=2, llm_start_timestamp=None, created_entities=None,
                                 tool_calls=[], usage_run_id=None, run_failed=None)


def _run(messages, answer, tool_error, task_meta=None):
    """emit_response_events then build_success_result, on one callback, as the predict methods do."""
    callback = _callback()
    custom = types.SimpleNamespace(tokens_in=0, tokens_out=0, additional_response_meta={}, modified_files=[],
                                   index_statuses=[])
    interface = run_status.FakeInterface()
    run_status.namespace['emit_response_events'](
        interface, {'messages': messages}, {'content': answer}, 'thread', 'message', callback, custom,
        task_meta or {'non_interactive': True}, {}, [], types.SimpleNamespace(content='question'),
        tool_error=tool_error)
    return interface, build_success_result([], callback, 1, 2, output_text=answer)


def test_a_failed_model_call_as_the_answer_is_reported_in_the_task_result():
    messages = [HumanMessage(content='hi'), AIMessage(content=NOTICE, response_metadata=run_status.MODEL_ERROR_TAGS)]
    interface, result = _run(messages, NOTICE, MODEL_ERROR)

    assert result['error'] is None
    assert result['output_text'] == NOTICE
    assert result['run_failed'] == run_status.metadata(interface)['error']
    assert 'could not be completed' in result['run_failed']


def test_a_chat_run_reports_it_too():
    messages = [HumanMessage(content='hi'), AIMessage(content=NOTICE, response_metadata=run_status.MODEL_ERROR_TAGS)]
    _, result = _run(messages, NOTICE, MODEL_ERROR, task_meta={})

    assert result['run_failed']


def test_a_recovered_model_error_leaves_the_result_clean():
    answer = 'Here is the answer after a retry.'
    messages = [HumanMessage(content='hi'), AIMessage(content=NOTICE, response_metadata=run_status.MODEL_ERROR_TAGS),
                AIMessage(content=answer)]
    _, result = _run(messages, answer, MODEL_ERROR)

    assert 'run_failed' not in result


def test_a_clean_run_has_no_run_failed_key():
    _, result = _run([HumanMessage(content='hi'), AIMessage(content='hello')], 'hello', {})

    assert 'run_failed' not in result


def test_a_callback_without_the_attribute_is_tolerated():
    result = build_success_result([], types.SimpleNamespace(), 1, 2, output_text='hello')

    assert 'run_failed' not in result


def _run_at_step_limit(tool_error, **kwargs):
    callback = _callback()
    custom = types.SimpleNamespace(tokens_in=0, tokens_out=0, additional_response_meta={}, modified_files=[],
                                   index_statuses=[])
    interface = run_status.FakeInterface()
    messages = [HumanMessage(content='do it'), AIMessage(content='Stopping: step limit reached.')]
    run_status.namespace['emit_response_events'](
        interface, {'messages': messages, 'tool_execution_limit_reached': True}, {'content': 'Stopped.'},
        'thread', 'message', callback, custom, {'non_interactive': True}, {}, [],
        types.SimpleNamespace(content='question'), tool_error=tool_error, **kwargs)
    return interface, build_success_result([], callback, 1, 2, output_text='Stopped.')


def test_a_step_limit_run_with_a_tool_error_is_not_reported_as_failed_in_the_task_result():
    """EL-6809: evaluation scores it as step_limit_hit; the chat message is still marked failed."""
    interface, result = _run_at_step_limit(run_status.MARKER)

    assert 'run_failed' not in result
    assert run_status.metadata(interface)['is_error'] is True


def test_a_step_limit_run_with_a_rejected_credential_still_fails():
    rejected = {**run_status.MARKER, 'credential_rejected': {'toolkit': 'github', 'tool': 'create_issue'}}
    _, result = _run_at_step_limit(rejected, trigger_source='scheduled')

    assert 'credential it uses was rejected' in result['run_failed']


def test_a_plain_agent_stopped_at_the_llm_node_tool_loop_cap_is_not_reported_as_failed():
    """A plain agent stops at the node's cap: tagged notice as last reply, no tool_execution_limit_reached."""
    callback = _callback()
    custom = types.SimpleNamespace(tokens_in=0, tokens_out=0, additional_response_meta={}, modified_files=[],
                                   index_statuses=[])
    interface = run_status.FakeInterface()
    messages = [HumanMessage(content='do it'),
                AIMessage(content=run_status.STEP_LIMIT_TEXT, response_metadata=run_status.TAG)]
    run_status.namespace['emit_response_events'](
        interface, {'messages': messages}, {'content': run_status.STEP_LIMIT_TEXT}, 'thread', 'message',
        callback, custom, {'non_interactive': True}, {}, [], types.SimpleNamespace(content='question'),
        tool_error=run_status.MARKER)
    result = build_success_result([], callback, 1, 2, output_text=run_status.STEP_LIMIT_TEXT)

    assert 'run_failed' not in result
    assert run_status.metadata(interface)['is_error'] is True


def test_an_untagged_reply_that_quotes_the_cap_text_is_still_reported_as_failed():
    messages = [HumanMessage(content='do it'), AIMessage(content=run_status.STEP_LIMIT_TEXT)]
    _, result = _run(messages, 'something else', run_status.MARKER)

    assert result['run_failed']
