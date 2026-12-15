"""A failed tool fails a non-interactive run only when the agent gives no final answer.

A scheduled or system run has no reader, so the stored run status must carry an
unrecovered tool failure. A recovered one leaves the run successful. A chat run is unchanged. The module needs the
pylon runtime to import, so the functions are loaded by source with small stand-ins.
"""
import ast
import json
import re
import typing
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, FunctionMessage, HumanMessage, SystemMessage, ToolMessage

source = Path(__file__).resolve().parents[1] / 'utils/agent_execution_common.py'
tree = ast.parse(source.read_text())
tree.body = [
    n for n in tree.body
    if (isinstance(n, ast.FunctionDef) and n.name in (
        'tool_error_text', 'emit_response_events', '_plain_name', '_has_final_answer', '_hit_step_limit', '_is_user_message',
        '_replies', '_kind_and_text', '_is_unfinished_reply', '_is_model_error_reply', '_reply_metadata',
        '_content_is_plain_text', '_step_label', 'credential_rejected_text', 'owner_absent_trigger',
        'normalize_response_content'))
    or (isinstance(n, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id in ('_TOOL_NAME_MAX_LEN', '_CONTROL_CHARS', '_PLAIN_NAME', 'OWNER_ABSENT_TRIGGERS')
        for t in n.targets))
]


class FakeNodeEvent:
    def __init__(self, type, stream_id, message_id, response_metadata, content):
        self.response_metadata = response_metadata
        self.content = content

    def model_dump_json(self):
        return json.dumps({'response_metadata': self.response_metadata, 'content': self.content})


class FakeInterface:
    stream_id = 'stream'
    payload_additional_kwargs = {}

    def __init__(self):
        self.emitted = []
        self.full_messages = []
        self.event_node = SimpleNamespace(emit=lambda name, payload: self.full_messages.append(payload))

    def emit(self, type, content, response_metadata):
        self.emitted.append({'type': type, 'content': content, 'response_metadata': response_metadata})


namespace = {
    'Optional': typing.Optional, 'Dict': typing.Dict, 'Any': typing.Any, 'List': typing.List,
    'NodeEventInterface': object, 'EliteACallback': object, 'EliteACustomCallback': object,
    'HumanMessage': object, 're': re, 'json': json,
    'log': SimpleNamespace(warning=lambda *a, **k: None),
    'NodeEvent': FakeNodeEvent,
    'EventTypes': SimpleNamespace(
        mcp_authorization_required='mcp_auth', agent_hitl_interrupt='hitl', pipeline_finish='finish',
        agent_response='agent_response', full_message='full_message'),
    'EVENTNODE_FULL_RESPONSE_NAME': 'full_response',
    'is_fanout_child': lambda meta: False,
    'split_mcp_auth_interrupts': lambda hitl, hitls: ([], hitl, hitls or []),
    '_merge_usage_by_model': lambda callbacks: {},
    '_collect_applied_skills': lambda applied, attached, calls: [],
    'RUN_FAILURE_NOTICE_KEY': 'run_failure_notice',
}
exec(compile(tree, str(source), "exec"), namespace)  # noqa: S102 -- the module pulls in heavy imports, so only the helpers under test are run
tool_error_text = namespace['tool_error_text']


def emit(task_meta, tool_error, response=None, answer='answer'):
    callback = SimpleNamespace(tokens_in=1, tokens_out=2, llm_start_timestamp=None, created_entities=None,
                               tool_calls=[], usage_run_id=None)
    custom = SimpleNamespace(tokens_in=0, tokens_out=0, additional_response_meta={}, modified_files=[],
                             index_statuses=[])
    interface = FakeInterface()
    namespace['emit_response_events'](
        interface, response or {}, {'content': answer}, 'thread', 'message', callback, custom,
        task_meta, {}, [], SimpleNamespace(content='question'), tool_error=tool_error)
    return interface


def metadata(interface):
    assert len(interface.full_messages) == 1
    return interface.full_messages[0]['response_metadata']


MARKER = {'error': {'toolkit': 'github', 'tool': 'create_issue', 'reason': 'HTTP 403'}}


ERROR_TEXT = ("The step 'create_issue' of github could not be completed. "
              'Open the run log or ask an administrator for details.')


MODEL_ERROR_TAGS = {'run_failure_notice': True, 'llm_node_exception_type': 'BadRequestError'}


def test_recovered_tool_error_keeps_the_run_successful():
    messages = [HumanMessage(content='create it'), AIMessage(content='The issue could not be created, here is why.')]
    meta = metadata(emit({'non_interactive': True}, MARKER, response={'messages': messages},
                         answer='The issue could not be created, here is why.'))

    assert 'is_error' not in meta
    assert 'error' not in meta


def test_recovered_run_with_an_ai_answer_as_last_message_stays_successful():
    messages = [HumanMessage(content='create it'), ToolMessage(content='HTTP 403', tool_call_id='1'),
                AIMessage(content='The issue could not be created, here is why.')]
    meta = metadata(emit({'non_interactive': True}, MARKER, response={'messages': messages},
                         answer='The issue could not be created, here is why.'))

    assert 'is_error' not in meta
    assert 'error' not in meta


def test_a_recovered_run_still_logs_the_failed_tool(monkeypatch):
    logged = []
    monkeypatch.setitem(namespace, 'log', SimpleNamespace(warning=lambda *args, **kwargs: logged.append(args)))
    messages = [HumanMessage(content='create it'), ToolMessage(content='HTTP 403', tool_call_id='1'),
                AIMessage(content='The issue could not be created, here is why.')]
    emit({'non_interactive': True}, MARKER, response={'messages': messages},
         answer='The issue could not be created, here is why.')

    assert len(logged) == 1
    assert logged[0][1:] == ('github', 'create_issue', 'HTTP 403')


def test_a_clean_reply_after_an_earlier_failure_notice_keeps_the_run_successful():
    messages = [HumanMessage(content='run it'),
                AIMessage(content=NODE_FAILURE_TEXT, response_metadata=TAG),
                ToolMessage(content='HTTP 403', tool_call_id='1'),
                AIMessage(content='Retried by hand, the sync is done.')]
    meta = metadata(emit({'non_interactive': True}, MARKER, response={'messages': messages},
                         answer='Retried by hand, the sync is done.'))

    assert 'is_error' not in meta
    assert 'error' not in meta


def test_an_output_with_extra_whitespace_still_equals_the_clean_reply():
    messages = [HumanMessage(content='run it'), ToolMessage(content='HTTP 403', tool_call_id='1'),
                AIMessage(content='Done, with a note.')]
    meta = metadata(emit({'non_interactive': True}, MARKER, response={'messages': messages},
                         answer='  Done, with a note.\n'))

    assert 'is_error' not in meta


@pytest.mark.parametrize('last', [
    AIMessage(content=''),
    AIMessage(content=[]),
    AIMessage(content=[{'type': 'tool_use', 'id': '1', 'name': 'create_issue', 'input': {}}]),
    ToolMessage(content='HTTP 403', tool_call_id='1'),
    {'type': 'tool', 'content': 'HTTP 403'},
])
def test_output_filled_from_the_tool_error_does_not_count_as_an_answer(last):
    messages = [HumanMessage(content='create it'), ToolMessage(content='HTTP 403', tool_call_id='1'), last]
    meta = metadata(emit({'non_interactive': True}, MARKER, response={'messages': messages}, answer='HTTP 403'))

    assert meta['is_error'] is True
    assert meta['error'] == ERROR_TEXT


@pytest.mark.parametrize('reply', [
    AIMessage(content='Working on it, the issue is created.',
              tool_calls=[{'name': 'create_issue', 'args': {}, 'id': '2'}]),
    {'role': 'assistant', 'content': 'Working on it.', 'tool_calls': [{'name': 'create_issue', 'id': '2'}]},
    AIMessage(content=[{'type': 'text', 'text': 'Working on it.'},
                       {'type': 'tool_use', 'id': '2', 'name': 'create_issue', 'input': {}}]),
], ids=['object-tool-calls', 'dict-tool-calls', 'tool-use-block'])
def test_ai_reply_with_text_and_pending_tool_calls_does_not_count_as_an_answer(reply):
    messages = [HumanMessage(content='create it'), ToolMessage(content='HTTP 403', tool_call_id='1'), reply]
    meta = metadata(emit({'non_interactive': True}, MARKER, response={'messages': messages},
                         answer='Working on it.'))

    assert meta['is_error'] is True
    assert meta['error'] == ERROR_TEXT


@pytest.mark.parametrize('reply', [
    AIMessage(content='Error: the model call failed', response_metadata=MODEL_ERROR_TAGS),
    {'type': 'ai', 'content': 'Error: the model call failed', 'response_metadata': MODEL_ERROR_TAGS},
], ids=['object', 'dict'])
def test_ai_reply_tagged_as_a_model_error_does_not_count_as_an_answer(reply):
    messages = [HumanMessage(content='create it'), ToolMessage(content='HTTP 403', tool_call_id='1'), reply]
    meta = metadata(emit({'non_interactive': True}, MARKER, response={'messages': messages},
                         answer='Error: the model call failed'))

    assert meta['is_error'] is True
    assert meta['error'] == ERROR_TEXT


TAG = {'run_failure_notice': True}
STEP_LIMIT_TEXT = 'Maximum tool execution iterations (25) reached. Stopping tool execution.'
NODE_FAILURE_TEXT = "Tool input to the sync with value {} raised Exception: boom"


@pytest.mark.parametrize('reply', [
    AIMessage(content=NODE_FAILURE_TEXT, response_metadata=TAG),
    {'type': 'ai', 'content': NODE_FAILURE_TEXT, 'response_metadata': TAG},
    {'role': 'assistant', 'content': NODE_FAILURE_TEXT, 'response_metadata': TAG},
], ids=['object', 'dict-type', 'dict-role'])
def test_ai_reply_tagged_as_a_failure_notice_does_not_count_as_an_answer(reply):
    messages = [HumanMessage(content='run it'), ToolMessage(content='HTTP 403', tool_call_id='1'), reply]
    meta = metadata(emit({'non_interactive': True}, MARKER, response={'messages': messages},
                         answer=NODE_FAILURE_TEXT))

    assert meta['is_error'] is True
    assert meta['error'] == ERROR_TEXT


@pytest.mark.parametrize('notice', [NODE_FAILURE_TEXT, STEP_LIMIT_TEXT], ids=['failed-pipeline-node', 'llm-step-limit'])
def test_a_failure_notice_as_the_last_ai_message_after_a_failed_tool_fails_the_run(notice):
    messages = [HumanMessage(content='run it'), AIMessage(content='Starting.'),
                ToolMessage(content='HTTP 403', tool_call_id='1'),
                AIMessage(content=notice, response_metadata=TAG)]
    meta = metadata(emit({'non_interactive': True}, MARKER, response={'messages': messages}, answer=notice))

    assert meta['is_error'] is True
    assert meta['error'] == ERROR_TEXT


def test_an_sdk_without_the_failure_notice_key_never_counts_a_reply_after_a_failed_tool(monkeypatch):
    monkeypatch.setitem(namespace, 'RUN_FAILURE_NOTICE_KEY', None)
    messages = [HumanMessage(content='run it'), ToolMessage(content='HTTP 403', tool_call_id='1'),
                AIMessage(content=STEP_LIMIT_TEXT)]
    meta = metadata(emit({'non_interactive': True}, MARKER, response={'messages': messages}, answer=STEP_LIMIT_TEXT))

    assert meta['is_error'] is True
    assert meta['error'] == ERROR_TEXT


def test_a_model_error_the_agent_recovered_from_keeps_the_run_successful():
    fallback = 'The model was not available, so here is a short answer from the data I have.'
    messages = [HumanMessage(content='run it'), ToolMessage(content='HTTP 403', tool_call_id='1'),
                AIMessage(content='Error: the model call failed', response_metadata=MODEL_ERROR_TAGS),
                AIMessage(content=fallback)]
    meta = metadata(emit({'non_interactive': True}, MARKER, response={'messages': messages}, answer=fallback))

    assert 'is_error' not in meta
    assert 'error' not in meta


def test_a_model_error_as_the_last_message_still_fails_the_run():
    notice = 'Error: the model call failed'
    messages = [HumanMessage(content='run it'), ToolMessage(content='HTTP 403', tool_call_id='1'),
                AIMessage(content=notice, response_metadata=MODEL_ERROR_TAGS)]
    meta = metadata(emit({'non_interactive': True}, MARKER, response={'messages': messages}, answer=notice))

    assert meta['is_error'] is True
    assert meta['error'] == ERROR_TEXT


@pytest.mark.parametrize('metadata_in, expected', [
    (MODEL_ERROR_TAGS, True),
    ({'run_failure_notice': True}, False),
    ({'llm_node_exception_type': 'BadRequestError'}, False),
    ({'llm_node_error': True}, False),
    ({}, False),
    (None, False),
], ids=['both-keys', 'tag-only', 'exception-type-only', 'old-tag-ignored', 'no-tags', 'no-metadata'])
def test_is_model_error_reply_reads_the_failure_tag_and_the_exception_type(metadata_in, expected):
    is_model_error = namespace['_is_model_error_reply']

    assert is_model_error(AIMessage(content='x', response_metadata=metadata_in or {})) is expected
    assert is_model_error({'type': 'ai', 'content': 'x', 'response_metadata': metadata_in}) is expected


def test_is_model_error_reply_falls_back_to_the_old_tag_when_the_sdk_has_no_tag_key(monkeypatch):
    monkeypatch.setitem(namespace, 'RUN_FAILURE_NOTICE_KEY', None)
    is_model_error = namespace['_is_model_error_reply']

    assert is_model_error(AIMessage(content='x', response_metadata={'llm_node_error': True})) is True
    assert is_model_error({'type': 'ai', 'response_metadata': {'llm_node_error': True}}) is True
    assert is_model_error(AIMessage(content='x', response_metadata={'run_failure_notice': True})) is False
    assert is_model_error(AIMessage(content='x')) is False


def test_a_clean_ai_reply_with_a_different_output_fails_the_run():
    messages = [HumanMessage(content='run it'), AIMessage(content='Done.')]
    meta = metadata(emit({'non_interactive': True}, MARKER, response={'messages': messages},
                         answer='Error: HTTP 403 from github'))

    assert meta['is_error'] is True
    assert meta['error'] == ERROR_TEXT


def test_a_blocked_pipeline_fails_the_run_even_after_a_clean_reply():
    messages = [HumanMessage(content='run it'), AIMessage(content='All steps done.')]
    response = {'messages': messages, '_pipeline_blocked': 'The pipeline is blocked.'}
    meta = metadata(emit({'non_interactive': True}, MARKER, response=response, answer='All steps done.'))

    assert meta['is_error'] is True
    assert meta['error'] == ERROR_TEXT


def test_a_nested_child_failure_copied_to_the_parent_fails_the_run():
    child_notice = {'role': 'assistant', 'content': NODE_FAILURE_TEXT, 'response_metadata': dict(TAG)}
    messages = [HumanMessage(content='run it'), child_notice]
    meta = metadata(emit({'non_interactive': True}, MARKER, response={'messages': messages}, answer=NODE_FAILURE_TEXT))

    assert meta['is_error'] is True
    assert meta['error'] == ERROR_TEXT


@pytest.mark.parametrize('reply', [
    AIMessage(content='I will call the tool.', invalid_tool_calls=[
        {'name': 'create_issue', 'args': '{', 'id': '2', 'error': 'bad json'}]),
    {'type': 'ai', 'content': 'I will call the tool.',
     'invalid_tool_calls': [{'name': 'create_issue', 'args': '{', 'id': '2', 'error': 'bad json'}]},
], ids=['object', 'dict'])
def test_ai_reply_with_an_invalid_tool_call_does_not_count_as_an_answer(reply):
    messages = [HumanMessage(content='run it'), ToolMessage(content='HTTP 403', tool_call_id='1'), reply]
    meta = metadata(emit({'non_interactive': True}, MARKER, response={'messages': messages},
                         answer='I will call the tool.'))

    assert meta['is_error'] is True
    assert meta['error'] == ERROR_TEXT


@pytest.mark.parametrize('content', [
    [{'text': 'a', 'score': 0.9}, {'text': 'b', 'score': 0.8}],
    [{'id': 1, 'name': 'x'}],
    [{'text': 'a'}],
], ids=['text-records', 'other-records', 'untyped-block'])
def test_a_tool_message_that_is_not_plain_text_leaves_no_safe_compare_and_fails_the_run(content):
    messages = [HumanMessage(content='run it'), ToolMessage(content='Error: boom', tool_call_id='1'),
                ToolMessage(content=content, tool_call_id='2')]
    meta = metadata(emit({'non_interactive': True}, MARKER, response={'messages': messages},
                         answer=json.dumps(content)))

    assert meta['is_error'] is True
    assert meta['error'] == ERROR_TEXT


def test_a_dict_tool_message_with_a_record_as_content_fails_the_run():
    messages = [HumanMessage(content='run it'), {'type': 'tool', 'content': {'id': 1, 'name': 'x'}}]
    meta = metadata(emit({'non_interactive': True}, MARKER, response={'messages': messages},
                         answer='{"id":1,"name":"x"}'))

    assert meta['is_error'] is True


@pytest.mark.parametrize('last', [AIMessage(content=''), AIMessage(content=[{'type': 'thinking', 'thinking': 'hm'}]),
                                  {'type': 'ai', 'content': ''}], ids=['empty', 'thinking-only', 'dict'])
def test_an_ai_message_without_text_fails_the_run_even_with_a_new_output(last):
    messages = [HumanMessage(content='run it'), ToolMessage(content='HTTP 403', tool_call_id='1'), last]
    meta = metadata(emit({'non_interactive': True}, MARKER, response={'messages': messages},
                         answer='Report: 3 items synced.'))

    assert meta['is_error'] is True
    assert meta['error'] == ERROR_TEXT


def test_an_ai_message_without_text_does_not_count_when_the_output_copies_an_earlier_ai_reply():
    messages = [HumanMessage(content='run it'), AIMessage(content='Starting.'),
                ToolMessage(content='HTTP 403', tool_call_id='1'), AIMessage(content='')]
    meta = metadata(emit({'non_interactive': True}, MARKER, response={'messages': messages}, answer='Starting.'))

    assert meta['is_error'] is True
    assert meta['error'] == ERROR_TEXT


@pytest.mark.parametrize('last', [
    AIMessage(content='', tool_calls=[{'name': 'create_issue', 'args': {}, 'id': '2'}]),
    AIMessage(content='', response_metadata=MODEL_ERROR_TAGS),
    AIMessage(content='', response_metadata=TAG),
    AIMessage(content='', invalid_tool_calls=[{'name': 'x', 'args': '{', 'id': '2', 'error': 'bad'}]),
], ids=['tool-calls', 'model-error', 'failure-notice', 'invalid-tool-call'])
def test_an_unfinished_ai_message_without_text_never_counts_even_with_a_new_output(last):
    messages = [HumanMessage(content='run it'), ToolMessage(content='HTTP 403', tool_call_id='1'), last]
    meta = metadata(emit({'non_interactive': True}, MARKER, response={'messages': messages},
                         answer='Report: 3 items synced.'))

    assert meta['is_error'] is True
    assert meta['error'] == ERROR_TEXT


@pytest.mark.parametrize('last', [
    ToolMessage(content='HTTP 403', tool_call_id='1'),
    AIMessage(content='Done, with a note.'),
], ids=['tool-message', 'ai-message'])
def test_a_run_stopped_at_the_step_limit_after_a_failed_tool_has_no_answer(last):
    messages = [HumanMessage(content='create it'), ToolMessage(content='HTTP 403', tool_call_id='1'), last]
    response = {'messages': messages, 'tool_execution_limit_reached': True}
    meta = metadata(emit({'non_interactive': True}, MARKER, response=response,
                         answer='Tool step limit 25 reached for this run.'))

    assert meta['is_error'] is True
    assert meta['error'] == ERROR_TEXT


@pytest.mark.parametrize('last', [
    ToolMessage(content='HTTP 403', tool_call_id='1'),
    {'type': 'tool', 'content': 'HTTP 403'},
    {'role': 'tool', 'content': 'HTTP 403'},
])
def test_a_run_ending_on_a_tool_message_fails_whatever_the_output(last):
    messages = [HumanMessage(content='run it'), last]
    meta = metadata(emit({'non_interactive': True}, MARKER, response={'messages': messages},
                         answer='Report: 3 items synced.'))

    assert meta['is_error'] is True
    assert meta['error'] == ERROR_TEXT


@pytest.mark.parametrize('answer', ['HTTP 403', '  HTTP 403\n', '', '   '])
def test_output_equal_to_the_tool_text_or_blank_does_not_count_as_an_answer(answer):
    messages = [HumanMessage(content='run it'), ToolMessage(content='HTTP 403', tool_call_id='1')]
    meta = metadata(emit({'non_interactive': True}, MARKER, response={'messages': messages}, answer=answer))

    assert meta['is_error'] is True
    assert meta['error'] == ERROR_TEXT


def test_an_output_equal_to_an_earlier_tool_text_does_not_count_as_an_answer():
    messages = [HumanMessage(content='run it'), ToolMessage(content='HTTP 403', tool_call_id='1'),
                ToolMessage(content='', tool_call_id='2')]
    meta = metadata(emit({'non_interactive': True}, MARKER, response={'messages': messages}, answer='HTTP 403'))

    assert meta['is_error'] is True


@pytest.mark.parametrize('response', [{}, {'messages': []}, {'messages': [HumanMessage(content='run it')]},
                                      {'messages': 'not a list'}])
def test_a_response_without_replies_has_no_answer_even_when_output_has_text(response):
    meta = metadata(emit({'non_interactive': True}, MARKER, response=response, answer='HTTP 403'))

    assert meta['is_error'] is True
    assert meta['error'] == ERROR_TEXT


@pytest.mark.parametrize('last', [
    FunctionMessage(content='HTTP 403', name='create_issue'),
    SystemMessage(content='The run was stopped.'),
    {'type': 'function', 'content': 'HTTP 403'},
    {'role': 'system', 'content': 'The run was stopped.'},
    {'content': 'no type at all'},
])
def test_a_function_or_system_message_with_text_does_not_count_as_an_answer(last):
    messages = [HumanMessage(content='create it'), ToolMessage(content='HTTP 403', tool_call_id='1'), last]
    meta = metadata(emit({'non_interactive': True}, MARKER, response={'messages': messages}, answer='Report: done.'))

    assert meta['is_error'] is True
    assert meta['error'] == ERROR_TEXT


@pytest.mark.parametrize('last', [
    {'role': 'assistant', 'content': 'Done, with a note.'},
    {'type': 'ai', 'content': [{'type': 'text', 'text': 'Done, with a note.'}]},
])
def test_assistant_dict_replies_count_as_an_answer(last):
    messages = [HumanMessage(content='create it'), ToolMessage(content='HTTP 403', tool_call_id='1'), last]
    meta = metadata(emit({'non_interactive': True}, MARKER, response={'messages': messages},
                         answer='Done, with a note.'))

    assert 'is_error' not in meta


@pytest.mark.parametrize('answer', ['', '   \n', None])
def test_unrecovered_tool_error_without_an_answer_fails_the_run(answer):
    meta = metadata(emit({'non_interactive': True}, MARKER, answer=answer))

    assert meta['is_error'] is True
    assert meta['error'] == ERROR_TEXT
    assert 'HTTP 403' not in meta['error']


def test_an_interactive_run_with_a_terminal_tool_error_is_marked_failed():
    meta = metadata(emit({}, MARKER, answer=''))

    assert meta['is_error'] is True
    assert meta['error'] == ERROR_TEXT


def test_an_interactive_run_with_a_recovered_tool_error_stays_successful():
    messages = [HumanMessage(content='create it'), ToolMessage(content='HTTP 403', tool_call_id='1'),
                AIMessage(content='The issue could not be created, here is why.')]
    meta = metadata(emit({}, MARKER, response={'messages': messages},
                         answer='The issue could not be created, here is why.'))

    assert 'is_error' not in meta
    assert 'error' not in meta


@pytest.mark.parametrize('empty', [None, {}])
def test_no_marker_adds_neither_key(empty):
    meta = metadata(emit({'non_interactive': True}, empty, answer=''))

    assert 'is_error' not in meta
    assert 'error' not in meta


def test_hitl_pause_emits_no_full_message():
    interface = emit({'non_interactive': True}, MARKER, response={'hitl_interrupt': {'message': 'wait'}})

    assert interface.full_messages == []


def test_content_is_unchanged_by_a_marker():
    interface = emit({'non_interactive': True}, MARKER)

    assert interface.full_messages[0]['content'] == 'answer'


def test_error_text_is_a_plain_sentence_without_the_technical_reason():
    reason = "langchain_core.tools.base.ToolException: Node x failed at /data/plugins/a.py with token=abc123 https://u:p@h/x?k=1"
    text = tool_error_text({'error': {'toolkit': 'GitHub toolkit', 'tool': 'create_issue', 'reason': reason}})

    assert text == ("The step 'create_issue' of GitHub toolkit could not be completed. "
                    "Open the run log or ask an administrator for details.")
    for leak in ('langchain', 'ToolException', '/data', 'abc123', 'u:p', 'k=1'):
        assert leak not in text


def test_names_are_cleaned_of_control_direction_and_markup_characters():
    text = tool_error_text({'error': {'toolkit': 'git\nhub\u202e', 'tool': 'run\x00it<b>' + 'x' * 500, 'reason': ''}})

    assert len(text) < 250
    assert '<' not in text and '>' not in text
    assert not re.search(r'[\x00-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202e]', text)


def test_empty_toolkit_names_the_step_only():
    text = tool_error_text({'error': {'toolkit': '', 'tool': 'create_issue', 'reason': 'boom'}})

    assert text.startswith("The step 'create_issue' could not be completed.")


@pytest.mark.parametrize('marker', [{'error': {'toolkit': 'github', 'tool': '', 'reason': 'boom'}}, {'error': {'toolkit': 'github'}}])
def test_a_failure_without_a_tool_name_still_fails_a_run_without_an_answer(marker):
    assert tool_error_text(marker).startswith('A step could not be completed.')
    meta = metadata(emit({'non_interactive': True}, marker, answer=''))
    assert meta['is_error'] is True


def test_an_empty_holder_gives_nothing():
    assert tool_error_text({'error': {}}) is None
    assert tool_error_text({}) is None


@pytest.mark.parametrize('method_file', ['indexer_agent.py', 'indexer_predict_agent.py'])
def test_both_agent_methods_open_the_holder_and_pass_it_to_the_response_events(method_file):
    source = (Path(__file__).resolve().parents[1] / 'methods' / method_file).read_text()

    assert 'run_error_flag() as tool_error' in source
    assert 'tool_error=tool_error' in source
    # The holder has to be open around the executor call, not after it
    assert source.index('run_error_flag() as tool_error') < source.index('agent_executor.invoke(')


def test_without_run_error_flag_in_the_sdk_the_worker_runs_as_before_and_says_so():
    common = Path(__file__).resolve().parents[1] / 'utils' / 'agent_execution_common.py'
    tree = ast.parse(common.read_text())
    guards = [n for n in tree.body if isinstance(n, ast.Try)
              and any(isinstance(h.type, ast.Name) and h.type.id == 'ImportError' for h in n.handlers)
              and 'run_error_flag' in ast.unparse(n)]
    assert len(guards) == 1
    guard = guards[0]
    warned = []
    fallback = ast.Module(body=[
        ast.ImportFrom(module='contextlib', names=[ast.alias(name='contextmanager')], level=0),
        *guard.handlers[0].body,
    ], type_ignores=[])
    scope = {'log': SimpleNamespace(warning=lambda *a: warned.append(a))}
    exec(compile(ast.fix_missing_locations(fallback), 'fallback', 'exec'), scope)  # noqa: S102 -- only the fallback branch runs

    with scope['run_error_flag']() as holder:
        pass

    assert holder == {}
    assert warned and 'run_error_flag' in warned[0][0]


def test_the_failure_notice_key_falls_back_to_none_without_the_sdk_name():
    common = Path(__file__).resolve().parents[1] / 'utils' / 'agent_execution_common.py'
    tree = ast.parse(common.read_text())
    guards = [n for n in tree.body if isinstance(n, ast.Try)
              and any(isinstance(h.type, ast.Name) and h.type.id == 'ImportError' for h in n.handlers)
              and 'RUN_FAILURE_NOTICE_KEY' in ast.unparse(n)]
    assert len(guards) == 1
    guard = guards[0]
    warned = []
    fallback = ast.Module(body=list(guard.handlers[0].body), type_ignores=[])
    scope = {'log': SimpleNamespace(warning=lambda *a: warned.append(a))}
    exec(compile(ast.fix_missing_locations(fallback), 'fallback', 'exec'), scope)  # noqa: S102 -- only the fallback branch runs

    assert scope['RUN_FAILURE_NOTICE_KEY'] is None
    assert warned and 'always fails' in warned[0][0]
    assert 'run_error_flag' not in warned[0][0]
