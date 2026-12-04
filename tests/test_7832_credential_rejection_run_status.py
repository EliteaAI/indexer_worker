"""#7832: a rejected credential fails a run whose owner is absent, even after a clean reply.

A schedule or webhook run (or a run resumed for such an owner) has nobody to read the agent's explanation, so
the run-error holder's ``credential_rejected`` entry fails it with a plain reason. Every other tool error keeps
the #7303/#7434 rule. The helpers are loaded by source with the stand-ins of test_tool_error_run_status.
"""
import ast
import sys
import typing
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))

from test_tool_error_run_status import FakeInterface, metadata, namespace  # noqa: E402

credential_rejected_text = namespace['credential_rejected_text']
owner_absent_trigger = namespace['owner_absent_trigger']

REJECTION = {'toolkit_id': 7, 'toolkit': 'GitHub Org-A', 'tool': 'get_issue'}
NOT_FOUND = {'toolkit': 'GitHub Org-A', 'tool': 'get_issue', 'reason': 'HTTP 404 Not Found'}
REJECTED_HOLDER = {'error': {'toolkit': 'GitHub Org-A', 'tool': 'get_issue', 'reason': '401 Bad credentials'},
                   'credential_rejected': REJECTION}
NOT_FOUND_HOLDER = {'error': NOT_FOUND}

CREDENTIAL_TEXT = ("The step 'get_issue' of GitHub Org-A was refused: a credential it uses was rejected. "
                   "Update the credential, or ask a project admin to, then run again.")
TOOL_ERROR_TEXT = ("The step 'get_issue' of GitHub Org-A could not be completed. "
                   'Open the run log or ask an administrator for details.')

AGENT_REPLY = "I couldn't get the issue: the GitHub credential was rejected."
PIPELINE_REPLY = 'Failed to get issue: 401 {"message": "Bad credentials"}'

AGENT_RESPONSE = {'messages': [HumanMessage(content='triage it'), ToolMessage(content='401', tool_call_id='1'),
                               AIMessage(content=AGENT_REPLY)]}
PIPELINE_RESPONSE = {'messages': [{'role': 'user', 'content': 'issue opened'},
                                  {'role': 'assistant', 'content': PIPELINE_REPLY}],
                     'input': 'issue opened', 'issue_text': PIPELINE_REPLY}
CLEAN_RUNS = [(AGENT_RESPONSE, AGENT_REPLY), (PIPELINE_RESPONSE, PIPELINE_REPLY)]
CLEAN_RUN_IDS = ['agent', 'pipeline']

OWNER_ABSENT_TRIGGER_VALUES = ['scheduled', 'schedule_manual', 'webhook']
NON_INTERACTIVE = {'non_interactive': True}
INTERACTIVE = {}


def emit(task_meta, tool_error, response, answer, **kwargs):
    callback = SimpleNamespace(tokens_in=1, tokens_out=2, llm_start_timestamp=None, created_entities=None,
                               tool_calls=[], usage_run_id=None)
    custom = SimpleNamespace(tokens_in=0, tokens_out=0, additional_response_meta={}, modified_files=[],
                             index_statuses=[])
    interface = FakeInterface()
    namespace['emit_response_events'](
        interface, response, {'content': answer}, 'thread', 'message', callback, custom,
        task_meta, {}, [], SimpleNamespace(content='question'), tool_error=tool_error, **kwargs)
    return metadata(interface)


@pytest.mark.parametrize('response, answer', CLEAN_RUNS, ids=CLEAN_RUN_IDS)
def test_the_clean_runs_count_as_a_final_answer(response, answer):
    assert namespace['_has_final_answer'](response, {'content': answer}) is True


@pytest.mark.parametrize('trigger', OWNER_ABSENT_TRIGGER_VALUES)
@pytest.mark.parametrize('response, answer', CLEAN_RUNS, ids=CLEAN_RUN_IDS)
def test_a_rejected_credential_fails_an_unattended_run_after_a_clean_reply(trigger, response, answer):
    meta = emit(NON_INTERACTIVE, REJECTED_HOLDER, response, answer, trigger_source=trigger)

    assert meta['is_error'] is True
    assert meta['error'] == CREDENTIAL_TEXT


@pytest.mark.parametrize('trigger', OWNER_ABSENT_TRIGGER_VALUES)
@pytest.mark.parametrize('response, answer', CLEAN_RUNS, ids=CLEAN_RUN_IDS)
def test_a_not_found_error_with_a_clean_reply_keeps_an_unattended_run_successful(trigger, response, answer):
    meta = emit(NON_INTERACTIVE, NOT_FOUND_HOLDER, response, answer, trigger_source=trigger)

    assert 'is_error' not in meta
    assert 'error' not in meta


@pytest.mark.parametrize('trigger', ['api', 'mcp'])
@pytest.mark.parametrize('response, answer', CLEAN_RUNS, ids=CLEAN_RUN_IDS)
def test_an_api_or_mcp_caller_gets_the_reply_as_success(trigger, response, answer):
    meta = emit(NON_INTERACTIVE, REJECTED_HOLDER, response, answer, trigger_source=trigger)

    assert 'is_error' not in meta
    assert 'error' not in meta


@pytest.mark.parametrize('trigger', ['chat', None])
def test_a_chat_run_with_a_rejected_credential_keeps_its_status(trigger):
    meta = emit(INTERACTIVE, REJECTED_HOLDER, AGENT_RESPONSE, AGENT_REPLY, trigger_source=trigger)

    assert 'is_error' not in meta
    assert 'error' not in meta


def test_a_chat_run_with_a_rejected_credential_and_no_answer_fails_with_the_tool_error():
    meta = emit(INTERACTIVE, REJECTED_HOLDER, {}, '', trigger_source='chat')

    assert meta['is_error'] is True
    assert meta['error'] == TOOL_ERROR_TEXT


@pytest.mark.parametrize('response, answer', CLEAN_RUNS, ids=CLEAN_RUN_IDS)
def test_a_resumed_leg_of_an_absent_owner_fails_on_a_rejected_credential(response, answer):
    meta = emit(INTERACTIVE, REJECTED_HOLDER, response, answer, trigger_source='chat', owner_absent=True)

    assert meta['is_error'] is True
    assert meta['error'] == CREDENTIAL_TEXT


def test_a_resumed_leg_without_owner_absent_keeps_its_status():
    meta = emit(INTERACTIVE, REJECTED_HOLDER, AGENT_RESPONSE, AGENT_REPLY, trigger_source='chat', owner_absent=False)

    assert 'is_error' not in meta


def test_a_resumed_leg_of_an_absent_owner_recovers_from_a_not_found_error():
    meta = emit(INTERACTIVE, NOT_FOUND_HOLDER, AGENT_RESPONSE, AGENT_REPLY,
                trigger_source='chat', owner_absent=True)

    assert 'is_error' not in meta
    assert 'error' not in meta


def test_a_resumed_leg_of_an_absent_owner_fails_on_a_not_found_error_without_an_answer():
    meta = emit(INTERACTIVE, NOT_FOUND_HOLDER, {}, '', trigger_source='chat', owner_absent=True)

    assert meta['is_error'] is True
    assert meta['error'] == TOOL_ERROR_TEXT


@pytest.mark.parametrize('kwargs', [{}, {'trigger_source': 'webhook'}, {'owner_absent': True}],
                         ids=['no-trigger', 'webhook', 'owner-absent'])
def test_a_holder_without_the_key_keeps_the_clean_reply_successful(kwargs):
    meta = emit(NON_INTERACTIVE, NOT_FOUND_HOLDER, AGENT_RESPONSE, AGENT_REPLY, **kwargs)

    assert 'is_error' not in meta


@pytest.mark.parametrize('kwargs', [{}, {'trigger_source': 'webhook'}, {'owner_absent': True}],
                         ids=['no-trigger', 'webhook', 'owner-absent'])
def test_a_holder_without_the_key_still_fails_a_run_without_an_answer(kwargs):
    meta = emit(NON_INTERACTIVE, NOT_FOUND_HOLDER, {}, '', **kwargs)

    assert meta['is_error'] is True
    assert meta['error'] == TOOL_ERROR_TEXT


@pytest.mark.parametrize('trigger', ['webhook', 'api'])
def test_an_empty_holder_adds_neither_key(trigger):
    meta = emit(NON_INTERACTIVE, {}, {}, '', trigger_source=trigger, owner_absent=True)

    assert 'is_error' not in meta


def test_the_credential_reason_wins_over_the_tool_error_reason():
    meta = emit(NON_INTERACTIVE, REJECTED_HOLDER, {}, '', trigger_source='webhook')

    assert meta['is_error'] is True
    assert meta['error'] == CREDENTIAL_TEXT


def test_an_api_run_without_an_answer_keeps_the_tool_error_reason():
    meta = emit(NON_INTERACTIVE, REJECTED_HOLDER, {}, '', trigger_source='api')

    assert meta['is_error'] is True
    assert meta['error'] == TOOL_ERROR_TEXT


def test_a_rejection_recorded_without_a_first_error_still_fails_the_run():
    meta = emit(NON_INTERACTIVE, {'credential_rejected': REJECTION}, AGENT_RESPONSE, AGENT_REPLY,
                trigger_source='scheduled')

    assert meta['is_error'] is True
    assert meta['error'] == CREDENTIAL_TEXT


def test_a_technical_looking_toolkit_name_still_fails_the_run():
    holder = {'credential_rejected': {'toolkit_id': 3, 'toolkit': 'GitHubError', 'tool': 'get_issue'}}
    meta = emit(NON_INTERACTIVE, holder, AGENT_RESPONSE, AGENT_REPLY, trigger_source='webhook')

    assert meta['is_error'] is True
    assert meta['error'] == ("The step 'get_issue' of GitHubError was refused: a credential it uses was rejected. "
                             "Update the credential, or ask a project admin to, then run again.")


@pytest.mark.parametrize('rejection, sentence', [
    ({'toolkit_id': None, 'toolkit': '', 'tool': 'get_issue'},
     "The step 'get_issue' was refused: a credential it uses was rejected. "
     "Update the credential, or ask a project admin to, then run again."),
    ({'toolkit_id': 7, 'toolkit': 'GitHub Org-A', 'tool': ''},
     'A step was refused: a credential it uses was rejected. '
     'Update the credential, or ask a project admin to, then run again.'),
    ({'toolkit_id': None}, 'A step was refused: a credential it uses was rejected. '
         'Update the credential, or ask a project admin to, then run again.'),
], ids=['no-toolkit', 'no-tool', 'neither'])
def test_the_reason_falls_back_when_a_name_is_missing(rejection, sentence):
    assert credential_rejected_text({'credential_rejected': rejection}) == sentence


def test_the_reason_carries_only_cleaned_names():
    text = credential_rejected_text({'credential_rejected': {
        'toolkit_id': 1, 'toolkit': 'git<b>hub‮\n', 'tool': 'get\x00issue' + 'x' * 500}})

    assert '<' not in text and '‮' not in text and '\x00' not in text
    assert len(text) < 300


@pytest.mark.parametrize('holder', [None, {}, NOT_FOUND_HOLDER, {'credential_rejected': None}])
def test_no_rejection_gives_no_reason(holder):
    assert credential_rejected_text(holder) is None


def test_a_rejection_logs_its_toolkit_and_tool(monkeypatch):
    logged = []
    monkeypatch.setitem(namespace, 'log', SimpleNamespace(warning=lambda *args, **kwargs: logged.append(args)))

    credential_rejected_text({'credential_rejected': REJECTION})

    assert len(logged) == 1
    assert logged[0][1:] == ('GitHub Org-A', 'get_issue')


@pytest.mark.parametrize('trigger', OWNER_ABSENT_TRIGGER_VALUES)
def test_schedule_and_webhook_triggers_have_an_absent_owner(trigger):
    assert owner_absent_trigger(trigger) is True


@pytest.mark.parametrize('trigger', ['chat', 'api', 'mcp', 'index', '', None])
def test_other_triggers_have_an_owner_present(trigger):
    assert owner_absent_trigger(trigger) is False


def _emit_call_keywords(method_file):
    tree = ast.parse((ROOT / 'methods' / method_file).read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == 'emit_response_events']
    assert len(calls) == 1
    return {k.arg: ast.unparse(k.value) for k in calls[0].keywords}


@pytest.mark.parametrize('method_file', ['indexer_agent.py', 'indexer_predict_agent.py'])
def test_both_agent_methods_pass_the_trigger_and_the_owner_flag(method_file):
    keywords = _emit_call_keywords(method_file)

    assert keywords['trigger_source'] == "kwargs.get('trigger_source')"
    assert keywords['owner_absent'] == "bool(kwargs.get('owner_absent'))"


def _build_parent_reconcile_payload():
    tree = ast.parse((ROOT / 'utils' / 'agent_execution_common.py').read_text())
    node = next(n for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == 'build_parent_reconcile_payload')
    scope = {
        'Dict': typing.Dict, 'Any': typing.Any,
        'PREDICT_RUN_ID_KWARGS_KEY': '_elitea_predict_run_id', 'ROOT_ENTITY_KWARGS_KEY': '_elitea_root_entity',
        'ENTITY_KWARGS_KEY': '_elitea_entity', 'TRIGGER_SOURCE_KWARGS_KEY': 'trigger_source',
        'ENVELOPE_KEY': '_elitea_envelope',
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<reconcile>', 'exec'), scope)  # noqa: S102
    return scope['build_parent_reconcile_payload']


def test_the_reconcile_payload_of_a_parked_parent_keeps_owner_absent():
    build = _build_parent_reconcile_payload()

    assert build({'thread_id': 't1', 'owner_absent': True})['owner_absent'] is True
    assert 'owner_absent' not in build({'thread_id': 't1'})
