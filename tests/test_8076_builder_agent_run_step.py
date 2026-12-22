"""The Thought step of an agent the Elitea Builder runs carries that agent's name (#8076)."""
import json
from uuid import uuid4

import pytest

from test_7470_tool_end_after_auth_pause import _NodeInterface, agent_common

PROPOSE = 'post_elitea_core_builder_propose'
APPLY = 'post_elitea_core_builder_apply'
RUN = {'id': 1, 'version_id': 10, 'name': 'Deck Writer'}


@pytest.fixture
def callback():
    return agent_common.EliteACallback(_NodeInterface())


def start(callback, name, inputs=None, metadata=None):
    run_id = uuid4()
    callback.on_tool_start({'name': name}, '{}', run_id=run_id, name=name, inputs=inputs or {}, metadata=metadata or {})
    return run_id


def end(callback, name, run_id, output):
    callback.on_tool_end(output if isinstance(output, str) else json.dumps(output), run_id=run_id, name=name)


def propose(callback, changeset_id='c1', run=RUN):
    run_id = start(callback, PROPOSE)
    end(callback, PROPOSE, run_id, {'status': 'ready', 'changeset_id': changeset_id, **({'run': run} if run else {})})
    return run_id


def events(callback, kind):
    return [event for event in callback.node_interface.emitted if event['type'] == kind]


def ran_agent(event):
    return (event['response_metadata']['metadata'] or {}).get('ran_agent')


def test_the_step_is_named_while_the_agent_runs(callback):
    propose(callback)
    start(callback, APPLY, {'changeset_id': 'c1'})

    assert ran_agent(events(callback, agent_common.EventTypes.agent_tool_start)[-1]) == 'Deck Writer'


def test_a_proposal_from_an_earlier_turn_is_named_when_the_run_ends(callback):
    run_id = start(callback, APPLY, {'changeset_id': 'c1'}, {'toolkit_name': 'Elitea Builder'})
    end(callback, APPLY, run_id, {'status': 'applied', 'run': RUN, 'result': {}})

    event = events(callback, agent_common.EventTypes.agent_tool_end)[-1]
    assert ran_agent(event) == 'Deck Writer'
    assert event['response_metadata']['metadata']['toolkit_name'] == 'Elitea Builder'
    assert callback.tool_calls[str(run_id)].metadata['ran_agent'] == 'Deck Writer'


def test_a_failed_run_is_named(callback):
    run_id = start(callback, APPLY, {'changeset_id': 'c1'})
    end(callback, APPLY, run_id, {'status': 'error', 'message': 'Timeout', 'run': RUN})

    assert ran_agent(events(callback, agent_common.EventTypes.agent_tool_end)[-1]) == 'Deck Writer'


def test_a_run_that_raised_keeps_the_name_from_its_start(callback):
    propose(callback)
    run_id = start(callback, APPLY, {'changeset_id': 'c1'})
    callback.on_tool_error(TimeoutError('timed out'), run_id=run_id, name=APPLY)

    assert callback.tool_calls[str(run_id)].metadata['ran_agent'] == 'Deck Writer'


def test_an_answer_longer_than_the_trace_limit_is_still_named(callback, monkeypatch):
    monkeypatch.setattr(agent_common, 'cap_trace_text', lambda value, *_a, **_k: value and value[:20])
    run_id = start(callback, APPLY, {'changeset_id': 'c1'})
    end(callback, APPLY, run_id, {'status': 'applied', 'run': RUN, 'result': {'output_text': 'x' * 300_000}})

    assert ran_agent(events(callback, agent_common.EventTypes.agent_tool_end)[-1]) == 'Deck Writer'


def test_two_runs_keep_their_own_names(callback):
    propose(callback, 'c1')
    propose(callback, 'c2', {**RUN, 'name': 'Trip Planner'})
    shared = {'toolkit_name': 'Elitea Builder'}
    start(callback, APPLY, {'changeset_id': 'c2'}, shared)
    start(callback, APPLY, {'changeset_id': 'c1'}, shared)

    started = events(callback, agent_common.EventTypes.agent_tool_start)[-2:]
    assert [ran_agent(event) for event in started] == ['Trip Planner', 'Deck Writer']
    assert shared == {'toolkit_name': 'Elitea Builder'}


def test_the_propose_step_is_not_a_run(callback):
    run_id = propose(callback)
    assert 'ran_agent' not in (callback.tool_calls[str(run_id)].metadata or {})


@pytest.mark.parametrize('name, output', [
    (APPLY, {'status': 'applied', 'summary': '**Updated agent "X"**'}),
    (APPLY, 'not json'),
    (APPLY, '[]'),
    ('read_file', {'run': RUN}),
])
def test_other_steps_are_not_named(callback, name, output):
    propose(callback, run=None)
    run_id = start(callback, name, {'changeset_id': 'c1'})
    end(callback, name, run_id, output)

    assert 'ran_agent' not in (callback.tool_calls[str(run_id)].metadata or {})


@pytest.mark.parametrize('name', [APPLY, PROPOSE])
def test_a_created_entity_still_gets_its_chip(callback, name):
    chip = {'type': 'agent', 'id': 7, 'version_id': 70, 'name': 'New'}
    end(callback, name, start(callback, name), {'status': 'applied', 'chip': chip})

    assert callback.created_entities == [
        {'entity_type': 'agent', 'entity_id': 7, 'version_id': 70, 'entity_name': 'New'}]


def test_a_run_creates_no_entity_chip(callback):
    end(callback, APPLY, start(callback, APPLY), {'status': 'applied', 'run': RUN})
    assert callback.created_entities == []
