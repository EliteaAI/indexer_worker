"""Chat recap generation (best-effort, persisted by elitea_core).

maybe_emit_chat_recap runs after the reply is on the wire, so every failure
mode must no-op silently. Loaded by source, like test_next_input_suggestion.py.
"""

import ast
import json
import pathlib
import threading
import time
import typing


def _load_target():
    source = (pathlib.Path(__file__).resolve().parents[1] / 'utils' / 'agent_execution_common.py').read_text()
    log = type('L', (), {'warning': lambda *a, **k: None, 'debug': lambda *a, **k: None, 'info': lambda *a, **k: None})()
    ns = {'json': json, 'threading': threading, 'Optional': typing.Optional, 'Dict': typing.Dict,
          'Any': typing.Any, 'log': log}
    names = {'maybe_emit_chat_recap', '_invoke_low_tier_bounded', 'run_post_reply_generations', '_recent_messages', '_CHAT_RECAP_PROMPT', '_EN_CHAT_RECAP_READY', '_RECAP_INPUT_CHARS'}
    for node in ast.parse(source).body:
        name = getattr(node, 'name', None) or next((getattr(t, 'id', '') for t in getattr(node, 'targets', [])), '')
        if name in names:
            exec(compile(ast.Module([node], []), '<target>', 'exec'), ns)  # pylint: disable=W0122
    return ns


NS = _load_target()
emit = NS['maybe_emit_chat_recap']


class Msg:
    def __init__(self, content):
        self.content = content


class LLM:
    def __init__(self, response='Recap text.', exc=None, delay=0):
        self.response, self.exc, self.delay, self.prompts = response, exc, delay, []

    def invoke(self, prompt, config=None):
        self.prompts.append(prompt)
        if self.delay:
            time.sleep(self.delay)
        if self.exc:
            raise self.exc
        return Msg(self.response)


class Client:
    def __init__(self, llm):
        self.llm = llm

    def get_low_tier_llm(self, max_tokens=None):
        return self.llm


class Node:
    def __init__(self):
        self.events = []

    def emit(self, name, payload):
        self.events.append((name, payload))


CFG = {'enabled': True, 'conversation_id': 'c-1', 'project_id': 3, 'turn': 6, 'max_chars': 50,
       'timeout_seconds': 2, 'previous_recap': 'Earlier: user wants a laptop.'}


def test_happy_path_emits_capped_recap_with_previous_in_prompt():
    node, llm = Node(), LLM(response='y' * 200)
    emit(node, Client(llm), CFG, 'Pick the first', 'Done, first one chosen.', message_id='m-1')
    assert node.events[0][0] == 'chat_recap_ready'
    payload = node.events[0][1]
    assert payload['recap'] == 'y' * 50 and payload['conversation_id'] == 'c-1' and payload['turn'] == 6
    assert 'Earlier: user wants a laptop.' in llm.prompts[0] and 'same language' in llm.prompts[0]


def test_seed_from_history_when_no_previous_recap():
    node, llm = Node(), LLM()
    history = [{'role': 'user', 'content': 'Plan Lisbon trip'}, {'role': 'assistant', 'content': [{'text': 'Sure'}]}]
    emit(node, Client(llm), {**CFG, 'previous_recap': ''}, 'next', 'reply', chat_history=history)
    assert 'Plan Lisbon trip' in llm.prompts[0] and 'assistant: Sure' in llm.prompts[0]


def test_refresh_includes_the_turns_since_the_previous_recap():
    # Refresh every 3 turns: the 2 skipped exchanges (4 messages) must reach the prompt, older ones must not
    node, llm = Node(), LLM()
    history = [{'role': 'user', 'content': f'msg {i}'} for i in range(10)]
    emit(node, Client(llm), {**CFG, 'every_n_turns': 3}, 'latest', 'reply', chat_history=history)
    prompt = llm.prompts[0]
    assert all(f'msg {i}' in prompt for i in range(6, 10))
    assert 'msg 5' not in prompt


def test_skip_matrix_never_emits():
    cases = [
        ({**CFG, 'enabled': False}, LLM(), 'reply'),
        ({**CFG, 'conversation_id': None}, LLM(), 'reply'),
        (CFG, LLM(), '   '),
        (CFG, LLM(response='  '), 'reply'),
        (CFG, LLM(exc=RuntimeError('boom')), 'reply'),
        ({**CFG, 'timeout_seconds': 0.1}, LLM(delay=0.5), 'reply'),
    ]
    for cfg, llm, reply in cases:
        node = Node()
        emit(node, Client(llm), cfg, 'u', reply)
        assert node.events == [], cfg


def test_no_low_tier_model_and_broken_client_never_raise():
    node = Node()
    emit(node, Client(None), CFG, 'u', 'reply')
    emit(node, object(), CFG, 'u', 'reply')
    assert node.events == []


def test_post_reply_generations_run_side_by_side():
    # Two 0.3s calls together should take ~0.3s, not 0.6s (bounded by the longest, not the sum).
    started = time.monotonic()
    NS['run_post_reply_generations'](
        (lambda: time.sleep(0.3), {}),
        (lambda: time.sleep(0.3), {}),
    )
    assert time.monotonic() - started < 0.5
