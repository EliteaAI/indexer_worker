"""Run id, task id and conversation id on every log line of a run (#7191). In-memory only: no network, DB or RPC."""

import contextvars
import copy
import functools
import logging
import re

# Literal, as in run_progress.py (== elitea_sdk.runtime.utils.utils.PREDICT_RUN_ID_KWARGS_KEY)
RUN_ID_KWARGS_KEY = "_elitea_predict_run_id"
MAX_ID_LENGTH = 128
NO_IDS = ("-", "-", "-")
MESSAGE_FIELD = "%(message)s"
RUN_FIELDS = "[run_id=%(elitea_run_id)s task_id=%(elitea_task_id)s conversation_id=%(elitea_conversation_id)s] "
_UNSAFE = re.compile(r"[^A-Za-z0-9_.:-]")

_CURRENT = contextvars.ContextVar("indexer_run_log_ids", default=None)
# Set in a forked task only: the process serves one run, so threads that do not copy the context may read it
_PROCESS_IDS = None


def _clean(value):
    """Some ids come from the caller: one must not add a field or a line."""
    if value is None or value == "":
        return "-"
    return _UNSAFE.sub("_", str(value))[:MAX_ID_LENGTH]


def _conversation(conversation_id, stream_id):
    """A toolkit participant's payload has the conversation's row id; its stream id is the conversation uuid."""
    if stream_id and (not conversation_id or str(conversation_id).isdigit()):
        return stream_id
    return conversation_id


def _current_task():
    """(task id, whether the process is forked for this task)."""
    try:
        import tasknode_task  # pylint: disable=E0401,C0415
    except ImportError:
        return None, False
    return getattr(tasknode_task, "id", None), getattr(tasknode_task, "multiprocessing_context", None) == "fork"


def begin_run_log_context(kwargs, stream_id=None):
    """Returns the token for ``end_run_log_context``, or None when the context could not be set."""
    global _PROCESS_IDS  # pylint: disable=W0603
    try:
        task_id, forked = _current_task()
        conversation_id = _conversation(kwargs.get("conversation_id"), stream_id)
        ids = (_clean(kwargs.get(RUN_ID_KWARGS_KEY)), _clean(task_id), _clean(conversation_id))
        if forked:
            _PROCESS_IDS = ids
        return _CURRENT.set(ids)
    except Exception:  # pylint: disable=W0703
        return None


def end_run_log_context(token):
    global _PROCESS_IDS  # pylint: disable=W0603
    _PROCESS_IDS = None
    if token is not None:
        _CURRENT.reset(token)


def with_run_log_context(handler):
    """For a task handler ``(self, stream_id=None, message_id=None, *args, **kwargs)``; goes below ``@web.method()``."""
    @functools.wraps(handler)
    def wrapper(self, *args, **kwargs):
        token = begin_run_log_context(kwargs, args[0] if args else kwargs.get("stream_id"))
        try:
            return handler(self, *args, **kwargs)
        finally:
            end_run_log_context(token)
    return wrapper


class RunLogFilter(logging.Filter):  # pylint: disable=R0903
    """Puts the current ids on the record; never drops one."""

    def filter(self, record):
        ids = _CURRENT.get() or _PROCESS_IDS or NO_IDS
        record.elitea_run_id, record.elitea_task_id, record.elitea_conversation_id = ids
        return True


def _with_run_fields(formatter):
    """A copy of the formatter that prints the ids before the message; None when there is nothing to change.

    A copy keeps what the original does besides the format, and shares its set of secrets to mask.
    """
    style = getattr(formatter, "_style", None)
    fmt = getattr(style, "_fmt", None)
    if type(style) is not logging.PercentStyle or MESSAGE_FIELD not in fmt or RUN_FIELDS in fmt:  # pylint: disable=C0123
        return None
    changed = copy.copy(formatter)
    changed._fmt = fmt.replace(MESSAGE_FIELD, RUN_FIELDS + MESSAGE_FIELD, 1)  # pylint: disable=W0212
    changed._style = logging.PercentStyle(  # pylint: disable=W0212
        changed._fmt,  # pylint: disable=W0212
        defaults={
            **(getattr(style, "_defaults", None) or {}),
            "elitea_run_id": "-", "elitea_task_id": "-", "elitea_conversation_id": "-",
        },
    )
    return changed


def install_run_log_fields():
    """Add the ids to every root handler with a known format. Safe to call again."""
    for handler in list(logging.root.handlers):
        try:
            formatter = _with_run_fields(handler.formatter)
            if formatter is not None:
                handler.addFilter(RunLogFilter())
                handler.setFormatter(formatter)
        except Exception:  # pylint: disable=W0703
            continue
