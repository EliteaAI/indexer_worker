#!/usr/bin/python3
# coding=utf-8

#   Copyright 2026 EPAM Systems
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

"""usage_event rows for capability discovery (#6748, D10)"""

from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler  # pylint: disable=E0401

from pylon.core.tools import log

from .usage_capability_events import (
    SOURCES,
    call_reference,
    personal_credential_meta,
    record_capability_call,
    record_parked_runs,
    record_unused_offer,
)

try:
    from elitea_sdk.runtime.langchain.constants import CAPABILITY_UNUSED_EVENT
    from elitea_sdk.runtime.tools.capability_outcomes import call_outcome
except ImportError:
    CAPABILITY_UNUSED_EVENT = "capability_unused"

    def call_outcome(tool_name, text, failed):  # pylint: disable=W0613
        """An SDK without discovery: no refusal can be told from an error."""
        return {"outcome": "error" if failed else "ok"}


def _text_of(output):
    return getattr(output, "content", output)


def _failed(output):
    return getattr(output, "status", None) == "error"


class UsageCapabilityCallback(BaseCallbackHandler):
    """One capability row per discovery call of the chat's own model, and one per turn for what went unused."""

    def __init__(self, attribution: dict):
        self._attribution = attribution
        self._open = {}

    def on_tool_start(self, *args, run_id: UUID, **kwargs):
        """Callback"""
        try:
            serialized = args[0] if args and isinstance(args[0], dict) else {}
            source = serialized.get("name") or kwargs.get("name")
            if source not in SOURCES or (kwargs.get("metadata") or {}).get("parent_agent_name"):
                return
            inputs = kwargs.get("inputs") if isinstance(kwargs.get("inputs"), dict) else {}
            self._open[str(run_id)] = {"source": source, "ref": call_reference(kwargs.get("metadata"), inputs),
                                       **personal_credential_meta(kwargs.get("metadata"))}
        except Exception as exc:  # pylint: disable=W0703
            log.debug("usage: capability call start capture failed: %s", exc)

    def on_tool_end(self, *args, run_id: UUID, **kwargs):
        """Callback"""
        output = args[0] if args else kwargs.get("output")
        self._finish(run_id, _text_of(output), _failed(output))

    def on_tool_error(self, *args, run_id: UUID, **kwargs):
        """Callback"""
        self._finish(run_id, str(args[0] if args else kwargs.get("error") or ""), True)

    def on_custom_event(self, name, data, *, run_id: UUID, **kwargs):
        """Callback"""
        if name == CAPABILITY_UNUSED_EVENT:
            record_unused_offer(self._attribution, data)

    def record_parked_runs(self, parallel_dispatch):
        """The run_agent calls of a parked parent, which run as child tasks and fire no tool event here."""
        record_parked_runs(self._attribution, parallel_dispatch)

    def _finish(self, run_id, text, failed):
        try:
            started = self._open.pop(str(run_id), None)
            if started is None:
                return
            ended = call_outcome(started["source"], text, failed)
            record_capability_call(self._attribution, started["source"], ended.get("outcome"), run_id, failed=failed,
                                   ref=started["ref"], results=ended.get("results"),
                                   personal_credential=started.get("personal_credential", False))
        except Exception as exc:  # pylint: disable=W0703
            log.debug("usage: capability call capture failed: %s", exc)
