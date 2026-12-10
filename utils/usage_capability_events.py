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

"""Capability discovery rows in `centry.usage_event` (#6748, D10).

One ``capability`` row per ``search_capabilities``, ``run_agent`` and ``load_toolkit`` call of the chat's model, with
its outcome, and at most one per turn naming what the prompt offered and the turn did not use. Like the skill rows
they carry a source, an outcome and counts; the only identity they hold is a reference (``agent:42``), never a name,
a description, a query or an argument.
"""

import json
import re

from pylon.core.tools import log

from .usage_skill_events import _INSERT_ONCE_SQL
from .usage_tool_events import _INSERT_SQL, _correlation, _row_params, _write

#: Zero tokens and cost, and outside the metered event types, like the skill rows
EVENT_TYPE_CAPABILITY = "capability"
SOURCE_SEARCH = "search_capabilities"
SOURCE_RUN_AGENT = "run_agent"
SOURCE_LOAD_TOOLKIT = "load_toolkit"
SOURCES = frozenset((SOURCE_SEARCH, SOURCE_RUN_AGENT, SOURCE_LOAD_TOOLKIT))
SOURCE_UNUSED = "unused_offer"
SOURCE_RANKING = "ranking"
OUTCOME_DISPATCHED = "dispatched"
OFFERED_BY = frozenset(("listed", "suggested", "searched"))
REFERENCE = re.compile(r"^(?:agent|pipeline|toolkit):[1-9][0-9]{0,9}$")
PARKED_REFERENCE = re.compile(r":dispatch_[0-9a-f]+:((?:agent|pipeline):[1-9][0-9]{0,9}):")


def reference_or_none(value):
    """A reference as the registry shapes it; anything else the model typed is not recorded."""
    return value.strip() if isinstance(value, str) and REFERENCE.match(value.strip()) else None


def call_reference(tool_metadata, inputs):
    """The reference of a discovery call: the one the SDK stamped on an accepted ``run_agent`` call, whose agent runs
    with its own arguments, else the call's ``ref`` argument."""
    return reference_or_none((tool_metadata or {}).get("discovered_ref")) or (inputs or {}).get("ref")


def discovery_meta(tool_metadata):
    """The source of a discovered tool's usage row: its reference, how the turn offered its toolkit when the SDK could
    tell (listed, suggested or searched), and whether it ran on the user's personal credential."""
    ref = reference_or_none((tool_metadata or {}).get("discovered_ref"))
    if ref is None:
        return {}
    offered_by = tool_metadata.get("discovered_via")
    return {"discovered": True, "discovered_ref": ref, **({"discovered_via": offered_by} if offered_by in OFFERED_BY else {}),
            **personal_credential_meta(tool_metadata)}


def personal_credential_meta(tool_metadata):
    """Only the fact that the call ran on the user's personal credential; never which credential."""
    return {"personal_credential": True} if (tool_metadata or {}).get("personal_credential") is True else {}


def _non_negative_int(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def record_capability_call(  # pylint: disable=R0913
    attribution, source, outcome, call_key, failed=False, ref=None, results=None, personal_credential=False,
):
    """One capability row per discovery call. Never raises: a usage write must not fail a user's run."""
    if not attribution or not attribution.get("project_id") or source not in SOURCES:
        return
    try:
        meta = {"source": source, "outcome": str(outcome)[:64]}
        if reference_or_none(ref):
            meta["ref"] = reference_or_none(ref)
        if _non_negative_int(results) is not None:
            meta["results"] = results
        if personal_credential is True:
            meta["personal_credential"] = True
        params = _row_params(
            attribution, f"capability:{_correlation(attribution)}:{source}:{call_key}", attribution,
            event_type=EVENT_TYPE_CAPABILITY, tool_name=source, duration_ms=None,
            is_error=bool(failed), meta=json.dumps(meta),
        )
    except Exception as exc:  # pylint: disable=W0703
        log.warning("usage: failed to build capability usage event: %s", exc)
        return
    _write(_INSERT_SQL, params, "capability")


def record_ranking(attribution, call_key, scored, unscored):
    """One row per ranking the run asked for: whether its texts were ranked by embeddings, fell back to keywords, or
    both, with the counts. Never raises."""
    if not attribution or not attribution.get("project_id") or _non_negative_int(scored) is None \
            or _non_negative_int(unscored) is None:
        return
    try:
        outcome = "embeddings" if not unscored else "keywords" if not scored else "mixed"
        params = _row_params(
            attribution, f"capability:{_correlation(attribution)}:{SOURCE_RANKING}:{attribution.get('task_id')}:{call_key}",
            attribution,
            event_type=EVENT_TYPE_CAPABILITY, tool_name=None, duration_ms=None, is_error=False,
            meta=json.dumps({"source": SOURCE_RANKING, "outcome": outcome, "scored": scored, "unscored": unscored}),
        )
    except Exception as exc:  # pylint: disable=W0703
        log.warning("usage: failed to build ranking usage event: %s", exc)
        return
    _write(_INSERT_SQL, params, "capability")


def record_parked_runs(attribution, parallel_dispatch):
    """One ``run_agent`` row per discovered agent a parked parent handed to durable dispatch: no tool event of the
    parent ever fires for such a call."""
    for spec in parallel_dispatch or []:
        if not isinstance(spec, dict) or spec.get("name") != SOURCE_RUN_AGENT:
            continue
        parked = PARKED_REFERENCE.search(str(spec.get("child_thread_id") or ""))
        record_capability_call(attribution, SOURCE_RUN_AGENT, OUTCOME_DISPATCHED, spec.get("tool_call_id"),
                               ref=parked.group(1) if parked else None)


def unused_offer_meta(offer):
    """The miss row's meta from the SDK's event: how the prompt offered, the counts, and the unused references only
    when they were suggested (a list names every entry, so only its count is kept)."""
    offered_by = offer.get("offered_by")
    offered, unused = _non_negative_int(offer.get("offered")), _non_negative_int(offer.get("unused"))
    if offered_by not in ("listed", "suggested") or offered is None or not unused:
        return None
    meta = {"source": SOURCE_UNUSED, "outcome": "unused", "offered_by": offered_by, "offered": offered, "unused": unused}
    if offered_by == "suggested":
        refs = [reference_or_none(ref) for ref in offer.get("refs") or [] if reference_or_none(ref)]
        # The SDK suggests at most 5 entries; a longer list is not one turn's suggestions
        meta["refs"] = refs[:5]
    return meta


def record_unused_offer(attribution, offer):
    """At most one row per run naming what the turn's prompt offered and the turn did not use."""
    if not attribution or not attribution.get("project_id") or not isinstance(offer, dict):
        return
    try:
        meta = unused_offer_meta(offer)
        if meta is None:
            return
        params = _row_params(
            attribution, f"capability:{_correlation(attribution)}:{SOURCE_UNUSED}", attribution,
            event_type=EVENT_TYPE_CAPABILITY, tool_name=None, duration_ms=None, is_error=False, meta=json.dumps(meta),
        )
    except Exception as exc:  # pylint: disable=W0703
        log.warning("usage: failed to build capability miss event: %s", exc)
        return
    _write(_INSERT_ONCE_SQL, params, "capability", lock_key=True)
