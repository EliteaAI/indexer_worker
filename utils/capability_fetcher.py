"""The run's fetch of a discovered agent, pipeline or toolkit (#6748, ADR revision 4, D6, step 3).

A model chat with discovery on carries ``project_capabilities``. The worker copies it into the run configuration
unchanged and adds one callable, ``capability_fetcher``: the SDK calls it with a reference (``agent:42``,
``pipeline:51``, ``toolkit:135``) and gets ``{"ok": True, "kind", "entity"}`` or ``{"ok": False, "error": <code>}``.
The callable asks Main over the worker bus (``restricted_fetch_discovered_capability``), naming the run as Main
dispatched it: under enforce by its admitted context, run id, message and generation; outside enforce by the ticket Main
minted at the dispatch (decision 11) with the run id and task name. Main takes the sender, project and conversation
from its own record of the run, so the reference is the only value the model supplies. A run with neither has nothing
Main can trust, so the callable answers ``not_available`` without asking. Nothing here keeps or logs what Main answers.

The ticket arrives as one task kwarg (``TICKET_KWARG``) that the task takes out first (``begin_capability_ticket``),
before anything reads or copies its kwargs, so no log, trace, event, checkpoint, reconcile or child payload carries
it. It lives in the callable only, which never shows it and is never pickled.
"""

import contextvars

from pylon.core.tools import log

from .capability_ranker import RANK_TIMEOUT_S, CapabilityRanker, query_embedder
from .context_guard import PREDICT_RUN_ID_KWARGS_KEY

TICKET_KWARG = "capability_ticket"
PROJECT_CAPABILITIES_KEY = "project_capabilities"
FETCH_TIMEOUT_S = 60
NOT_AVAILABLE = "not_available"
ERROR_CODES = frozenset({
    "not_found", "not_allowed", NOT_AVAILABLE, "governance_refused", "attached", "wrong_kind", "build_failed",
    "consent_required",
})
KINDS = frozenset({"agent", "pipeline", "toolkit"})

_TICKET = contextvars.ContextVar("indexer_capability_ticket", default=None)


def take_capability_ticket(kwargs):
    """Remove the delivery from ``kwargs``; the ticket it carried, or None (none sent, or not a ticket)."""
    ticket = kwargs.pop(TICKET_KWARG, None) if isinstance(kwargs, dict) else None
    return ticket if isinstance(ticket, str) and ticket else None


def begin_capability_ticket(kwargs):
    """Take the ticket out of ``kwargs`` for the duration of the task; the marker ``end_capability_ticket`` takes
    back."""
    return _TICKET.set(take_capability_ticket(kwargs))


def end_capability_ticket(marker):
    _TICKET.reset(marker)


def refusal(code) -> dict:
    """One fixed code; anything Main did not answer with a known code is ``not_available``."""
    return {"ok": False, "error": code if code in ERROR_CODES else NOT_AVAILABLE}


def checked_reply(reply) -> dict:
    """Main's answer as the SDK may see it: a known kind with its entity and the consent fingerprint it was served
    under, or one fixed code."""
    if isinstance(reply, dict) and reply.get("ok") is True and reply.get("kind") in KINDS \
            and isinstance(reply.get("entity"), dict):
        consented = reply.get("consent_fingerprint")
        return {"ok": True, "kind": reply["kind"], "entity": reply["entity"],
                **({"consent_fingerprint": consented} if isinstance(consented, str) else {})}
    return refusal(reply.get("error") if isinstance(reply, dict) else None)


class CapabilityFetcher:
    """``fetcher(ref, consent_fingerprint=None) -> {"ok": True, "kind", "entity"} | {"ok": False, "error"}``; never
    raises. The fingerprint is the consent the run's user gave for the entity (#6748, decision 12)."""

    def __init__(self, rpc, *, project_id, task_name, context_ref, ticket, run_id, message_id, execution_generation,
                 timeout_s=FETCH_TIMEOUT_S):
        self._rpc = rpc
        self._project_id = project_id
        self._task_name = task_name
        self._context_ref = context_ref
        self._ticket = ticket
        self._run_id = run_id
        self._message_id = message_id
        self._execution_generation = execution_generation
        self._timeout_s = timeout_s

    # Shared by reference with whatever copies the run configuration; it never pickles.
    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        raise TypeError("CapabilityFetcher must not be pickled")

    def __repr__(self):
        return f"CapabilityFetcher(task={self._task_name})"

    def _run_identity(self) -> dict:
        """The context when the run has one, else its ticket; empty when it has neither."""
        if self._context_ref:
            return {"context_ref": self._context_ref}
        return {"capability_ticket": self._ticket} if self._ticket else {}

    def __call__(self, ref, consent_fingerprint=None) -> dict:
        identity = self._run_identity()
        if not identity:
            return refusal(NOT_AVAILABLE)
        try:
            reply = self._rpc.proxy(self._timeout_s).restricted_fetch_discovered_capability(
                project_id=self._project_id,
                **identity,
                caller={"kind": "indexer_worker", "task_name": self._task_name, "run_id": self._run_id},
                message_id=self._message_id,
                execution_generation=self._execution_generation,
                ref=ref,
                **({"consent_fingerprint": consent_fingerprint} if isinstance(consent_fingerprint, str) else {}),
            )
        except Exception:  # pylint: disable=W0718  # includes queue.Empty (proxy timeout)
            return refusal(NOT_AVAILABLE)
        return checked_reply(reply)

    def has_run_identity(self) -> bool:
        return bool(self._run_identity())

    def rank(self, queries: list):
        """Main's scores for the run's query vectors, one result per query; None when Main did not answer them."""
        identity = self._run_identity()
        if not identity:
            return None
        reply = self._rpc.proxy(RANK_TIMEOUT_S).restricted_rank_discovered_capabilities(
            project_id=self._project_id,
            **identity,
            caller={"kind": "indexer_worker", "task_name": self._task_name, "run_id": self._run_id},
            message_id=self._message_id,
            execution_generation=self._execution_generation,
            queries=queries,
        )
        results = reply.get("results") if isinstance(reply, dict) and reply.get("ok") is True else None
        return results if isinstance(results, list) else None


def embedding_ranking(registry) -> dict:
    """Main's marker of a registry it can rank by embeddings: the model and the wait; empty for keywords."""
    marker = registry.get("ranking") if isinstance(registry, dict) else None
    usable = isinstance(marker, dict) and marker.get("mode") == "embeddings" and isinstance(marker.get("model"), str) \
        and isinstance(marker.get("wait_ms"), int) and not isinstance(marker.get("wait_ms"), bool)
    return marker if usable else {}


def capability_configuration(kwargs, rpc, context_view, *, task_name, project_id, message_id, client=None) -> dict:  # pylint: disable=R0913
    """The run configuration keys of discovery: the registry as the payload carried it and the fetch callable, or
    nothing when the payload carries no registry (discovery off, an agent chat, a sub-agent). A registry Main marked
    for embeddings also gets the ranking callable, already scoring the user's request."""
    if PROJECT_CAPABILITIES_KEY not in kwargs:
        return {}
    fetcher = CapabilityFetcher(
        rpc,
        project_id=project_id if project_id is not None else kwargs.get("project_id"),
        task_name=task_name,
        context_ref=(context_view or {}).get("context_ref"),
        ticket=_TICKET.get(),
        run_id=kwargs.get(PREDICT_RUN_ID_KWARGS_KEY),
        message_id=message_id,
        execution_generation=kwargs.get("execution_generation"),
    )
    configuration = {PROJECT_CAPABILITIES_KEY: kwargs[PROJECT_CAPABILITIES_KEY], "capability_fetcher": fetcher}
    ranking = embedding_ranking(kwargs[PROJECT_CAPABILITIES_KEY])
    if ranking and client is not None:
        ranker = ranker_for(kwargs, fetcher, client, ranking)
        if ranker is not None:
            configuration["capability_ranker"] = ranker
    return configuration


def ranker_for(kwargs, fetcher, client, ranking):
    """The run's ranking callable, already scoring the request when that helps; None when it cannot be built, and the
    run ranks by keywords."""
    if not fetcher.has_run_identity():
        return None
    # A reconcile continues the parked turn: like a resume, it ranks with the scores Main kept for it
    resumed = bool(kwargs.get("hitl_resume") or kwargs.get("mcp_auth_resume") or kwargs.get("should_continue")
                   or kwargs.get("parallel_reconcile"))
    try:
        ranker = CapabilityRanker(
            fetcher.rank, query_embedder(client, ranking["model"]), wait_s=ranking["wait_ms"] / 1000, resumed=resumed,
        )
        # A resumed run ranks the request it paused on, which Main kept scores for; what it was sent is its decision.
        # A registry listed in full is never ranked for the request, only for searches
        if not resumed and ranking.get("embed_request_early") is True:
            ranker.start(kwargs.get("user_input"), kwargs.get("supports_vision", True))
    except Exception as exc:  # pylint: disable=W0718
        log.warning("[Capabilities] Ranking by keywords: no embedding client (%s)", type(exc).__name__)
        return None
    return ranker
