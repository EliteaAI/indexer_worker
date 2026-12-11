"""The run's similarity scores for capability discovery (#6748, embedding-ranking ADR, decisions 2, 7 and 8).

When Main marks a registry for ranking by embeddings, the run configuration gets one more callable,
``capability_ranker``: the SDK hands it texts (the user's request, the model's search queries) and gets, for each,
``{reference: cosine}`` of the entities Main offered the run, or None to rank that text by keywords. The callable
embeds a text with the model Main named and asks Main for the scores over the worker bus
(``restricted_rank_discovered_capabilities``), naming the run as the fetch does. Main never receives a text, only its
hash and its vector, and a resumed run asks for the scores Main kept before it embeds anything.

The user's request is embedded while the run is still being set up; when the SDK asks, the run waits for it no
longer than the allowance Main set. A text passes the input guardrail's redaction first, and one that cannot be
inspected is not embedded. Nothing here raises, keeps or logs a text, a vector or a score.
"""
import hashlib
import struct
from threading import Thread

from pylon.core.tools import log

from .input_guardrail import redact_span_text

EMBED_TIMEOUT_S = 1.5
RANK_TIMEOUT_S = 1.5
MAX_TEXTS_PER_CALL = 4


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def packed(vector) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)


def scores_of(result) -> dict:
    """``{reference: cosine}`` of one query's answer; None when Main had no scores for it, so the text is ranked by
    keywords."""
    scores = result.get("scores") if isinstance(result, dict) else None
    if not isinstance(scores, list) or not scores:
        return None
    return {pair[0]: pair[1] for pair in scores
            if isinstance(pair, (list, tuple)) and len(pair) == 2 and isinstance(pair[0], str)
            and isinstance(pair[1], (int, float)) and not isinstance(pair[1], bool)}


def request_text(user_input, supports_vision=True):
    """The request text the SDK ranks for this chat input: a text-only list of blocks is joined into the task with
    ". ", and a list that keeps an image stays a list whose text blocks are read joined with " ". A model without
    vision gets the list without its images, as the run prepares it."""
    if isinstance(user_input, str) or not isinstance(user_input, list):
        return user_input
    if not supports_vision:
        user_input = [block for block in user_input
                      if not (isinstance(block, dict) and block.get("type") == "image_url")]
    texts = [block["text"] if isinstance(block, dict) else block for block in user_input
             if isinstance(block, str) or (isinstance(block, dict) and block.get("type") == "text")]
    if len(texts) == len(user_input):
        return ". ".join(text or "" for text in texts)
    return " ".join(block.get("text") or "" for block in user_input
                    if isinstance(block, dict) and block.get("type") == "text")


class CapabilityRanker:
    """``ranker(texts) -> [{reference: cosine} | None, ...]``, one answer per text; never raises."""

    def __init__(self, ask, embed, *, wait_s, resumed=False):
        self._ask = ask
        self._embed = embed
        self._wait_s = wait_s
        self._resumed = resumed
        self._started = {}
        self.on_ranked = None

    # Shared by reference with whatever copies the run configuration; it never pickles.
    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        raise TypeError("CapabilityRanker must not be pickled")

    def __repr__(self):
        return "CapabilityRanker()"

    def _kept(self, hashes: list):
        """What Main kept for these hashes from an earlier run of the message; None when Main does not answer this
        run, so embedding would be paid for nothing."""
        results = self._ask([{"hash": each} for each in hashes])
        if results is None:
            return None
        return {result["hash"]: scores_of(result) for result in results
                if isinstance(result, dict) and scores_of(result) is not None}

    def _score(self, safe_texts: list) -> list:
        hashes = [text_hash(text) for text in safe_texts]
        known = self._kept(hashes) if self._resumed else {}
        if known is None:
            return [None] * len(hashes)
        missing = [position for position, each in enumerate(hashes) if each not in known]
        if missing:
            vectors = self._embed([safe_texts[position] for position in missing])
            results = self._ask([{"hash": hashes[position], "vector": packed(vector)}
                                 for position, vector in zip(missing, vectors)]) or []
            known.update((result.get("hash"), scores_of(result)) for result in results if isinstance(result, dict))
        return [known.get(each) for each in hashes]

    def _run(self, safe_texts: list, holder: list) -> None:
        try:
            holder.extend(self._score(safe_texts))
        except Exception as exc:  # pylint: disable=W0718
            log.warning("[Capabilities] No similarity scores for %d text(s) (%s)", len(safe_texts), type(exc).__name__)

    def start(self, user_input, supports_vision=True) -> None:
        """Begin scoring the user's request now, so the answer is there when the SDK asks for it."""
        text = request_text(user_input, supports_vision)
        safe = redact_span_text(text) if isinstance(text, str) and text.strip() else None
        if safe is None or text in self._started:
            return
        holder = []
        thread = Thread(target=self._run, args=([safe], holder), daemon=True)
        self._started[text] = (thread, holder)
        thread.start()

    def _answered(self, thread, holder, count: int, timeout_s: float) -> list:
        thread.join(timeout_s)
        if thread.is_alive():
            log.info("[Capabilities] Ranking %d text(s) by keywords: no similarity scores within %.1f s", count, timeout_s)
            return [None] * count
        return list(holder) if len(holder) == count else [None] * count

    def __call__(self, texts) -> list:
        texts = list(texts)[:MAX_TEXTS_PER_CALL] if isinstance(texts, (list, tuple)) else []
        answers = {}
        for text in texts:
            if text in self._started:
                answers[text] = self._answered(*self._started[text], 1, self._wait_s)[0]
        safe = {text: redact_span_text(text) for text in texts if text not in answers and isinstance(text, str)}
        fresh = [text for text, redacted in safe.items() if redacted]
        if fresh:
            holder = []
            thread = Thread(target=self._run, args=([safe[text] for text in fresh], holder), daemon=True)
            thread.start()
            # How long the run waits, not a cap on each step: scores later than this are dropped for keywords.
            # A resumed run first asks for the scores Main kept
            budget = EMBED_TIMEOUT_S + RANK_TIMEOUT_S * (2 if self._resumed else 1)
            answers.update(zip(fresh, self._answered(thread, holder, len(fresh), budget)))
        ranked = [answers.get(text) for text in texts]
        self._report(ranked)
        return ranked

    def _report(self, ranked: list) -> None:
        """Tell the run's usage recorder how many texts were scored and how many fell back to keywords."""
        if not ranked or not callable(self.on_ranked):
            return
        scored = sum(answer is not None for answer in ranked)
        try:
            self.on_ranked(scored, len(ranked) - scored)
        except Exception as exc:  # pylint: disable=W0718
            log.debug("usage: ranking capture failed: %s", type(exc).__name__)


def query_embedder(client, model: str):
    """Embeds texts with the project's model, once, with no retry: a slow or failing call means keywords."""
    embeddings = client.get_embeddings(
        model, request_timeout=EMBED_TIMEOUT_S, max_retries=0, check_embedding_ctx_length=False,
    )
    return embeddings.embed_documents
