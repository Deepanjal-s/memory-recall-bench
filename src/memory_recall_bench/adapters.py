"""Reference memory strategies, implemented as streaming adapters.

They double as baselines: run your own adapter next to them to see where it sits.
"""
from __future__ import annotations

import random
from typing import Sequence

from .bm25 import BM25, tokenize
from .types import Message


class FIFO:
    """Keep the most recent messages that fit the budget."""

    name = "fifo"

    def reset(self, budget_tokens: int) -> None:
        self.budget = budget_tokens
        self.messages: list[Message] = []

    def add(self, message: Message) -> None:
        self.messages.append(message)

    def context(self, query: str) -> Sequence[str]:
        kept, used = [], 0
        for m in reversed(self.messages):
            if used + m.tokens > self.budget:
                break
            kept.append(m.id)
            used += m.tokens
        return kept


class FlushToArchive:
    """A dependency-free port of llama_index ``Memory``'s queue ("waterfall") logic,
    without memory blocks (flushed messages leave the context).

    Mirrors ``Memory._manage_queue`` in llama-index-core 0.14.x: when the active
    history exceeds ``ratio * budget``, oldest messages are flushed in chunks of at
    least ``flush_size`` tokens; at least one message is always kept; the remaining
    history must start with a user message; and if that would leave nothing, the last
    complete user turn is restored. ``tests/test_llamaindex.py`` checks that this
    produces exactly the same context as the real library. One difference: when the
    active history exceeds the full benchmark budget (possible because the queue limit is
    ``ratio * budget`` and at least one complete user turn is kept), scoring gets the
    newest suffix that fits instead of an over-budget context.

    ``flush_size=None`` reproduces ``Memory.from_defaults``: 3000 tokens, or
    ``int(0.7 * budget)`` when 3000 exceeds the budget. ``flush_fraction=0.1`` instead
    scales the flush size to 10% of the history limit.
    """

    def __init__(self, flush_size: int | None = None, flush_fraction: float | None = None, ratio: float = 0.7):
        self.flush_size, self.flush_fraction, self.ratio = flush_size, flush_fraction, ratio
        self.name = "flush" if flush_fraction is None else f"flush-{int(flush_fraction * 100)}pct"

    def reset(self, budget_tokens: int) -> None:
        self.budget = budget_tokens
        self.limit = budget_tokens * self.ratio
        if self.flush_fraction is not None:
            size = max(1, int(self.limit * self.flush_fraction))
        else:
            size = self.flush_size if self.flush_size is not None else 3000
            if size > budget_tokens:  # same rule as Memory.from_defaults
                size = int(budget_tokens * 0.7)
        self._flush = size
        self.active: list[Message] = []
        self.used = 0
        self.fill_trace: list[int] = []

    def add(self, message: Message) -> None:
        self.active.append(message)
        self._manage_queue()
        self.used = sum(m.tokens for m in self.active)
        self.fill_trace.append(self.used)

    def _manage_queue(self) -> None:
        queue = self.active
        tokens = sum(m.tokens for m in queue)
        if tokens <= self.limit:
            return
        rev = queue[::-1]  # newest first; pop() takes the oldest
        to_remove = tokens - self.limit
        archived = 0  # the library archives the N *oldest* stored rows each round
        while to_remove > 0:
            if len(rev) <= 1:
                break
            flushed: list[Message] = []
            flushed_tokens = 0
            while flushed_tokens < self._flush and rev and len(rev) > 1:
                m = rev.pop()
                flushed.append(m)
                flushed_tokens += m.tokens
            if not rev and flushed:
                rev.append(flushed.pop())
            chrono = rev[::-1]
            if chrono:
                while chrono and chrono[0].role != "user" and len(rev) > 1:
                    flushed.append(rev.pop())
                    chrono = rev[::-1]
                if (not rev or (len(rev) == 1 and rev[0].role != "user")) and flushed:
                    if rev and rev[0].role != "user":
                        flushed.append(rev.pop(0))
                    start = next((i for i in range(len(flushed) - 1, -1, -1) if flushed[i].role == "user"), -1)
                    if start >= 0:
                        turn = flushed[start:]
                        flushed = flushed[:start]
                        rev = turn[::-1] + rev
            archived += len(flushed)
            to_remove = sum(m.tokens for m in rev) - self.limit
            if not flushed:
                break
        self.active = queue[archived:]

    def context(self, query: str) -> Sequence[str]:
        used = 0
        for i in range(len(self.active) - 1, -1, -1):
            used += self.active[i].tokens
            if used > self.budget:
                return [m.id for m in self.active[i + 1:]]
        return [m.id for m in self.active]


_EXCHANGE = ("user", "assistant")


class _RecentPlusArchive:
    """Shared logic: a recent FIFO window plus a selection from the older archive."""

    def __init__(self, recent_share: float = 0.5):
        if not 0 <= recent_share <= 1:
            raise ValueError("recent_share must be between 0 and 1")
        self.recent_share = recent_share

    def reset(self, budget_tokens: int) -> None:
        self.budget = budget_tokens
        self.messages: list[Message] = []

    def add(self, message: Message) -> None:
        self.messages.append(message)

    def _split(self) -> tuple[list[Message], list[Message], int]:
        window, used = [], 0
        for m in reversed(self.messages):
            if used + m.tokens > self.budget * self.recent_share:
                break
            window.append(m)
            used += m.tokens
        recent_ids = {m.id for m in window}
        archive = [m for m in self.messages if m.id not in recent_ids]
        return window, archive, used

    def _fill(self, ranked: list[Message], window: list[Message], used: int,
              max_hits: int | None = None) -> list[str]:
        kept = [m.id for m in window]
        for m in ranked:
            if used + m.tokens <= self.budget:
                kept.append(m.id)
                used += m.tokens
                if max_hits is not None and len(kept) - len(window) == max_hits:
                    break
        return kept

    def _fill_pairs(self, ranked: list[Message], window: list[Message], used: int,
                    max_hits: int | None = None, *,
                    skipped: list[tuple[str, list[str], bool]] | None = None) -> list[str]:
        """Like _fill, but each hit brings its reply partner (user -> next message,
        assistant -> previous) so retrieved exchanges stay readable. Groups that don't
        fit are skipped. The optional trace records the hit, its omitted group
        members, and whether earlier ranked hits used the space it needed."""
        position = {m.id: i for i, m in enumerate(self.messages)}
        kept = [m.id for m in window]
        kept_set = set(kept)
        archive_budget = self.budget - used
        hits = 0
        for m in ranked:
            group = [m]
            i = position[m.id] + (1 if m.role == "user" else -1)
            # the partner is the other side of a user/assistant exchange; a same-role neighbour is
            # the edge of another session, not a reply, and system/tool messages are never partners.
            # Message has no session field, so a user turn ending one session can still pair with an
            # assistant turn opening the next: 4 of 236,184 LongMemEval_s messages, none evidence,
            # recall unchanged at 2k/4k/8k (measured 2026-11-30)
            if (m.role in _EXCHANGE and 0 <= i < len(self.messages)
                    and self.messages[i].role in _EXCHANGE and self.messages[i].role != m.role):
                group.append(self.messages[i])
            new = [g for g in group if g.id not in kept_set]
            cost = sum(g.tokens for g in new)
            if not new:
                continue
            cap_reached = hits == max_hits
            if cap_reached or used + cost > self.budget:
                if skipped is not None:
                    displaced = not cap_reached and cost <= archive_budget
                    skipped.append((m.id, [g.id for g in new], displaced))
                continue
            for g in new:
                kept.append(g.id)
                kept_set.add(g.id)
            used += cost
            hits += 1
            if hits == max_hits and skipped is None:
                break
        return kept


class RankedRetriever(_RecentPlusArchive):
    """Base for retrieval strategies: a recent window plus the archive ranked by
    :meth:`rank`. Subclass and implement ``rank(query, archive) -> list[Message]``
    (best first; omit messages you would never retrieve)."""

    name = "ranked"

    def __init__(self, recent_share: float = 0.5, pair: bool = True, max_hits: int | None = None):
        super().__init__(recent_share)
        if max_hits is not None and (isinstance(max_hits, bool) or not isinstance(max_hits, int) or max_hits < 1):
            raise ValueError("max_hits must be a positive integer")
        self.pair = pair
        self.max_hits = max_hits

    def rank(self, query: str, archive: list[Message]) -> list[Message]:  # pragma: no cover
        raise NotImplementedError

    def context(self, query: str) -> Sequence[str]:
        window, archive, used = self._split()
        if not archive:
            return [m.id for m in window]
        ranked = self.rank(query, archive)
        fill = self._fill_pairs if self.pair else self._fill
        return fill(ranked, window, used, self.max_hits)


class RecentPlusBM25(RankedRetriever):
    """Recent window + archived messages ranked by BM25 against the query."""

    name = "recent+bm25"

    def rank(self, query: str, archive: list[Message]) -> list[Message]:
        scores = BM25([tokenize(m.content) for m in archive]).scores(tokenize(query))
        return [m for s, m in sorted(zip(scores, archive), key=lambda x: -x[0]) if s > 0]


class RecentPlusRandom(_RecentPlusArchive):
    """Control: same budget split as RecentPlusBM25 but random archive selection.
    If your retriever doesn't beat this, its gain comes from budget, not retrieval."""

    name = "recent+random"

    def __init__(self, recent_share: float = 0.5, seed: int = 0):
        super().__init__(recent_share)
        self.seed = seed

    def context(self, query: str) -> Sequence[str]:
        window, archive, used = self._split()
        rng = random.Random(f"{self.seed}:{query}")  # stable across processes
        shuffled = archive[:]
        rng.shuffle(shuffled)
        return self._fill(shuffled, window, used)


def _llamaindex():
    from .integrations.llamaindex import LlamaIndexMemory  # needs the [llamaindex] extra
    return LlamaIndexMemory()


def _mem0(**kwargs):
    from .integrations.mem0 import Mem0Retriever  # needs the [mem0] extra
    return Mem0Retriever(**kwargs)


BUILTIN = {
    "fifo": FIFO,
    "flush": FlushToArchive,
    "flush-10pct": lambda: FlushToArchive(flush_fraction=0.1),
    "recent+bm25": RecentPlusBM25,
    "recent+random": RecentPlusRandom,
    "llamaindex": _llamaindex,
    "mem0": _mem0,
}
