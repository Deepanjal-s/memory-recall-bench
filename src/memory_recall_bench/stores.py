"""What must a chat memory store, and what should it write into the prompt?

The runner gives every adapter the full messages. A *store* is a function that returns two texts for every message:
the one that is stored and searched, and the one that goes into the prompt (mostly the same). :func:`apply_store`
returns the conversation as such a memory holds it, so adapters, budgets and the strict replay need no change::

    user_only = [apply_store(c, first_words(None, 0)) for c in convs]
    run([lambda: RecentPlusBM25(recent_share=0)], user_only, budgets=[1000, 4000])

A shortened message is evidence only if the answer is still in the text for the prompt (:func:`still_there`).
:class:`UserFirst` fills the prompt with the user's messages before the replies.
"""
from __future__ import annotations

import re
from dataclasses import replace
from itertools import groupby, islice
from typing import Callable, Iterable, Sequence

from .adapters import RecentPlusBM25
from .summaries import session_of
from .types import Conversation, Message, TokenCounter, approx_tokens

Store = Callable[[Sequence[Message]], Iterable[tuple[str, str]]]

_WORD = re.compile(r"[^\W_]+")
# The word list of threadrecall's own measurement (eval/what_to_store.mjs), so that both count the same messages.
_NOT_CONTENT = frozenset(
    """a an the of to in on at for and or but is are was were be been i my me you your it its that this with as by from
    do does did have has had what which who when where how why can could would will about there their they we our he she
    his her not no so if any some""".split()
)


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def still_there(full: str, kept: str, answer: str) -> bool:
    """Are at least 80% of the answer's content words that the full message has also in the kept text?
    If the message has none of them (a question that counts or compares), 90% of its text must be kept."""
    needed = (_words(answer) - _NOT_CONTENT) & _words(full)
    if not needed:
        return len(kept) >= 0.9 * len(full)
    return len(needed & _words(kept)) >= 0.8 * len(needed)


def _head(text: str, limit: int | None) -> str:
    if limit is None:
        return text
    words = list(islice(re.finditer(r"\S+", text), limit + 1))
    return text if len(words) <= limit else text[:words[limit - 1].end()] if limit else ""


def first_words(user: int | None, reply: int | None) -> Store:
    """Keep the first words of every message. ``None`` keeps all of them and 0 does not store the message."""
    def store(messages: Sequence[Message]) -> list[tuple[str, str]]:
        return [(_head(m.content, user if m.role == "user" else reply),) * 2 for m in messages]
    return store


def threadrecall_rule(messages: Sequence[Message]) -> list[tuple[str, str]]:
    """The storing rule of threadrecall, an optional library: the user's messages in full, replies as an outline.
    Rare words of the part that is left out are stored for the search and never go into the prompt."""
    from threadrecall.sift import sift

    chats = [list(chat) for _, chat in groupby(messages, lambda m: session_of(m.id))]
    decisions = sift([[(m.role, m.content) for m in chat] for chat in chats])
    return [(" ".join((d.kept, *d.keywords)), d.kept) for chat in decisions for d in chat]


def shorten_replies_in_prompt(store: Store) -> Store:
    """Store and search every message in full. Only the replies in the prompt are shortened as ``store`` does it."""
    def everything(messages: Sequence[Message]) -> list[tuple[str, str]]:
        return [(m.content, m.content if m.role == "user" else prompt)
                for m, (_, prompt) in zip(messages, store(messages), strict=True)]
    return everything


def apply_store(conv: Conversation, store: Store, strict: bool = False,
                count_tokens: TokenCounter = approx_tokens) -> Conversation:
    """The conversation as a memory with this store holds it. ``content`` is what the search sees and ``tokens`` is
    the size in the prompt. With ``strict``, only messages that go into the prompt in full count as evidence."""
    messages, evidence = [], set()
    for m, (stored, prompt) in zip(conv.messages, store(conv.messages), strict=True):
        if m.content and not stored:
            continue
        same = prompt == m.content
        messages.append(Message(m.id, m.role, stored, m.tokens if same else count_tokens(prompt) if prompt else 0))
        whole = m.content in prompt  # a store can add text, for example the question that a short answer belongs to
        if m.id in conv.evidence_ids and (whole or not strict and still_there(m.content, prompt, conv.answer)):
            evidence.add(m.id)
    return replace(conv, messages=messages, evidence_ids=frozenset(evidence),
                   evidence_groups=tuple(group & evidence for group in conv.evidence_groups))


class UserFirst(RecentPlusBM25):
    """The best exchange, then the user's messages, then the replies, each from the best match to the weakest.

    This is how threadrecall fills a prompt: the user's messages are short, and one long reply can push many of them
    out. The reply of the best exchange comes first only if it needs at most a third of the budget. One difference:
    threadrecall also cuts a best match that is too long, here a message goes in as a whole or not at all."""

    name = "user-first+bm25"

    def __init__(self) -> None:
        super().__init__(recent_share=0)

    def context(self, query: str) -> list[str]:
        place, exchanges = {m.id: i for i, m in enumerate(self.messages)}, []
        for m in self.rank(query, self.messages):
            i = place[m.id] + (1 if m.role == "user" else -1)
            partner = [p for p in self.messages[max(i, 0):i + 1] if {p.role, m.role} == {"user", "assistant"}]
            exchanges.append(sorted([m, *partner], key=_is_reply))
        best = (exchanges or [[]])[0]
        first = [m for m in best if m.role == "user" or m.tokens <= self.budget / 3] or best
        rest = sorted((m for exchange in exchanges for m in exchange), key=_is_reply)
        return self._fill(list(dict.fromkeys([*first, *rest])), [], 0)


def _is_reply(m: Message) -> bool:
    return m.role != "user"
