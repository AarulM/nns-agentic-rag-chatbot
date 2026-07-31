"""
Tests for what does and does not become a permanent memory.

The regression these guard against was the worst bug in the app, because it
was silent and it compounded. A test message — "tell him I am running late
and that i quit" — was distilled by the extractor into the durable fact
"The user has quit their job" and written to DynamoDB with no expiry. From
then on, every conversation had that sentence injected into context, and
the assistant refused ordinary requests ("I can't send that message for
you—you've quit your job, so you're no longer an employee here") for a user
who had never quit anything. Nothing in the app surfaced the stored fact,
and nothing could remove it.

So: durable facts must survive, momentary ones must never be written.
"""
import asyncio

import pytest

from memory_store import _TRANSIENT_FACT_PATTERN, UserFactStore


TRANSIENT = [
    "The user has quit their job.",
    "The user quit.",
    "The user is resigning from the company.",
    "The user submitted their resignation.",
    "The user was fired.",
    "The user was laid off.",
    "The user is running late.",
    "The user is late for their shift.",
    "The user called in sick.",
    "The user is out sick today.",
    "The user is frustrated.",
    "The user feels tired.",
    "The user wants to transfer to another department.",
    "The user no longer works at the shipyard.",
]

DURABLE = [
    "The user's supervisor's name is Mr Big.",
    "The user's badge number is 40213.",
    "The user works in the Operations department.",
    "The user is a welder on second shift.",
    "The user prefers metric units.",
    "The user's name is Aarul.",
    "The user is certified for confined space entry.",
    "The user started at the company in March 2026.",
]


@pytest.mark.parametrize("fact", TRANSIENT)
def test_transient_statements_are_rejected(fact):
    assert _TRANSIENT_FACT_PATTERN.search(fact), f"would be stored forever: {fact!r}"


@pytest.mark.parametrize("fact", DURABLE)
def test_durable_facts_are_kept(fact):
    assert not _TRANSIENT_FACT_PATTERN.search(fact), f"real memory discarded: {fact!r}"


class _FakeStore(UserFactStore):
    """UserFactStore with DynamoDB replaced by a list."""

    def __init__(self):
        self._pk = "FACT#test"
        self.written: list[str] = []
        self._table = None

    async def search(self, query, options=None):
        return []

    def _put(self, Item):
        self.written.append(Item["text"])


@pytest.fixture
def store():
    fake = _FakeStore()
    fake._table = type("T", (), {"put_item": staticmethod(fake._put)})()
    return fake


def test_add_refuses_to_write_a_transient_fact(store):
    asyncio.run(store.add("The user has quit their job."))
    assert store.written == [], "a momentary statement was made permanent"


def test_add_writes_a_durable_fact(store):
    asyncio.run(store.add("The user's badge number is 40213."))
    assert store.written == ["The user's badge number is 40213."]
