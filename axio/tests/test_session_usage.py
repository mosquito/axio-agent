from __future__ import annotations

import math

import pytest

from axio import Agent, IterationStart, MemoryContextStore, Usage
from axio.compaction import AutoCompactStore
from axio.messages import Message
from axio.models import ModelRegistry, ModelSpec
from axio.testing import StubTransport, make_text_response
from axio.usage import format_usage, total_usage

COUNTS = Usage(100, 30, cache_read_tokens=60, cache_write_tokens=10, reasoning_tokens=20)
MODEL = ModelSpec("served", input_cost=2, output_cost=5, cache_read_cost=0.5, cache_write_cost=3)


def test_rates_only_apply_to_tokens_in_their_slice() -> None:
    assert MODEL.estimate_cost(COUNTS) == pytest.approx((30 * 2 + 60 * 0.5 + 10 * 3 + 30 * 5) / 1e6)
    assert ModelSpec("unknown").estimate_cost(COUNTS) is None
    assert ModelSpec("free", cache_read_cost=0, cache_write_cost=0).estimate_cost(COUNTS) == 0
    assert ModelSpec("plain", input_cost=1).estimate_cost(Usage(1, 0)) == 1e-6
    assert ModelSpec("plan", input_cost=math.nan).estimate_cost(Usage(1, 0)) is None


async def test_usage_tracks_the_served_model_across_runs_and_forks() -> None:
    class Transport(StubTransport):
        name = "fixture"
        model = ModelSpec("requested", input_cost=100)
        models = ModelRegistry([model, MODEL])

    transport = Transport(
        [
            [IterationStart(0, model=name), *make_text_response(usage=COUNTS)]
            for name in ("served", "served", "unlisted")
        ]
    )
    agent = Agent(system="", transport=transport)
    store = MemoryContextStore()
    await agent.run("one", store)
    await agent.run("two", store)
    child = await store.fork()
    await agent.run("three", child)
    rows = await child.get_usage_by_model()
    assert rows["fixture", "served"].usage == COUNTS + COUNTS
    assert rows["fixture", "served"].estimated_cost == pytest.approx(0.00054)
    assert rows["fixture", "unlisted"].estimated_cost is None
    assert total_usage(rows).estimated_cost is None
    assert "180 cached (60.0%)" in format_usage(rows)
    assert await store.get_usage() == COUNTS + COUNTS
    assert (await store.list_sessions())[0].cache_write_tokens == 20
    await child.clear()
    assert await child.get_usage_by_model() == {}


async def test_compaction_charges_summary_once_and_includes_cached_input() -> None:
    inner = MemoryContextStore([Message("user") for _ in range(6)])
    transport = StubTransport([[IterationStart(0, model="summary"), *make_text_response(usage=COUNTS)]])
    store = AutoCompactStore(inner, transport, keep_recent=2, max_tokens=50)
    await store.add_usage(COUNTS, provider="demo", model="chat", cost=0.01)
    rows = await store.get_usage_by_model()
    assert rows["StubTransport", "summary"].usage == COUNTS
    assert rows["demo", "chat"].estimated_cost == 0.01
    assert await store.get_usage() == COUNTS + COUNTS
    assert len(await inner.get_history()) == 4


async def test_transport_without_a_model_registry_keeps_counts() -> None:
    class Transport(StubTransport):
        models = ["served"]

    transport = Transport([[IterationStart(0, model="served"), *make_text_response(usage=COUNTS)]])
    store = MemoryContextStore()
    await Agent(system="", transport=transport).run("one", store)
    row = (await store.get_usage_by_model())["Transport", "served"]
    assert row.usage == COUNTS
    assert row.estimated_cost is None
