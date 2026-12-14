from __future__ import annotations

import math

import pytest

from axio import Agent, ContextUsage, IterationStart, MemoryContextStore, TextBlock, ToolResultBlock, Usage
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
    free = ModelSpec("free", input_cost=0, output_cost=0, cache_read_cost=0, cache_write_cost=0)
    assert free.estimate_cost(COUNTS) == 0
    assert ModelSpec("custom").estimate_cost(Usage(100, 2)) is None
    assert ModelSpec("plain", input_cost=1).estimate_cost(Usage(1, 0)) == 1e-6
    assert ModelSpec("plan", input_cost=math.nan).estimate_cost(Usage(1, 0)) is None


async def test_usage_tracks_the_served_model_across_runs_and_forks() -> None:
    class Transport(StubTransport):
        name = "fixture"
        model = ModelSpec("requested", input_cost=100)
        models = ModelRegistry([model, MODEL])

    transport = Transport(
        [
            [IterationStart(0, id="r", model=name), *make_text_response(usage=COUNTS)]
            for name in ("served", "served", "unlisted")
        ]
    )
    agent = Agent(system="", transport=transport)
    store = MemoryContextStore()
    await agent.run("one", store)
    await agent.run("two", store)
    state = await store.get_context_usage()
    assert state.last_usage == COUNTS
    assert (state.model, state.requested_model, state.response_id) == ("served", "requested", "r")
    assert state.remaining_tokens == MODEL.context_window - 130
    child = await store.fork()
    assert await child.get_context_usage() == state
    await agent.run("three", child)
    rows = await child.get_usage_by_model()
    assert rows["fixture", "served"].usage == COUNTS + COUNTS
    assert rows["fixture", "served"].estimated_cost == pytest.approx(0.00054)
    assert rows["fixture", "unlisted"].estimated_cost is None
    assert total_usage(rows).estimated_cost is None
    assert total_usage(rows).partial_cost == pytest.approx(0.00054)
    assert "$0.000540 (partial)" in format_usage(rows)
    assert "180 cached (60.0%)" in format_usage(rows)
    assert await store.get_usage() == COUNTS + COUNTS
    assert (await store.list_sessions())[0].cache_write_tokens == 20
    await child.clear()
    assert await child.get_usage_by_model() == {}
    assert await child.get_context_usage() == ContextUsage()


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


async def test_tool_result_can_trigger_compaction_before_the_next_request() -> None:
    inner = MemoryContextStore([Message("user") for _ in range(6)])
    transport = StubTransport([make_text_response("summary", usage=Usage(4, 1))])
    store = AutoCompactStore(inner, transport, keep_recent=2, max_tokens=150)
    await store.set_context_usage(ContextUsage(last_usage=COUNTS))
    await store.add_usage(COUNTS)
    await store.append(Message("assistant", [TextBlock("already counted")]))
    assert (await store.get_context_usage()).used_tokens == 130
    await store.append(Message("user", [ToolResultBlock("tool", "x" * 100)]))
    assert len(await store.get_history()) == 4
    assert (await store.get_context_usage()).last_usage is None
    assert await store.get_usage() == COUNTS + Usage(4, 1)


def test_model_budget_and_explicit_overrides() -> None:
    class Transport(StubTransport):
        model = ModelSpec("a", context_window=1000, effective_context_window_percent=80, auto_compact_token_limit=500)

    transport = Transport([])
    assert ModelSpec.from_dict(transport.model.to_dict()) == transport.model
    store = AutoCompactStore(MemoryContextStore(), transport)
    assert store._max_tokens == 500
    assert AutoCompactStore(MemoryContextStore(), transport, threshold=0.5)._max_tokens == 400
    assert AutoCompactStore(MemoryContextStore(), transport, max_tokens=300)._max_tokens == 300
    transport.model = ModelSpec("b", context_window=2000)
    assert store._max_tokens == 1500


def test_unknown_prices_sort_after_known_prices() -> None:
    registry = ModelRegistry([ModelSpec("unknown"), MODEL, ModelSpec("free", input_cost=0)])
    assert registry.by_cost().ids() == ["free", "served", "unknown"]
    assert registry.by_cost(desc=True).ids() == ["served", "free", "unknown"]
