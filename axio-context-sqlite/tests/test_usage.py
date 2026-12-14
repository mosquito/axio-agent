from __future__ import annotations

import asyncio
from pathlib import Path

import aiosqlite
import pytest
from axio import ContextUsage, Message, TextBlock, Usage

from axio_context_sqlite import SQLiteContextStore, connect


async def test_upgrade_preserves_unattributed_totals(tmp_path: Path) -> None:
    path = tmp_path / "legacy.db"
    async with aiosqlite.connect(path) as old:
        await old.execute("CREATE TABLE axio_context_tokens(session_id, project, input_tokens, output_tokens)")
        await old.execute("INSERT INTO axio_context_tokens VALUES ('s', 'p', 100, 30)")
        await old.commit()
    for _ in range(2):
        conn = await connect(path)
        try:
            store = SQLiteContextStore(conn, "s", "p")
            assert await store.get_usage() == Usage(100, 30)
            assert (await store.get_usage_by_model())["", ""].estimated_cost is None
        finally:
            await conn.close()


async def test_usage_survives_reopen_fork_and_clear(tmp_path: Path) -> None:
    path = tmp_path / "history.db"
    counts = Usage(40, 20, cache_read_tokens=30, cache_write_tokens=5, reasoning_tokens=10)
    conn = await connect(path)
    try:
        store = SQLiteContextStore(conn, "s", "p")
        await store.append(Message("user"))
        await asyncio.gather(*(store.add_usage(counts, provider="x", model="a", cost=0.01) for _ in range(3)))
        await store.add_usage(counts, provider="y", model="a", cost=0.02)
        assert await SQLiteContextStore(conn, "s", "other").get_usage() == Usage(0, 0)
    finally:
        await conn.close()
    conn = await connect(path)
    try:
        store = SQLiteContextStore(conn, "s", "p")
        (info,) = await store.list_sessions()
        assert info.message_count == 1
        assert info.estimated_cost == pytest.approx(0.05)
        assert (info.cache_read_tokens, info.cache_write_tokens, info.reasoning_tokens) == (120, 20, 40)
        child = await store.fork()
        assert await child.get_usage_by_model() == await store.get_usage_by_model()
        await child.clear()
        assert await child.get_usage_by_model() == {}
        assert await store.get_context_tokens() == (160, 80)
        await store.add_usage(counts, provider="x", model="a")
        assert (await store.list_sessions())[0].estimated_cost is None
        await store.add_usage(counts, provider="x", model="a", cost=0.03)
        rows = await store.get_usage_by_model()
        assert rows["x", "a"].partial_cost == pytest.approx(0.06)
        await store.replace_usage(rows)
        assert await store.get_usage_by_model() == rows
        await store.set_usage(counts)
        assert await store.get_usage() == counts
    finally:
        await conn.close()


async def test_restore_context_after_an_unreported_message(tmp_path: Path) -> None:
    path = tmp_path / "context.db"
    conn = await connect(path)
    try:
        store = SQLiteContextStore(conn, "s", "p")
        await store.set_context_usage(
            ContextUsage(Usage(100, 8, cache_read_tokens=60), model="a", context_window=200, response_id="r")
        )
        await store.append(Message("assistant", [TextBlock("already counted")]))
        await store.append(Message("user", [TextBlock("12345678")]))
    finally:
        await conn.close()
    conn = await connect(path)
    try:
        store = SQLiteContextStore(conn, "s", "p")
        state = await store.get_context_usage()
        assert state.used_tokens == 110 and state.remaining_tokens == 90
        assert state.response_id == "r" and state.model == "a"
        assert state.last_usage and state.last_usage.cache_read_tokens == 60
        assert await SQLiteContextStore(conn, "s", "other").get_context_usage() == ContextUsage()
        child = await store.fork()
        assert await child.get_context_usage() == state
        await child.clear()
        assert await child.get_context_usage() == ContextUsage()
        assert await store.get_context_usage() == state
    finally:
        await conn.close()
