"""SQLiteContextStore: persistent conversation storage backed by SQLite."""

from __future__ import annotations

import asyncio
import base64
import gzip
import json
from dataclasses import asdict, astuple
from pathlib import Path
from uuid import uuid4

import aiosqlite
from axio.context import SessionInfo, UsageStore
from axio.messages import Message
from axio.types import Usage
from axio.usage import ContextUsage, ModelUsage, UsageByModel

# Compress content payloads above this size (bytes of UTF-8 JSON).
COMPRESS_THRESHOLD = 512


def compress_payload(data: str) -> str:
    raw = data.encode()
    if len(raw) < COMPRESS_THRESHOLD:
        return "plain:" + data
    return "gzip:" + base64.b64encode(gzip.compress(raw, compresslevel=6)).decode()


def decompress_payload(data: str) -> str:
    if data.startswith("gzip:"):
        return gzip.decompress(base64.b64decode(data[5:])).decode()
    if data.startswith("plain:"):
        return data[6:]
    # raw JSON
    return data


async def connect(db_path: str | Path) -> aiosqlite.Connection:
    """Open (or create) a SQLite database and initialise the schema.

    The caller is responsible for closing the returned connection.
    """
    path = Path(db_path)
    await asyncio.to_thread(path.parent.mkdir, parents=True, exist_ok=True)
    conn = await aiosqlite.connect(str(path))
    await conn.create_function("compress_payload", 1, compress_payload, deterministic=True)
    await conn.create_function("decompress_payload", 1, decompress_payload, deterministic=True)
    await conn.execute("PRAGMA journal_mode=WAL")
    await conn.execute("PRAGMA busy_timeout=5000")
    await conn.execute("PRAGMA synchronous=NORMAL")
    await conn.execute(
        "CREATE TABLE IF NOT EXISTS axio_context_messages ("
        "  id INTEGER PRIMARY KEY AUTOINCREMENT,"
        "  session_id TEXT NOT NULL,"
        "  project TEXT NOT NULL,"
        "  position INTEGER NOT NULL,"
        "  role TEXT NOT NULL,"
        "  content TEXT NOT NULL,"
        "  created_at TEXT NOT NULL DEFAULT (datetime('now')),"
        "  UNIQUE(session_id, position)"
        ")"
    )
    await conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_axio_context_messages_session ON axio_context_messages(session_id)"
    )
    await conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_axio_context_messages_project ON axio_context_messages(project)"
    )
    try:
        await conn.execute("BEGIN IMMEDIATE")
        await conn.execute(
            "CREATE TABLE IF NOT EXISTS axio_context_usage ("
            "session_id TEXT NOT NULL, project TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL, "
            "input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL, "
            "cache_read_tokens INTEGER NOT NULL, cache_write_tokens INTEGER NOT NULL, "
            "reasoning_tokens INTEGER NOT NULL, "
            "estimated_cost REAL, PRIMARY KEY(session_id, project, provider, model))"
        )
        async with conn.execute("PRAGMA table_info(axio_context_usage)") as cursor:
            if "partial_cost" not in {row[1] for row in await cursor.fetchall()}:
                await conn.execute("ALTER TABLE axio_context_usage ADD COLUMN partial_cost REAL NOT NULL DEFAULT 0")
        await conn.execute(
            "CREATE TABLE IF NOT EXISTS axio_context_state ("
            "session_id TEXT NOT NULL, project TEXT NOT NULL, state TEXT, pending INTEGER NOT NULL, "
            "PRIMARY KEY(session_id, project))"
        )
        query = "SELECT 1 FROM sqlite_master WHERE type='table' AND name='axio_context_tokens'"
        async with conn.execute(query) as cur:
            legacy = await cur.fetchone()
        if legacy:
            await conn.execute(
                "INSERT INTO axio_context_usage "
                "SELECT session_id, project, '', '', input_tokens, output_tokens, 0, 0, 0, NULL, 0 "
                "FROM axio_context_tokens"
            )
            await conn.execute("DROP TABLE axio_context_tokens")
        await conn.commit()
    except BaseException:
        await conn.rollback()
        await conn.close()
        raise
    return conn


def _extract_preview(content_json: str, max_len: int = 80) -> str:
    """Extract text preview from serialized content JSON."""
    try:
        blocks = json.loads(content_json)
        for b in blocks:
            if b.get("type") == "text":
                text: str = b["text"]
                return text[:max_len] + ("..." if len(text) > max_len else "")
    except (json.JSONDecodeError, KeyError):
        pass
    return "(no preview)"


class SQLiteContextStore(UsageStore):
    """Persistent conversation storage backed by SQLite.

    The caller owns the connection and is responsible for closing it.
    Use :func:`connect` to open a properly initialized connection.
    """

    def __init__(
        self,
        conn: aiosqlite.Connection,
        session_id: str,
        project: str | None = None,
        db_name: str = "axio_context",
    ) -> None:
        self._conn = conn
        self._db_name = db_name
        self._session_id = session_id
        self._project = project or str(Path.cwd().resolve())

    @property
    def session_id(self) -> str:
        return self._session_id

    async def append(self, message: Message) -> None:
        content_json = json.dumps(message.to_dict()["content"])
        await self._conn.execute(
            "INSERT INTO axio_context_messages (session_id, project, position, role, content)"
            "VALUES (?, ?, (SELECT COUNT(*) FROM axio_context_messages WHERE session_id = ?), ?, compress_payload(?))",
            (self._session_id, self._project, self._session_id, message.role, content_json),
        )
        pending = ContextUsage().with_message(message).estimated_tokens
        if pending:
            await self._conn.execute(
                "INSERT INTO axio_context_state VALUES (?, ?, NULL, ?) "
                "ON CONFLICT(session_id, project) DO UPDATE SET pending = pending + excluded.pending "
                "WHERE state IS NULL OR ? != 'assistant'",
                (self._session_id, self._project, pending, message.role),
            )
        await self._conn.commit()

    async def get_context_usage(self) -> ContextUsage:
        async with self._conn.execute(
            "SELECT state, pending FROM axio_context_state WHERE session_id = ? AND project = ?",
            (self._session_id, self._project),
        ) as cursor:
            row = await cursor.fetchone()
        if row is None:
            return ContextUsage()
        if row[0] is None:
            return ContextUsage(estimated_tokens=row[1])
        data = json.loads(row[0])
        data["estimated_tokens"] += row[1]
        if data["last_usage"] is not None:
            data["last_usage"] = Usage(**data["last_usage"])
        return ContextUsage(**data)

    async def set_context_usage(self, state: ContextUsage) -> None:
        await self._conn.execute(
            "INSERT OR REPLACE INTO axio_context_state VALUES (?, ?, ?, 0)",
            (self._session_id, self._project, json.dumps(asdict(state))),
        )
        await self._conn.commit()

    async def get_history(self) -> list[Message]:
        async with self._conn.execute(
            "SELECT role, decompress_payload(content) FROM axio_context_messages"
            " WHERE session_id = ? ORDER BY position",
            (self._session_id,),
        ) as cursor:
            rows = await cursor.fetchall()
        return [Message.from_dict({"role": role, "content": json.loads(content)}) for role, content in rows]

    async def clear(self) -> None:
        await self._conn.execute(
            "DELETE FROM axio_context_state WHERE session_id = ? AND project = ?", (self._session_id, self._project)
        )
        await self._conn.execute("DELETE FROM axio_context_messages WHERE session_id = ?", (self._session_id,))
        await self._conn.execute(
            "DELETE FROM axio_context_usage WHERE session_id = ? AND project = ?",
            (self._session_id, self._project),
        )
        await self._conn.commit()

    async def fork(self) -> SQLiteContextStore:
        new_id = uuid4().hex
        await self._conn.execute(
            "INSERT INTO axio_context_state SELECT ?, project, state, pending FROM axio_context_state "
            "WHERE session_id = ? AND project = ?",
            (new_id, self._session_id, self._project),
        )
        await self._conn.execute(
            "INSERT INTO axio_context_messages (session_id, project, position, role, content)"
            "SELECT ?, project, position, role, content FROM axio_context_messages WHERE session_id = ?",
            (new_id, self._session_id),
        )
        await self._conn.execute(
            "INSERT INTO axio_context_usage "
            "SELECT ?, project, provider, model, input_tokens, output_tokens, cache_read_tokens, "
            "cache_write_tokens, reasoning_tokens, estimated_cost, partial_cost FROM axio_context_usage "
            "WHERE session_id = ? AND project = ?",
            (new_id, self._session_id, self._project),
        )
        await self._conn.commit()
        return SQLiteContextStore(self._conn, new_id, self._project)

    async def replace_usage(self, rows: UsageByModel) -> None:
        await self._conn.execute(
            "DELETE FROM axio_context_usage WHERE session_id = ? AND project = ?", (self._session_id, self._project)
        )
        await self._conn.executemany(
            "INSERT INTO axio_context_usage VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (self.session_id, self._project, *key, *astuple(row.usage), row.estimated_cost, row.partial_cost)
                for key, row in rows.items()
            ],
        )
        await self._conn.commit()

    async def add_usage(self, usage: Usage, *, provider: str = "", model: str = "", cost: float | None = None) -> None:
        if not usage.total_tokens:
            return
        await self._conn.execute(
            "INSERT INTO axio_context_usage VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(session_id, project, provider, model) DO UPDATE SET "
            "input_tokens = input_tokens + excluded.input_tokens, "
            "output_tokens = output_tokens + excluded.output_tokens, "
            "cache_read_tokens = cache_read_tokens + excluded.cache_read_tokens, "
            "cache_write_tokens = cache_write_tokens + excluded.cache_write_tokens, "
            "reasoning_tokens = reasoning_tokens + excluded.reasoning_tokens, "
            "partial_cost = CASE WHEN estimated_cost IS NULL OR excluded.estimated_cost IS NULL "
            "THEN COALESCE(estimated_cost, partial_cost) + COALESCE(excluded.estimated_cost, 0) ELSE 0 END, "
            "estimated_cost = estimated_cost + excluded.estimated_cost",
            (self._session_id, self._project, provider, model, *astuple(usage), cost, 0),
        )
        await self._conn.commit()

    async def get_usage_by_model(self) -> UsageByModel:
        async with self._conn.execute(
            "SELECT provider, model, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, "
            "reasoning_tokens, estimated_cost, partial_cost FROM axio_context_usage "
            "WHERE session_id = ? AND project = ?",
            (self._session_id, self._project),
        ) as cursor:
            rows = await cursor.fetchall()
        return {
            (provider, model): ModelUsage(
                Usage(inp, out, cache_read_tokens=read, cache_write_tokens=written, reasoning_tokens=reasoning),
                cost,
                partial,
            )
            for provider, model, inp, out, read, written, reasoning, cost, partial in rows
        }

    async def close(self) -> None:
        """No-op: the caller owns the connection."""

    async def list_sessions(self) -> list[SessionInfo]:
        """List all sessions for a project, newest first."""
        async with self._conn.execute(
            "SELECT m.session_id, COUNT(*) as cnt, "
            "(SELECT decompress_payload(content) FROM axio_context_messages WHERE session_id = m.session_id "
            "AND role = 'user' ORDER BY position LIMIT 1) as first_content, "
            "MIN(m.created_at) as created, "
            "COALESCE(ct.inp, 0), COALESCE(ct.out, 0), COALESCE(ct.reads, 0), COALESCE(ct.writes, 0), "
            "COALESCE(ct.reasoning, 0), ct.cost FROM axio_context_messages m "
            "LEFT JOIN (SELECT session_id, SUM(input_tokens) inp, SUM(output_tokens) out, "
            "SUM(cache_read_tokens) reads, SUM(cache_write_tokens) writes, SUM(reasoning_tokens) reasoning, "
            "CASE WHEN COUNT(estimated_cost) = COUNT(*) THEN SUM(estimated_cost) END cost "
            "FROM axio_context_usage WHERE project = ? GROUP BY session_id) ct ON ct.session_id = m.session_id "
            "WHERE m.project = ? "
            "GROUP BY m.session_id ORDER BY created DESC",
            (self._project, self._project),
        ) as cursor:
            rows = await cursor.fetchall()
        result: list[SessionInfo] = []
        for session_id, count, first_content, created_at, in_tok, out_tok, reads, writes, reasoning, cost in rows:
            preview = _extract_preview(first_content) if first_content else "(no preview)"
            result.append(
                SessionInfo(
                    session_id=session_id,
                    message_count=count,
                    preview=preview,
                    created_at=created_at,
                    input_tokens=int(in_tok),
                    output_tokens=int(out_tok),
                    cache_read_tokens=reads,
                    cache_write_tokens=writes,
                    reasoning_tokens=reasoning,
                    estimated_cost=cost,
                )
            )
        return result
