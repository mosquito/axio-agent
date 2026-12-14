"""Context compaction: summarise old history to stay within token limits."""

from __future__ import annotations

import logging

from .agent import Agent
from .blocks import TextBlock, ToolResultBlock
from .context import ContextStore, MemoryContextStore, SessionInfo, UsageStore
from .messages import Message
from .models import ModelSpec
from .transport import CompletionTransport
from .types import Usage
from .usage import ContextUsage, UsageByModel

logger = logging.getLogger(__name__)


DEFAULT_COMPACTION_PROMPT = (
    "You are a conversation summarizer. You will see a conversation between"
    " a user and an AI assistant, including tool calls and their results."
    " Produce a concise summary preserving: user goals, decisions made,"
    " key facts, tool outcomes, and state changes. Write as narrative prose,"
    " not as a transcript."
)


async def compact_context(
    context: ContextStore,
    transport: CompletionTransport,
    *,
    keep_recent: int = 6,
    system_prompt: str = DEFAULT_COMPACTION_PROMPT,
    usage_store: ContextStore | None = None,
) -> list[Message] | None:
    """Summarize old messages from *context*, keeping recent ones verbatim.

    Returns a compacted message list ready to populate a fresh store,
    or ``None`` if the history is too short to compact (split <= 0).

    The caller is responsible for deciding *when* to compact (e.g. by tracking
    ``usage.input_tokens`` from ``IterationEnd`` events).
    """
    history = await context.get_history()
    split = _find_safe_boundary(history, keep_recent)
    if split <= 0:
        return None

    old, recent = history[:split], history[split:]

    summary_ctx = MemoryContextStore(old)
    agent = Agent(system=system_prompt, transport=transport, max_iterations=1)
    try:
        summary = await agent.run("Summarize the conversation above.", summary_ctx)
    except Exception:
        logger.warning("Context compaction failed, keeping original history", exc_info=True)
        return None
    finally:
        target = usage_store if usage_store is not None else context
        if isinstance(target, AutoCompactStore):
            target = target._store
        for (provider, model), row in (await summary_ctx.get_usage_by_model()).items():
            await target.add_usage(row.usage, provider=provider, model=model, cost=row.estimated_cost)

    return [
        Message(role="user", content=[TextBlock(text=summary)]),
        Message(role="assistant", content=[TextBlock(text="Understood, context restored.")]),
        *recent,
    ]


def _find_safe_boundary(history: list[Message], keep_recent: int) -> int:
    """Return a split index that never separates a tool_use from its tool_result."""
    split = len(history) - keep_recent
    while split > 0 and any(isinstance(b, ToolResultBlock) for b in history[split].content):
        split -= 1
    return split


class AutoCompactStore(UsageStore):
    """Delegating ``ContextStore`` wrapper that auto-compacts the inner store
    when token usage exceeds a threshold.  Works with any ``ContextStore``
    backend - ``MemoryContextStore``, ``SQLiteContextStore``, etc.

    Use the model limit or 75 % of the usable window. Set ``threshold``
    for a different fraction. An explicit ``max_tokens`` takes priority.

    Compaction fires from :meth:`add_usage`, which the agent loop
    calls immediately after ``IterationEnd``.  ``input_tokens`` there equals
    the real context size sent to the model in that iteration.

    The summary uses a snapshot in memory. Its usage belongs to the live
    session. A failed summary leaves the original history in place.

    Example::

        from axio.compaction import AutoCompactStore
        from axio.context import MemoryContextStore

        store = AutoCompactStore(MemoryContextStore(), transport, keep_recent=6)
        result = await agent.run(task, store)
    """

    def __init__(
        self,
        store: ContextStore,
        transport: CompletionTransport,
        *,
        keep_recent: int = 6,
        max_tokens: int | None = None,
        threshold: float | None = None,
    ) -> None:
        self._store = store
        self._transport = transport
        self._keep_recent = keep_recent
        self._threshold = threshold
        self._limit = max_tokens

    @property
    def _max_tokens(self) -> int:
        if self._limit is not None:
            return self._limit
        model = getattr(self._transport, "model", None)
        if not isinstance(model, ModelSpec):
            model = ModelSpec("", context_window=getattr(model, "context_window", 128_000))
        if self._threshold is not None:
            return int(model.usable_context_window * self._threshold)
        return model.compact_at

    async def get_context_usage(self) -> ContextUsage:
        return await self._store.get_context_usage()

    async def set_context_usage(self, state: ContextUsage) -> None:
        await self._store.set_context_usage(state)

    @property
    def session_id(self) -> str:
        return self._store.session_id

    async def append(self, message: Message) -> None:
        await self._store.append(message)
        if message.role == "user":
            state = await self.get_context_usage()
            if state.last_usage and state.used_tokens > self._max_tokens:
                await self._do_compact()

    async def get_history(self) -> list[Message]:
        return await self._store.get_history()

    async def clear(self) -> None:
        await self._store.clear()

    async def fork(self) -> AutoCompactStore:
        """Return an ``AutoCompactStore`` wrapping a fork of the inner store."""
        return AutoCompactStore(
            await self._store.fork(),
            self._transport,
            keep_recent=self._keep_recent,
            max_tokens=self._limit,
            threshold=self._threshold,
        )

    async def get_usage_by_model(self) -> UsageByModel:
        return await self._store.get_usage_by_model()

    async def replace_usage(self, rows: UsageByModel) -> None:
        await self._store.replace_usage(rows)

    async def add_usage(self, usage: Usage, *, provider: str = "", model: str = "", cost: float | None = None) -> None:
        await self._store.add_usage(usage, provider=provider, model=model, cost=cost)
        if usage.total_tokens > self._max_tokens:
            await self._do_compact()

    async def close(self) -> None:
        await self._store.close()

    async def list_sessions(self) -> list[SessionInfo]:
        return await self._store.list_sessions()

    async def _do_compact(self) -> None:
        snapshot = await MemoryContextStore.from_context(self._store)
        compacted = await compact_context(
            snapshot, self._transport, keep_recent=self._keep_recent, usage_store=self._store
        )
        if compacted is None:
            return
        rows = await self._store.get_usage_by_model()
        await self._store.clear()
        for msg in compacted:
            await self._store.append(msg)
        await self._store.replace_usage(rows)
