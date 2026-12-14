"""ContextStore: protocol for conversation history storage."""

from __future__ import annotations

import copy
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Self
from uuid import uuid4

from .blocks import TextBlock
from .messages import Message
from .types import Usage
from .usage import ContextUsage, ModelUsage, UsageByModel, total_usage

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SessionInfo:
    session_id: str
    message_count: int
    preview: str
    created_at: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    estimated_cost: float | None = None


class ContextStore(ABC):
    @property
    def session_id(self) -> str:
        """Lazy-init UUID hex; works without calling super().__init__()."""
        if "_session_id" not in self.__dict__:
            self.__dict__["_session_id"] = uuid4().hex
        return str(self.__dict__["_session_id"])

    @abstractmethod
    async def append(self, message: Message) -> None: ...

    @abstractmethod
    async def get_history(self) -> list[Message]: ...

    async def clear(self) -> None:
        raise NotImplementedError(f"{type(self).__name__} does not support clear()")

    async def fork(self) -> ContextStore:
        """Returns a MemoryContextStore deep copy by default."""
        messages = copy.deepcopy(await self.get_history())
        store = MemoryContextStore(messages)
        await store.replace_usage(await self.get_usage_by_model())
        await store.set_context_usage(await self.get_context_usage())
        return store

    async def get_usage_by_model(self) -> UsageByModel:
        """Keep totals from stores that implement only the original token methods."""
        usage = Usage(*await self.get_context_tokens())
        return {("", ""): ModelUsage(usage)} if usage.total_tokens else {}

    async def get_context_usage(self) -> ContextUsage:
        return ContextUsage()

    async def set_context_usage(self, state: ContextUsage) -> None:
        """Store the latest context estimate if the backend supports it."""

    async def get_usage(self) -> Usage:
        return total_usage(await self.get_usage_by_model()).usage

    async def replace_usage(self, rows: UsageByModel) -> None:
        usage = total_usage(rows).usage
        await self.set_context_tokens(usage.input_tokens, usage.output_tokens)

    async def set_usage(self, usage: Usage, *, provider: str = "", model: str = "", cost: float | None = None) -> None:
        await self.replace_usage({(provider, model): ModelUsage(usage, cost)} if usage.total_tokens else {})

    async def add_usage(self, usage: Usage, *, provider: str = "", model: str = "", cost: float | None = None) -> None:
        await self.add_context_tokens(usage.input_tokens, usage.output_tokens)

    async def set_context_tokens(self, input_tokens: int, output_tokens: int) -> None:
        """No-op by default; tokens are silently dropped."""

    async def get_context_tokens(self) -> tuple[int, int]:
        """Returns (0, 0) by default."""
        return 0, 0

    async def close(self) -> None:
        """No-op by default."""

    async def list_sessions(self) -> list[SessionInfo]:
        """List available sessions. Default: returns a single entry for the current session."""
        history = await self.get_history()
        total = total_usage(await self.get_usage_by_model())
        preview = "(empty)"
        for msg in history:
            if msg.role == "user":
                for block in msg.content:
                    if isinstance(block, TextBlock):
                        text = block.text
                        preview = text[:80] + ("..." if len(text) > 80 else "")
                        break
                break
        return [
            SessionInfo(
                session_id=self.session_id,
                message_count=len(history),
                preview=preview,
                created_at="",
                input_tokens=total.usage.input_tokens,
                output_tokens=total.usage.output_tokens,
                cache_read_tokens=total.usage.cache_read_tokens,
                cache_write_tokens=total.usage.cache_write_tokens,
                reasoning_tokens=total.usage.reasoning_tokens,
                estimated_cost=total.estimated_cost,
            ),
        ]

    async def add_context_tokens(self, input_tokens: int, output_tokens: int) -> None:
        cur_in, cur_out = await self.get_context_tokens()
        await self.set_context_tokens(cur_in + input_tokens, cur_out + output_tokens)

    @classmethod
    async def from_history(cls, history: list[Message]) -> Self:
        """Create a new ContextStore pre-populated with *history*."""
        store = cls()
        for message in history:
            await store.append(message)
        return store

    @classmethod
    async def from_context(cls, context: ContextStore) -> Self:
        return await cls.from_history(await context.get_history())


class UsageStore(ContextStore):
    """Provide the original token methods for stores with per-model counts."""

    @abstractmethod
    async def get_usage_by_model(self) -> UsageByModel: ...

    @abstractmethod
    async def replace_usage(self, rows: UsageByModel) -> None: ...

    @abstractmethod
    async def add_usage(
        self, usage: Usage, *, provider: str = "", model: str = "", cost: float | None = None
    ) -> None: ...

    async def set_context_tokens(self, input_tokens: int, output_tokens: int) -> None:
        await self.set_usage(Usage(input_tokens, output_tokens))

    async def add_context_tokens(self, input_tokens: int, output_tokens: int) -> None:
        await self.add_usage(Usage(input_tokens, output_tokens))

    async def get_context_tokens(self) -> tuple[int, int]:
        usage = await self.get_usage()
        return usage.input_tokens, usage.output_tokens


class MemoryContextStore(UsageStore):
    """Simple in-memory context store. fork() returns a deep copy."""

    def __init__(self, history: list[Message] | None = None) -> None:
        self._session_id = uuid4().hex
        self._history: list[Message] = list(history or [])
        self._usage: UsageByModel = {}
        self._context_usage = ContextUsage()
        for message in self._history:
            self._context_usage = self._context_usage.with_message(message)

    @property
    def session_id(self) -> str:
        return self._session_id

    async def append(self, message: Message) -> None:
        self._history.append(message)
        self._context_usage = self._context_usage.with_message(message)

    async def get_history(self) -> list[Message]:
        return list(self._history)

    async def clear(self) -> None:
        self._history.clear()
        self._usage.clear()
        self._context_usage = ContextUsage()

    async def get_context_usage(self) -> ContextUsage:
        return self._context_usage

    async def set_context_usage(self, state: ContextUsage) -> None:
        self._context_usage = state

    async def fork(self) -> MemoryContextStore:
        store = MemoryContextStore(copy.deepcopy(self._history))
        store._usage = self._usage.copy()
        store._context_usage = self._context_usage
        return store

    async def get_usage_by_model(self) -> UsageByModel:
        return self._usage.copy()

    async def replace_usage(self, rows: UsageByModel) -> None:
        self._usage = rows.copy()

    async def add_usage(self, usage: Usage, *, provider: str = "", model: str = "", cost: float | None = None) -> None:
        if usage.total_tokens:
            key = provider, model
            row = ModelUsage(usage, cost)
            self._usage[key] = self._usage[key] + row if key in self._usage else row
