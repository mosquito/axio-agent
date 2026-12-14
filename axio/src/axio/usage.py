"""Session token counts and cost estimates by provider and model."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .blocks import TextBlock, ToolResultBlock
from .messages import Message
from .types import Usage

__all__ = ("ContextUsage", "ModelUsage", "UsageByModel", "format_usage", "total_usage")


@dataclass(frozen=True, slots=True)
class ContextUsage:
    """Keep the last request separate from the sum of all requests."""

    last_usage: Usage | None = None
    provider: str = ""
    model: str = ""
    requested_model: str | None = None
    response_id: str | None = None
    context_window: int | None = None
    estimated_tokens: int = 0

    @property
    def used_tokens(self) -> int:
        return (self.last_usage.total_tokens if self.last_usage else 0) + self.estimated_tokens

    @property
    def remaining_tokens(self) -> int | None:
        return max(0, self.context_window - self.used_tokens) if self.context_window else None

    def with_message(self, message: Message) -> ContextUsage:
        # The previous response already includes the assistant output.
        if message.role == "assistant" and self.last_usage is not None:
            return self
        size = 0
        for block in message.content:
            if isinstance(block, TextBlock):
                size += len(block.text)
            elif isinstance(block, ToolResultBlock):
                if isinstance(block.content, str):
                    size += len(block.content)
                else:
                    size += sum(len(b.text) for b in block.content if isinstance(b, TextBlock))
        # shortcut: Estimate text only until a transport supplies a tokenizer.
        return replace(self, estimated_tokens=self.estimated_tokens + (size + 3) // 4)


@dataclass(frozen=True, slots=True)
class ModelUsage:
    usage: Usage
    estimated_cost: float | None = None
    partial_cost: float = 0.0

    @property
    def cost_label(self) -> str:
        if self.estimated_cost is not None:
            return f"~${self.estimated_cost:.6f}"
        return f"~${self.partial_cost:.6f} (partial)" if self.partial_cost else ""

    def __add__(self, other: ModelUsage) -> ModelUsage:
        cost = None
        if self.estimated_cost is not None and other.estimated_cost is not None:
            cost = self.estimated_cost + other.estimated_cost
        partial = 0.0
        if cost is None:
            partial = (self.estimated_cost or self.partial_cost) + (other.estimated_cost or other.partial_cost)
        return ModelUsage(self.usage + other.usage, cost, partial)

    def summary(self) -> str:
        u = self.usage
        rate = u.cache_read_tokens / u.input_tokens if u.input_tokens else 0
        cost = f" · {self.cost_label}" if self.cost_label else ""
        return (
            f"{u.input_tokens:,} in / {u.output_tokens:,} out · "
            f"{u.cache_read_tokens:,} cached ({rate:.1%}) · {u.cache_write_tokens:,} written · "
            f"{u.reasoning_tokens:,} reasoning{cost}"
        )


type UsageByModel = dict[tuple[str, str], ModelUsage]


def total_usage(rows: UsageByModel) -> ModelUsage:
    total = ModelUsage(Usage(0, 0), 0.0 if rows else None)
    for row in rows.values():
        total += row
    return total


def format_usage(rows: UsageByModel, context: ContextUsage | None = None) -> str:
    lines = ["Session usage"]
    if context and context.used_tokens:
        window = f" / {context.context_window:,}" if context.context_window else ""
        lines.append(f"Context  ~{context.used_tokens:,}{window}")
    for (provider, model), row in sorted(rows.items()):
        label = f"{provider or 'Unknown'} / {model or 'Unknown'}"
        lines.append(f"{''.join(c for c in label if c.isprintable())}  {row.summary()}")
    lines.append(f"Total  {total_usage(rows).summary()}")
    return "\n".join(lines)
