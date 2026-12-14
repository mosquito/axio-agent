"""Session token counts and cost estimates by provider and model."""

from __future__ import annotations

from dataclasses import dataclass

from .types import Usage

__all__ = ("ModelUsage", "UsageByModel", "format_usage", "total_usage")


@dataclass(frozen=True, slots=True)
class ModelUsage:
    usage: Usage
    estimated_cost: float | None = None

    def __add__(self, other: ModelUsage) -> ModelUsage:
        cost = None
        if self.estimated_cost is not None and other.estimated_cost is not None:
            cost = self.estimated_cost + other.estimated_cost
        return ModelUsage(self.usage + other.usage, cost)

    def summary(self) -> str:
        u = self.usage
        rate = u.cache_read_tokens / u.input_tokens if u.input_tokens else 0
        cost = "" if self.estimated_cost is None else f" · ~${self.estimated_cost:.6f}"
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


def format_usage(rows: UsageByModel) -> str:
    lines = ["Session usage"]
    for (provider, model), row in sorted(rows.items()):
        label = f"{provider or 'Unknown'} / {model or 'Unknown'}"
        lines.append(f"{''.join(c for c in label if c.isprintable())}  {row.summary()}")
    lines.append(f"Total  {total_usage(rows).summary()}")
    return "\n".join(lines)
