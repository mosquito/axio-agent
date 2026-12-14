"""Transport-agnostic model types: Capability, ModelSpec, ModelRegistry."""

from __future__ import annotations

import math
from collections.abc import ItemsView, Iterable, Iterator, KeysView, MutableMapping, ValuesView
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

from .types import Usage


class Capability(StrEnum):
    # Input modalities
    text = "text"
    vision = "vision"
    video = "video"
    audio = "audio"
    # Output modalities
    image_generation = "image_generation"
    image_editing = "image_editing"
    video_generation = "video_generation"
    # Processing capabilities
    reasoning = "reasoning"
    tool_use = "tool_use"
    json_mode = "json_mode"
    structured_outputs = "structured_outputs"
    embedding = "embedding"


@dataclass(frozen=True, slots=True)
class TruncationPolicy:
    mode: Literal["tokens", "bytes"]
    limit: int

    @classmethod
    def parse(cls, value: object) -> TruncationPolicy | None:
        if isinstance(value, dict):
            mode, limit = value.get("mode"), value.get("limit")
            if mode in ("tokens", "bytes") and type(limit) is int and limit > 0:
                return cls(mode, limit)
        return None


@dataclass(frozen=True, slots=True)
class ModelSpec:
    id: str
    capabilities: frozenset[Capability] = frozenset()
    max_output_tokens: int = 8192
    context_window: int = 128000
    input_cost: float | None = None
    output_cost: float | None = None
    cache_read_cost: float | None = field(default=None, kw_only=True)
    cache_write_cost: float | None = field(default=None, kw_only=True)

    max_context_window: int | None = field(default=None, kw_only=True)
    effective_context_window_percent: int = field(default=100, kw_only=True)
    auto_compact_token_limit: int | None = field(default=None, kw_only=True)

    supported_reasoning_levels: tuple[str, ...] | None = field(default=None, kw_only=True)
    default_reasoning_level: str | None = field(default=None, kw_only=True)
    service_tiers: tuple[str, ...] = field(default=(), kw_only=True)
    default_service_tier: str | None = field(default=None, kw_only=True)
    truncation_policy: TruncationPolicy | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not 1 <= self.effective_context_window_percent <= 100:
            raise ValueError("The usable context percentage must be between 1 and 100.")
        if self.auto_compact_token_limit is not None and self.auto_compact_token_limit <= 0:
            raise ValueError("The compaction limit must be positive.")

    @property
    def usable_context_window(self) -> int:
        return self.context_window * self.effective_context_window_percent // 100

    @property
    def compact_at(self) -> int:
        window = self.usable_context_window
        return min(window, self.auto_compact_token_limit or window * 3 // 4)

    def to_dict(self) -> dict[str, Any]:
        policy = self.truncation_policy
        levels = self.supported_reasoning_levels
        return {
            "id": self.id,
            "supported_reasoning_levels": list(levels) if levels is not None else None,
            "default_reasoning_level": self.default_reasoning_level,
            "service_tiers": list(self.service_tiers),
            "default_service_tier": self.default_service_tier,
            "truncation_policy": {"mode": policy.mode, "limit": policy.limit} if policy else None,
            "capabilities": sorted(c.value for c in self.capabilities),
            "context_window": self.context_window,
            "max_context_window": self.max_context_window,
            "effective_context_window_percent": self.effective_context_window_percent,
            "auto_compact_token_limit": self.auto_compact_token_limit,
            "max_output_tokens": self.max_output_tokens,
            "input_cost": self.input_cost,
            "output_cost": self.output_cost,
            "cache_read_cost": self.cache_read_cost,
            "cache_write_cost": self.cache_write_cost,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, window: int = 128_000, output: int = 8192) -> ModelSpec:
        def price(key: str) -> float | None:
            return float(data[key]) if data.get(key) is not None else None

        def limit(key: str) -> int | None:
            return int(data[key]) if data.get(key) is not None else None

        def names(key: str) -> tuple[str, ...] | None:
            values = data.get(key)
            if values is None:
                return None
            if not isinstance(values, list) or not all(isinstance(v, str) and v for v in values):
                raise ValueError(f"{key} must contain a list of names.")
            return tuple(values)

        return cls(
            id=str(data["id"]),
            supported_reasoning_levels=names("supported_reasoning_levels"),
            default_reasoning_level=data.get("default_reasoning_level"),
            service_tiers=names("service_tiers") or (),
            default_service_tier=data.get("default_service_tier"),
            truncation_policy=TruncationPolicy.parse(data.get("truncation_policy")),
            capabilities=frozenset(Capability(c) for c in data.get("capabilities", []) if c in Capability.__members__),
            context_window=int(data.get("context_window", window)),
            max_context_window=limit("max_context_window"),
            effective_context_window_percent=int(data.get("effective_context_window_percent", 100)),
            auto_compact_token_limit=limit("auto_compact_token_limit"),
            max_output_tokens=int(data.get("max_output_tokens", output)),
            input_cost=price("input_cost"),
            output_cost=price("output_cost"),
            cache_read_cost=price("cache_read_cost"),
            cache_write_cost=price("cache_write_cost"),
        )

    def estimate_cost(self, usage: Usage) -> float | None:
        """Estimate USD at the configured rates per million tokens."""
        total = 0.0
        for count, rate in (
            (usage.uncached_input_tokens, self.input_cost),
            (usage.cache_read_tokens, self.cache_read_cost),
            (usage.cache_write_tokens, self.cache_write_cost),
            (usage.output_tokens, self.output_cost),
        ):
            if count:
                if rate is None or not math.isfinite(rate) or rate < 0:
                    return None
                total += count * rate
        return total / 1_000_000


class ModelRegistry(MutableMapping[str, ModelSpec]):
    __slots__ = ("_models",)

    def __init__(self, models: Iterable[ModelSpec] | None = None) -> None:
        self._models: dict[str, ModelSpec] = {m.id: m for m in (models or [])}

    def __setitem__(self, key: str, value: ModelSpec, /) -> None:
        if not isinstance(value, ModelSpec):
            raise ValueError("ModelRegistry values must be ModelSpec instances")
        self._models[key] = value

    def __delitem__(self, key: str, /) -> None:
        del self._models[key]

    def __getitem__(self, key: str, /) -> ModelSpec:
        return self._models[key]

    def __len__(self) -> int:
        return len(self._models)

    def __iter__(self) -> Iterator[ModelSpec]:  # type: ignore[override]
        return iter(self._models.values())

    def __eq__(self, other: object) -> bool:
        if isinstance(other, ModelRegistry):
            return self._models == other._models
        if isinstance(other, dict):
            return self._models == other
        return NotImplemented

    def __repr__(self) -> str:
        return f"ModelRegistry({self._models!r})"

    def clear(self) -> None:
        self._models.clear()

    def keys(self) -> KeysView[str]:
        return self._models.keys()

    def values(self) -> ValuesView[ModelSpec]:
        return self._models.values()

    def items(self) -> ItemsView[str, ModelSpec]:
        return self._models.items()

    def by_prefix(self, prefix: str) -> ModelRegistry:
        return ModelRegistry(v for k, v in self._models.items() if k.startswith(prefix))

    def by_capability(self, *caps: Capability) -> ModelRegistry:
        required = frozenset(caps)
        return ModelRegistry(v for v in self._models.values() if required <= v.capabilities)

    def search(self, *q: str) -> ModelRegistry:
        """search by parts of id"""
        if len(q) == 1 and q[0] in self._models:
            return ModelRegistry([self._models[q[0]]])
        return ModelRegistry(v for k, v in self._models.items() if all(part in k for part in q))

    def by_cost(self, *, output: bool = False, desc: bool = False) -> ModelRegistry:
        """Return registry ordered by cost (input by default, output if *output=True*)."""

        def key(model: ModelSpec) -> float:
            rate = model.output_cost if output else model.input_cost
            if rate is None or not math.isfinite(rate) or rate < 0:
                return math.inf
            return -rate if desc else rate

        return ModelRegistry(sorted(self._models.values(), key=key))

    def ids(self) -> list[str]:
        return list(self._models)

    def _get_model_by_index(self, index: int) -> ModelSpec:
        vals = list(iter(self._models.values()))
        if len(vals) >= 1:
            return vals[index]
        raise IndexError("ModelRegistry is empty")

    def first(self) -> ModelSpec:
        return self._get_model_by_index(0)

    def last(self) -> ModelSpec:
        return self._get_model_by_index(-1)
