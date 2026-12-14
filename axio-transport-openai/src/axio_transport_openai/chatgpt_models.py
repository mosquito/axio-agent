"""Account-specific ChatGPT model capabilities and limits from the API catalog."""

from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from axio.models import Capability, ModelRegistry, ModelSpec, TruncationPolicy

# These are capabilities of the implemented transport, not assertions about a model.
SUPPORTED_CAPABILITIES = frozenset(
    {Capability.text, Capability.vision, Capability.audio, Capability.reasoning, Capability.tool_use}
)


@dataclass(frozen=True, slots=True)
class ChatGPTModel(ModelSpec):
    """A server catalog entry with capabilities and limits from API metadata.

    Subscription costs are unknown, represented as NaN rather than zero. Generic
    ModelSpec token budgets remain fallbacks when no model metadata is available.
    All catalog models support text and function tools. Missing metadata can use
    an explicitly supplied ModelSpec. The API-key registry is not consulted.
    """

    input_cost: float = math.nan
    output_cost: float = math.nan
    display_name: str = ""
    visibility: str = ""
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}), repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class ChatGPTImageModel(ChatGPTModel):
    """A native ChatGPT Images model, separate from completion catalog metadata.

    Token budgets and token prices do not describe image generation. Availability
    is checked by the image endpoint for the selected account on each request.
    """

    capabilities: frozenset[Capability] = frozenset({Capability.image_generation, Capability.image_editing})
    context_window: int = 0
    max_output_tokens: int = 0
    visibility: str = "list"


CHATGPT_IMAGE_MODELS = ModelRegistry([ChatGPTImageModel("gpt-image-2", display_name="GPT Image 2")])


def supported_reasoning_efforts(model: ModelSpec | None) -> tuple[str, ...]:
    """Use catalog levels when present; otherwise retain the generic fallback."""
    if model is None or Capability.reasoning not in model.capabilities:
        return ()
    if model.supported_reasoning_levels is not None:
        return model.supported_reasoning_levels
    return ("none", "minimal", "low", "medium", "high", "xhigh")


def _names(items: object, key: str) -> tuple[str, ...]:
    if not isinstance(items, list):
        return ()
    values = (item.get(key) for item in items if isinstance(item, dict))
    return tuple(dict.fromkeys(value for value in values if isinstance(value, str) and value))


def model_capabilities(
    entry: Mapping[str, Any], fallback: ModelSpec, levels: tuple[str, ...] | None
) -> frozenset[Capability]:
    """Enable text/tools for catalog models and read optional API capabilities."""
    caps = set(fallback.capabilities & SUPPORTED_CAPABILITIES) | {Capability.text, Capability.tool_use}
    if "input_modalities" in entry:
        caps.discard(Capability.vision)
        caps.discard(Capability.audio)
        modalities = entry["input_modalities"]
        if isinstance(modalities, list):
            if "image" in modalities:
                caps.add(Capability.vision)
            if "audio" in modalities:
                caps.add(Capability.audio)
    if levels is not None:
        caps.discard(Capability.reasoning)
        if any(level != "none" for level in levels):
            caps.add(Capability.reasoning)
    return frozenset(caps)


def token_limit(entry: Mapping[str, Any], key: str, fallback: int) -> int:
    """Use a positive API token limit, with a fallback for absent fields."""
    value = entry.get(key)
    return value if type(value) is int and value > 0 else fallback


def parse_models(body: Any, known: Mapping[str, ModelSpec], *, native: bool = False) -> tuple[ChatGPTModel, ...]:
    """Validate the documented catalog shape and retain server order and hidden entries."""
    if not isinstance(body, dict) or not isinstance(body.get("models"), list):
        raise ValueError("ChatGPT model catalog must contain a models array.")
    result: list[ChatGPTModel] = []
    seen: set[str] = set()
    for entry in body["models"]:
        if not isinstance(entry, dict) or any(
            not isinstance(entry.get(key), str) or not entry[key] for key in ("slug", "display_name", "visibility")
        ):
            raise ValueError("ChatGPT models require nonempty slug, display_name, and visibility strings.")
        slug = entry["slug"]
        if slug in seen:
            raise ValueError(f"Duplicate ChatGPT model slug: {slug}")
        seen.add(slug)
        spec = known.get(slug, ModelSpec(slug))
        levels = spec.supported_reasoning_levels
        if "supported_reasoning_levels" in entry:
            levels = _names(entry["supported_reasoning_levels"], "effort")
        tiers = _names(entry["service_tiers"], "id") if "service_tiers" in entry else spec.service_tiers
        default_level = entry.get("default_reasoning_level", spec.default_reasoning_level)
        default_tier = entry.get("default_service_tier", spec.default_service_tier)
        caps = model_capabilities(entry, spec, levels)
        if not native:
            # Plan sharing excludes audio even when the model accepts it.
            caps = caps - {Capability.audio}
        window = token_limit(entry, "context_window", spec.context_window)
        percent = token_limit(entry, "effective_context_window_percent", spec.effective_context_window_percent)
        maximum = token_limit(entry, "max_context_window", spec.max_context_window or window)
        compact = token_limit(entry, "auto_compact_token_limit", 0)
        result.append(
            ChatGPTModel(
                id=slug,
                display_name=entry["display_name"],
                visibility=entry["visibility"],
                capabilities=caps,
                context_window=window,
                supported_reasoning_levels=levels,
                default_reasoning_level=default_level if isinstance(default_level, str) else None,
                service_tiers=tiers,
                default_service_tier=default_tier if isinstance(default_tier, str) else None,
                truncation_policy=TruncationPolicy.parse(entry.get("truncation_policy")) or spec.truncation_policy,
                max_context_window=max(window, maximum),
                effective_context_window_percent=percent if percent <= 100 else spec.effective_context_window_percent,
                auto_compact_token_limit=compact or spec.auto_compact_token_limit,
                max_output_tokens=token_limit(entry, "max_output_tokens", spec.max_output_tokens),
                metadata=MappingProxyType(deepcopy(entry)),
            )
        )
    return tuple(result)
