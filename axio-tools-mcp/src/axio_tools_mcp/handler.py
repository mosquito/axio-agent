"""MCP tool handler factory."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Iterable, Mapping
from types import MappingProxyType
from typing import Any

from aiohttp_tiny_mcp import CallToolResult, EmbeddedResource, TextContent, TextResourceContents
from aiohttp_tiny_mcp.protocol.models import ToolDef
from axio.tool import Tool

from .session import MCPSession

logger = logging.getLogger(__name__)


def hint(annotations: Mapping[str, Any] | None, spellings: tuple[str, ...], *, default: bool) -> bool:
    """One tool hint a server declared, or `default` when it declared none.

    The protocol names a hint with the `Hint` suffix. A server that leaves the suffix out, or
    writes the name in snake case, is read too. A value that is not a boolean is ignored and
    reported, because a wrong type says nothing about the call.
    """
    if annotations is None:
        return default
    for spelling in spellings:
        if spelling not in annotations:
            continue
        value = annotations[spelling]
        if isinstance(value, bool):
            return value
        logger.warning("MCP tool hint %s is %r, not a boolean; ignored", spelling, value)
        return default
    return default


def result_text(result: CallToolResult) -> str:
    """Join the text a tool returned. Binary and linked content carry no text."""
    parts: list[str] = []
    for block in result.content:
        if isinstance(block, TextContent):
            parts.append(block.text)
        elif isinstance(block, EmbeddedResource) and isinstance(block.resource, TextResourceContents):
            parts.append(block.resource.text)
    return "\n".join(parts)


def build_handler(
    tool_name: str,
    mcp_tool_name: str,
    description: str,
    session: MCPSession,
) -> Callable[..., Awaitable[str]]:
    """Return a plain async handler that forwards calls to the MCP session.

    The schema is provided separately via ``Tool(schema=MappingProxyType(input_schema))``;
    no annotation injection is needed here.
    """

    async def handler(**kwargs: Any) -> str:
        result = await session.call_tool(mcp_tool_name, kwargs)
        text = result_text(result)
        if result.is_error:
            raise RuntimeError(text or "MCP tool error")
        return text

    handler.__doc__ = description
    handler.__name__ = tool_name
    handler.__annotations__ = {"return": str}
    return handler


def build_tools(session: MCPSession, definitions: Iterable[ToolDef]) -> list[Tool[Any]]:
    """Wrap every tool a server offers as an Axio tool named ``<server>__<tool>``."""
    tools: list[Tool[Any]] = []
    for definition in definitions:
        tool_name = f"{session.config.name}__{definition.name}"
        description = definition.description or definition.name
        handler = build_handler(
            tool_name=tool_name,
            mcp_tool_name=definition.name,
            description=description,
            session=session,
        )
        # The defaults are the defaults of the protocol: a tool a server says nothing about
        # is destructive and reaches the outside world.
        annotations = definition.annotations
        tools.append(
            Tool(
                name=tool_name,
                description=description,
                handler=handler,
                schema=MappingProxyType(dict(definition.input_schema)),
                permission_identity=session.config.permission_identity,
                read_only=hint(annotations, ("readOnlyHint", "readOnly", "read_only"), default=False),
                destructive=hint(annotations, ("destructiveHint", "destructive"), default=True),
                idempotent=hint(annotations, ("idempotentHint", "idempotent"), default=False),
                open_world=hint(annotations, ("openWorldHint", "openWorld", "open_world"), default=True),
            )
        )
    return tools
