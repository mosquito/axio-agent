"""Tests for what a tool says about its effects."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from axio.plugins import tool_from_handler
from axio.tool import ReadOnlyTool, Tool


async def handler(value: str) -> str:
    """A handler."""
    return value


class TestTheDefault:
    """An undeclared tool counts as the dangerous kind."""

    def test_a_tool_is_destructive_and_open_until_declared_otherwise(self) -> None:
        # The four flags and their defaults are the four hints of an MCP tool.
        tool: Tool[Any] = Tool(name="unknown", handler=handler)

        assert tool.destructive and tool.open_world
        assert not tool.read_only
        assert not tool.idempotent


class TestWhatTheAuthorDeclares:
    """The author who builds the tool sets the flags."""

    def test_a_reading_tool_is_declared_on_the_tool(self) -> None:
        tool: Tool[Any] = Tool(name="ls", handler=handler, read_only=True, idempotent=True)

        assert tool.read_only and tool.idempotent
        assert not tool.destructive

    def test_read_only_clears_destructive(self) -> None:
        # `destructive` is true by default, so declaring a read cancels it.
        tool: Tool[Any] = Tool(name="ls", handler=handler, read_only=True)

        assert not tool.destructive

    def test_a_local_call_closes_the_world(self) -> None:
        # A read of a local file reaches nothing outside this machine; a read of a web page
        # does, so the flag is separate from `read_only`.
        local: Tool[Any] = ReadOnlyTool(name="ls", handler=handler, open_world=False)
        remote: Tool[Any] = ReadOnlyTool(name="fetch", handler=handler)

        assert not local.open_world
        assert remote.open_world

    def test_a_call_that_only_adds_is_not_destructive(self) -> None:
        # Neither a read nor a destroy: `destructive` is not the opposite of `read_only`.
        appending: Tool[Any] = Tool(name="append", handler=handler, destructive=False)

        assert not appending.destructive
        assert not appending.read_only

    def test_a_repeatable_call_need_not_be_a_read(self) -> None:
        tool: Tool[Any] = Tool(name="put", handler=handler, idempotent=True)

        assert tool.idempotent and tool.destructive

    def test_the_read_only_class_says_the_same_in_one_word(self) -> None:
        declared: Tool[Any] = ReadOnlyTool(name="ls", handler=handler)
        spelled_out: Tool[Any] = Tool(name="ls", handler=handler, read_only=True, idempotent=True)

        assert (declared.read_only, declared.destructive, declared.idempotent) == (
            spelled_out.read_only,
            spelled_out.destructive,
            spelled_out.idempotent,
        )

    def test_the_flags_can_be_restated_for_the_surroundings(self) -> None:
        # A read-only filesystem makes a listing repeatable, which its author cannot know.
        listing: Tool[Any] = Tool(name="ls", handler=handler, read_only=True)

        on_frozen_fs = replace(listing, idempotent=True)

        assert on_frozen_fs.idempotent
        assert not listing.idempotent


class TestAToolFromAnEntryPoint:
    """An entry point carries a ready tool, or a bare handler."""

    def test_a_ready_tool_is_taken_as_it_is(self) -> None:
        declared: Tool[Any] = ReadOnlyTool(name="ls", handler=handler)

        assert tool_from_handler("ls", declared) is declared

    def test_a_bare_handler_counts_as_destructive(self) -> None:
        assert tool_from_handler("shell", handler).destructive

    def test_a_name_that_disagrees_is_refused(self) -> None:
        # The entry-point name keys the catalogue, so a mismatch would hide the tool.
        with pytest.raises(TypeError, match="the names must match"):
            tool_from_handler("ls", ReadOnlyTool(name="listing", handler=handler))

    def test_something_that_is_neither_is_refused(self) -> None:
        with pytest.raises(TypeError, match="Tool or an async tool handler"):
            tool_from_handler("ls", "not a tool")
