"""Tests for what a tool says about its own effects."""

from __future__ import annotations

from typing import Any

import pytest

from axio.tool import DestructiveTool, ReadOnlyTool, Safety, Tool, destructive_tool, read_only_tool


async def plain(value: str) -> str:
    """A handler that declares nothing."""
    return value


@read_only_tool
async def peek(value: str) -> str:
    """A handler that changes nothing."""
    return value


@destructive_tool
async def wipe(value: str) -> str:
    """A handler that removes something."""
    return value


class TestTheFlagsOnATool:
    """A tool carries the three flags whether or not the handler declared them."""

    def test_nothing_is_claimed_by_default(self) -> None:
        tool: Tool[Any] = Tool(name="plain", handler=plain)

        assert not tool.read_only
        assert not tool.destructive
        assert not tool.idempotent

    def test_nothing_outside_the_tool_can_set_them(self) -> None:
        # A tool knows its own implementation and nothing outside it does, so the flags are
        # not arguments. They come from the handler or from the tool class.
        for flag in ("read_only", "destructive", "idempotent"):
            with pytest.raises(TypeError, match=flag):
                Tool(name="plain", handler=plain, **{flag: True})  # type: ignore[arg-type]


class TestWhatAHandlerDeclares:
    """A handler declares its effects once, and every tool that binds it carries them."""

    def test_a_read_only_handler_makes_a_read_only_tool(self) -> None:
        tool: Tool[Any] = Tool(name="peek", handler=peek)

        assert tool.read_only and tool.idempotent
        assert not tool.destructive

    def test_a_destructive_handler_makes_a_destructive_tool(self) -> None:
        tool: Tool[Any] = Tool(name="wipe", handler=wipe)

        assert tool.destructive
        assert not tool.read_only
        assert not tool.idempotent

    def test_a_class_and_a_handler_that_disagree_are_refused(self) -> None:
        # Both know the implementation, so a disagreement is a mistake, not a choice.
        with pytest.raises(ValueError, match="declares the opposite"):
            ReadOnlyTool(name="wipe", handler=wipe)
        with pytest.raises(ValueError, match="declares the opposite"):
            DestructiveTool(name="peek", handler=peek)

    def test_a_declaration_that_is_not_a_safety_is_ignored(self) -> None:
        async def odd(value: str) -> str:
            """A handler whose declaration is of the wrong type."""
            return value

        odd.__axio_safety__ = "read-only"  # type: ignore[attr-defined]

        assert not Tool(name="odd", handler=odd).read_only

    def test_the_declaration_survives_a_wrapped_handler(self) -> None:
        # The local provider wraps each handler with functools.wraps, which copies __dict__.
        from functools import wraps

        @wraps(peek)
        async def bound(**values: str) -> str:
            return await peek(**values)

        assert Tool(name="peek", handler=bound).read_only


class TestTheSpecialisedClasses:
    """Two classes carry the flags so a provider does not repeat them."""

    def test_a_read_only_tool_changes_nothing(self) -> None:
        tool: Tool[Any] = ReadOnlyTool(name="peek", handler=plain)

        assert tool.read_only and tool.idempotent
        assert not tool.destructive

    def test_a_destructive_tool_says_so(self) -> None:
        tool: Tool[Any] = DestructiveTool(name="wipe", handler=plain)

        assert tool.destructive
        assert not tool.read_only

    def test_a_read_only_tool_is_a_tool(self) -> None:
        assert isinstance(ReadOnlyTool(name="peek", handler=plain), Tool)
        assert isinstance(DestructiveTool(name="wipe", handler=plain), Tool)

    def test_a_class_keeps_what_it_states_over_the_handler_default(self) -> None:
        # A handler that declares nothing leaves the flags of its class alone.
        assert ReadOnlyTool(name="peek", handler=plain).read_only
        assert DestructiveTool(name="wipe", handler=plain).destructive

    async def test_the_classes_call_their_handler(self) -> None:
        assert await ReadOnlyTool(name="peek", handler=plain)(value="x") == "x"


class TestTheDeclaration:
    """The decorators leave the handler callable and attach one declaration."""

    def test_a_decorator_returns_the_same_handler(self) -> None:
        async def handler(value: str) -> str:
            """A handler."""
            return value

        assert read_only_tool(handler) is handler

    def test_a_read_only_declaration_says_it_can_be_repeated(self) -> None:
        assert peek.__axio_safety__ == Safety(read_only=True, idempotent=True)  # type: ignore[attr-defined]

    def test_a_destructive_declaration_claims_nothing_else(self) -> None:
        assert wipe.__axio_safety__ == Safety(destructive=True)  # type: ignore[attr-defined]


class TestRestatingTheEffects:
    """A caller knows the surroundings, and restates the effects for them."""

    async def test_a_restated_tool_keeps_everything_else(self) -> None:
        # A read-only filesystem makes a listing repeatable, which the handler cannot know.
        listing: Tool[Any] = Tool(name="ls", handler=plain)

        on_frozen_fs = listing.with_safety(Safety(read_only=True, idempotent=True))

        assert on_frozen_fs.safety == Safety(read_only=True, idempotent=True)
        assert on_frozen_fs.name == listing.name
        assert on_frozen_fs.input_schema == listing.input_schema
        assert await on_frozen_fs(value="x") == "x"

    def test_the_tool_it_came_from_is_unchanged(self) -> None:
        listing: Tool[Any] = Tool(name="peek", handler=peek)

        listing.with_safety(Safety(destructive=True))

        assert listing.safety == Safety(read_only=True, idempotent=True)

    def test_a_sandbox_can_take_the_destructive_flag_off(self) -> None:
        command: Tool[Any] = Tool(name="wipe", handler=wipe)

        sandboxed = command.with_safety(Safety(read_only=True, idempotent=True))

        assert sandboxed.read_only and not sandboxed.destructive

    def test_the_conflict_is_still_refused(self) -> None:
        with pytest.raises(ValueError, match="both read-only and destructive"):
            Tool(name="plain", handler=plain).with_safety(Safety(read_only=True, destructive=True))

    def test_the_flags_read_back_as_one_value(self) -> None:
        assert Tool(name="peek", handler=peek).safety == Safety(read_only=True, idempotent=True)
        assert Tool(name="wipe", handler=wipe).safety == Safety(destructive=True)
