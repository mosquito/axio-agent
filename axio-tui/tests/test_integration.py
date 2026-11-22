"""End-to-end tests of one turn: the input field, the agent, and what reaches the screen.

These drive the real application and the real agent loop, with a stub transport in place of a
provider. They cover what unit tests of a single widget cannot: that a turn finishes, that it
leaves the application usable, and that a failing provider is reported instead of swallowed.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from axio.blocks import TextBlock
from axio.events import IterationEnd, TextDelta, ToolInputDelta, ToolUseStart
from axio.testing import StubTransport
from axio.tool import ReadOnlyTool, Tool
from axio.types import StopReason, Usage
from textual.widgets import Input, Markdown, Static

from axio_tui.app import AgentApp
from axio_tui.mode import Mode
from axio_tui.toolcard import ToolCard

#: How long a turn may take in a test before it is called stuck.
TURN_TIMEOUT = 10


async def echo(message: str = "hi") -> str:
    """A tool that answers with what it was given."""
    return message


def text_answer(text: str) -> list[Any]:
    return [TextDelta(0, text), IterationEnd(1, StopReason.end_turn, Usage(10, 5))]


def tool_then_answer(tool: str, arguments: dict[str, Any], text: str) -> list[list[Any]]:
    """One turn that calls a tool, and a second that answers."""
    return [
        [
            ToolUseStart(0, "call_1", tool),
            ToolInputDelta(0, "call_1", json.dumps({"message": arguments.get("message", "hi")})),
            IterationEnd(1, StopReason.tool_use, Usage(10, 5)),
        ],
        text_answer(text),
    ]


async def run_turn(app: AgentApp, task: str) -> None:
    """Type `task`, wait for the turn it starts, and let the loop finish its work.

    The context and the widgets are written from the message loop, so a check made the moment
    the worker ends can run before the last of those writes.
    """
    app.query_one("#input", Input).value = task
    await app.query_one("#input", Input).action_submit()
    await asyncio.wait_for(wait_idle(app), TURN_TIMEOUT)
    await asyncio.sleep(0.05)


async def wait_idle(app: AgentApp) -> None:
    """Wait until the turn is over and its worker has finished.

    The flag drops before the worker leaves its cleanup, and a run started in that window is
    cancelled by the next one, because the worker is exclusive.
    """
    while app._is_running:
        await asyncio.sleep(0.01)
    worker = app._worker
    if worker is not None:
        while worker.is_running:
            await asyncio.sleep(0.01)
    # The worker object changes only when the next run starts, so this one is done with.


def transcript(app: AgentApp) -> str:
    """Everything the log shows, as one string."""
    parts = []
    for child in app.query_one("#log").children:
        if isinstance(child, Markdown):
            parts.append(child.source)
        elif isinstance(child, Static):
            parts.append(str(child.render()))
        elif isinstance(child, ToolCard):
            parts.append(str(child.title))
    return "\n".join(parts)


def arm(app: AgentApp, responses: list[list[Any]], tools: list[Tool[Any]] | None = None) -> None:
    """Put a stub transport and a known tool set behind the agent."""
    assert app._agent is not None
    app._agent.transport = StubTransport(responses)
    app._agent.providers = []
    app._agent.tools = tools or []
    app._all_tools = list(tools or [])
    app._active_tools = list(app._all_tools)


class TestOneTurn:
    """A message goes in, an answer comes out, and the application stays usable."""

    async def test_an_answer_reaches_the_transcript(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), TURN_TIMEOUT)
            arm(app, [text_answer("The answer is 42.")])

            await run_turn(app, "what is the answer")
            await pilot.pause()

            shown = transcript(app)
            assert "what is the answer" in shown
            assert "The answer is 42." in shown

    async def test_the_turn_ends_and_the_input_is_free(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), TURN_TIMEOUT)
            arm(app, [text_answer("done")])

            await run_turn(app, "first")
            await pilot.pause()

            assert not app._is_running
            assert app.query_one("#input", Input).value == ""
            assert not app.query_one("#tui-status", Static).has_class("visible")

    async def test_the_answer_is_stored_in_the_context(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), TURN_TIMEOUT)
            arm(app, [text_answer("stored")])

            await run_turn(app, "remember this")
            await pilot.pause()

            history = await app._chat_context.get_history()
            texts = [
                "".join(block.text for block in message.content if isinstance(block, TextBlock)) for message in history
            ]
            assert any("remember this" in text for text in texts)
            assert any("stored" in text for text in texts)

    async def test_a_second_turn_follows_the_first(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), TURN_TIMEOUT)
            arm(app, [text_answer("one"), text_answer("two")])

            await run_turn(app, "first")
            await run_turn(app, "second")
            await pilot.pause()

            shown = transcript(app)
            assert "one" in shown and "two" in shown


class TestATurnThatCallsATool:
    """A tool call gets a card, and the card says what the tool is."""

    async def test_a_card_appears_and_completes(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), TURN_TIMEOUT)
            # Auto mode, so the reading call runs instead of waiting on a dialog.
            await app.set_mode(Mode.AUTO)
            arm(
                app,
                tool_then_answer("echo", {"message": "hi"}, "used the tool"),
                [ReadOnlyTool(name="echo", handler=echo)],
            )

            await run_turn(app, "use the tool")
            await pilot.pause()

            cards = [child for child in app.query_one("#log").children if isinstance(child, ToolCard)]
            assert len(cards) == 1
            assert cards[0].status is True
            assert "echo" in str(cards[0].title)
            assert "used the tool" in transcript(app)

    async def test_a_reading_tool_runs_without_a_question(self, isolated_app: AgentApp) -> None:
        # Auto mode allows a call that destroys nothing, so no dialog opens.
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), TURN_TIMEOUT)
            await app.set_mode(Mode.AUTO)
            arm(app, tool_then_answer("echo", {"message": "hi"}, "done"), [ReadOnlyTool(name="echo", handler=echo)])

            await run_turn(app, "read something")
            await pilot.pause()

            assert app.screen is app.screen_stack[0]
            assert "done" in transcript(app)


class TestAProviderThatFails:
    """A failing provider is reported, and the application survives it."""

    async def test_the_error_reaches_the_transcript(self, isolated_app: AgentApp) -> None:
        # This is the shape of an Antigravity 403: the transport raises inside the stream.
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), TURN_TIMEOUT)
            arm(app, [[RuntimeError("Antigravity HTTP 403 (permission; unknown).")]])

            await run_turn(app, "test")
            await pilot.pause()

            assert "403" in transcript(app)
            assert not app._is_running

    async def test_a_turn_after_a_failure_still_works(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), TURN_TIMEOUT)
            arm(app, [[RuntimeError("HTTP 403")], text_answer("recovered")])

            await run_turn(app, "first")
            await run_turn(app, "second")
            await pilot.pause()

            assert "recovered" in transcript(app)

    async def test_the_run_status_goes_away_after_a_failure(self, isolated_app: AgentApp) -> None:
        # A spinner left running would say the agent is still working.
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), TURN_TIMEOUT)
            arm(app, [[RuntimeError("HTTP 403")]])

            await run_turn(app, "test")
            await pilot.pause()

            assert not app.query_one("#tui-status", Static).has_class("visible")
            assert app._run_timer is None


class TestInputDuringATurn:
    """A message typed while the agent runs enters the conversation between turns."""

    async def test_it_reaches_the_context_of_the_same_run(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), TURN_TIMEOUT)
            await app.set_mode(Mode.AUTO)
            arm(app, tool_then_answer("echo", {"message": "hi"}, "done"), [ReadOnlyTool(name="echo", handler=echo)])

            app.query_one("#input", Input).value = "start"
            await app.query_one("#input", Input).action_submit()
            # The turn is running now, so this one is queued.
            app.query_one("#input", Input).value = "and also check the tests"
            await app.query_one("#input", Input).action_submit()
            await asyncio.wait_for(wait_idle(app), TURN_TIMEOUT)
            await pilot.pause()

            history = await app._chat_context.get_history()
            stored = " | ".join(
                "".join(block.text for block in message.content if isinstance(block, TextBlock)) for message in history
            )
            assert "and also check the tests" in stored
            assert app._pending_input.empty()
