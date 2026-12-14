"""Tests for what happens to a message typed while the agent is running."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from axio.blocks import TextBlock
from axio.messages import Message
from textual.widgets import Static

from axio_tui.app import AgentApp


def texts(messages: Sequence[Message]) -> list[str]:
    """The text of each message, which is what the model reads."""
    return ["".join(block.text for block in message.content if isinstance(block, TextBlock)) for message in messages]


async def test_a_queued_message_reaches_the_context_before_the_next_turn(isolated_app: AgentApp) -> None:
    # A turn reads the history again, so a message placed here reaches the model on the next
    # turn instead of waiting for the whole run to end.
    app = isolated_app
    async with app.run_test():
        await asyncio.wait_for(app.ready.wait(), 5)
        widget = Static("")
        app._pending_input.put_nowait(("also check the tests", widget))

        await app._take_queued_input(2)

        stored = texts(await app._chat_context.get_history())
        assert any("also check the tests" in text for text in stored)
        assert app._pending_input.empty()
        assert "queued" not in str(widget.render())


async def test_the_first_turn_carries_the_task_itself(isolated_app: AgentApp) -> None:
    # Taking the queue on the first turn would put a later message before the task.
    app = isolated_app
    async with app.run_test():
        await asyncio.wait_for(app.ready.wait(), 5)
        app._pending_input.put_nowait(("later", Static("")))

        await app._take_queued_input(1)

        assert not app._pending_input.empty()


async def test_every_queued_message_is_taken_in_order(isolated_app: AgentApp) -> None:
    app = isolated_app
    async with app.run_test():
        await asyncio.wait_for(app.ready.wait(), 5)
        for message in ("first", "second", "third"):
            app._pending_input.put_nowait((message, Static("")))

        await app._take_queued_input(3)

        stored = " | ".join(texts(await app._chat_context.get_history()))
        assert stored.index("first") < stored.index("second") < stored.index("third")


async def test_an_empty_queue_adds_nothing(isolated_app: AgentApp) -> None:
    app = isolated_app
    async with app.run_test():
        await asyncio.wait_for(app.ready.wait(), 5)
        before = len(await app._chat_context.get_history())

        await app._take_queued_input(2)

        assert len(await app._chat_context.get_history()) == before


async def test_the_agent_takes_the_queue_before_each_turn(isolated_app: AgentApp) -> None:
    # The hook is what the agent calls before it reads the history.
    app = isolated_app
    async with app.run_test():
        await asyncio.wait_for(app.ready.wait(), 5)

        assert app._agent is not None
        assert app._agent.before_turn == app._take_queued_input


class TestTheRunStatus:
    """The line that says a run is alive, and what it is doing."""

    async def test_it_appears_before_the_model_answers(self, isolated_app: AgentApp) -> None:
        # Nothing arrives between the request and the first token, which is the wait that read
        # as a frozen interface.
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)
            app._is_running = True

            app._start_run_status()
            await pilot.pause()

            line = app.query_one("#tui-status", Static)
            assert line.has_class("visible")
            assert "waiting for the model" in str(line.render())

    async def test_the_spinner_keeps_moving_while_the_model_is_quiet(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)
            app._is_running = True
            app._start_run_status()

            first = str(app.query_one("#tui-status", Static).render())
            await pilot.pause(0.4)
            second = str(app.query_one("#tui-status", Static).render())

            assert first != second

    async def test_the_phase_follows_the_run(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)
            app._is_running = True
            app._start_run_status()

            app._set_run_phase("running shell")
            await pilot.pause(0.2)

            assert "running shell" in str(app.query_one("#tui-status", Static).render())

    async def test_what_the_model_says_joins_the_phase(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)
            app._is_running = True
            app._start_run_status()

            app._on_agent_status("Checking the test suite")
            await pilot.pause()

            assert "Checking the test suite" in str(app.query_one("#tui-status", Static).render())

    async def test_a_new_phase_drops_the_old_message(self, isolated_app: AgentApp) -> None:
        # The message belongs to what the model was doing, not to what it does next.
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)
            app._is_running = True
            app._start_run_status()
            app._on_agent_status("Reading the files")

            app._set_run_phase("writing the answer")
            await pilot.pause(0.2)

            assert "Reading the files" not in str(app.query_one("#tui-status", Static).render())

    async def test_the_line_goes_when_the_run_ends(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)
            app._is_running = True
            app._start_run_status()

            app._is_running = False
            app._hide_agent_status()
            await pilot.pause()

            assert not app.query_one("#tui-status", Static).has_class("visible")
            assert app._run_timer is None
