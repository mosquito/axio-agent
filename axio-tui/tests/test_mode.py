"""Tests for the mode that decides what happens to a call no rule covers."""

from __future__ import annotations

import asyncio

import pytest
from axio.exceptions import GuardError
from axio.permission_policy import PermissionRequest
from axio.tool_access import Access
from textual.widgets import Input, Static

from axio_tui.app import AgentApp
from axio_tui.mode import DESCRIPTIONS, ORDER, Mode, badge, cycle, parse, reads_only


def request_for(*accesses: Access, tool: str = "write_file") -> PermissionRequest:
    return PermissionRequest(tool, accesses, "{}", "0" * 64, "/tmp")


class TestTheModeItself:
    """The rules the three modes follow, without an application."""

    def test_the_hotkey_visits_every_mode_and_comes_back(self) -> None:
        seen = [Mode.ASK]
        for _ in ORDER[1:]:
            seen.append(cycle(seen[-1]))

        assert set(seen) == set(Mode)
        assert cycle(seen[-1]) is Mode.ASK

    @pytest.mark.parametrize("name", ["ask", "AUTO", " plan "])
    def test_a_named_mode_is_accepted_in_any_case(self, name: str) -> None:
        assert parse(name) is not None

    def test_a_name_that_is_not_a_mode_is_refused(self) -> None:
        assert parse("yolo") is None

    def test_every_mode_has_a_badge_and_a_description(self) -> None:
        for mode in Mode:
            assert mode.upper() in badge(mode)
            assert DESCRIPTIONS[mode]

    def test_a_call_that_only_reads_is_a_read(self) -> None:
        assert reads_only(request_for(Access("read", "/tmp/a"), Access("read", "/tmp/b")))

    def test_a_call_that_also_writes_is_not(self) -> None:
        assert not reads_only(request_for(Access("read", "/tmp/a"), Access("write", "/tmp/b")))

    def test_a_call_that_declares_nothing_is_not_a_read(self) -> None:
        # Nothing is known about it, so plan mode must not treat it as harmless.
        assert not reads_only(request_for())


class TestWhatTheModeAnswers:
    """What the application answers for a call that needs permission."""

    async def test_auto_mode_allows_without_a_dialog(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test():
            await asyncio.wait_for(app.ready.wait(), 5)
            await app.set_mode(Mode.AUTO)

            answer = await app._permission_prompt(request_for(Access("write", "/tmp/a")))

            assert answer.decision == "allow"
            assert answer.lifetime == "once"
            assert app.screen is app.screen_stack[0]

    async def test_plan_mode_allows_a_read(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test():
            await asyncio.wait_for(app.ready.wait(), 5)
            await app.set_mode(Mode.PLAN)

            answer = await app._permission_prompt(request_for(Access("read", "/tmp/a"), tool="read_file"))

            assert answer.decision == "allow"

    async def test_plan_mode_refuses_a_change_and_says_why(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test():
            await asyncio.wait_for(app.ready.wait(), 5)
            await app.set_mode(Mode.PLAN)

            with pytest.raises(GuardError) as error:
                await app._permission_prompt(request_for(Access("write", "/tmp/a")))

            assert "plan mode" in str(error.value).lower()
            assert "write_file" in str(error.value)


class TestHowTheModeIsChanged:
    """The hotkey, the command and the badge."""

    async def test_a_session_starts_in_ask_mode(self, isolated_app: AgentApp) -> None:
        # A mode that approves calls is not carried over from a previous session.
        app = isolated_app
        async with app.run_test():
            await asyncio.wait_for(app.ready.wait(), 5)

            assert app.mode is Mode.ASK

    async def test_the_hotkey_changes_the_mode(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)

            await pilot.press("ctrl+y")

            assert app.mode is cycle(Mode.ASK)

    async def test_the_command_selects_a_mode(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)
            prompt = app.query_one("#input", Input)

            prompt.value = "/mode auto"
            await pilot.press("enter")

            assert app.mode is Mode.AUTO

    async def test_the_command_refuses_a_mode_it_does_not_have(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)
            prompt = app.query_one("#input", Input)

            prompt.value = "/mode yolo"
            await pilot.press("enter")

            assert app.mode is Mode.ASK

    async def test_the_command_reports_the_mode_it_is_in(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)
            prompt = app.query_one("#input", Input)

            prompt.value = "/mode"
            await pilot.press("enter")
            await pilot.pause()

            lines = [child for child in app.query_one("#log").children if isinstance(child, Static)]
            assert "ASK" in str(lines[-1].render())

    async def test_the_status_line_carries_the_badge(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)

            await app.set_mode(Mode.AUTO)
            await pilot.pause()

            assert "AUTO" in str(app.query_one("#status", Static).render())
