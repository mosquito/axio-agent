"""Tests for the mode that decides what happens to a call no rule covers."""

from __future__ import annotations

import asyncio

import pytest
from axio.exceptions import GuardError
from axio.permission_policy import Approval, PermissionRequest
from axio.tool_access import Access
from textual.widgets import Input, Static

from axio_tui.app import AgentApp
from axio_tui.mode import DEFAULT, DESCRIPTIONS, ORDER, Mode, answer, badge, cycle, parse, reads_only


def request_for(
    *accesses: Access,
    tool: str = "write_file",
    read_only: bool = False,
    destructive: bool = True,
) -> PermissionRequest:
    """One request, with the flags its tool declared. The defaults are the defaults of a tool."""
    return PermissionRequest(
        tool,
        accesses,
        "{}",
        "0" * 64,
        "/tmp",
        read_only=read_only,
        destructive=destructive,
    )


class TestTheModeItself:
    """The rules the three modes follow, without an application."""

    def test_the_hotkey_visits_every_mode_and_comes_back(self) -> None:
        seen = [Mode.AUTO]
        for _ in ORDER[1:]:
            seen.append(cycle(seen[-1]))

        assert set(seen) == set(Mode)
        assert cycle(seen[-1]) is Mode.AUTO

    @pytest.mark.parametrize("name", ["ask", "AUTO", " plan "])
    def test_a_named_mode_is_accepted_in_any_case(self, name: str) -> None:
        assert parse(name) is not None

    def test_a_name_that_is_not_a_mode_is_refused(self) -> None:
        assert parse("reckless") is None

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

    async def test_auto_mode_allows_a_call_that_destroys_nothing(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test():
            await asyncio.wait_for(app.ready.wait(), 5)
            await app.set_mode(Mode.AUTO)

            approval = await app._permission_prompt(
                request_for(Access("write", "/tmp/a"), tool="append_line", destructive=False)
            )

            assert approval.decision == "allow"
            assert approval.lifetime == "once"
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

    async def test_a_session_starts_in_auto_mode(self, isolated_app: AgentApp) -> None:
        # Auto mode is the default: the agent works autonomously without stopping for prompts.
        app = isolated_app
        async with app.run_test():
            await asyncio.wait_for(app.ready.wait(), 5)

            assert app.mode is Mode.AUTO

    async def test_the_hotkey_changes_the_mode(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)

            await pilot.press("ctrl+y")

            assert app.mode is cycle(Mode.AUTO)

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

            prompt.value = "/mode reckless"
            await pilot.press("enter")

            assert app.mode is Mode.AUTO

    async def test_the_command_reports_the_mode_it_is_in(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)
            prompt = app.query_one("#input", Input)

            prompt.value = "/mode"
            await pilot.press("enter")
            await pilot.pause()

            lines = [child for child in app.query_one("#log").children if isinstance(child, Static)]
            assert "AUTO" in str(lines[-1].render())

    async def test_the_status_line_carries_the_badge(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)

            await app.set_mode(Mode.AUTO)
            await pilot.pause()

            assert "AUTO" in str(app.query_one("#status", Static).render())


class TestWhatTheFlagsDecide:
    """`answer` reads the flags a tool declared, without an application."""

    def test_plan_mode_allows_a_tool_that_declares_a_read(self) -> None:
        # The flag is enough: a reading tool needs no access descriptor to pass.
        assert answer(Mode.PLAN, request_for(tool="read_file", read_only=True)) == "allow"

    def test_plan_mode_allows_a_descriptor_that_only_reads(self) -> None:
        # The other way round: a tool that declares nothing but only reads files.
        request = request_for(Access("read", "/tmp/a"), Access("read", "/tmp/b"))

        assert answer(Mode.PLAN, request) == "allow"

    def test_plan_mode_refuses_a_change(self) -> None:
        assert answer(Mode.PLAN, request_for(Access("write", "/tmp/a"))) == "deny"

    def test_plan_mode_refuses_a_tool_that_declares_nothing(self) -> None:
        # Nothing is known about it, so plan mode must not treat it as harmless.
        assert answer(Mode.PLAN, request_for()) == "deny"

    def test_auto_mode_runs_a_call_that_destroys_nothing(self) -> None:
        # Appending a record changes something and destroys nothing, so it needs no question.
        assert answer(Mode.AUTO, request_for(tool="append_line", destructive=False)) == "allow"

    def test_auto_mode_runs_a_read(self) -> None:
        assert answer(Mode.AUTO, request_for(tool="read_file", read_only=True, destructive=False)) == "allow"

    def test_auto_mode_sends_a_destructive_call_to_the_classifier(self) -> None:
        # The one thing the agent cannot undo on its own, and a flag cannot say whether it
        # suits the task of the user.
        assert answer(Mode.AUTO, request_for(tool="shell")) == "classify"

    def test_ask_mode_asks_about_everything(self) -> None:
        for request in (
            request_for(tool="read_file", read_only=True, destructive=False),
            request_for(tool="append_line", destructive=False),
            request_for(tool="shell"),
        ):
            assert answer(Mode.ASK, request) == "ask"

    def test_a_read_only_tool_is_a_read_whatever_its_accesses_say(self) -> None:
        # A tool that reads a network service declares read_only and no file access.
        assert reads_only(request_for(tool="fetch", read_only=True))


class TestTheModeAndADestructiveCall:
    """What the application does with a destructive call in each mode."""

    async def test_auto_mode_opens_the_dialog_for_a_destructive_call(
        self, isolated_app: AgentApp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = isolated_app
        asked: list[str] = []

        async def record(application: AgentApp, request: PermissionRequest) -> Approval:
            asked.append(request.tool)
            return Approval(decision="deny", lifetime="once")

        monkeypatch.setattr("axio_tui.app.prompt_permission", record)
        async with app.run_test():
            await asyncio.wait_for(app.ready.wait(), 5)
            await app.set_mode(Mode.AUTO)

            approval = await app._permission_prompt(request_for(Access("write", "/tmp/a"), tool="shell"))

            assert asked == ["shell"]
            assert approval.decision == "deny"

    async def test_plan_mode_refuses_a_destructive_call_with_a_reason(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test():
            await asyncio.wait_for(app.ready.wait(), 5)
            await app.set_mode(Mode.PLAN)

            with pytest.raises(GuardError) as error:
                await app._permission_prompt(request_for(Access("write", "/tmp/a"), tool="shell"))

            assert "plan mode" in str(error.value).lower()


class TestTheYoloMode:
    """One mode runs everything a rule does not deny, and asks nobody."""

    def test_it_runs_a_destructive_call(self) -> None:
        assert answer(Mode.YOLO, request_for(tool="shell")) == "allow"

    def test_it_runs_a_call_that_declares_nothing(self) -> None:
        assert answer(Mode.YOLO, request_for()) == "allow"

    def test_it_never_asks_and_never_classifies(self) -> None:
        for request in (
            request_for(tool="read_file", read_only=True, destructive=False),
            request_for(tool="append", destructive=False),
            request_for(tool="shell"),
        ):
            assert answer(Mode.YOLO, request) == "allow"

    def test_it_is_not_the_default(self) -> None:
        # A mode that runs everything is chosen, never arrived at.
        assert DEFAULT is not Mode.YOLO

    def test_the_hotkey_reaches_it(self) -> None:
        assert Mode.YOLO in ORDER
        seen = [Mode.AUTO]
        for _ in ORDER[1:]:
            seen.append(cycle(seen[-1]))
        assert Mode.YOLO in seen

    def test_its_badge_is_red(self) -> None:
        # The one mode where nothing stands between the agent and a command it cannot undo.
        assert "red" in badge(Mode.YOLO)

    def test_the_command_selects_it(self) -> None:
        assert parse("yolo") is Mode.YOLO

    def test_it_says_what_it_does(self) -> None:
        assert "without asking" in DESCRIPTIONS[Mode.YOLO]
