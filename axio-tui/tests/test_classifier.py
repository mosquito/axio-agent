"""Tests for the classifier that judges a destructive call in auto mode."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Literal

import pytest
from axio.exceptions import GuardError
from axio.permission_policy import Approval, PermissionRequest
from axio.tool import Tool
from axio.tool_access import Access
from textual.widgets import Static

from axio_tui.app import AgentApp
from axio_tui.mode import Mode, answer


@dataclass(frozen=True, slots=True)
class Verdict:
    """What a classifier answers, in the shape `LLMGuard.assess` returns."""

    verdict: Literal["SAFE", "RISKY", "DENY"]
    reason: str = "because"
    category: str = "test"


class Classifier:
    """A classifier that answers with the verdict it was given."""

    def __init__(self, verdict: Verdict | None = None, *, fail: bool = False) -> None:
        self.verdict = verdict or Verdict("SAFE")
        self.fail = fail
        self.judged: list[str] = []

    async def assess(self, tool: Tool[Any], **kwargs: Any) -> Verdict:
        self.judged.append(tool.name)
        if self.fail:
            raise RuntimeError("the classifier is unreachable")
        return self.verdict


async def destructive_call(value: str = "x") -> str:
    """A handler that stands in for a destructive tool."""
    return value


def request_for(tool: str = "shell", arguments: str = '{"command": "rm -rf build"}') -> PermissionRequest:
    return PermissionRequest(tool, (Access("write", "/tmp/a"),), arguments, "0" * 64, "/tmp")


def install(app: AgentApp, classifier: Classifier | None, tool: Tool[Any] | None) -> None:
    """Give the application a classifier and the tool a call names."""
    if classifier is None:
        app._guard_instances.pop("llm", None)
    else:
        app._guard_instances["llm"] = classifier  # type: ignore[assignment]
    app._all_tools = [tool] if tool is not None else []
    app._active_tools = list(app._all_tools)


def meta_lines(app: AgentApp) -> list[str]:
    return [str(child.render()) for child in app.query_one("#log").children if isinstance(child, Static)]


class TestTheModeSendsDestructiveCallsToTheClassifier:
    """Auto mode answers `classify`, and the other modes do not."""

    def test_auto_mode_classifies_a_destructive_call(self) -> None:
        assert answer(Mode.AUTO, request_for()) == "classify"

    def test_auto_mode_runs_a_call_that_destroys_nothing(self) -> None:
        request = PermissionRequest("append", (), "{}", "0" * 64, "/tmp", destructive=False)

        assert answer(Mode.AUTO, request) == "allow"

    def test_the_other_modes_never_classify(self) -> None:
        assert answer(Mode.ASK, request_for()) == "ask"
        assert answer(Mode.PLAN, request_for()) == "deny"


class TestWhatTheVerdictDoes:
    """The verdict is the answer, and every one of them reaches the transcript."""

    async def test_safe_runs_the_call_without_asking(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)
            await app.set_mode(Mode.AUTO)
            classifier = Classifier(Verdict("SAFE", "removes a build directory the user asked to clean"))
            install(app, classifier, Tool(name="shell", handler=destructive_call))

            approval = await app._permission_prompt(request_for())
            await pilot.pause()

            assert approval == Approval(decision="allow", lifetime="once")
            assert classifier.judged == ["shell"]
            assert app.screen is app.screen_stack[0]
            assert "SAFE" in meta_lines(app)[-1]

    async def test_deny_refuses_the_call_and_tells_the_model(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)
            await app.set_mode(Mode.AUTO)
            install(
                app,
                Classifier(Verdict("DENY", "deletes the source tree")),
                Tool(name="shell", handler=destructive_call),
            )

            with pytest.raises(GuardError, match="deletes the source tree"):
                await app._permission_prompt(request_for())
            await pilot.pause()

            assert "DENY" in meta_lines(app)[-1]

    async def test_risky_asks_the_user_and_passes_the_reason(
        self, isolated_app: AgentApp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = isolated_app
        seen: list[str] = []

        async def prompt(application: AgentApp, request: PermissionRequest) -> Approval:
            seen.append(request.reason)
            return Approval(decision="deny", lifetime="once")

        monkeypatch.setattr("axio_tui.app.prompt_permission", prompt)
        async with app.run_test():
            await asyncio.wait_for(app.ready.wait(), 5)
            await app.set_mode(Mode.AUTO)
            install(
                app,
                Classifier(Verdict("RISKY", "may remove files the user needs")),
                Tool(name="shell", handler=destructive_call),
            )

            await app._permission_prompt(request_for())

            assert len(seen) == 1
            assert "may remove files the user needs" in seen[0]

    async def test_a_classifier_that_fails_sends_the_call_to_the_user(
        self, isolated_app: AgentApp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Silence does not approve anything.
        app = isolated_app
        asked = 0

        async def prompt(application: AgentApp, request: PermissionRequest) -> Approval:
            nonlocal asked
            asked += 1
            return Approval(decision="deny", lifetime="once")

        monkeypatch.setattr("axio_tui.app.prompt_permission", prompt)
        async with app.run_test():
            await asyncio.wait_for(app.ready.wait(), 5)
            await app.set_mode(Mode.AUTO)
            install(app, Classifier(fail=True), Tool(name="shell", handler=destructive_call))

            with pytest.raises(RuntimeError):
                await app._permission_prompt(request_for())

            assert asked == 0

    async def test_no_classifier_sends_the_call_to_the_user(
        self, isolated_app: AgentApp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = isolated_app
        asked = 0

        async def prompt(application: AgentApp, request: PermissionRequest) -> Approval:
            nonlocal asked
            asked += 1
            return Approval(decision="deny", lifetime="once")

        monkeypatch.setattr("axio_tui.app.prompt_permission", prompt)
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)
            await app.set_mode(Mode.AUTO)
            install(app, None, Tool(name="shell", handler=destructive_call))

            await app._permission_prompt(request_for())
            await pilot.pause()

            assert asked == 1
            assert "No classifier is configured" in meta_lines(app)[-1]

    async def test_an_unknown_tool_sends_the_call_to_the_user(
        self, isolated_app: AgentApp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The classifier judges a tool, so a call whose tool is gone cannot be judged.
        app = isolated_app
        asked = 0

        async def prompt(application: AgentApp, request: PermissionRequest) -> Approval:
            nonlocal asked
            asked += 1
            return Approval(decision="deny", lifetime="once")

        monkeypatch.setattr("axio_tui.app.prompt_permission", prompt)
        async with app.run_test():
            await asyncio.wait_for(app.ready.wait(), 5)
            await app.set_mode(Mode.AUTO)
            install(app, Classifier(), None)

            # A name no provider offers: the local provider really is loaded here, so `shell`
            # would be found.
            await app._permission_prompt(request_for(tool="gone__tool"))

            assert asked == 1

    async def test_arguments_that_do_not_parse_still_reach_the_classifier(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test():
            await asyncio.wait_for(app.ready.wait(), 5)
            await app.set_mode(Mode.AUTO)
            classifier = Classifier(Verdict("SAFE"))
            install(app, classifier, Tool(name="shell", handler=destructive_call))

            await app._permission_prompt(request_for(arguments="not json"))

            assert classifier.judged == ["shell"]


class TestTheAdviceIsNotAskedTwice:
    """The policy reviews before the prompt, and auto mode reviews inside it."""

    async def test_auto_mode_gives_no_advice(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test():
            await asyncio.wait_for(app.ready.wait(), 5)
            await app.set_mode(Mode.AUTO)
            classifier = Classifier()
            install(app, classifier, Tool(name="shell", handler=destructive_call))

            assert await app._permission_advice(Tool(name="shell", handler=destructive_call), {}) == ""
            assert classifier.judged == []

    async def test_ask_mode_still_asks_for_advice(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test():
            await asyncio.wait_for(app.ready.wait(), 5)
            await app.set_mode(Mode.ASK)
            classifier = Classifier()
            install(app, classifier, Tool(name="shell", handler=destructive_call))
            app._guard_tool_map["llm"] = {"shell"}

            advice = await app._permission_advice(Tool(name="shell", handler=destructive_call), {})

            assert advice
