"""Tests for the reasoning effort of the chat model."""

from __future__ import annotations

import asyncio
from typing import Any, ClassVar

import pytest
from axio.models import ModelSpec
from axio.types import Usage
from axio.usage import ContextUsage
from textual.widgets import Input, Static

from axio_tui.app import AgentApp, ModelRole
from axio_tui.thinking import DEFAULT, ThinkingSelectScreen, apply, read
from axio_tui.transport_registry import RoleBinding


class LevelTransport:
    """A transport of the OpenAI kind: named levels and `reasoning_effort`."""

    supports_thinking: ClassVar[bool] = True

    def __init__(self) -> None:
        self.model = object()
        self.reasoning_effort: str | None = None

    @staticmethod
    def supported_thinking_levels(model: object) -> tuple[str, ...]:
        return ("low", "medium", "high")


class OptionTransport:
    """A transport of the Google kind: `get_thinking_options` and a level or a budget."""

    def __init__(self, levels: tuple[str, ...] | None) -> None:
        self.levels = levels
        self.thinking_level: str | None = None
        self.thinking_budget: int | None = None

    def get_thinking_options(self) -> tuple[str, ...] | None:
        return self.levels


class ConfiguringTransport:
    """A transport that validates the value itself."""

    def __init__(self) -> None:
        self.state = "off"

    def describe_thinking(self) -> str:
        return f"Thinking: {self.state}. Valid levels: on, off, default."

    def configure_thinking(self, value: str) -> str:
        if value not in {"on", "off", "default"}:
            raise ValueError("This transport accepts thinking on, off, or default.")
        self.state = value
        return self.describe_thinking()


class Unsupported:
    """A transport with no reasoning setting at all."""

    supports_thinking: ClassVar[bool] = False


class TestReadingTheSetting:
    """One state over the three conventions the transports use."""

    def test_named_levels_and_the_level_in_use(self) -> None:
        transport = LevelTransport()
        transport.reasoning_effort = "high"

        state = read(transport)

        assert state.supported
        assert state.levels == ("low", "medium", "high")
        assert state.current == "high"
        assert state.options == (DEFAULT, "low", "medium", "high")

    def test_a_model_with_no_levels_takes_a_budget(self) -> None:
        transport = OptionTransport(None)
        transport.thinking_budget = 4096

        state = read(transport)

        assert state.budget and not state.levels
        assert state.current == "4096"

    def test_a_transport_that_validates_its_own_value(self) -> None:
        state = read(ConfiguringTransport())

        assert state.supported and state.free
        assert "on, off, default" in state.report()

    def test_a_transport_with_no_setting_has_none(self) -> None:
        for transport in (Unsupported(), object(), None):
            assert not read(transport).supported

    def test_nothing_set_reads_as_the_default(self) -> None:
        assert DEFAULT in read(LevelTransport()).report()


class TestApplyingTheSetting:
    """What each kind of transport accepts, and what it refuses."""

    def test_a_level_is_matched_without_regard_to_case(self) -> None:
        transport = LevelTransport()

        state = apply(transport, "HIGH")

        assert transport.reasoning_effort == "high"
        assert state.current == "high"

    def test_the_default_clears_the_level(self) -> None:
        transport = LevelTransport()
        apply(transport, "high")

        apply(transport, DEFAULT)

        assert transport.reasoning_effort is None

    def test_a_level_the_model_does_not_have_is_refused(self) -> None:
        transport = LevelTransport()

        with pytest.raises(ValueError, match="not a level"):
            apply(transport, "extreme")

        assert transport.reasoning_effort is None

    def test_a_level_transport_of_the_other_kind_is_set_too(self) -> None:
        transport = OptionTransport(("LOW", "HIGH"))

        apply(transport, "high")

        assert transport.thinking_level == "HIGH"
        assert transport.thinking_budget is None

    def test_a_budget_model_takes_a_number(self) -> None:
        transport = OptionTransport(None)

        state = apply(transport, "8192")

        assert transport.thinking_budget == 8192
        assert state.current == "8192"

    def test_a_budget_model_refuses_a_word(self) -> None:
        transport = OptionTransport(None)

        with pytest.raises(ValueError, match="number of tokens"):
            apply(transport, "high")

    def test_a_level_model_refuses_a_number(self) -> None:
        transport = OptionTransport(("LOW", "HIGH"))

        with pytest.raises(ValueError, match="not a level"):
            apply(transport, "8192")

    def test_a_configuring_transport_decides_for_itself(self) -> None:
        transport = ConfiguringTransport()

        apply(transport, "on")

        assert transport.state == "on"
        with pytest.raises(ValueError):
            apply(transport, "sometimes")

    def test_a_transport_with_no_setting_refuses_every_value(self) -> None:
        with pytest.raises(ValueError, match="no reasoning effort"):
            apply(Unsupported(), "high")

    def test_an_empty_value_is_refused(self) -> None:
        with pytest.raises(ValueError, match="Give a level"):
            apply(LevelTransport(), "  ")


class TestTheRoles:
    """The roles a model can be bound to."""

    def test_the_reasoning_role_is_gone(self) -> None:
        # It was in the menu and did nothing: reasoning is how the chat model generates, not a
        # separate agent.
        assert not hasattr(ModelRole, "REASONING")
        assert {role.value for role in ModelRole} == {"chat", "compact", "subagent", "guard", "vision"}


class TestTheApplication:
    """The command, the status line and what is saved for the model."""

    async def test_usage_after_context_replacement(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)
            await app._chat_context.add_usage(Usage(100, 2, cache_read_tokens=75), model="demo", cost=0.01)
            app._chat_model = ModelSpec("demo", context_window=200, auto_compact_token_limit=101)
            await app._chat_context.set_context_usage(ContextUsage(last_usage=Usage(100, 2)))
            await app._refresh_token_totals()
            assert app._should_compact()
            assert "~102 / 200" in str(app.query_one("#status", Static).render())
            await app._replace_context([])
            assert not app._should_compact()
            await app._refresh_token_totals()
            assert "75 (75%)" in str(app.query_one("#status", Static).render())
            app.query_one("#input", Input).value = "/usage"
            await pilot.press("enter")
            await pilot.pause()
            lines = [child for child in app.query_one("#log").children if isinstance(child, Static)]
            report = str(lines[-1].render())
            assert "demo" in report and "75 cached" in report and "$0.01" in report

    async def test_the_command_reports_a_model_with_no_setting(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)

            app.query_one("#input", Input).value = "/thinking"
            await pilot.press("enter")
            await pilot.pause()

            lines = [child for child in app.query_one("#log").children if isinstance(child, Static)]
            assert "no reasoning effort" in str(lines[-1].render())

    async def test_the_command_sets_and_saves_the_level(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)
            app._chat_transport = LevelTransport()

            app.query_one("#input", Input).value = "/thinking high"
            await pilot.press("enter")
            await pilot.pause()

            assert app._chat_transport.reasoning_effort == "high"
            key = app._thinking_key()
            assert key is not None
            assert await app._config.get(key) == "high"
            assert "Thinking: high" in str(app.query_one("#status", Static).render())

    async def test_a_level_the_model_refuses_changes_nothing(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)
            app._chat_transport = LevelTransport()

            app.query_one("#input", Input).value = "/thinking extreme"
            await pilot.press("enter")
            await pilot.pause()

            assert app._chat_transport.reasoning_effort is None
            lines = [child for child in app.query_one("#log").children if isinstance(child, Static)]
            assert "not a level" in str(lines[-1].render())

    async def test_the_saved_level_is_applied_to_a_new_transport(self, isolated_app: AgentApp) -> None:
        # A transport is rebuilt on every model change and carries no setting of its own.
        app = isolated_app
        async with app.run_test():
            await asyncio.wait_for(app.ready.wait(), 5)
            key = app._thinking_key()
            assert key is not None
            await app._config.set(key, "medium")
            app._chat_transport = LevelTransport()

            await app._restore_thinking()

            assert app._chat_transport.reasoning_effort == "medium"

    async def test_a_saved_level_the_model_lost_is_dropped(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test():
            await asyncio.wait_for(app.ready.wait(), 5)
            key = app._thinking_key()
            assert key is not None
            await app._config.set(key, "extreme")
            app._chat_transport = LevelTransport()

            await app._restore_thinking()

            assert app._chat_transport.reasoning_effort is None
            assert not await app._config.get(key)

    async def test_the_level_is_saved_for_one_model_only(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test():
            await asyncio.wait_for(app.ready.wait(), 5)
            first = app._thinking_key()

            app._role_bindings[ModelRole.CHAT] = RoleBinding(transport="fake", model=ModelSpec(id="other"))

            assert first != app._thinking_key()

    async def test_the_dialog_offers_the_levels_of_the_model(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)
            app._chat_transport = LevelTransport()

            app._show_thinking_select()
            await pilot.pause()

            assert isinstance(app.screen, ThinkingSelectScreen)
            assert app.screen.state.options == (DEFAULT, "low", "medium", "high")

    async def test_the_dialog_sets_what_was_chosen(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)
            app._chat_transport = LevelTransport()
            app._show_thinking_select()
            await pilot.pause()

            app.screen.dismiss("high")
            await pilot.pause()
            await pilot.pause()

            assert app._chat_transport.reasoning_effort == "high"

    async def test_a_model_with_no_levels_gets_no_dialog(self, isolated_app: AgentApp) -> None:
        app = isolated_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)
            app._chat_transport = OptionTransport(None)

            app._show_thinking_select()
            await pilot.pause()

            assert not isinstance(app.screen, ThinkingSelectScreen)


def transport_states() -> list[Any]:
    """Every transport kind the tests above cover, for the report line."""
    return [LevelTransport(), OptionTransport(("LOW",)), OptionTransport(None), ConfiguringTransport()]


@pytest.mark.parametrize("transport", transport_states())
def test_every_supported_transport_has_something_to_report(transport: Any) -> None:
    state = read(transport)

    assert state.supported
    assert state.report()
