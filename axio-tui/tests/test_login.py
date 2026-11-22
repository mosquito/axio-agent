"""Tests for signing an account in and out of a transport."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from axio.models import Capability, ModelRegistry, ModelSpec
from axio.transport import TransportCatalog, TransportEntry
from axio_tools_local.paths import LocalPaths as Workspace
from textual.widgets import Button, Input, Static

from axio_tui.app import AgentApp, ModelRole
from axio_tui.login import ID_LENGTH, NO_ACCOUNT, AccountScreen, LoginScreen, account_label, account_lines
from axio_tui.options import StartupOptions


def failing_account_id(transport: Any) -> str:
    """Stand in for a transport that cannot name its account."""
    raise RuntimeError("no account")


class Account:
    """The account operations of a transport, as `TransportAuth` declares them."""

    def __init__(self, *, fail: bool = False, account: str = "acc-1") -> None:
        self.fail = fail
        self.account = account
        self.signed_in: list[str | None] = []
        self.selected: list[str] = []
        self.logged_out = 0

    async def has_accounts(self, credentials: Path | None = None) -> bool:
        return bool(self.account)

    async def describe_accounts(self, credentials: Path | None, transport: Any) -> str:
        return "acc-1  someone@example.com  selected, active\nacc-2  other@example.com"

    async def prompt_login_if_needed(self, credentials: Path | None, account: str | None) -> None:
        return None

    async def sign_in(self, credentials: Path | None, account: str | None) -> str:
        self.signed_in.append(account)
        if self.fail:
            raise RuntimeError("the browser never answered")
        return self.account

    async def select_account(self, credentials: Path | None, account: str) -> None:
        self.selected.append(account)

    async def logout(self, transport: Any) -> None:
        self.logged_out += 1

    def account_id(self, transport: Any) -> str:
        return self.account


class AccountTransport:
    """A transport that owns its accounts and publishes no settings screen."""

    name = "Fixture Account"
    api_key = ""
    model = ModelSpec(id="fixture", capabilities=frozenset({Capability.text, Capability.tool_use}))
    models = ModelRegistry([model])
    auth = Account()

    def __init__(self, **kwargs: object) -> None:
        self.session = kwargs.get("session")

    async def fetch_models(self) -> None:
        pass


@pytest.fixture
def account_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AgentApp:
    """An application whose only transport signs an account in."""
    AccountTransport.auth = Account()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr("axio_tui.app.DB_PATH", tmp_path / "app.db")
    monkeypatch.setattr("axio_tui.app.discover_tools_plugins", lambda: {})
    monkeypatch.setattr("axio_tui.app.discover_guards", lambda: {})
    monkeypatch.setattr("axio_tui.transport_registry.discover_transport_settings", lambda: {})
    monkeypatch.setattr(
        "axio_tui.transport_registry.discover_transports",
        lambda: TransportCatalog({"account": TransportEntry.from_target("account", AccountTransport)}),
    )
    return AgentApp(paths=Workspace.discover(tmp_path), options=StartupOptions())


class TestReadingTheAccounts:
    """What the description of a transport says about its accounts."""

    def test_the_ids_are_taken_from_the_lines(self) -> None:
        description = "acc-1  someone@example.com  selected\nacc-2  other@example.com"

        assert account_lines(description) == ("acc-1", "acc-2")

    def test_a_transport_with_no_accounts_reports_no_ids(self) -> None:
        # The transport answers in prose, which carries no id to select by.
        assert account_lines("No ChatGPT accounts are saved.") == ()

    def test_the_label_comes_from_the_transport(self) -> None:
        assert account_label(Account(account="acc-9"), object()) == "acc-9"

    def test_an_email_names_the_account(self) -> None:
        # The id of a transport can be a hash, which fills the status line and names nothing.
        transport = SimpleNamespace(account=SimpleNamespace(email="someone@example.com"))

        assert account_label(Account(account="917ecc82cc6f" * 4), transport) == "someone@example.com"

    def test_a_long_id_is_cut(self) -> None:
        transport = SimpleNamespace(account=SimpleNamespace(email=""))

        label = account_label(Account(account="917ecc82cc6fd8e314a59cc4cc321f732"), transport)

        assert label == "917ecc82cc6f..."
        assert len(label) <= ID_LENGTH + 3

    def test_a_short_id_is_left_alone(self) -> None:
        assert account_label(Account(account="acc-1"), SimpleNamespace()) == "acc-1"

    def test_a_transport_that_cannot_name_an_account_gives_nothing(self) -> None:
        broken = Account()
        broken.account_id = failing_account_id  # type: ignore[method-assign]

        assert account_label(broken, object()) == ""


class TestTheLoginScreen:
    """The screen that serves a transport with no settings screen of its own."""

    async def test_it_dismisses_with_the_account_it_signed_in(self, account_app: AgentApp) -> None:
        app = account_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)
            auth = Account()
            result: list[str | None] = []
            app.push_screen(LoginScreen("account", "Fixture", auth), result.append)
            await pilot.pause()

            app.screen.query_one("#login-start", Button).press()
            await pilot.pause()
            await pilot.pause()

            assert auth.signed_in == [None]
            assert result == ["acc-1"]

    async def test_a_failed_sign_in_stays_open_and_says_why(self, account_app: AgentApp) -> None:
        app = account_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)
            screen = LoginScreen("account", "Fixture", Account(fail=True))
            app.push_screen(screen)
            await pilot.pause()

            screen.query_one("#login-start", Button).press()
            await pilot.pause()
            await pilot.pause()

            assert isinstance(app.screen, LoginScreen)
            assert "never answered" in str(screen.status.render())
            assert not screen.query_one("#login-start", Button).disabled

    async def test_a_sign_in_without_an_account_says_so(self, account_app: AgentApp) -> None:
        app = account_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)
            screen = LoginScreen("account", "Fixture", Account(account=""))
            app.push_screen(screen)
            await pilot.pause()

            screen.query_one("#login-start", Button).press()
            await pilot.pause()
            await pilot.pause()

            assert NO_ACCOUNT in str(screen.status.render())

    async def test_closing_it_signs_nothing_in(self, account_app: AgentApp) -> None:
        app = account_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)
            auth = Account()
            result: list[str | None] = []
            app.push_screen(LoginScreen("account", "Fixture", auth), result.append)
            await pilot.pause()

            app.screen.query_one("#login-close", Button).press()
            await pilot.pause()

            assert auth.signed_in == []
            assert result == [None]


class TestTheAccountScreen:
    """The screen that lists the accounts of one transport."""

    def test_the_first_option_signs_another_account_in(self) -> None:
        screen = AccountScreen("Fixture", "acc-1  a@b  selected", ("acc-1",))

        assert screen.choose(0) == AccountScreen.LOGIN

    def test_the_last_option_signs_out(self) -> None:
        screen = AccountScreen("Fixture", "acc-1  a@b", ("acc-1", "acc-2"))

        assert screen.choose(3) == AccountScreen.LOGOUT

    def test_an_account_in_between_is_selected(self) -> None:
        screen = AccountScreen("Fixture", "acc-1  a@b", ("acc-1", "acc-2"))

        assert screen.choose(1) == "acc-1"
        assert screen.choose(2) == "acc-2"

    def test_an_index_outside_the_list_chooses_nothing(self) -> None:
        screen = AccountScreen("Fixture", "acc-1  a@b", ("acc-1",))

        assert screen.choose(9) is None

    def test_a_transport_with_no_accounts_still_offers_both_actions(self) -> None:
        screen = AccountScreen("Fixture", "No accounts are saved.", ())

        assert screen.choose(0) == AccountScreen.LOGIN
        assert screen.choose(1) == AccountScreen.LOGOUT


class TestTheApplication:
    """The palette, the commands and the status line."""

    async def test_the_registry_reports_the_transports_with_accounts(self, account_app: AgentApp) -> None:
        app = account_app
        async with app.run_test():
            await asyncio.wait_for(app.ready.wait(), 5)

            assert app._transports.auth_names() == ["account"]
            assert app._transports.auth("account") is not None
            assert app._transports.auth("missing") is None

    async def test_the_palette_offers_sign_in_and_accounts(self, account_app: AgentApp) -> None:
        app = account_app
        async with app.run_test():
            await asyncio.wait_for(app.ready.wait(), 5)

            titles = [command.title for command in app.get_system_commands(app.screen)]

            assert "Sign in to Fixture Account" in titles
            assert "Accounts (Fixture Account)" in titles

    async def test_the_status_line_names_the_account(self, account_app: AgentApp) -> None:
        app = account_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)
            await app._update_status()
            await pilot.pause()

            assert "Account: acc-1" in str(app.query_one("#status", Static).render())

    async def test_login_opens_the_generic_screen(self, account_app: AgentApp) -> None:
        # The transport publishes no settings screen, so the generic one serves it.
        app = account_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)

            app.query_one("#input", Input).value = "/login"
            await pilot.press("enter")
            await pilot.pause()

            assert isinstance(app.screen, LoginScreen)

    async def test_logout_calls_the_transport(self, account_app: AgentApp) -> None:
        app = account_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)

            app.query_one("#input", Input).value = "/logout"
            await pilot.press("enter")
            await pilot.pause()

            assert AccountTransport.auth.logged_out == 1

    async def test_a_transport_with_a_key_is_refused_by_name(self, account_app: AgentApp) -> None:
        app = account_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)

            app.query_one("#input", Input).value = "/login nosuch"
            await pilot.press("enter")
            await pilot.pause()

            lines = [child for child in app.query_one("#log").children if isinstance(child, Static)]
            assert "not an account" in str(lines[-1].render())

    async def test_the_settings_screen_of_a_transport_wins(self, account_app: AgentApp) -> None:
        # Its own screen knows the provider and takes a pasted redirect URL, so it is preferred.
        app = account_app

        class Settings(Static):
            def __init__(self, settings: dict[str, str]) -> None:
                super().__init__("")

        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)
            opened: list[tuple[str, type]] = []

            async def record(name: str, screen_cls: type) -> None:
                opened.append((name, screen_cls))

            app._show_transport_settings = record  # type: ignore[method-assign]
            app._transports._screens["account"] = Settings

            await app._sign_in("account")
            await pilot.pause()

            assert opened == [("account", Settings)]

    async def test_an_active_run_keeps_the_account(self, account_app: AgentApp) -> None:
        app = account_app
        async with app.run_test() as pilot:
            await asyncio.wait_for(app.ready.wait(), 5)
            app._is_running = True

            await app._sign_in("account")
            await app._sign_out("account")
            await pilot.pause()

            assert AccountTransport.auth.signed_in == []
            assert AccountTransport.auth.logged_out == 0
            assert not isinstance(app.screen, LoginScreen)

    async def test_the_selected_account_is_applied(self, account_app: AgentApp) -> None:
        app = account_app
        async with app.run_test():
            await asyncio.wait_for(app.ready.wait(), 5)

            await app._apply_account_action("account", "acc-2")

            assert AccountTransport.auth.selected == ["acc-2"]
            assert app._role_bindings[ModelRole.CHAT].transport == "account"
