"""Signing an account in and out of a transport that owns its own accounts.

A transport declares its account operations as `TransportAuth`, which the registry carries as
`entry.auth`. Some transports also publish a settings screen of their own, and that screen is
the better place to sign in because it knows the provider. This module serves the rest: it
starts the sign-in the transport implements, and reports what happened.
"""

from __future__ import annotations

import re
from typing import Any

from axio.transport import TransportAuth
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal
from textual.screen import ModalScreen
from textual.widgets import Button, OptionList, Static

#: What `sign_in` reports when it ends with no account and no error of its own.
NO_ACCOUNT = "Sign-in ended without an account."

#: How a transport separates the fields of one account. Prose keeps its single spaces.
FIELDS = re.compile(r"\s{2,}")

#: Characters of an account id on the status line. An id can be a long hash, which fills the
#: line and names nothing.
ID_LENGTH = 12


class LoginScreen(ModalScreen[str | None]):
    """Sign in to a transport that publishes no settings screen of its own.

    Dismisses with the account the transport returned, or None when nothing was signed in.
    The sign-in runs in a worker, because it waits for the browser.
    """

    BINDINGS = [Binding("escape", "cancel", "Cancel")]
    CSS = """
    LoginScreen { align: center middle; }
    #login {
        width: 72;
        height: auto;
        border: heavy $accent;
        background: $panel;
        padding: 1 2;
    }
    #login-status { height: auto; margin: 1 0; }
    #login-buttons { height: auto; align-horizontal: right; }
    #login-buttons Button { margin-left: 1; }
    """

    def __init__(self, name: str, label: str, auth: TransportAuth) -> None:
        super().__init__()
        self.transport_name = name
        self.label = label
        self.auth = auth
        self.status = Static(id="login-status")
        self.running = False

    def compose(self) -> ComposeResult:
        with Container(id="login"):
            yield Static(f"[bold]Sign in to {self.label}[/]")
            yield Static(
                "[dim]The transport opens your browser and waits for the approval. "
                "Over SSH, use the settings screen of the transport instead, "
                "because pasting the redirect URL needs its own screen.[/]"
            )
            yield self.status
            with Horizontal(id="login-buttons"):
                yield Button("Open in Browser", variant="primary", id="login-start")
                yield Button("Close", id="login-close")

    def on_mount(self) -> None:
        self.query_one("#login-start", Button).focus()

    def on_button_pressed(self, message: Button.Pressed) -> None:
        if message.button.id == "login-close":
            self.dismiss(None)
            return
        if not self.running:
            self.run_worker(self.sign_in(), exclusive=True)

    async def sign_in(self) -> None:
        """Run the sign-in the transport implements and report how it ended."""
        self.running = True
        self.query_one("#login-start", Button).disabled = True
        self.status.update("[dim]Waiting for the browser to approve the sign-in...[/]")
        try:
            account = await self.auth.sign_in(None, None)
        except Exception as error:
            self.running = False
            self.query_one("#login-start", Button).disabled = False
            self.status.update(f"[red]{type(error).__name__}: {error}[/]")
            return
        self.running = False
        if not account:
            self.status.update(f"[yellow]{NO_ACCOUNT}[/]")
            self.query_one("#login-start", Button).disabled = False
            return
        self.dismiss(account)

    def action_cancel(self) -> None:
        self.dismiss(None)


class AccountScreen(ModalScreen[str | None]):
    """The accounts of one transport, and what can be done with them.

    Dismisses with the action the user chose: "login", "logout", or an account to select.
    """

    BINDINGS = [Binding("escape", "cancel", "Cancel")]
    CSS = """
    AccountScreen { align: center middle; }
    #accounts {
        width: 78;
        height: auto;
        border: heavy $accent;
        background: $panel;
        padding: 1 2;
    }
    #accounts-list { height: auto; }
    #accounts-detail { height: auto; margin-bottom: 1; }
    """

    #: The actions that are not an account id.
    LOGIN = "login"
    LOGOUT = "logout"

    def __init__(self, label: str, description: str, accounts: tuple[str, ...]) -> None:
        super().__init__()
        self.label = label
        self.description = description
        self.accounts = accounts

    def compose(self) -> ComposeResult:
        with Container(id="accounts"):
            yield Static(f"[bold]{self.label} accounts[/]")
            yield Static(f"[dim]{self.description}[/]", id="accounts-detail")
            options = ["Sign in to another account", *self.accounts, "Sign out"]
            yield OptionList(*options, id="accounts-list")

    def on_mount(self) -> None:
        self.query_one("#accounts-list", OptionList).focus()

    def choose(self, index: int) -> str | None:
        """What the option at `index` means: sign in, sign out, or an account to select.

        The first option signs another account in and the last one signs out, so the accounts
        sit between them. An index outside the list means nothing was chosen.
        """
        if index == 0:
            return self.LOGIN
        if index == len(self.accounts) + 1:
            return self.LOGOUT
        if 1 <= index <= len(self.accounts):
            return self.accounts[index - 1]
        return None

    def on_option_list_option_selected(self, message: OptionList.OptionSelected) -> None:
        self.dismiss(self.choose(message.option_index))

    def action_cancel(self) -> None:
        self.dismiss(None)


def account_lines(description: str) -> tuple[str, ...]:
    """The account ids in what `describe_accounts` returned, one per line.

    A transport separates the fields of an account by two spaces, and the first field is the id
    it selects by. A transport with no accounts answers in prose, where single spaces leave one
    field, so that line carries no id and is left out.
    """
    lines = []
    for line in description.splitlines():
        fields = FIELDS.split(line.strip())
        if len(fields) >= 2 and fields[0]:
            lines.append(fields[0])
    return tuple(lines)


def account_label(auth: TransportAuth, transport: Any) -> str:
    """The account the agent works under, for the status line.

    The email names the account to a person. The id behind it can be a long hash, so it is cut
    and used only when there is no email. Returns an empty string when the transport names
    neither, which is what an unsigned transport does.
    """
    email = getattr(getattr(transport, "account", None), "email", "")
    if isinstance(email, str) and email:
        return email
    try:
        account = str(auth.account_id(transport))
    except Exception:
        return ""
    return account if len(account) <= ID_LENGTH else f"{account[:ID_LENGTH]}..."
