"""The reasoning effort of the active model, over the names the transports give it.

Three conventions are in use, and a transport carries one of them:

- `configure_thinking(value)` with `describe_thinking()`, which validate the value themselves.
- `supported_thinking_levels(model)` with `reasoning_effort`, which the OpenAI transports use.
- `get_thinking_options()` with `thinking_level` and `thinking_budget`, which the Google ones
  use. A model with no named levels takes a number of tokens instead.

`read` and `apply` hide the difference, so the application has one setting to show and save.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Container
from textual.screen import ModalScreen
from textual.widgets import OptionList, Static

#: The value that returns a model to the effort its provider chooses.
DEFAULT = "default"


@dataclass(frozen=True, slots=True)
class Thinking:
    """What the active model accepts for reasoning, and what it is set to."""

    #: The named levels it accepts. Empty when it takes a token budget or validates its own.
    levels: tuple[str, ...] = ()

    #: It takes a number of tokens instead of a named level.
    budget: bool = False

    #: It accepts a value this module cannot list, because the transport validates it.
    free: bool = False

    #: What it is set to, as one word for the status line. Empty when nothing is set.
    current: str = ""

    #: What the transport says about the setting, for the report line.
    description: str = ""

    @property
    def supported(self) -> bool:
        """The model has a reasoning effort to set."""
        return bool(self.levels) or self.budget or self.free

    @property
    def options(self) -> tuple[str, ...]:
        """Every value `apply` accepts, which is what the dialog offers."""
        return (DEFAULT, *self.levels) if self.levels else (DEFAULT,)

    def report(self) -> str:
        """One line that says what the effort is and what else it could be."""
        if not self.supported:
            return "This model has no reasoning effort to set."
        if self.description:
            return self.description
        state = self.current or DEFAULT
        if self.levels:
            return f"Thinking: {state}. Valid levels: {', '.join(self.options)}."
        return f"Thinking: {state}. Give a number of tokens, or {DEFAULT}."


def read(transport: Any) -> Thinking:
    """What `transport` accepts for reasoning and what it is set to now."""
    if transport is None or not getattr(transport, "supports_thinking", True):
        return Thinking()
    if callable(getattr(transport, "configure_thinking", None)):
        describe = getattr(transport, "describe_thinking", None)
        description = str(describe()) if callable(describe) else ""
        return Thinking(free=True, description=description)
    levels_for = getattr(transport, "supported_thinking_levels", None)
    if callable(levels_for):
        levels = tuple(levels_for(transport.model))
        return Thinking(levels=levels, current=getattr(transport, "reasoning_effort", None) or "")
    options = getattr(transport, "get_thinking_options", None)
    if callable(options):
        levels = tuple(options() or ())
        tokens = getattr(transport, "thinking_budget", None)
        current = getattr(transport, "thinking_level", None) or ""
        if not current and tokens is not None:
            current = str(tokens)
        return Thinking(levels=levels, budget=not levels, current=current)
    return Thinking()


def named_level(wanted: str, levels: tuple[str, ...]) -> str:
    """The level `wanted` names, matched without regard to case.

    Raises `ValueError` naming the levels the model has, which is what the user needs to read.
    """
    for level in levels:
        if level.lower() == wanted.lower():
            return level
    raise ValueError(f"{wanted} is not a level of this model. Valid levels: {', '.join((DEFAULT, *levels))}.")


def apply(transport: Any, value: str) -> Thinking:
    """Set the reasoning effort of `transport` to `value`, and return what it is then.

    Raises `ValueError` when the model does not accept the value, which is what the caller
    reports to the user.
    """
    state = read(transport)
    if not state.supported:
        raise ValueError("This model has no reasoning effort to set.")
    wanted = value.strip()
    if not wanted:
        raise ValueError("Give a level or a number of tokens.")
    configure = getattr(transport, "configure_thinking", None)
    if callable(configure):
        configure(wanted)
        return read(transport)
    if state.levels:
        name = DEFAULT if wanted.lower() == DEFAULT else named_level(wanted, state.levels)
        if callable(getattr(transport, "supported_thinking_levels", None)):
            transport.reasoning_effort = None if name == DEFAULT else name
        else:
            transport.thinking_level = None if name == DEFAULT else name
            transport.thinking_budget = None
        return read(transport)
    if wanted.lower() == DEFAULT:
        transport.thinking_level = None
        transport.thinking_budget = None
        return read(transport)
    if not wanted.isdigit():
        raise ValueError(f"This model takes a number of tokens, or {DEFAULT}.")
    transport.thinking_budget = int(wanted)
    transport.thinking_level = None
    return read(transport)


class ThinkingSelectScreen(ModalScreen[str | None]):
    """The reasoning effort of a model, chosen from the levels it accepts."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]
    CSS = """
    ThinkingSelectScreen { align: center middle; }
    #thinking-select {
        width: 60;
        height: auto;
        border: heavy $accent;
        background: $panel;
        padding: 1 2;
    }
    #thinking-list { height: auto; }
    """

    def __init__(self, model_id: str, state: Thinking) -> None:
        super().__init__()
        self.model_id = model_id
        self.state = state

    def compose(self) -> ComposeResult:
        with Container(id="thinking-select"):
            yield Static(f"[bold]Reasoning effort for {self.model_id}[/]")
            yield Static(f"[dim]{self.state.report()}[/]")
            yield OptionList(*self.state.options, id="thinking-list")

    def on_mount(self) -> None:
        self.query_one("#thinking-list", OptionList).focus()

    def on_option_list_option_selected(self, message: OptionList.OptionSelected) -> None:
        options = self.state.options
        if 0 <= message.option_index < len(options):
            self.dismiss(options[message.option_index])

    def action_cancel(self) -> None:
        self.dismiss(None)
