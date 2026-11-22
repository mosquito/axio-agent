"""How much the agent may do without asking.

The mode decides what happens to a call that no permission rule covers. It does not replace
the rules: a call a rule denies stays denied in every mode.
"""

from __future__ import annotations

from enum import StrEnum

from axio.permission_policy import PermissionRequest


class Mode(StrEnum):
    """What the application answers when a call needs permission."""

    #: Ask the user. The default, because a call that gets this far changes something.
    ASK = "ask"

    #: Allow the call. The agent works without stopping, and nothing is confirmed.
    AUTO = "auto"

    #: Allow reading and deny every change.
    PLAN = "plan"


#: The order `cycle` follows, from the safest answer to the one that asks nothing.
ORDER = (Mode.ASK, Mode.AUTO, Mode.PLAN)

#: What each mode does, for the help line and the mode report.
DESCRIPTIONS = {
    Mode.ASK: "confirm every call a rule does not cover",
    Mode.AUTO: "allow those calls without asking",
    Mode.PLAN: "allow reading and deny every change",
}

#: The colour of each badge, which is the one place the mode is visible at a glance.
COLOURS = {Mode.ASK: "cyan", Mode.AUTO: "yellow", Mode.PLAN: "green"}


def cycle(mode: Mode) -> Mode:
    """The next mode, which is what the hotkey selects."""
    return ORDER[(ORDER.index(mode) + 1) % len(ORDER)]


def parse(value: str) -> Mode | None:
    """The mode `value` names, or None when it names none of them."""
    try:
        return Mode(value.strip().lower())
    except ValueError:
        return None


def badge(mode: Mode) -> str:
    """The mode as one coloured word for the status line."""
    return f"[{COLOURS[mode]}]\\[{mode.upper()}][/]"


def reads_only(request: PermissionRequest) -> bool:
    """The call only reads, and therefore changes nothing that plan mode protects."""
    return bool(request.accesses) and all(access.operation == "read" for access in request.accesses)
