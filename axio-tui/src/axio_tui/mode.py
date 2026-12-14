"""How much the agent may do without asking.

The mode decides what happens to a call that no permission rule covers. It does not replace
the rules: a call a rule denies stays denied in every mode.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from axio.permission_policy import PermissionRequest


class Mode(StrEnum):
    """What the application answers when a call needs permission."""

    #: Allow a call that destroys nothing, and confirm the rest. The default: the agent works
    #: without stopping until it reaches something it cannot undo.
    AUTO = "auto"

    #: Allow every call a rule does not deny, with no question and no classifier. The agent
    #: runs unattended, and nothing stands between it and a command it cannot undo.
    YOLO = "yolo"

    #: Ask the user to confirm every call a rule does not cover.
    ASK = "ask"

    #: Allow reading and deny every change.
    PLAN = "plan"


#: The default mode when a session starts.
DEFAULT = Mode.AUTO

#: The order `cycle` follows, starting from the default mode.
ORDER = (Mode.AUTO, Mode.YOLO, Mode.ASK, Mode.PLAN)

#: What each mode does, for the help line and the mode report.
DESCRIPTIONS = {
    Mode.ASK: "confirm every call a rule does not cover",
    Mode.AUTO: "allow a call that destroys nothing, and let the classifier judge the rest",
    Mode.YOLO: "allow every call a rule does not deny, without asking anyone",
    Mode.PLAN: "allow reading and deny every change",
}

#: What a mode does with one call: run it, let the classifier judge it, confirm it with the
#: user, or refuse it.
type Answer = Literal["allow", "classify", "ask", "deny"]

#: The colour of each badge, which is the one place the mode is visible at a glance.
COLOURS = {Mode.ASK: "cyan", Mode.AUTO: "yellow", Mode.YOLO: "red", Mode.PLAN: "green"}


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
    """The call only reads, and therefore changes nothing that plan mode protects.

    The tool declares `read_only`, and its access descriptor may say the same. Either is
    enough. A call with neither changes something, or says nothing about itself, and plan mode
    treats those alike.
    """
    if request.read_only:
        return True
    return bool(request.accesses) and all(access.operation == "read" for access in request.accesses)


def answer(mode: Mode, request: PermissionRequest) -> Answer:
    """What `mode` does with a call that no permission rule covers.

    The flags come from the tool, which declares them. They are not a verified fact, so they
    are used to ask less, never to allow what a rule denies: a rule is applied before this.
    """
    if mode is Mode.PLAN:
        return "allow" if reads_only(request) else "deny"
    if mode is Mode.YOLO:
        # A rule that denies the call was applied before this, and nothing else stands in the
        # way: that is what this mode is for.
        return "allow"
    if mode is Mode.AUTO:
        # A call that destroys nothing can be undone or repeated, so it runs unattended. The
        # classifier judges the rest against the task of the user, which no flag can say.
        return "classify" if request.destructive else "allow"
    return "ask"
