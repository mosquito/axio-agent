"""Tool calls in the transcript, one card for each call.

A card is a line that says what the tool is doing, and a folded body that holds the
arguments, the change a file tool made and the output it returned. Folded, a long output
stays out of the conversation. The line is enough to follow a turn without opening anything.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Mapping
from time import monotonic
from typing import Any

from rich.text import Text
from textual.containers import VerticalScroll
from textual.timer import Timer
from textual.widgets import Collapsible, Static

from .tools import short

#: Lines of diff a card shows. A longer change is cut, because the card is a summary of it.
DIFF_LINES = 200

#: Characters of output a card shows. The whole of it is in the detail screen.
OUTPUT_CHARS = 16384

#: Lines of context around each change in a diff.
DIFF_CONTEXT = 3

#: Bytes of a file the application reads before a tool changes it. A larger file leaves no
#: snapshot and therefore no diff, because the read would hold the whole of it in memory.
DIFF_SOURCE_BYTES = 4 * 1024 * 1024

#: Tools that change a file, and therefore have a diff to show.
FILE_TOOLS = frozenset({"write_file", "patch_file"})

#: What `shell` appends to its output when the command failed.
EXIT_CODE = re.compile(r"\[exit code: (-?\d+)\]")

#: How `shell` labels each block of output it returns.
OUTPUT_STREAM = re.compile(r"^\[\d\d:\d\d\.\d\d\d (stdout|stderr)\] ?")

#: Title frames, one per tick, which is what says a tool is still running.
SPINNER = "|/-\\"

#: Title updates per second while a tool runs.
TICK_HZ = 10


def patched_content(old: str, from_line: int, to_line: int, content: str) -> str:
    """Return what `patch_file` writes: lines `from_line` to `to_line` replaced by `content`.

    Both bounds are inclusive and 1-indexed, as the tool takes them. `to_line` one below
    `from_line` inserts without deleting.
    """
    lines = old.splitlines(keepends=True)
    added = content.splitlines(keepends=True)
    if added and not added[-1].endswith("\n"):
        added[-1] += "\n"
    return "".join(lines[: from_line - 1] + added + lines[to_line:])


def render_diff(old: str, new: str, path: str) -> Text | None:
    """Return the change from `old` to `new` as a coloured unified diff.

    Returns `None` when the two are the same, because there is nothing to show then.
    """
    lines = list(
        difflib.unified_diff(
            old.splitlines(),
            new.splitlines(),
            fromfile=path,
            tofile=path,
            lineterm="",
            n=DIFF_CONTEXT,
        )
    )
    if not lines:
        return None
    cut = len(lines) - DIFF_LINES
    text = Text(overflow="ellipsis", no_wrap=True)
    for line in lines[:DIFF_LINES]:
        if line.startswith(("+++", "---")):
            style = "dim"
        elif line.startswith("@@"):
            style = "cyan"
        elif line.startswith("+"):
            style = "green"
        elif line.startswith("-"):
            style = "red"
        else:
            style = "dim white"
        text.append(line + "\n", style=style)
    if cut > 0:
        text.append(f"... {cut} more lines\n", style="dim italic")
    # Without the final newline, which would otherwise show as a blank row.
    text.rstrip()
    return text


def diff_for(name: str, tool_input: Mapping[str, Any], before: str | None) -> Text | None:
    """The change a file tool made, built from its arguments and the file before the call.

    `before` is the content the application read before the tool ran, and is `None` for a file
    that did not exist. Returns `None` when the arguments do not say what changed.
    """
    path = str(tool_input.get("file_path", ""))
    content = tool_input.get("content")
    if not path or not isinstance(content, str):
        return None
    old = before or ""
    if name == "write_file":
        return render_diff(old, content, path)
    from_line, to_line = tool_input.get("from_line"), tool_input.get("to_line")
    if not isinstance(from_line, int) or not isinstance(to_line, int):
        return None
    return render_diff(old, patched_content(old, from_line, to_line, content), path)


def render_output(content: str) -> Text:
    """Return tool output as text, with the lines `shell` wrote to stderr in red."""
    cut = len(content) - OUTPUT_CHARS
    text = Text()
    for line in content[:OUTPUT_CHARS].splitlines():
        match = OUTPUT_STREAM.match(line)
        if match is None:
            text.append(line + "\n")
            continue
        text.append(line[match.end() :] + "\n", style="red" if match[1] == "stderr" else "")
    if cut > 0:
        text.append(f"... {cut} more characters\n", style="dim italic")
    # Without the final newline, which would otherwise show as a blank row.
    text.rstrip()
    return text


def effect_badge(*, read_only: bool, destructive: bool) -> Text:
    """One word about what the call does, for the line of a card.

    A destructive call is the one worth noticing, so it is the only one in red. A reading call
    is named to say that it is safe to ignore. A call that changes something without
    destroying it gets no badge, because the line is already full.
    """
    if read_only:
        return Text(" read-only", style="blue")
    if destructive:
        return Text(" destructive", style="red")
    return Text()


class ToolCard(Collapsible):
    """One tool call: a live line while it runs, and its arguments and output when it ends.

    Folded while it succeeds, because the line says what happened. A call that failed opens
    itself, because the reason is in the output.
    """

    DEFAULT_CSS = """
    ToolCard {
        border: none;
        background: transparent;
        margin: 0;
        padding: 0;
    }
    ToolCard > CollapsibleTitle {
        padding: 0 1;
    }
    ToolCard > Contents {
        border: none;
        padding: 0 0 0 2;
    }
    ToolCard #card-body {
        height: auto;
        max-height: 20;
    }
    ToolCard .card-section {
        height: auto;
        color: $text-muted;
    }
    """

    def __init__(self, tool_use_id: str, name: str, *, read_only: bool = False, destructive: bool = True) -> None:
        self.tool_use_id = tool_use_id
        self.tool_name = name
        #: What the tool declares about the call, which the line says in one word. The defaults
        #: are the defaults of a tool, so a call whose tool is unknown reads as destructive.
        self.read_only = read_only
        self.destructive = destructive
        #: The arguments as they stream, keyed by argument name.
        self.live_args: dict[str, str] = {}
        #: How the call ended. None while it runs.
        self.status: bool | None = None
        self.content = ""
        self.tool_input: dict[str, Any] = {}
        #: The change a file tool made, or None for a call that changed no file.
        self.diff: Text | None = None
        self.args_pane = Static(classes="card-section")
        self.diff_pane = Static(classes="card-section")
        self.output_pane = Static(classes="card-section")
        self.body_scroll = VerticalScroll(self.args_pane, self.diff_pane, self.output_pane, id="card-body")
        super().__init__(self.body_scroll, title=name, collapsed=True)
        self.spinner_frame = 0
        self.started_at = monotonic()
        self.elapsed = 0.0
        self.exit_code: int | None = None
        self.tick_timer: Timer | None = None

    def on_mount(self) -> None:
        self.started_at = monotonic()
        self.diff_pane.display = False
        self.output_pane.display = False
        self.tick_timer = self.set_interval(1 / TICK_HZ, self.tick)
        self.draw_title()

    @property
    def is_error(self) -> bool:
        """The call ended and the tool reported a failure."""
        return self.status is False

    def set_arg(self, key: str, value: str) -> None:
        """Keep an argument that is still streaming. The next tick puts it in the title."""
        self.live_args[key] = value

    def complete(self, *, is_error: bool, content: str, tool_input: Mapping[str, Any], diff: Text | None) -> None:
        """Record how the call ended and fill the body with what it did."""
        self.status = not is_error
        self.content = content
        self.tool_input = dict(tool_input)
        self.elapsed = monotonic() - self.started_at
        exit_code = EXIT_CODE.search(content)
        self.exit_code = int(exit_code[1]) if exit_code else None
        if self.tick_timer is not None:
            self.tick_timer.stop()
            self.tick_timer = None
        self.diff = diff
        self.args_pane.update(self.render_args())
        if diff is not None:
            self.diff_pane.update(diff)
            self.diff_pane.display = True
        if content:
            self.output_pane.update(render_output(content))
            self.output_pane.display = True
        if is_error:
            # The line says only that the call failed. The reason is in the output.
            self.collapsed = False
        self.draw_title()

    def render_args(self) -> Text:
        """The arguments of the call, one per line, each cut to one line."""
        text = Text(overflow="ellipsis", no_wrap=True)
        for key, value in (self.tool_input or self.live_args).items():
            text.append(f"{key}: ", style="bold")
            text.append(f"{short(value, 200)}\n")
        # Without the final newline, which would otherwise show as a blank row.
        text.rstrip()
        return text

    def tick(self) -> None:
        """Advance the spinner, which is what says the tool is still running."""
        self.spinner_frame = (self.spinner_frame + 1) % len(SPINNER)
        self.draw_title()

    def draw_title(self) -> None:
        """Compose the one line that says what this call is or was doing."""
        title = Text()
        if self.status is None:
            frame = SPINNER[self.spinner_frame]
            took = f"{monotonic() - self.started_at:.1f}s"
            title.append(f"{frame} {self.tool_name}", style="yellow")
            title.append(f" running {took}", style="dim")
        else:
            took = f"{self.elapsed:.1f}s"
            code = f" exit {self.exit_code}" if self.exit_code else ""
            if self.status:
                title.append(self.tool_name, style="green")
            else:
                title.append(f"{self.tool_name} failed", style="red")
            title.append(f" {took}{code}", style="dim")

        title.append_text(effect_badge(read_only=self.read_only, destructive=self.destructive))
        if self.live_args:
            flat_args = [
                f"{key}={short(re.sub(r'\\s+', ' ', str(value)), 30)}" for key, value in self.live_args.items()
            ]
            title.append(f" ({', '.join(flat_args)})", style="dim")

        # Textual declares `title` as a string and takes any ContentText, which a Text is:
        # `CollapsibleTitle.label` converts it with `Content.from_text`.
        self.title = title  # type: ignore[assignment]
