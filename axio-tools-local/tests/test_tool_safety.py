"""Tests for the effects the local tools declare."""

from __future__ import annotations

from pathlib import Path

from axio.plugins import discover_tools

from axio_tools_local.provider import local_tools

#: What each local tool says about its effects.
EXPECTED = {
    "read_file": (True, False),
    "list_files": (True, False),
    "search_files": (True, False),
    "write_file": (False, True),
    "patch_file": (False, True),
    "shell": (False, True),
    "run_python": (False, True),
}


def test_the_provider_marks_every_tool() -> None:
    flags = {tool.name: (tool.read_only, tool.destructive) for tool in local_tools(Path.cwd())}

    assert flags == EXPECTED


def test_a_reading_tool_can_be_repeated() -> None:
    for tool in local_tools(Path.cwd()):
        assert tool.idempotent == tool.read_only


def test_an_entry_point_handler_keeps_its_declaration() -> None:
    # These tools are also published as `axio.tools` entry points, where the core builds the
    # Tool. Without the declaration on the handler, `shell` would arrive unmarked and a caller
    # that approves calls on its own would run it without asking.
    entries = discover_tools().entries

    for name in ("shell", "run_python", "search_files"):
        assert name in entries, name
        assert (entries[name].read_only, entries[name].destructive) == EXPECTED[name]
