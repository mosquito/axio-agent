"""Tests for the effects the local tools declare."""

from __future__ import annotations

from pathlib import Path

from axio.plugins import discover_tools

from axio_tools_local.provider import local_tools

#: What each local tool declares: read_only, destructive, idempotent, open_world.
EXPECTED = {
    "read_file": (True, False, True, False),
    "list_files": (True, False, True, False),
    "search_files": (True, False, True, False),
    "write_file": (False, True, False, False),
    "patch_file": (False, True, False, False),
    "shell": (False, True, False, True),
    "run_python": (False, True, False, True),
}


def flags(tool: object) -> tuple[bool, bool, bool, bool]:
    return (
        tool.read_only,  # type: ignore[attr-defined]
        tool.destructive,  # type: ignore[attr-defined]
        tool.idempotent,  # type: ignore[attr-defined]
        tool.open_world,  # type: ignore[attr-defined]
    )


def test_the_provider_declares_every_tool() -> None:
    assert {tool.name: flags(tool) for tool in local_tools(Path.cwd())} == EXPECTED


def test_a_file_tool_stays_on_this_machine() -> None:
    # A command or a script can reach anything, so only the file tools close the world.
    for tool in local_tools(Path.cwd()):
        assert tool.open_world == (tool.name in {"shell", "run_python"})


def test_an_entry_point_tool_declares_the_same() -> None:
    # These tools are also published as `axio.tools` entry points. A bare handler there would
    # count as destructive, so the reading ones publish a declared tool instead.
    entries = discover_tools().entries

    for name in ("shell", "run_python", "search_files", "read_file", "list_files"):
        assert name in entries, name
        assert flags(entries[name]) == EXPECTED[name], name
