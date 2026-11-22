"""Tests for the card of one tool call and for the diff it shows."""

from __future__ import annotations

from textual.app import App, ComposeResult
from textual.containers import VerticalScroll

from axio_tui.toolcard import (
    DIFF_LINES,
    OUTPUT_CHARS,
    ToolCard,
    diff_for,
    patched_content,
    render_diff,
    render_output,
)


class CardApp(App[None]):
    """One card in a log, which is where the application puts it."""

    def __init__(self, name: str = "shell") -> None:
        super().__init__()
        self.card = ToolCard("t1", name)

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="log"):
            yield self.card


class TestWhatPatchFileWrites:
    """The new file is rebuilt from the arguments, so the diff is the change the tool made."""

    def test_it_replaces_an_inclusive_range(self) -> None:
        assert patched_content("a\nb\nc\nd\n", 2, 3, "B\n") == "a\nB\nd\n"

    def test_a_range_that_deletes_nothing_inserts(self) -> None:
        # to_line one below from_line is how the tool is told to insert.
        assert patched_content("a\nb\n", 2, 1, "x\n") == "a\nx\nb\n"

    def test_content_without_a_final_newline_gets_one(self) -> None:
        # The tool adds it, so a diff built without it would report a change that was not made.
        assert patched_content("a\nb\n", 1, 1, "A") == "A\nb\n"

    def test_a_range_past_the_end_appends(self) -> None:
        assert patched_content("a\n", 2, 1, "b\n") == "a\nb\n"


class TestTheDiff:
    """What the user is shown of a file change."""

    def test_it_marks_added_and_removed_lines(self) -> None:
        diff = render_diff("one\ntwo\n", "one\ntwo and a half\n", "notes.txt")

        assert diff is not None
        assert "-two" in diff.plain and "+two and a half" in diff.plain
        styles = {str(span.style) for span in diff.spans}
        assert "green" in styles and "red" in styles

    def test_a_change_that_changed_nothing_has_no_diff(self) -> None:
        assert render_diff("same\n", "same\n", "notes.txt") is None

    def test_a_long_diff_is_cut_and_says_so(self) -> None:
        old = "".join(f"line {at}\n" for at in range(DIFF_LINES * 2))

        diff = render_diff(old, "", "big.txt")

        assert diff is not None
        assert len(diff.plain.splitlines()) == DIFF_LINES + 1
        assert "more lines" in diff.plain

    def test_write_file_diffs_against_the_file_it_replaced(self) -> None:
        diff = diff_for("write_file", {"file_path": "a.py", "content": "new\n"}, "old\n")

        assert diff is not None
        assert "-old" in diff.plain and "+new" in diff.plain

    def test_a_new_file_is_all_additions(self) -> None:
        diff = diff_for("write_file", {"file_path": "a.py", "content": "first\n"}, None)

        assert diff is not None
        body = [line for line in diff.plain.splitlines() if not line.startswith(("---", "+++", "@@"))]
        assert body == ["+first"]

    def test_patch_file_diffs_the_range_it_replaced(self) -> None:
        diff = diff_for(
            "patch_file",
            {"file_path": "a.py", "from_line": 2, "to_line": 2, "content": "second\n"},
            "one\ntwo\nthree\n",
        )

        assert diff is not None
        assert "-two" in diff.plain and "+second" in diff.plain
        assert "three" in diff.plain

    def test_a_tool_that_changes_no_file_has_no_diff(self) -> None:
        assert diff_for("shell", {"command": "ls"}, None) is None

    def test_arguments_that_do_not_say_what_changed_have_no_diff(self) -> None:
        # A patch call whose line numbers never arrived cannot be reproduced.
        assert diff_for("patch_file", {"file_path": "a.py", "content": "x"}, "y") is None


class TestTheOutput:
    """What the user is shown of what a tool returned."""

    def test_the_stream_label_is_dropped_and_stderr_is_red(self) -> None:
        content = "[00:00.100 stdout] fine\n[00:00.200 stderr] broken\n"

        text = render_output(content)

        assert text.plain == "fine\nbroken"
        assert "red" in {str(span.style) for span in text.spans}

    def test_output_of_another_tool_is_left_alone(self) -> None:
        assert render_output("plain result\n").plain == "plain result"

    def test_a_long_output_is_cut_and_says_so(self) -> None:
        text = render_output("x" * (OUTPUT_CHARS + 100))

        assert "more characters" in text.plain


class TestTheCard:
    """One line while the call runs, and its arguments and output when it ends."""

    async def test_it_says_the_tool_is_running(self) -> None:
        app = CardApp()
        async with app.run_test() as pilot:
            await pilot.pause()

            assert "running" in app.card.title
            assert app.card.status is None

    async def test_an_argument_reaches_the_line_while_it_streams(self) -> None:
        app = CardApp()
        async with app.run_test() as pilot:
            app.card.set_arg("command", "make test")
            await pilot.pause(1 / 5)

            assert "command=make test" in app.card.title

    async def test_a_call_that_ended_reports_what_it_did(self) -> None:
        app = CardApp()
        async with app.run_test() as pilot:
            app.card.complete(is_error=False, content="ok", tool_input={"command": "ls"}, diff=None)
            await pilot.pause()

            assert "running" not in app.card.title
            assert not app.card.is_error
            assert "command" in app.card.render_args().plain
            assert app.card.output_pane.display

    async def test_it_stays_folded_while_it_succeeds(self) -> None:
        # A long output would otherwise bury the conversation it belongs to.
        app = CardApp()
        async with app.run_test() as pilot:
            app.card.complete(is_error=False, content="lots\n" * 100, tool_input={}, diff=None)
            await pilot.pause()

            assert app.card.collapsed

    async def test_a_call_that_failed_opens_itself(self) -> None:
        # The line says only that the call failed. The reason is in the output.
        app = CardApp()
        async with app.run_test() as pilot:
            app.card.complete(is_error=True, content="boom", tool_input={}, diff=None)
            await pilot.pause()

            assert app.card.is_error
            assert not app.card.collapsed
            assert "failed" in app.card.title

    async def test_it_reports_the_exit_code_of_a_command(self) -> None:
        app = CardApp()
        async with app.run_test() as pilot:
            app.card.complete(
                is_error=True,
                content="[00:00.100 stderr] [exit code: 2]",
                tool_input={"command": "false"},
                diff=None,
            )
            await pilot.pause()

            assert "exit 2" in app.card.title

    async def test_a_file_change_is_shown_as_a_diff(self) -> None:
        app = CardApp("write_file")
        async with app.run_test() as pilot:
            diff = diff_for("write_file", {"file_path": "a.py", "content": "new\n"}, "old\n")

            app.card.complete(is_error=False, content="4 bytes written", tool_input={}, diff=diff)
            await pilot.pause()

            assert app.card.diff_pane.display
            assert app.card.diff is not None and "+new" in app.card.diff.plain

    async def test_a_call_with_no_diff_shows_no_diff_pane(self) -> None:
        app = CardApp()
        async with app.run_test() as pilot:
            app.card.complete(is_error=False, content="ok", tool_input={}, diff=None)
            await pilot.pause()

            assert not app.card.diff_pane.display

    async def test_a_call_that_returned_nothing_shows_no_output_pane(self) -> None:
        app = CardApp()
        async with app.run_test() as pilot:
            app.card.complete(is_error=False, content="", tool_input={"path": "a"}, diff=None)
            await pilot.pause()

            assert not app.card.output_pane.display
