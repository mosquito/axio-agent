# Writing Tools

This guide walks through creating a custom tool from scratch and registering
it as a plugin.

## 1. Create the handler

A tool handler is a plain `async def` function. Parameters become the tool's
input parameters; the docstring becomes the description.

<!-- name: test_word_count_tool -->
```python
# my_tools/word_count.py
from axio import Tool


async def word_count(text: str) -> str:
    """Count the number of words in the given text."""
    count = len(text.split())
    return f"The text contains {count} words."
```
Key points:

- The **docstring** becomes the tool description sent to the LLM.
- Parameters support all standard Python type annotations. Use `Annotated` +
  `Field` from `axio.field` for descriptions, defaults, or numeric bounds.
- The function must be `async`. It can return a `str`, a `dict`, or any
  JSON-serialisable value. The agent coerces non-string return values to
  JSON when building the `ToolResultBlock`.

## Annotating parameters

Use `Annotated` together with `Field` from `axio.field` to attach metadata
to individual parameters. This controls what the LLM sees in the generated
JSON schema: descriptions, optional defaults, and numeric constraints.

### Descriptions and optional parameters

Parameter descriptions are included in the JSON schema sent to the LLM with
every tool call. Clear descriptions help the model understand what each
parameter expects and produce correct values - especially for parameters
whose purpose isn't obvious from the name alone.

<!-- name: test_annotated_parameters -->
```python
from typing import Annotated
from axio import Field, Tool


async def search(
    query: Annotated[str, Field(description="Search query string")],
    limit: Annotated[int, Field(description="Maximum results to return", default=10)],
) -> str:
    """Search for items matching the query."""
    return f"Found results for '{query}' (limit={limit})"


tool = Tool(name="search", handler=search)
schema = tool.input_schema

assert schema["properties"]["query"]["description"] == "Search query string"
assert schema["properties"]["limit"]["description"] == "Maximum results to return"
# 'query' is required; 'limit' has a default so it is optional
assert "query" in schema["required"]
assert "limit" not in schema.get("required", [])
```

Parameters with a `default` value are omitted from `required` in the schema.
When the LLM omits an optional parameter, the default is applied
automatically before the handler is called. No `None` check is needed.

### Numeric constraints

Use `ge` (≥) and `le` (≤) to add bounds that are included in the JSON schema
and enforced at call time:

<!-- name: test_annotated_constraints -->
```python
from typing import Annotated
from axio import Field, Tool


async def resize(
    width: Annotated[int, Field(description="Width in pixels", ge=1, le=4096)],
    height: Annotated[int, Field(description="Height in pixels", ge=1, le=4096)],
) -> str:
    """Resize an image."""
    return f"Resized to {width}x{height}"


tool = Tool(name="resize", handler=resize)
schema = tool.input_schema

assert schema["properties"]["width"]["minimum"] == 1
assert schema["properties"]["width"]["maximum"] == 4096
```

### Strict string parameters

`StrictStr` rejects values that are not already a `str` (no silent coercion
from `int` or other types). Import it from `axio.field`:

<!-- name: test_strict_str -->
```python
from axio import StrictStr, Tool


async def echo(message: StrictStr) -> str:
    """Echo the message back."""
    return message


tool = Tool(name="echo", handler=echo)
schema = tool.input_schema

assert schema["properties"]["message"]["type"] == "string"
```

`StrictStr` is equivalent to `Annotated[str, FieldInfo(strict=True)]`. The LLM
always sends strings, so `StrictStr` is mainly useful when you call a tool from
Python code and want to catch accidental non-string inputs early.

## 2. Wrap it in a Tool

<!-- name: test_word_count_tool -->
```python
from axio import Tool

word_count_tool = Tool(
    name="word_count",
    handler=word_count,
)
```

`Tool` reads the description from `handler.__doc__` automatically.
Pass an explicit `description=` string to override it.

## 3. Use it with an agent

<!--
name: test_word_count_tool
```python
from axio import Agent, MemoryContextStore
from axio.testing import StubTransport, make_text_response

my_transport = StubTransport([make_text_response("ok")])
context = MemoryContextStore()
```
-->
<!-- name: test_word_count_tool -->
```python
agent = Agent(
    system="You are a helpful assistant.",
    tools=[word_count_tool],
    transport=my_transport,
)
```

## Saying what a tool does

A tool carries four flags, and a caller reads them to decide whether to run the call without
asking. They are the four hints of an MCP tool, with the defaults of that protocol:

| Flag | Default | Meaning |
|---|---|---|
| `destructive` | `True` | The call can destroy or overwrite something, or spend a resource. |
| `open_world` | `True` | The call reaches entities outside this machine, such as a network service. |
| `read_only` | `False` | The call changes nothing outside the process. Setting it clears `destructive`. |
| `idempotent` | `False` | The same call with the same arguments can be repeated safely. |

An undeclared tool counts as destructive and open, so a caller that approves calls on its own
stops at anything whose author said nothing.

`destructive` is not the opposite of `read_only`. A call that is not a read can still only add
something, such as a line appended to a log, and a caller may treat that differently from a
call that overwrites a file.

Declare a reading tool where you build it:

<!-- name: test_tool_safety -->
```python
from axio import ReadOnlyTool, Tool


async def count_lines(text: str) -> int:
    """Count the lines of a text."""
    return len(text.splitlines())


async def truncate(path: str) -> str:
    """Empty a file."""
    return f"emptied {path}"


counter = Tool(name="count_lines", handler=count_lines, read_only=True, idempotent=True)
emptier = Tool(name="truncate", handler=truncate)

assert counter.read_only and not counter.destructive
assert emptier.destructive
```

`ReadOnlyTool` says the same in one word:

<!-- name: test_tool_safety -->
```python
same = ReadOnlyTool(name="count_lines", handler=count_lines)

assert (same.read_only, same.destructive, same.idempotent) == (True, False, True)
```

A destructive tool needs no class of its own: that is the default of every tool.

A local file tool also closes the world, because it reaches nothing outside this machine:

<!-- name: test_tool_safety -->
```python
local = ReadOnlyTool(name="count_lines", handler=count_lines, open_world=False)

assert not local.open_world
```

An entry point may carry a declared tool instead of a bare handler, which is how a reading
tool keeps its flags on that path:

```toml
[project.entry-points."axio.tools"]
count_lines = "mypkg.tools:count_lines_tool"
```

```python
count_lines_tool = ReadOnlyTool(name="count_lines", handler=count_lines)
```

The entry-point name keys the catalogue, so it must match the name of the tool.

A caller that knows the surroundings restates the flags with `dataclasses.replace`: a
read-only filesystem makes a listing repeatable, and the author of the listing cannot know
that.

<!-- name: test_tool_safety -->
```python
from dataclasses import replace

on_frozen_fs = replace(counter, idempotent=True)

assert on_frozen_fs.idempotent
```

## Adding guards

Attach guards to control when the tool can run:

<!--
name: test_tool_with_guard
```python
from axio import Tool


async def word_count(text: str) -> str:
    """Count words."""
    return str(len(text.split()))
```
-->
<!-- name: test_tool_with_guard -->
```python
from axio.permission import AllowAllGuard

tool = Tool(
    name="word_count",
    handler=word_count,
    guards=(AllowAllGuard(),),
)
```

See [Guards](../concepts/guards.md) for more on the guard system.

## Concurrency control

Limit how many instances of your tool can run simultaneously:

```python
async def web_fetch(url: str) -> str:
    """Fetch a URL."""
    ...


tool = Tool(
    name="web_fetch",
    handler=web_fetch,
    concurrency=3,  # at most 3 concurrent fetches
)
```

## Error handling

If your handler raises an exception, Axio wraps it in `HandlerError`. It
sends the error message back to the model as a `ToolResultBlock` with
`is_error=True`. The model sees the error and can adjust its approach.

For expected failures, raise `HandlerError` directly with a clear message:

<!--
name: test_error_handling
```python
from pathlib import Path
```
-->
<!-- name: test_error_handling -->
```python
from axio import HandlerError, Tool


async def read_file(path: str) -> str:
    """Read a file."""
    p = Path(path)
    if not p.exists():
        raise HandlerError(f"File not found: {path}")
    return p.read_text()
```
