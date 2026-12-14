# axio-tui

[![PyPI](https://img.shields.io/pypi/v/axio-tui)](https://pypi.org/project/axio-tui/)
[![Python](https://img.shields.io/pypi/pyversions/axio-tui)](https://pypi.org/project/axio-tui/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/mosquito/axio-agent/blob/main/LICENSE)

Textual TUI application for [axio](https://github.com/mosquito/axio-agent).

A full-featured terminal chat interface with session management, a plugin system for transports and tools, and a built-in SQLite context store. Pick your LLM backend, load your tools, and start chatting - all from the terminal.

## Features

- **Plugin system** - transports, tools, and guards discovered automatically via entry points
- **Session management** - persistent SQLite-backed conversations; fork, switch, and resume sessions
- **Streaming UI** - text appended to the answer as it arrives, never reparsed as a whole
- **Modes** - ask, auto, or plan, so the agent asks for every change, for none, or may not change anything
- **Tool cards** - one card per call with its arguments, duration, a coloured diff and the output
- **Live reasoning** - the model's reasoning streamed in full and folded to one line you can open again
- **Multi-transport** - switch between Anthropic, OpenAI, Nebius, Codex, or any registered backend at runtime
- **Sub-agent support** - the `subagent` tool lets the agent spin up nested agent sessions
- **Vision** - `vision` tool for image analysis (with compatible models)
- **Serveable** - `textual-serve` support for browser-based access

## Installation

Minimal (core TUI only, bring your own transport):

```bash
pip install axio-tui
```

With everything:

```bash
pip install "axio-tui[all]"
```

Pick what you need:

```bash
pip install "axio-tui[openai,local,mcp]"
```

| Extra | Installs |
|---|---|
| `anthropic` | axio-transport-anthropic |
| `openai` | axio-transport-openai |
| `codex` | axio-transport-codex |
| `local` | axio-tools-local |
| `history` | axio-context-sqlite |
| `mcp` | axio-tools-mcp |
| `guards` | axio-tui-guards |
| `all` | Everything above |

## Quick start

```bash
pip install "axio-tui[openai,local]"
axio
```

On first launch, press **Ctrl+P** to configure a transport and choose a model. Sessions and UI settings are stored in `~/.local/share/axio-tui/axio.db`.

## While the agent runs

A line above the input says what the run is doing and that it is still doing it: a spinner, the
phase, the elapsed time, and whatever the model reported through `status_line`.

```
/ waiting for the model 4.2s
| thinking 11.8s
- running shell 0.6s - Checking the test suite
```

`waiting for the model` covers the time before the first token, which is the longest silence of
a turn on a model that reasons.

A message typed while the agent runs is queued, and it enters the conversation before the next
turn rather than after the whole run. The agent reads the history again on each turn, so it
sees the message on the next one. A message typed during the last turn of a run starts a new
one, as before.

## Workspace instructions, skills and MCP

TUI and REPL compose providers from `axio-tools-local` and `axio-tools-mcp`. Both load global and project `AGENTS.md`,
local Agent Skills, MCP tools, MCP skills, and ordinary MCP resources. New scoped instructions
reach the model before the affected tool batch runs. Subagents keep separate instruction
snapshots and retain the same tools and resource schemas.

Start `axio` from the working directory. The nearest Git root defines the project boundary;
without Git, the working directory is the root. Use `--project-root PATH` to override it
and repeat `--additional-root PATH` for independent roots.

MCP configuration loads in this order, replacing each server entry as a whole:

1. `$XDG_CONFIG_HOME/axio/mcp.json` (default `~/.config/axio/mcp.json`).
2. `<root>/.mcp.json`.
3. `<root>/.axio/mcp.local.json`.
4. Explicit `--mcp-config PATH` files.

Enabled servers connect automatically. A failed connection does not disable other servers.
Manual servers in **Manage MCP Servers** remain available alongside file configuration;
use distinct server names to avoid tool-name collisions. Manual servers also expose skills
and resources. Resource URIs, including `skill://`, are passed unchanged to their server.

Local skills come from the same home directories as REPL. Add explicit locations with
`--skills-dir PATH`. Skill bodies load only when the agent reads them or you open them in the skills window. Use `--instructions-file PATH`
for explicit instructions. `--isolated` disables automatic instructions, home skills,
file MCP configuration, and saved manual MCP servers; explicit paths still load.

Use these commands in the input field or their equivalents in **Ctrl+P**:

| Command | Result |
|---|---|
| `/skills` | Open the local and MCP skills browser |
| `/mcp` | Open the detailed MCP server browser |
| `/permissions` | Inspect and revoke chat or project permission rules |
| `/instructions` or `/config` | Show instruction sources and redacted MCP configuration |
| `/config reload` | Reload instructions, skills, and automatic MCP connections |
| `/mode [ask\|auto\|plan]` | Show or change how much the agent may do without asking |
| `/usage` | Show token counts, cache use and available cost estimates by model |
| `/thinking [level]` | Show or change the reasoning effort of the chat model |
| `/login [transport]` | Sign an account in to the chat transport, or to the one you name |
| `/logout [transport]` | Sign the account out of that transport |

The skills window shows full descriptions and source paths or URIs. Filter by name,
description, or source, then press **Enter** or **Open skill** to read the instructions.
Copies with identical full `SKILL.md` content share one entry, with their paths or
URIs separated by commas. Filtering matches every path. Different content stays
separate, even when names and descriptions match. Local files use content hashes;
MCP catalogs supply hashes that are verified when the skill is opened.
Use **Tab** to move between the list and details, **Ctrl+F** to filter, and **Esc** to close.
Automatic and manual MCP connections have separate labels. The layout stacks vertically
in narrow terminals. Read failures appear inside the window and can be retried.

The MCP window includes automatic and saved connections. Expand a server to browse
its tools, resources, URI templates, and skills. Select an item to see its full
description, input schema, or resource metadata. Server details include configuration
sources, connection state, protocol, capabilities, and discovery errors. Connection
secrets remain masked. Filter by name or metadata, use **Tab** to scroll the details,
and press **Esc** to close. **Refresh** reads the current connection state and
cached catalogs; it does not reconnect servers or execute tools.

Open **Manage** in `/mcp` to add, edit, rename, enable, disable, or delete file-based
servers. Choose **User (~)** for `~/.config/axio/mcp.json` (or the XDG path),
**Project (.)** for `<root>/.mcp.json`, or **private** for `<root>/.axio/mcp.local.json`.
Additional roots and explicit configuration files appear with their full paths.
The editor preserves other entries and rejects edits if the file changed while open.
Deleting an override can expose a lower-priority entry. Changes reconnect MCP when
you close the manager. Isolated mode still loads only explicit files.

For HTTP authorization, select **Authorization header** and enter the complete value
(for example, `Bearer ...`), or select **OAuth (browser sign-in)**. Save the entry,
select it in the manager, and click **Authorize**. OAuth uses server discovery and
dynamic client registration by default. Pre-registered public clients can specify
an issuer, client ID, scopes, and callback port. The callback is
`http://127.0.0.1:<port>/callback`. A zero port selects a free port on first sign-in;
later sign-ins reuse the registered port. Open the displayed URL manually if the
browser does not start. Closing the authorization window cancels pending sign-in.

OAuth credentials stay in `$XDG_CONFIG_HOME/axio/mcp.auth`, separate from MCP JSON
and the settings database. Connections refresh saved tokens without opening a browser.
**Sign out** removes local tokens and keeps the client registration; it does not revoke
access at the authorization server. Configurations with the same endpoint, issuer,
client ID, and fixed callback port share this local authorization. Header credentials are saved in the
selected JSON file with mode `0600`; use environment references or a private file
when the project configuration is committed. The **Additional options** field accepts
`headersFrom`, `envFrom`, environment values, timeout, and other supported JSON options.

Use **Reconnect all**, `/mcp reconnect` (alias `/mcp reload`), or **Reconnect MCP** in
the command palette to reconnect both automatic and saved servers. The window closes
and progress appears in the chat. Tools and catalogs are updated after reconnection.
Initialization has one deadline per server, covering the handshake and all catalogs.
The default is 30 seconds. Set `timeout` in the server's JSON configuration, or edit
**Initialization timeout (seconds)** in **Manage MCP Servers** for a saved server. Progress
and errors show the server and its limit. Other servers still connect after a failure.
Stopping a stdio process can take up to five additional seconds before it is killed.

`/skills reload` and `/instructions reload` reload the workspace.
Stop an active run before reconnecting MCP or changing accounts. Shell and MCP tools can
access paths outside the workspace; instruction scopes do not provide filesystem isolation.

## Modes

The mode decides what happens to a call that no permission rule covers. Cycle it with
**Ctrl+Y**, set it with `/mode`, or choose it in **Ctrl+P**. The status line carries the
current mode as a badge.

| Mode | What happens to a call that needs permission |
|---|---|
| `auto` | A call that destroys nothing runs. A destructive call goes to the classifier. The default. |
| `yolo` | Every call a rule does not deny runs. Nothing is asked and nothing is classified. |
| `ask` | The confirmation dialog opens for every call. |
| `plan` | A call that only reads is allowed. Any change is refused, and the model is told to report the change instead. |

Each mode reads what the tool declares about the call: `read_only`, `destructive`, and the
other two flags of an MCP tool. A tool that declares nothing counts as destructive, so
`auto` stops at it and `plan` refuses it.

`destructive` is not the opposite of `read_only`. A call that appends a record changes
something and destroys nothing, so `auto` runs it without a question while `plan` still
refuses it.

`yolo` is the one mode with nothing between the agent and a command it cannot undo: no
question, no classifier, only the permission rules. Its badge is red, and a session never
starts in it.

The flags are a declaration of the provider, not a verified fact, so a mode uses them to ask
less and never to allow what a rule denies: a rule is applied before the mode.

### The classifier

In `auto` mode a destructive call is judged by a classifier instead of by you. The classifier
is the model of the **Guard** role, and it holds one tool, `classify`; that call is its answer.
The main agent does not have that tool: an agent able to judge its own calls would be judging
itself.

| Verdict | What happens |
|---|---|
| `SAFE` | The call runs. |
| `RISKY` | You are asked, with the reason of the classifier in the dialog. |
| `DENY` | The call is refused, and the agent reads the reason. |

Every verdict reaches the transcript, because you are not in the loop for it. A classifier
that fails, answers nothing, or was never configured sends the call to you: silence approves
nothing.

The classifier keeps its own context between calls, separate from the conversation. It holds
up to 100 judged calls, each as one record:

```
<unsafe_block>shell({"command": "make tests"})</unsafe_block><verdict>SAFE</verdict>
```

Everything inside `<unsafe_block>` is data, and its angle brackets are quoted so that a
command cannot close the tag and state its own verdict. The output of tools never enters that
context: a file or a web page the agent read could otherwise tell the classifier what to
answer, through the very channel the classifier is there to watch.

## Reasoning

A model that reasons streams its reasoning into a pane above the answer, with a spinner and
the elapsed time. The answer folds the pane to one line that gives the time and the token
count. The reasoning is kept whole: press **Enter** on the line or click it to read it again.
A provider that charges for reasoning and sends none of it says so on that line.

`/thinking` shows the reasoning effort of the chat model and the values it accepts.
`/thinking <level>` sets it, and `/thinking default` returns the model to the effort its
provider chooses. A model that takes a token budget instead of named levels accepts a number.
The level is saved for that model, applied again when the model is selected or the
application starts, and shown on the status line. Choosing a chat model that has named
levels offers them straight away.

## Tool calls

Each call is a card. Its one line gives the tool, the arguments as they stream, a spinner
while it runs, then the duration and the exit code of a command. The body holds the
arguments, the output, and for `write_file` and `patch_file` a coloured unified diff of the
change. The line also carries one word about the call: `read-only` in blue, or
`destructive` in red. A call that changes something without destroying it gets no word. A call that failed opens itself, because its line says only that it failed. A call
that succeeded stays folded, so a long output does not bury the conversation. Press **Enter**
on a card with **Alt+Up** and **Alt+Down** to open the whole call in its own window.

The diff of a patch needs the file as it was, which the tool has already replaced by the time
it reports. The application reads the file before the call. A file over 4 MiB, or one it
cannot read, leaves no diff; the call itself goes ahead either way.

## Tool permissions

Read-only file operations inside the project root run without a prompt. Reading
outside the root, writing files, and operations with unknown effects require a
matching rule or confirmation. Explicit denials take priority over automatic reads
and allow rules. The root is the discovered project root or `--project-root`, not
necessarily the shell's current directory. Additional workspace roots do not receive
automatic permission.

The dialog shows the tool, arguments, resolved resources, and reason for asking.
Choose **This call only**, **Until this chat ends**, or **Save for this project**,
then allow or deny. File rules cover the displayed operations and exact paths;
selecting parent directories explicitly includes their descendants. Reading never
grants permission to write. Shell, Python, MCP, and other opaque calls use exact
tool/argument approvals, not command prefixes or model-generated categories.
Changing an MCP server configuration invalidates its previous exact-call approvals.

Open **Ctrl+P → Permissions** or `/permissions` to inspect and revoke rules.
Project rules persist in the TUI configuration database under the canonical project
root. Chat rules expire when you start, restore, or fork another chat; compaction
keeps them. Exact-call rules store a fingerprint instead of raw arguments.
Revocation affects subsequent calls, not tools that are already running.

Every agent tool, including MCP and subagent tools, passes through the policy after
its original guards. Concurrent prompts form a queue and recheck rules before asking.
Cancellation closes the pending dialog without granting permission. Rules also work
without `axio-tui-guards`. The old PathGuard configuration no longer controls TUI
permissions. An optional LLM reviewer supplies advice, never an automatic grant.

Tool providers declare their effects with `Tool(access=...)` or a handler decorator:

<!-- name: test_readme_tool_access -->
```python
from pathlib import Path
from axio.tool import Tool
from axio.tool_access import file_access, tool_access


@tool_access(file_access("read", "filename"))
async def read_text(filename: str) -> str:
    return Path(filename).read_text()


tool = Tool(name="read_text", handler=read_text)
```

A custom descriptor returns every `Access(operation, path)` the handler can perform.
Paths are relative to the process working directory, as for the local file tools.
Recursive tools must declare symlink targets they follow. An absent declaration means
unknown effects; an explicit empty tuple declares no external effects. The host trusts
installed provider code, not claims in model arguments or MCP tool descriptions.

These are pre-execution checks, not an OS sandbox. Paths are resolved again after
confirmation, but another process can still change the filesystem during execution.
Running shell or Python code in the project directory does not restrict its effects
to that directory.

## Accounts

A transport either reads a key from its settings or signs an account in. For every transport
of the second kind, **Ctrl+P** offers `Sign in to {transport}`, and `Accounts ({transport})`
once it is available. The same is reachable from the input field with `/login` and `/logout`,
which act on the chat transport unless you name another one.

The account in use is on the status line as `Account: <id>`. Click it to open the accounts of
the chat transport, where you can sign another account in, select a saved one, or sign out.

A transport that publishes a settings screen of its own is opened there, because that screen
knows the provider and can take a pasted redirect URL over SSH. ChatGPT and Antigravity both
have one, and the sections below describe them. A transport without one gets the generic
sign-in dialog: it starts the sign-in the transport implements, waits for the browser, and
reports the account or the error. That dialog cannot take a pasted redirect URL, because
`TransportAuth.sign_in` has no hook for one.

Changing an account needs the active run stopped.

## ChatGPT accounts

Install `axio-tui[openai]`, open **Ctrl+P → Configure ChatGPT**, and select
**Continue with ChatGPT**. The screen supports new accounts, returning sign-in,
registration selection, plan-permission status, sign-out, and a **ChatGPT Usage** link.
Over SSH, copy the authorization URL and paste the complete browser redirect URL into
the screen. Closing the screen cancels an unfinished sign-in.

Credentials use the same protected `$XDG_CONFIG_HOME/axio/chatgpt.auth` file as
`axio-chatgpt` and REPL. SQLite stores the selected registration reference, never its
tokens. Model choices reload for the selected account. Model copies share its token
session, and existing copies retain their original account. Account settings remain
accessible when signed out or model discovery fails. API-key and Codex settings remain separate.

## Architecture

```
axio-tui
├── App (Textual)
│   ├── ChatScreen        - message list, input, streaming
│   ├── SessionScreen     - session list and management
│   └── SettingsScreen    - per-plugin configuration
├── SQLiteContextStore    - persistent conversation history
├── TransportRegistry     - discovers axio.transport entry points
└── Plugin system
    ├── ToolsPlugin       - wraps axio.tools.settings providers
    └── PermissionGuard   - wraps axio.guards providers
```

## Built-in tools

These tools are always available regardless of installed plugins:

| Tool | Description |
|---|---|
| `status_line` | Update the TUI status bar from within the agent |
| `subagent` | Spawn a nested agent with its own tools and context |
| `vision` | Analyse an image file (requires a vision-capable model) |

## Plugin entry points

`axio-tui` discovers plugins automatically when installed packages declare:

```toml
# Transport backend
[project.entry-points."axio.transport"]
openai = "axio_transport_openai:OpenAITransport"

# Tool group with settings screen
[project.entry-points."axio.tools.settings"]
docker = "axio_tools_docker.plugin:DockerPlugin"

# Simple tools (no settings)
[project.entry-points."axio.tools"]
shell = "axio_tools_local.shell:Shell"

# Permission guards
[project.entry-points."axio.guards"]
llm = "axio_tui_guards.guards:LLMGuard"
```

## Serve over HTTP

```bash
axio --serve --web-listen localhost:8086
# Open http://localhost:8086 in your browser
```

## Part of the axio ecosystem

[axio](https://github.com/mosquito/axio-agent) · [axio-transport-anthropic](https://github.com/mosquito/axio-agent) · [axio-tui-guards](https://github.com/mosquito/axio-agent) · [axio-tools-local](https://github.com/mosquito/axio-agent) · [axio-tools-mcp](https://github.com/mosquito/axio-agent) · [axio-tools-docker](https://github.com/mosquito/axio-agent)

## License

MIT

Both applications discover `axio.tools.providers` entry points. They pass initialized
providers to `Agent`, which handles instruction activation and associated tools.
TUI settings and permission guards also apply to tools added by an instruction.
The TUI's own tools use a provider enabled by `application="tui"`; installing the
TUI does not expose its UI callbacks in the REPL.


## Optional integrations

The base installation starts without tools, transports, or persistent history.
Install `axio-tui[local]` for local files and instructions, `axio-tui[mcp]` for
MCP, and `axio-tui[history]` for SQLite conversations. These extras are independent.
Transport extras and `guards` remain optional; `all` includes `history`.

Without a context backend, the interface labels history as temporary. New chats,
forks, and compaction work in memory; previous chats cannot be restored after
restart. TUI configuration still uses its own SQLite database.

Tools and instruction providers use `axio.tools.providers`; plain tools use
`axio.tools`. Refreshable providers implement `refresh(*, config=None)`.
Context backends register zero-argument factories in `axio.context`, implementing
`axio.plugins.ContextBackend`. The application initializes the first available
backend and closes it at shutdown. Failed providers report a diagnostic without
preventing independent providers from starting.

Without a transport, configuration and inspection remain available. Sending a
request requires configuring a transport. Unavailable saved models remain in
configuration until the user explicitly selects another model.
