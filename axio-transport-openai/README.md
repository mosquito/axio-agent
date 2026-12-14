# axio-transport-openai

[![PyPI](https://img.shields.io/pypi/v/axio-transport-openai)](https://pypi.org/project/axio-transport-openai/)
[![Python](https://img.shields.io/pypi/pyversions/axio-transport-openai)](https://pypi.org/project/axio-transport-openai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/mosquito/axio-agent/blob/main/LICENSE)

OpenAI-compatible streaming transport for [axio](https://github.com/mosquito/axio-agent).

Works with any API that speaks the OpenAI chat completions format - OpenAI itself, local models via Ollama/vLLM/LM Studio, Nebius AI Studio, OpenRouter, and any other compatible provider.

## Features

- **Full SSE streaming** - parses `data:` chunks incrementally; no waiting for full responses
- **Automatic retry** - configurable backoff on 429 and 5xx responses; honours `Retry-After` header
- **Tool calling** - streams tool-use JSON fragments as `ToolInputDelta` events; parallel tool calls supported
- **Reasoning support** - `<think>...</think>` blocks emitted as `ReasoningDelta` events
- **Embeddings** - `embed()` method for models that support `/v1/embeddings`
- **Sub-transports** - `NebiusTransport`, `OpenRouterTransport`, and `OpenAICompatibleTransport` for common providers
- **aiohttp-based** - zero blocking I/O
- **Optional TUI settings screen** - install with `[tui]` extra for a Textual configuration UI

## Installation

```bash
pip install axio-transport-openai
```

With TUI settings screens:

```bash
pip install "axio-transport-openai[tui]"
```

## Usage

```python
import asyncio
import aiohttp
from axio.agent import Agent
from axio.context import MemoryContextStore
from axio.events import TextDelta
from axio_transport_openai import OpenAITransport, OPENAI_MODELS


async def main() -> None:
    async with aiohttp.ClientSession() as session:
        transport = OpenAITransport(
            api_key="sk-...",
            model=OPENAI_MODELS["gpt-4.1-mini"],
            session=session,
        )
        agent = Agent(system="You are a helpful assistant.", tools=[], transport=transport)
        ctx = MemoryContextStore()
        async for event in agent.run_stream("What is 2 + 2?", ctx):
            if isinstance(event, TextDelta):
                print(event.delta, end="", flush=True)
        print()


asyncio.run(main())
```

The `session` parameter is **required** for streaming. Create an `aiohttp.ClientSession` in an async context and pass it to the transport.

### Sign in with ChatGPT

`axio_transport_openai.oauth` provides browser registration and returning sign-in.
It uses `aiohttp` for HTTP and PyJWT for ID-token verification. It does not require
Textual. `ChatGPTTransport` uses this account session for subscription inference.

```python
import aiohttp
from axio_transport_openai.oauth import ChatGPTAccount, ChatGPTOAuth


async def sign_in(host_id: str, account: ChatGPTAccount | None = None) -> ChatGPTAccount:
    async with aiohttp.ClientSession() as session:
        oauth = ChatGPTOAuth(session=session, host_id=host_id)
        return await oauth.sign_in(account)
```

Choose and persist a unique host ID before calling this function, for example a
`urn:uuid:` value. Reuse it for every sign-in on that host. Pass a saved account to
reauthorize its issued client ID; omit it to register another account. The caller
owns credential storage. Keep tokens in protected storage and never log them.

`sign_in()` returns an immutable `ChatGPTAccount` after verifying the ID token's
signature, issuer, audience, expiry, nonce, and subject. It does not modify the
selected account. The returned `tokens.scopes` contains the granted permissions;
`tokens.plan_enabled` reports permission to use the ChatGPT plan. Identity-only
sign-in succeeds with this property set to `False`.

The callback binds to `127.0.0.1` on an available port and uses `/auth/callback`.
Pass `port=` when a fixed port is required. The default timeout is 300 seconds and
covers the complete flow. Cancellation or timeout closes the listener. A declined
consent raises `OAuthDenied`; invalid identity or callback data raises
`OAuthValidationError`. Other OAuth failures raise `OAuthError` with safe
`status` and `code` fields. An expired authorization code triggers one fresh
browser attempt with the issued client ID.

After validation, the browser shows a local status page with the Axio owl. It
supports light and dark themes and attempts to close after five seconds. The
close button also attempts immediate closure. If the browser blocks closure, the
page asks the user to close the tab manually. The page loads no remote assets and
includes no account details or credentials.

See the [OpenAI registration and sign-in specification](https://developers.openai.com/siwc/token-sharing-open-source/sign-in).

### ChatGPT subscription transport

`ChatGPTTransport` implements completion using the selected `ChatGPTSession` and
the caller's `aiohttp.ClientSession`. Ordinary sign-in uses public `/v1/responses`;
native sign-in (`axio-chatgpt login --codex`) uses the Codex backend for completion
and image generation. The registration determines the route. It does not read
`OPENAI_API_KEY` or import credentials from Codex CLI.

<!-- name: test_readme_chatgpt_transport -->
```python
import aiohttp
from axio import Agent, MemoryContextStore
from axio_transport_openai import ChatGPTTransport
from axio_transport_openai.session import ChatGPTSession


async def ask(account: ChatGPTSession, http: aiohttp.ClientSession) -> str:
    transport = ChatGPTTransport(account=account, session=http)
    await transport.fetch_models()
    choices = [model for model in transport.catalog if model.visibility == "list"]
    if not choices:
        raise ValueError("This account has no visible models.")
    selected = transport.with_model(choices[0].id)
    agent = Agent(system="Be concise.", transport=selected)
    return await agent.run("Hello", MemoryContextStore())
```

The catalog retains `slug` as `id`, `display_name`, `visibility`, and server order.
`models` contains visible entries; `catalog` also retains hidden entries. Refresh
with `fetch_models()`. A failed refresh clears the catalog and raises its error.
There is no static fallback. A removed selected model requires a new selection.

`with_model()` shares the account session, connection pool, and catalog. Each new
request reads current credentials, including rotated tokens. `with_account()`
creates an independent catalog for the new account; existing transports remain
bound to their original account. Fetch the new catalog before showing its choices.
`stream()` fetches lazily if needed. Keep both sessions open until consumers finish.

Capabilities and token budgets come from the selected account's API catalog.
All server completion catalog models are treated as supporting text and function tools, including
new model IDs. `input_modalities` enables vision when it contains `image`;
`supported_reasoning_levels` enables reasoning and restricts explicit effort values
in payloads. Unsupported efforts raise `ValueError` before inference, including
after `with_model()` changes the selected model. When the field is absent, an
explicitly supplied reasoning-capable `ModelSpec` uses the generic effort levels.
Axio uses `context_window` by default. To use the larger catalog limit for local
history management, call `transport.with_model("gpt-6.3-astra", extended_context=True)`.
This changes the budget for that transport only. Server limits still apply.
Axio uses `max_output_tokens` when the catalog supplies a positive value.

Missing metadata uses explicitly supplied `model_specs=[...]`, or generic token
budgets when no override exists. The ChatGPT transport does not consult the static
`OPENAI_MODELS` registry. `ChatGPTModel.input_cost` and `output_cost` are `NaN`:
subscription pricing is unknown here, not zero. API-key prices do not describe
subscription billing.

Requests include the complete history, encrypted reasoning, and tool results.
History system messages become developer messages. Current function declarations
occupy one developer `additional_tools` item at the start of `input`, without
namespaces. Its position stays fixed across turns. A selector or schema change
replaces this declaration; old calls remain in history. This can invalidate cached
prefixes, but it does not retain removed tools or share tool state across contexts.
Native Codex sessions instead send current function declarations in top-level `tools`.

`reasoning_effort` and `reasoning_summary` configure known reasoning models. The
builder always sets `store=false` and `stream=true`; it exposes no arbitrary extra
parameters or unsupported sampling/output limits. Plan sharing excludes audio and video.
Native Codex sessions accept audio when the catalog lists `audio` in `input_modalities`.
Embedding and realtime interfaces are not exposed.

The subscription API also accepts inline `input_file` attachments, including PDF
and text files. The Files upload API is unavailable on this route. Axio's current
content-block API does not expose native file attachments: the REPL reads local
text files through tools and sends images as `ImageBlock`. Callers that construct
raw Responses inputs can use `ChatGPTResponses` for inline files.

See the [subscription route restrictions](https://developers.openai.com/siwc/token-sharing-open-source/preview-limitations)
and [account model discovery](https://developers.openai.com/siwc/token-sharing-open-source/models-and-inference).

### GPT-6.3 Astra

For ChatGPT, select `gpt-6.3-astra` from the account catalog. Set `reasoning_effort`
to a listed level. For `ultra`, Axio uses the catalog effort for a single request.
It does not start other agents. Native Codex maps `persistent` to `disabled`.
This setting alone does not run the Codex scheduling loop.

For the public Responses API, use an API key and the model in `OPENAI_MODELS`.
The example builds a request without sending it.

<!-- name: test_astra_request -->
```python
from axio import Message
from axio_responses import video_reference
from axio_transport_openai import OPENAI_MODELS, OpenAITransport

transport = OpenAITransport(
    model=OPENAI_MODELS["gpt-6.3-astra"],
    api="responses",
    extra_params={"reasoning": {"effort": "persistent"}},
)
message = Message("user", [video_reference("file-123")])
payload = transport.build_payload([message], [], "")
assert payload["reasoning"]["experimental"]["persistent"]["deadline"] == "24h"
assert [tool["type"] for tool in payload["tools"]] == ["video_read", "clock"]
```

[Persistent reasoning](https://developers.openai.com/api/docs/guides/persistent-reasoning)
can increase token use. Set the HTTP session timeout and the agent iteration limit
for the task. The 24-hour deadline does not change those limits.

For [video](https://developers.openai.com/api/docs/guides/tools-video-understanding),
upload the file with purpose `user_data` and replace `file-123` with its ID.
Keep the file for follow-up requests. Delete it after the last request.
For [audio](https://developers.openai.com/api/docs/guides/audio-understanding),
use an `AudioBlock` in a user message or a tool result. Use WAV, MP3, M4A, Ogg,
or WebM. The data URL must fit within 50 MiB. Put raw PCM in a WAV container
to supply its sample rate.

### ChatGPT image generation

Run `axio-chatgpt login --codex` once to authorize and select a native ChatGPT
registration. This uses the public OAuth client and backend protocol from
[Codex CLI rust-v0.163.0](https://github.com/openai/codex/tree/rust-v0.163.0),
with a loopback callback on port 1455 by default. `--manual` also works over SSH.
The ordinary Sign in with ChatGPT token cannot call this image route; Axio reports
that an explicit native sign-in is needed. Existing registrations remain saved.
Reauthorize a native registration with `login --account CLIENT_ID`.

`ChatGPTImageTransport` implements `ImageGenTransport` and returns `list[bytes]`.
`ChatGPTImageModel` describes an image-only model with
`Capability.image_generation` and `Capability.image_editing`. `CHATGPT_IMAGE_MODELS` currently contains
`gpt-image-2`. After a successful catalog fetch, native `ChatGPTTransport.models`
appends these image presets to the server's completion models. Presets describe
the implemented endpoint; the endpoint still checks account access and quota.
Select completion models by `Capability.text` and image models by
`Capability.image_generation`. Image models cannot be used with `stream()`.

<!-- name: test_readme_chatgpt_images -->
```python
import aiohttp
from axio.models import Capability
from axio_transport_openai.accounts import open_chatgpt
from axio_transport_openai.chatgpt_images import image_media_type
from axio_transport_openai.credential_stores import FileCredentialStore


async def draw(prompt: str) -> tuple[bytes, str]:
    async with aiohttp.ClientSession() as http:
        async with open_chatgpt(FileCredentialStore(), http) as chatgpt:
            model = chatgpt.models.by_capability(Capability.image_generation).first()
            generator = chatgpt.image_transport(model)
            images = await generator.generate_images(prompt, quality="low")
            return images[0], image_media_type(images[0])
```

For an existing account session, construct
`ChatGPTImageTransport(account=account, session=http)` directly; it needs no
completion catalog request. `chatgpt.with_model("gpt-image-2").generate_images(prompt)`
is also supported. The generator shares credential renewal, account selection,
and quota state with completion. It never changes the account or billing method.

The current interface generates one image per call (`n=1`). The standalone class
accepts `size="auto"`, `"1024x1024"`, `"1536x1024"`, or `"1024x1536"`;
`quality="auto"`, `"low"`, `"medium"`, or `"high"`; and
`transparent_background=True`. Native generation returns PNG; `image_media_type`
recognizes PNG, JPEG and WebP signatures. Output format selection,
partial previews, seeds and reproducibility are not exposed.

Requests use `POST https://chatgpt.com/backend-api/codex/images/generations`.
This backend protocol can change independently of the public OpenAI API.
`ChatGPTImageError` (a `ResponsesAPIError`) retains provider errors and request IDs.
Missing or invalid image results raise an error. Quota exhaustion pauses the shared
session until `resume_plan_usage()`. Generation POSTs are never automatically
retried: cancellation or a lost response may leave a completed generation on the
server. Closing the caller's sessions does not sign out.

### Editing images and agent tools

`ChatGPTImageTransport` also implements `axio.transport.ImageEditTransport`.
`edit_images(prompt, images=[...])` requires a nonempty list of `ImageBlock`
sources, preserves their order, and posts inline data to `/images/edits` using
the same account session. PNG, JPEG and WebP are accepted; a mismatched MIME type
is rejected before HTTP. The model's `image_editing` capability is independent of
`vision` (understanding images) and `image_generation` (drawing from text).

<!-- name: test_readme_chatgpt_edit -->
```python
from axio.blocks import ImageBlock
from axio_transport_openai import ChatGPTImageTransport


async def recolor(transport: ChatGPTImageTransport, source: ImageBlock) -> bytes:
    images = await transport.edit_images("Change the circle to red", images=[source])
    return images[0]
```

`ChatGPTTransport.edit_images()` exposes the same core interface. The standalone
image transport additionally accepts the same size, quality, and background
options as generation. One result per request is supported. The native Codex
protocol has no mask field, so a non-None `mask` raises `ValueError` instead of
being ignored. Editing has the same quota gate and no automatic request retries.

`ChatGPTImageTools` provides separate `generate_image(prompt)` and
`edit_image(prompt, images)` tools. Model-facing `images` contains registered IDs;
the host supplies the actual `ImageBlock` data. Results include both an image ID
and the image, allowing subsequent edits. Neither tool reads paths or downloads URLs.

<!-- name: test_readme_chatgpt_image_tools -->
```python
from axio import Agent
from axio.blocks import ImageBlock
from axio_transport_openai import ChatGPTImageTools, ChatGPTTransport


def editing_agent(chatgpt: ChatGPTTransport, source: ImageBlock) -> Agent:
    images = ChatGPTImageTools(chatgpt.image_transport())
    source_id = images.add_image(source)
    return Agent(
        system=f"Edit the supplied attachment when requested. Its image ID is {source_id}.",
        transport=chatgpt.with_model("gpt-6-luna"),
        tools=images.tools,
    )
```

Keep one `ChatGPTImageTools` instance per conversation. Its `images` mapping
retains sources and results; the application controls their lifetime. To resume,
persist the mapping using image block serialization and pass it as `images=` to a
new instance. Session and conversation-history persistence remain the host's job.
Both tools declare external access for normal Axio permission guards.

### Token renewal and application storage

`ChatGPTSession` renews tokens in the background inside an async context manager.
`access_token()` also checks expiry and renews on demand. A session stays pinned
to its issued client ID. Selecting another account in the application does not
change an existing session.

```python
from collections.abc import Awaitable, Callable

import aiohttp
from axio_transport_openai.credentials import CredentialStore
from axio_transport_openai.oauth import ChatGPTOAuth
from axio_transport_openai.session import ChatGPTSession


async def with_chatgpt(
    store: CredentialStore,
    host_id: str,
    client_id: str,
    run: Callable[[ChatGPTSession], Awaitable[None]],
) -> None:
    async with aiohttp.ClientSession() as http:
        oauth = ChatGPTOAuth(http, host_id)
        async with ChatGPTSession(store, oauth, client_id) as session:
            await run(session)
```

Inside `run`, call `await session.access_token()` before each new API request.
Keep the HTTP session open until the ChatGPT session closes. `start()` and
`close()` provide the same lifecycle without a context manager. Closing stops
background renewal and waits for active credential commits; it does not sign out.
Cancellation of an exchange waits for its result to be stored before propagating.

Use `FileCredentialStore` or `SQLiteCredentialStore` from
`axio_transport_openai.credential_stores`, or implement `CredentialStore` for
PostgreSQL, Redis, or another backend. The interface has three methods:

These classes bind the shared `axio.credentials` backends to `CredentialRecord`.
The transport supplies the dataclass and filename. Core owns serialization,
file protection, process locks, and cancellation handling.

| Method | Required behavior |
|---|---|
| `lock(client_id)` | Return an async context manager that excludes writers for this registration across all participating processes. Keep the lock through the HTTP exchange and each save. |
| `load(client_id)` | Return the latest `CredentialRecord`, or `None`. Read under the lock; do not return a stale cached record. |
| `save(record)` | Atomically commit the entire record before returning. Raise `CredentialError` with a safe message on failure. Call under the lock. |

Each `save` must be durable independently. The lock is not a database transaction
that rolls back earlier saves when an exception occurs. Distributed lock leases
must stay exclusive through the complete operation. Protect stored secrets with
file permissions, database access controls, or equivalent. Persist a stable host
ID separately and retain it after sign-out. Key registrations by issued client
ID and verified identity; use email only as a display label.

Store every `CredentialRecord` field: `account`, `revision`, and `operation`.
The account contains the complete token set, scopes, expiry, and verified identity.
A recovery marker is saved before refreshing. If saving rotated tokens fails,
the same live session can retry the save without another token exchange. After
a process crash with that marker present, reauthorize the same registration;
the old refresh token may already have been spent. `record.public_account()`
omits tokens when such an operation was interrupted.

Use `save_account(store, account)` from `axio_transport_openai.credentials` to
save an initial validated sign-in. For returning sign-in, load the existing record
under its lock, pass `record.public_account()` to `oauth.sign_in()`, then call
`save_account(store, result, expected=record)`. `CredentialConflict` means another
operation changed the record during sign-in; it prevents overwriting newer tokens.

Renewal normally starts 60 seconds before expiry, or halfway through a shorter
token lifetime. Failures before the refresh request and explicit temporary HTTP
errors retain credentials and retry with bounded backoff. A still-valid access
token remains usable on those paths. A lost response or timeout after sending
retains the recovery marker: the old refresh token must not be replayed.
Reauthorize the same registration to recover from that uncertain outcome.
`last_error` exposes background
failures without logging secrets. Terminal refresh errors clear tokens and raise
`SignInRequired`; missing plan consent raises `PlanConsentRequired`. Neither case
switches accounts or billing modes.

`await session.sign_out()` stops renewal, revokes the latest refresh token, and
clears local tokens while retaining the registration. Its `SignOutResult` contains
`revocation_confirmed`. If false, local tokens are cleared but remote revocation
could not be confirmed. Storage failures raise `CredentialError` instead of
reporting successful local sign-out.

See the [OpenAI account lifecycle specification](https://developers.openai.com/siwc/token-sharing-open-source/profiles-and-sessions).

### Subscription request execution

`ChatGPTResponses` in `axio_transport_openai.subscription` sends a prepared subscription
request through a `ChatGPTSession` and an `aiohttp.ClientSession`. It provides HTTP/SSE
execution for transport integrations; it does not build agent requests or discover models.
The caller must supply a subscription-compatible body and keep both sessions open.

`stream(payload)` checks plan consent before sending and reads through response completion.
HTTP and SSE failures raise `axio_responses.ResponsesAPIError`, which retains the provider code,
parameter, HTTP status, request ID, and diagnostic body. `ResponsesIncompleteError` and
`ResponsesInterruptedError` distinguish incomplete responses from disconnected streams.
`SignInRequired` and `PlanConsentRequired` also remain catchable as `StreamError`.

Temporary failures receive at most `max_attempts` attempts, including the initial request.
Backoff uses `Retry-After` or `retry_base_delay` and is capped at 300 seconds. No retry occurs
after an event reaches the caller. Authentication and eligibility failures retain credentials;
they do not trigger OAuth loops or a switch to API-key billing.

A quota error sets `session.plan_usage_error` and pauses new requests through that session,
including requests from another executor sharing it. Direct the user to ChatGPT settings →
Usage. After resolving the limit, the caller can explicitly call `session.resume_plan_usage()`.
The session does not infer a reset time. This pause is local to the session, not persisted
across processes. Token renewal remains independent of the inference pause.

See the [OpenAI recovery rules](https://developers.openai.com/siwc/token-sharing-open-source/errors-and-recovery).

### File and SQLite credentials

```python
from pathlib import Path
from axio_transport_openai.credential_stores import FileCredentialStore, SQLiteCredentialStore

file_store = FileCredentialStore()
sqlite_store = SQLiteCredentialStore(Path.home() / ".config" / "axio" / "chatgpt.db")
```

`FileCredentialStore()` defaults to `$XDG_CONFIG_HOME/axio/chatgpt.auth`, or
`~/.config/axio/chatgpt.auth` when the XDG variable is unset, empty, or relative.
Pass a path to override it. The file holds all registrations and the host ID.
Writes replace the complete file atomically. A short file-update lock prevents
concurrent writes to different registrations from overwriting each other.

`SQLiteCredentialStore(path)` uses a caller-selected database. Each load opens
a fresh `mode=ro` connection, reads, and closes within one worker-thread call.
Each write opens its own connection, commits, and closes in one worker thread.
Reads retain SQLite locking and change detection. `immutable=1` is unsuitable for
a database that other connections modify; SQLite documents possible incorrect
results and `SQLITE_CORRUPT` errors. See [SQLite URI parameters](https://www.sqlite.org/uri.html).

Both stores provide `await store.host_id()` to create or retrieve the stable host
identity. Each `save` commits separately, including recovery markers. An adjacent
`<filename>.locks` directory holds per-registration process locks across OAuth
requests. Keep that directory intact while applications use the store. Neither
backend needs a `close()` call.

The built-in stores require a local POSIX filesystem with `flock`, atomic rename,
and durable writes. They create directories with mode `0700` and files with mode
`0600`. Existing directories must belong to the current user and must not be
writable by other users. Insecure files, symlinks, and hard-linked files are
rejected. Credentials use filesystem access controls; they are not encrypted.
Custom backends can support other platforms or shared database services.

`LocalCredentialStore.read_value()` and `write_value()` are public extension
methods inherited from `axio.credentials.Credentials`. They exchange dictionaries
and run in worker threads under the corresponding registration lock. JSON is
encoded only at the file or SQLite boundary.
`SQLiteCredentialStore.connect()` can also be overridden; its caller closes the
connection. Shared file helpers are public in `axio.credentials.files`, and
`CredentialCodec` provides typed serialization in `axio.credentials`.
The previous `axio_transport_openai.credential_files` imports remain available.

Use `accounts.list_accounts(store)` for metadata without tokens.
The generic `store.list_records()` returns complete records and must not be used
directly as CLI output. Existing credential files and SQLite databases retain
their records, selection, host identity, and recovery markers.

### Terminal and SSH sign-in

Install this package to get the `axio-chatgpt` command. It does not require Textual.

```bash
axio-chatgpt login
axio-chatgpt accounts
axio-chatgpt select CLIENT_ID
axio-chatgpt status
axio-chatgpt models
```

`login` saves and selects a registration only after successful authorization.
Use `login --account CLIENT_ID` to reauthorize it; plain `login` registers another
account. Account references are issued client IDs, so accounts with the same email
remain distinct. Identity-only authorization succeeds, but `status` reports
`consent_required` until the user grants ChatGPT plan access.

`accounts`, `status`, and `models` support `--json`. Status is local and offline;
`ready` describes saved credentials, not remaining plan quota. Expired credentials
with a refresh token report `refresh_required`; opening a session renews them.
`models` lists the selected account's visible catalog and fails without a fallback
if discovery fails. Commands do not print token values or provider error bodies.

Pass `--credentials PATH` to any command to override the default XDG file.
`status`, `models`, and `logout` accept `--account CLIENT_ID` without changing the
saved selection. Otherwise, commands use the saved selection, or the sole stored
registration. Multiple registrations without a selection require an explicit choice.
Selection affects new sessions; running sessions keep their original account.

`axio-chatgpt logout` clears local tokens and attempts server revocation. It keeps
the registration and selection for returning sign-in. If revocation fails, it
prints a warning after clearing local credentials. Command failures exit with
status 1, invalid arguments with 2, and cancellation with 130.

For the terminal agent, install `axio-repl` and run:

```bash
axio-repl --transport chatgpt --model gpt-6-luna
```

On first use with an empty credential store, the REPL offers sign-in and continues
after browser authorization. This requires terminal input; piped input does not
prompt. The separate `axio-chatgpt login` command is optional for this workflow.

The [standalone example](https://github.com/mosquito/axio-agent/blob/main/axio-transport-openai/examples/chatgpt_agent.py) runs an agent with a local
multiplication tool and the selected saved account:

```bash
python axio-transport-openai/examples/chatgpt_agent.py --model gpt-6-luna
```

Run this example from the repository root. It uses `accounts.open_chatgpt()` to
resolve the account, fetch its models, and close background renewal on exit.
The caller owns the HTTP session. Credentials remain saved for later runs.

Use `axio-chatgpt login --manual` over SSH. The standalone sign-in module remains
available for callers that manage selection themselves:

```bash
python -m axio_transport_openai.auth
```

This command signs in and saves credentials in the default XDG file. It prints
the issued client ID after saving. Use `--client-id ID` for returning sign-in,
`--credentials PATH` to override the file, and `--timeout SECONDS` to change the
default five-minute timeout.

When no browser is available, or when Axio runs over SSH, the command prints the
authorization URL to stdout and accepts the final redirect URL on stdin. Use
`--manual` to select this behavior explicitly:

```bash
ssh user@remote
python -m axio_transport_openai.auth --manual
```

Open the printed URL in your local browser and approve sign-in. The browser may
then report that it cannot connect to `127.0.0.1`. Copy the complete URL from its
address bar and paste it into the remote terminal. No SSH port forwarding is
required. The pasted callback uses the same state and identity checks as a
browser callback. The command does not print access, refresh, or ID tokens.

A browser callback can still complete the flow while stdin is waiting. For SSH
port forwarding instead of pasting, start SSH with
`-L 1455:127.0.0.1:1455` and run the command with `--port 1455`.

Library callers can supply an asynchronous `read_callback` function to
`ChatGPTOAuth.sign_in()`. It must return the complete redirect URL. The callback
listener remains active while the function waits; completion, cancellation, or
timeout cancels the pending input reader.

### Environment variables

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | Default API key if not passed to the constructor |
| `OPENAI_BASE_URL` | Default base URL (falls back to `https://api.openai.com/v1`) |

### Local models (Ollama, vLLM, LM Studio)

```python
from axio.models import ModelSpec, Capability
from axio_transport_openai import OpenAITransport

transport = OpenAITransport(
    api_key="ollama",  # any non-empty string
    model=ModelSpec(id="llama3.2", capabilities=frozenset({Capability.text})),
    base_url="http://localhost:11434/v1",
)
```

### Streaming events

```python
import asyncio
from axio.agent import Agent
from axio.context import MemoryContextStore
from axio.testing import StubTransport, make_text_response
from axio.events import TextDelta, SessionEndEvent

agent = Agent(
    system="",
    tools=[],
    transport=StubTransport([make_text_response("Why did the chicken cross the road?")]),
)


async def main() -> None:
    ctx = MemoryContextStore()
    async for event in agent.run_stream("Tell me a joke", ctx):
        match event:
            case TextDelta(delta=text):
                print(text, end="", flush=True)
            case SessionEndEvent(total_usage=usage):
                print(f"\n[{usage.input_tokens}in / {usage.output_tokens}out tokens]")


asyncio.run(main())
```

## Configuration reference

`OpenAITransport` is a dataclass with the following fields:

| Field | Type | Default | Description |
|---|---|---|---|
| `name` | `str` | `"OpenAI"` | Display name (used by TUI) |
| `api_key` | `str` | `$OPENAI_API_KEY` | API key |
| `base_url` | `str` | `$OPENAI_BASE_URL` or `https://api.openai.com/v1` | API base URL |
| `model` | `ModelSpec` | `OPENAI_MODELS["gpt-4.1-mini"]` | Active model |
| `models` | `ModelRegistry` | all `OPENAI_MODELS` | Available models |
| `session` | `aiohttp.ClientSession \| None` | `None` | HTTP session (required for streaming) |
| `max_retries` | `int` | `10` | Maximum retry attempts on 429 / 5xx |
| `retry_base_delay` | `float` | `5.0` | Base delay in seconds for exponential backoff |

## Models

| Model ID | Context | Max output | Capabilities |
|---|---|---|---|
| `gpt-5.4` | 1,050,000 | 128,000 | text, vision, tool use |
| `gpt-5.4-mini` | 400,000 | 128,000 | text, vision, tool use |
| `gpt-5.4-nano` | 400,000 | 128,000 | text, tool use |
| `gpt-5.1` | 400,000 | 128,000 | text, vision, tool use |
| `gpt-5` | 400,000 | 128,000 | text, vision, tool use |
| `gpt-5-mini` | 400,000 | 128,000 | text, vision, tool use |
| `gpt-5-nano` | 400,000 | 128,000 | text, tool use |
| `o4-mini` | 200,000 | 100,000 | text, reasoning, tool use |
| `o3` | 200,000 | 100,000 | text, reasoning, tool use |
| `o3-mini` | 200,000 | 100,000 | text, reasoning, tool use |
| `gpt-4.1` | 1,047,576 | 32,768 | text, vision, tool use |
| `gpt-4.1-mini` | 1,047,576 | 32,768 | text, vision, tool use |
| `gpt-4.1-nano` | 1,047,576 | 32,768 | text, tool use |
| `gpt-4o` | 128,000 | 16,384 | text, vision, tool use |
| `gpt-4o-mini` | 128,000 | 16,384 | text, vision, tool use |

For the base rates in USD per million tokens, see `input_cost`, `cache_read_cost`,
`cache_write_cost`, and `output_cost` on each model in `OPENAI_MODELS`.
Use `model.estimate_cost(usage)` for an estimate. It returns `None` if a necessary
rate is missing. See [OpenAI pricing](https://developers.openai.com/api/docs/pricing/)
for other rates.

The default model is `gpt-4.1-mini`.

## `fetch_models()`

`await transport.fetch_models()` resets `transport.models` to the built-in `OPENAI_MODELS` registry. It does not make a network request. Override `model` directly to switch the active model.

## Serialisation

`OpenAITransport` supports JSON round-trip for storing and restoring configuration:

```python
# Serialise
data = transport.to_dict()  # -> {"name": ..., "base_url": ..., "api_key": ..., "models": [...]}

# Restore
transport = OpenAITransport.from_dict(data, session=session)
```

`from_dict` falls back to `OPENAI_API_KEY` and `OPENAI_BASE_URL` environment variables if the stored values are empty.

## Sub-transports

### NebiusTransport

`NebiusTransport` connects to [Nebius AI Studio](https://studio.nebius.com/) (`https://api.tokenfactory.nebius.com/v1`). It inherits all retry and streaming behaviour from `OpenAITransport`.

```python
from axio_transport_openai.nebius import NebiusTransport

transport = NebiusTransport(
    api_key="...",  # or set NEBIUS_API_KEY
    session=session,
)
```

| Field | Default |
|---|---|
| `name` | `"Nebius AI Studio"` |
| `api_key` | `$NEBIUS_API_KEY` |
| `base_url` | `https://api.tokenfactory.nebius.com/v1` |
| `model` | `deepseek-ai/DeepSeek-V3-0324` |

`fetch_models()` queries `/v1/models?verbose=true` and populates `transport.models` with all models returned by the API, including their context windows, output limits, capabilities (text, vision, tool use, embedding), and pricing.

### OpenRouterTransport

`OpenRouterTransport` connects to [OpenRouter](https://openrouter.ai/) (`https://openrouter.ai/api/v1`), which provides a unified API over hundreds of models from many providers.

```python
from axio_transport_openai.openrouter import OpenRouterTransport

transport = OpenRouterTransport(
    api_key="...",  # or set OPENROUTER_API_KEY
    session=session,
)
```

| Field | Default |
|---|---|
| `name` | `"OpenRouter"` |
| `api_key` | `$OPENROUTER_API_KEY` |
| `base_url` | `https://openrouter.ai/api/v1` |
| `model` | `google/gemini-2.5-pro-preview` |

`fetch_models()` queries `/v1/models` and populates `transport.models` with all models returned by the API, including their context windows, output limits, capabilities (text, vision, tool use, embedding), and pricing.

### OpenAICompatibleTransport

`OpenAICompatibleTransport` is a thin subclass of `OpenAITransport` for user-defined custom providers. Instances are created by the TUI hub screen and persisted to `~/.local/share/axio/openai-custom.json`. You can also instantiate them directly:

```python
from axio.models import ModelSpec, ModelRegistry, Capability
from axio_transport_openai.custom import OpenAICompatibleTransport

transport = OpenAICompatibleTransport(
    name="localai",
    base_url="http://localhost:8080/v1",
    api_key="",
    models=ModelRegistry(
        [
            ModelSpec(
                id="llama3.2",
                context_window=131_072,
                max_output_tokens=4_096,
                capabilities=frozenset({Capability.text, Capability.tool_use}),
            )
        ]
    ),
    session=session,
)
```

`fetch_models()` is a no-op for this transport - the model list is provided at construction time.

The JSON configuration format used by the TUI is:

```json
[
  {
    "name": "localai",
    "base_url": "http://localhost:8080/v1",
    "api_key": "",
    "models": [
      {
        "id": "llama3.2",
        "context_window": 131072,
        "max_output_tokens": 4096,
        "capabilities": ["text", "tool_use"],
        "input_cost": 0.0,
        "output_cost": 0.0
      }
    ]
  }
]
```

## Plugin registration

When installed, this package registers these transports via entry points. ChatGPT
requires an authenticated account session supplied by its caller. TUI opens this session
through `open_for_app()` and uses `with_model()` to retain shared credentials.
Its **Configure ChatGPT** screen provides login, account selection, permission status,
sign-out, and a [ChatGPT Usage link](https://chatgpt.com/settings/usage), as described in
the [official recovery guidance](https://developers.openai.com/siwc/token-sharing-open-source/errors-and-recovery).
The screen stores only the credential-file path and registration reference in TUI settings.

```toml
[project.entry-points."axio.transport"]
chatgpt        = "axio_transport_openai:ChatGPTTransport"
openai         = "axio_transport_openai:OpenAITransport"
nebius         = "axio_transport_openai.nebius:NebiusTransport"
openrouter     = "axio_transport_openai.openrouter:OpenRouterTransport"
openai-custom  = "axio_transport_openai.custom:OpenAICompatibleTransport"
```

## Part of the axio ecosystem

[axio](https://github.com/mosquito/axio-agent) · [axio-transport-codex](https://github.com/mosquito/axio-agent) · [axio-transport-anthropic](https://github.com/mosquito/axio-agent) · [axio-tui](https://github.com/mosquito/axio-agent)

## Standalone speech (API key; separately billed)

`OpenAISTTTransport` implements `axio.transport.STTTransport` through
`POST /v1/audio/transcriptions`; `OpenAITTSTransport` implements `TTSTransport`
through `POST /v1/audio/speech`. Both are exported from `axio_transport_openai`.
They are also registered as `openai` in the capability-specific entry-point groups
`axio.transport.stt` and `axio.transport.tts`, **not** as text-completion providers.
Construct them directly, or load those groups with `importlib.metadata.entry_points`.

```python
import aiohttp
from contextlib import aclosing
from axio_transport_openai import OpenAISTTTransport, OpenAITTSTransport


async def speech_round_trip(recorded_wav: bytes) -> bytes:
    async with aiohttp.ClientSession() as http:
        stt = OpenAISTTTransport(session=http, language="en")
        text = await stt.transcribe(recorded_wav, "audio/wav")
        tts = OpenAITTSTransport(session=http, response_format="mp3")
        async with aclosing(tts.synthesize(text, voice="coral")) as stream:
            return b"".join([chunk async for chunk in stream])
```

Configuration is explicit constructor kwargs: `api_key` defaults only to
`OPENAI_API_KEY`; `base_url` defaults to `OPENAI_BASE_URL` or
`https://api.openai.com/v1`; `session` is an optional borrowed aiohttp session;
`timeout_seconds` defaults to 120. Omit `session` for a per-request owned session.
Borrowed sessions are never closed. No automatic retry/replay is performed, avoiding
duplicate billing or duplicate partial audio. HTTP failures raise `StreamError`
without echoing request/response contents; cancellation propagates. When abandoning
TTS early, use `aclosing` so its generator releases the HTTP response promptly.

STT defaults to `gpt-4o-mini-transcribe`, JSON text output, and accepts encoded WAV,
MP3/MPEG, MP4/M4A or WebM files (maximum 25 MB). Raw PCM is rejected: wrap it in a
WAV container with the actual sample rate first. `language` and `prompt` are optional.
TTS defaults to `gpt-4o-mini-tts`, voice `coral`, MP3, speed 1; configurable formats:
`mp3`, `opus`, `aac`, `flac`, `wav`, `pcm`. `instructions` are optional and must be
supported by the chosen model. PCM output is 24 kHz signed little-endian PCM16 mono,
without a header. HTTP chunks are arbitrary bytes, **not** independently decodable
files or sample-aligned PCM frames. Reassemble/buffer them before playback.
Tell end users that generated speech is AI-generated.

### ChatGPT text plus API speech: explicit composition only

ChatGPT subscription authentication remains owned by `ChatGPTTransport` (native
Codex and dynamic OAuth flows are unchanged). Subscription voice/STT/TTS contracts
have not been verified and are **not implemented**. A subscription does not pay
for API speech or Realtime. Never supply subscription access tokens as `api_key`.
There is no implicit subscription-to-paid-API fallback.

For an end-to-end WAV -> agent -> MP3 example, see
[`speech_pipeline.py`](https://github.com/mosquito/axio-agent/blob/main/examples/realtime_chat/speech_pipeline.py):

```bash
# From examples/realtime_chat, with OPENAI_API_KEY configured separately:
uv run python speech_pipeline.py input.wav output.mp3 --text-provider openai --allow-paid-audio
# Existing ChatGPT account for text, API key for speech, deliberately separate billing:
uv run python speech_pipeline.py input.wav output.mp3 --text-provider chatgpt --allow-paid-audio
```

For ChatGPT text, first sign in using the existing `axio-chatgpt login` workflow.
Only transcript and answer text cross the composition boundary; OAuth tokens do not.

## Realtime GA migration

`OpenAIRealtimeTransport` now sends GA `session.update` with `type="realtime"`,
`output_modalities=["audio"]`, nested `audio.input` / `audio.output` format objects,
and no beta header. PCM requires **24 kHz mono PCM16 in both directions**; invalid
rates fail before opening a socket. The common `RealtimeAgent` default input rate
is still 16 kHz for Gemini compatibility, so set
`input_audio_format="audio/pcm;rate=24000"` explicitly when constructing an OpenAI
agent and capture/resample the actual microphone bytes to that rate. Bare
`AudioBlock(media_type="audio/pcm", ...)` means the negotiated session rate.
G.711 `audio/pcmu` and `audio/pcma` are supported without resampling (8 kHz).

Server VAD is the default: stream microphone blocks continuously, **do not call
commit per chunk**. Set `server_vad=False` for manual boundaries and call `commit()`
once per utterance. Set `transcription_model="gpt-4o-mini-transcribe"` to opt into
user transcripts. GA output text/audio/transcript events are translated, legacy
output aliases remain readable, and unhandled lifecycle events are forwarded as
`ProviderEvent`. Failed/cancelled/incomplete responses do not masquerade as success.
`connect()` waits for `session.updated` (at most `ready_timeout`, default 10 seconds)
before returning, so input cannot race session configuration. Early events remain
available through `events()`. Rejection, timeout and cancellation release owned
resources; a borrowed `http_session` remains open.
Always close the session (normally via `async with RealtimeAgent(...)`).

### Tool groups and session lifecycle

`RealtimeAgent` executes calls from one response concurrently through the regular
`Tool` validation, guards and concurrency limits. `ToolResult` events appear as
handlers finish and retain the call ID, input, error flag and optional response ID.
They report execution; successful delivery is a separate concern. OpenAI receives
all outputs together followed by **one** `response.create`, including when one
handler fails. Invalid or non-object argument JSON returns an error without
running the handler. JSON-serializable structured results are encoded as JSON.

For manual integrations, `OpenAIRealtimeSession.send_tool_results()` accepts a
list of `RealtimeToolResponse(tool_use_id, name, content)` values. It validates the
complete batch, sends all function outputs, and creates one continuation. An empty
batch does nothing. `send_tool_result()` remains the single-result convenience API;
avoid calling it concurrently for one response. Other providers can implement the
optional `RealtimeToolBatch` capability without changing `RealtimeSession`.

`TurnStarted` identifies a new response. `SpeechStarted` invalidates old tool work
before reaching the consumer; call `agent.interrupt()` to explicitly cancel
generation as well. Repeated interruption is idempotent until the next response or
speech turn. Late audio, captions and tool fragments from recently interrupted
response IDs are suppressed, while final transcripts and completion status still
reach the archive. A transport without response IDs cannot distinguish late output
from a new response; its own interruption mechanism remains responsible for that.

`close()` cancels tools and closes the socket concurrently, bounded by
`close_timeout` (default 5 seconds). Cancelling the caller leaves cleanup running;
later calls await the same cleanup. Stream EOF also has a bounded tool drain.
An uncooperative handler or transport causes `TimeoutError`; Python cannot forcibly
stop such a coroutine, but its stale result cannot reach another session. Handlers
must cooperate with cancellation, especially before physical side effects. Delivery
failures emit `Error` (raised by default; use `raise_on_error=False` to inspect them).
An end-conversation tool should signal its application coordinator rather than wait
for its own group to close; the application chooses whether to deliver its result
and finish queued playback before closing the session.

### Camera frames and interrupted playback

`send([TextBlock(...), ImageBlock(...), ...])` creates one ordered user message,
including multiple camera views and their text labels. It does not automatically
start a response: call `commit()` when appropriate. Audio appends use a separate
buffer and must be sent in separate calls. Unsupported blocks and mixed audio /
text-image lists fail before any part is sent. Image bytes must be nonempty;
decoding and model-specific image limits remain the provider's responsibility.

`AudioOutputDelta` carries optional `item_id`, `response_id` and `content_index`.
Track actual speaker progress per item/content part. On barge-in, clear your local
speaker queue, cancel generation with `interrupt()`, and call
`truncate(item_id, audio_end_ms, content_index=...)` with the duration actually
played. Truncation removes the unplayed audio/transcript from server context.
Neither receiving a delta nor `AudioOutputEnd` proves the speaker played it.
`RealtimeAgent.truncate()` delegates to the optional `RealtimePlaybackControl`
session capability; unsupported transports raise `NotImplementedError`.

This offline example uses the real session with only its WebSocket boundary replaced:

<!--
name: test_realtime_camera_and_playback
-->
```python
import asyncio
import base64
import json
from axio import RealtimePlaybackControl, RealtimeToolResponse
from axio.blocks import ImageBlock, TextBlock
from axio_transport_openai import OpenAIRealtimeSession


class RecordingSocket:
    def __init__(self):
        self.sent = []
        self.closed = False

    async def send_str(self, payload):
        self.sent.append(json.loads(payload))

    async def close(self):
        self.closed = True


async def example():
    socket = RecordingSocket()
    session = OpenAIRealtimeSession(ws=socket)
    image = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII="
    )
    await session.send(
        [
            TextBlock(text="Current camera view, body yaw +10 degrees"),
            ImageBlock(media_type="image/png", data=image),
        ]
    )
    await session.commit()
    assert len(socket.sent[0]["item"]["content"]) == 2
    assert socket.sent[1] == {"type": "response.create"}
    assert isinstance(session, RealtimePlaybackControl)
    # The application measured 320 ms played for this content part.
    await session.interrupt()
    await session.truncate("assistant-audio-item", 320, content_index=0)
    assert socket.sent[-1] == {
        "type": "conversation.item.truncate",
        "item_id": "assistant-audio-item",
        "content_index": 0,
        "audio_end_ms": 320,
    }
    await session.send_tool_results(
        [
            RealtimeToolResponse("look-call", "look", "Camera view delivered"),
            RealtimeToolResponse("turn-call", "turn", "Motion completed"),
        ]
    )
    assert [event["type"] for event in socket.sent[-3:]] == [
        "conversation.item.create",
        "conversation.item.create",
        "response.create",
    ]
    await session.close()
    assert socket.closed


asyncio.run(example())
```

### Collecting final transcripts

`TranscriptDelta` serves live captions. `TranscriptFinal` replaces the accumulated
text for its item/content part, including corrected or non-prefix transcripts.
It includes `role`, `text`, transcription `status` and optional provider IDs.
Input transcription is opt-in, separately billed and asynchronously delivered:
its final event may arrive after `TurnComplete`. Leaving the transcription language
unspecified supports automatic language detection.

Assistant transcript completion also occurs for interrupted responses. Correlate
`TranscriptFinal.response_id` with `TurnComplete.response_id` and `stop_reason`
before recording response status. `status="completed"` on the transcript means
the transcript part ended; it does not mean the response succeeded or was heard.
Failed input ASR emits `TranscriptFinal(status="failed", text="")` followed by
`Error`. Store generated text and measured playback progress separately, with
stable item IDs so late finals can update the correct conversation record.
These additional events/identifiers are currently emitted by OpenAI; other
transports may omit them and continue using `None` for unknown IDs.

Public contract references verified during implementation (2026-10-19):
[Realtime conversations](https://developers.openai.com/api/docs/guides/realtime-conversations),
[file transcription](https://developers.openai.com/api/docs/guides/speech-to-text),
[text to speech](https://developers.openai.com/api/docs/guides/text-to-speech).

## License

MIT
