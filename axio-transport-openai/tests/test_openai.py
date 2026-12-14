"""Tests for OpenAI-compatible CompletionTransport."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from types import MappingProxyType
from typing import Any

import aiohttp
import pytest
from aiohttp import web
from axio import Agent, MemoryContextStore
from axio.blocks import ImageBlock, ReasoningBlock, TextBlock, ToolResultBlock, ToolUseBlock
from axio.events import (
    IterationEnd,
    IterationStart,
    ProviderEvent,
    ReasoningDelta,
    Refusal,
    StreamEvent,
    TextDelta,
    ToolInputDelta,
    ToolUseStart,
)
from axio.exceptions import StreamError
from axio.messages import Message
from axio.models import Capability, ModelRegistry, ModelSpec
from axio.testing import assert_static_model_transport_contract, assert_stream_contract
from axio.tool import Tool
from axio.types import StopReason, Usage

from axio_transport_openai import OPENAI_MODELS, OpenAITransport, ThinkTagParser, _chat_messages
from axio_transport_openai.custom import OpenAICompatibleTransport
from axio_transport_openai.nebius import NebiusTransport

# ---------------------------------------------------------------------------
# Test tool handler
# ---------------------------------------------------------------------------


async def get_weather(location: str, units: str = "celsius") -> str:
    return f"Weather in {location}: 22{units[0]}"


# ---------------------------------------------------------------------------
# SSE helpers
# ---------------------------------------------------------------------------


def _sse_chunk(data: dict[str, Any]) -> str:
    return f"data: {json.dumps(data)}\n\n"


def _sse_done() -> str:
    return "data: [DONE]\n\n"


def _text_chunks(text: str, finish_reason: str = "stop", usage: dict[str, int] | None = None) -> str:
    """Build SSE for a simple text response."""
    parts = list(text)
    lines = ""
    for i, ch in enumerate(parts):
        lines += _sse_chunk(
            {
                "choices": [{"index": 0, "delta": {"content": ch}, "finish_reason": None}],
            }
        )
    lines += _sse_chunk(
        {
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        }
    )
    lines += _sse_chunk(
        {
            "choices": [],
            "usage": usage or {"prompt_tokens": 10, "completion_tokens": 5},
        }
    )
    lines += _sse_done()
    return lines


def _tool_call_chunks(
    tool_id: str,
    name: str,
    arguments: str,
    *,
    finish_reason: str = "tool_calls",
    usage: dict[str, int] | None = None,
) -> str:
    """Build SSE for a single tool call response."""
    lines = ""
    # First chunk: id + name
    lines += _sse_chunk(
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [{"index": 0, "id": tool_id, "type": "function", "function": {"name": name}}],
                    },
                    "finish_reason": None,
                }
            ],
        }
    )
    # Argument chunks (split into halves)
    mid = len(arguments) // 2
    for part in [arguments[:mid], arguments[mid:]]:
        if part:
            lines += _sse_chunk(
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"tool_calls": [{"index": 0, "function": {"arguments": part}}]},
                            "finish_reason": None,
                        }
                    ],
                }
            )
    # Finish
    lines += _sse_chunk(
        {
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        }
    )
    lines += _sse_chunk(
        {
            "choices": [],
            "usage": usage or {"prompt_tokens": 15, "completion_tokens": 8},
        }
    )
    lines += _sse_done()
    return lines


# ---------------------------------------------------------------------------
# Fake OpenAI server
# ---------------------------------------------------------------------------


class FakeOpenAIServer:
    """aiohttp app that serves /v1/chat/completions and /v1/embeddings with configurable responses."""

    def __init__(self) -> None:
        self.responses: list[str] = []
        self.received_payloads: list[dict[str, Any]] = []
        self.status_code: int = 200
        self.error_body: str = ""
        self.error_headers: dict[str, str] = {}
        self._status_sequence: list[int] = []
        self._error_headers_sequence: list[dict[str, str]] = []
        self.embedding_responses: list[dict[str, Any]] = []
        self.embedding_status: int = 200
        self.embedding_error: str = ""
        self.embedding_error_headers: dict[str, str] = {}
        self._embedding_status_sequence: list[int] = []
        self._embedding_error_headers_sequence: list[dict[str, str]] = []
        self.received_embedding_payloads: list[dict[str, Any]] = []
        self._call_count = 0
        self._embedding_call_count = 0

    def make_app(self) -> web.Application:
        app = web.Application()
        app.router.add_post("/v1/chat/completions", self._handle)
        app.router.add_post("/v1/responses", self._handle)
        app.router.add_post("/v1/embeddings", self._handle_embeddings)
        return app

    def _get_status(self) -> tuple[int, dict[str, str]]:
        idx = self._call_count
        self._call_count += 1
        if idx < len(self._status_sequence):
            hdrs = self._error_headers_sequence[idx] if idx < len(self._error_headers_sequence) else {}
            return self._status_sequence[idx], hdrs
        return self.status_code, self.error_headers

    def _get_embedding_status(self) -> tuple[int, dict[str, str]]:
        idx = self._embedding_call_count
        self._embedding_call_count += 1
        if idx < len(self._embedding_status_sequence):
            hdrs = (
                self._embedding_error_headers_sequence[idx]
                if idx < len(self._embedding_error_headers_sequence)
                else {}
            )
            return self._embedding_status_sequence[idx], hdrs
        return self.embedding_status, self.embedding_error_headers

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        payload = await request.json()
        self.received_payloads.append(payload)

        status, hdrs = self._get_status()
        if status != 200:
            return web.Response(status=status, text=self.error_body, headers=hdrs)

        sse_body = self.responses.pop(0) if self.responses else _sse_done()

        resp = web.StreamResponse(
            status=200,
            headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
        )
        await resp.prepare(request)
        await resp.write(sse_body.encode("utf-8"))
        await resp.write_eof()
        return resp

    async def _handle_embeddings(self, request: web.Request) -> web.Response:
        payload = await request.json()
        self.received_embedding_payloads.append(payload)

        status, hdrs = self._get_embedding_status()
        if status != 200:
            return web.Response(status=status, text=self.embedding_error, headers=hdrs)

        if self.embedding_responses:
            body = self.embedding_responses.pop(0)
        else:
            texts = payload.get("input", [])
            body = {
                "object": "list",
                "data": [
                    {"object": "embedding", "index": i, "embedding": [0.1 * (i + 1)] * 3} for i in range(len(texts))
                ],
                "model": payload.get("model", "test"),
                "usage": {"prompt_tokens": 5, "total_tokens": 5},
            }
        return web.json_response(body)


@pytest.fixture
async def fake_server() -> AsyncIterator[tuple[FakeOpenAIServer, str]]:
    server = FakeOpenAIServer()
    app = server.make_app()
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()

    # Get the bound address
    sock = site._server.sockets[0]  # type: ignore[union-attr]
    host, port = sock.getsockname()[:2]
    base_url = f"http://{host}:{port}/v1"

    yield server, base_url

    await runner.cleanup()


@pytest.fixture
async def transport(fake_server: tuple[FakeOpenAIServer, str]) -> AsyncIterator[OpenAITransport]:
    _, base_url = fake_server
    async with aiohttp.ClientSession() as session:
        yield OpenAITransport(
            base_url=base_url,
            api_key="test-key",
            model=OPENAI_MODELS["gpt-4.1-mini"],
            session=session,
            retry_base_delay=0.0,
            # These tests drive /v1/chat/completions, and say so: the transport now speaks
            # /v1/responses by default, which is a different request and a different stream.
            api="chat",
        )


async def _collect(stream: AsyncIterator[StreamEvent]) -> list[StreamEvent]:
    """Every event the stream produced, checked against what any transport must produce."""
    made = [event async for event in stream]
    assert_stream_contract(made)
    return made


# ---------------------------------------------------------------------------
# Text streaming
# ---------------------------------------------------------------------------


async def test_text_streaming(
    fake_server: tuple[FakeOpenAIServer, str],
    transport: OpenAITransport,
    caplog: pytest.LogCaptureFixture,
) -> None:
    server, _ = fake_server
    server.responses.append(_text_chunks("Hello"))

    with caplog.at_level(logging.DEBUG, logger="axio_transport_openai"):
        events = await _collect(transport.stream([], [], ""))

    text_deltas = [e for e in events if isinstance(e, TextDelta)]
    assert len(text_deltas) == 5  # H, e, l, l, o
    assert "".join(e.delta for e in text_deltas) == "Hello"

    ends = [e for e in events if isinstance(e, IterationEnd)]
    assert len(ends) == 1
    assert ends[0].stop_reason == StopReason.end_turn
    assert ends[0].usage == Usage(10, 5)

    assert any("Stream complete" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# Tool call streaming
# ---------------------------------------------------------------------------


async def test_tool_call_streaming(fake_server: tuple[FakeOpenAIServer, str], transport: OpenAITransport) -> None:
    server, _ = fake_server
    args = json.dumps({"location": "Paris"})
    server.responses.append(_tool_call_chunks("call_abc", "get_weather", args))

    events = await _collect(transport.stream([], [], ""))

    starts = [e for e in events if isinstance(e, ToolUseStart)]
    assert len(starts) == 1
    assert starts[0].tool_use_id == "call_abc"
    assert starts[0].name == "get_weather"

    deltas = [e for e in events if isinstance(e, ToolInputDelta)]
    assert len(deltas) == 2
    assert all(d.tool_use_id == "call_abc" for d in deltas)
    assert "".join(d.partial_json for d in deltas) == args

    ends = [e for e in events if isinstance(e, IterationEnd)]
    assert ends[0].stop_reason == StopReason.tool_use


# ---------------------------------------------------------------------------
# Multiple tool calls in one response
# ---------------------------------------------------------------------------


async def test_multiple_tool_calls(fake_server: tuple[FakeOpenAIServer, str], transport: OpenAITransport) -> None:
    server, _ = fake_server
    args_a = json.dumps({"location": "Paris"})
    args_b = json.dumps({"location": "London"})
    sse = ""
    # Tool A start
    sse += _sse_chunk(
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "id": "call_a", "type": "function", "function": {"name": "get_weather"}}
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        }
    )
    # Tool B start
    sse += _sse_chunk(
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {"index": 1, "id": "call_b", "type": "function", "function": {"name": "get_weather"}}
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        }
    )
    # Tool A args
    sse += _sse_chunk(
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 0, "function": {"arguments": args_a}}]},
                    "finish_reason": None,
                }
            ],
        }
    )
    # Tool B args
    sse += _sse_chunk(
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 1, "function": {"arguments": args_b}}]},
                    "finish_reason": None,
                }
            ],
        }
    )
    # Finish
    sse += _sse_chunk({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})
    sse += _sse_chunk({"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 10}})
    sse += _sse_done()

    server.responses.append(sse)
    events = await _collect(transport.stream([], [], ""))

    starts = [e for e in events if isinstance(e, ToolUseStart)]
    assert len(starts) == 2
    assert starts[0].tool_use_id == "call_a"
    assert starts[0].index == 0
    assert starts[1].tool_use_id == "call_b"
    assert starts[1].index == 1

    deltas = [e for e in events if isinstance(e, ToolInputDelta)]
    assert len(deltas) == 2
    assert deltas[0].tool_use_id == "call_a"
    assert deltas[0].partial_json == args_a
    assert deltas[1].tool_use_id == "call_b"
    assert deltas[1].partial_json == args_b


# ---------------------------------------------------------------------------
# Null-field resilience (DeepSeek-style quirks)
# ---------------------------------------------------------------------------


async def test_tool_calls_null_in_delta(
    fake_server: tuple[FakeOpenAIServer, str],
    transport: OpenAITransport,
) -> None:
    """delta.tool_calls=null must be ignored, not iterated."""
    sse = _sse_chunk({"choices": [{"index": 0, "delta": {"tool_calls": None}, "finish_reason": None}]})
    sse += _sse_chunk({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    sse += _sse_chunk({"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 1}})
    sse += _sse_done()
    fake_server[0].responses.append(sse)

    events = await _collect(transport.stream([], [], ""))

    assert not any(isinstance(e, ToolUseStart) for e in events)
    ends = [e for e in events if isinstance(e, IterationEnd)]
    assert ends[0].stop_reason == StopReason.end_turn


async def test_delta_null_in_choice(
    fake_server: tuple[FakeOpenAIServer, str],
    transport: OpenAITransport,
) -> None:
    """choice.delta=null must be treated as empty delta, not raise TypeError."""
    sse = _sse_chunk({"choices": [{"index": 0, "delta": None, "finish_reason": None}]})
    sse += _sse_chunk({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    sse += _sse_chunk({"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 1}})
    sse += _sse_done()
    fake_server[0].responses.append(sse)

    events = await _collect(transport.stream([], [], ""))

    ends = [e for e in events if isinstance(e, IterationEnd)]
    assert ends[0].stop_reason == StopReason.end_turn


async def test_tool_call_function_null(
    fake_server: tuple[FakeOpenAIServer, str],
    transport: OpenAITransport,
) -> None:
    """tc.function=null in a tool_calls delta must be skipped without raising."""
    sse = _sse_chunk(
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 0, "id": "call_x", "type": "function", "function": None}]},
                    "finish_reason": None,
                }
            ]
        }
    )
    sse += _sse_chunk({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    sse += _sse_chunk({"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 1}})
    sse += _sse_done()
    fake_server[0].responses.append(sse)

    events = await _collect(transport.stream([], [], ""))

    ends = [e for e in events if isinstance(e, IterationEnd)]
    assert ends[0].stop_reason == StopReason.end_turn


# ---------------------------------------------------------------------------
# Stop reason mapping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("openai_reason", "expected"),
    [
        ("stop", StopReason.end_turn),
        ("tool_calls", StopReason.tool_use),
        ("function_call", StopReason.tool_use),
        ("length", StopReason.max_tokens),
        ("content_filter", StopReason.refusal),
    ],
)
async def test_stop_reason_mapping(
    fake_server: tuple[FakeOpenAIServer, str],
    transport: OpenAITransport,
    openai_reason: str,
    expected: StopReason,
) -> None:
    server, _ = fake_server
    server.responses.append(_text_chunks("x", finish_reason=openai_reason))

    events = await _collect(transport.stream([], [], ""))

    ends = [e for e in events if isinstance(e, IterationEnd)]
    assert ends[0].stop_reason == expected


async def test_a_blocked_turn_ends_as_a_refusal_and_not_as_a_transport_error(
    fake_server: tuple[FakeOpenAIServer, str],
    transport: OpenAITransport,
) -> None:
    """content_filter means the provider blocked the turn, which is not the transport failing.

    It used to raise, which said the request never completed. Sending the same prompt again cannot
    succeed, so the caller needs to tell a block from a broken connection.
    """
    server, _ = fake_server
    server.responses.append(_text_chunks("x", finish_reason="content_filter"))

    events = await _collect(transport.stream([], [], ""))

    ends = [e for e in events if isinstance(e, IterationEnd)]
    assert ends[0].stop_reason == StopReason.refusal


async def test_a_closing_word_nobody_published_reads_as_unknown(
    fake_server: tuple[FakeOpenAIServer, str],
    transport: OpenAITransport,
) -> None:
    # Compatible servers invent closing words: eos_token, abort, length_cap. Every other answer
    # claims something the server did not say.
    server, _ = fake_server
    server.responses.append(_text_chunks("x", finish_reason="something-nobody-published"))

    events = await _collect(transport.stream([], [], ""))

    assert "".join(e.delta for e in events if isinstance(e, TextDelta)) == "x"
    assert [e.stop_reason for e in events if isinstance(e, IterationEnd)] == [StopReason.unknown]


async def test_no_closing_word_at_all_still_raises(
    fake_server: tuple[FakeOpenAIServer, str],
    transport: OpenAITransport,
) -> None:
    # Not an unknown ending but a cut connection, which the caller may want to retry.
    server, _ = fake_server
    server.responses.append(_sse_chunk({"choices": [{"index": 0, "delta": {"content": "half"}}]}))

    with pytest.raises(StreamError, match="without a finish_reason"):
        await _collect(transport.stream([], [], ""))


# ---------------------------------------------------------------------------
# build_payload
# ---------------------------------------------------------------------------


def test_build_payload_system_prompt() -> None:
    t = OpenAITransport(model=OPENAI_MODELS["gpt-4.1-mini"], api="chat")
    payload = t.build_payload([], [], "You are helpful.")
    msgs = payload["messages"]
    assert msgs[0] == {"role": "system", "content": "You are helpful."}
    assert payload["stream"] is True
    assert payload["stream_options"] == {"include_usage": True}
    assert payload["max_completion_tokens"] == 32_768


def test_build_payload_user_text() -> None:
    t = OpenAITransport(model=OPENAI_MODELS["gpt-4.1-mini"], api="chat")
    messages = [Message(role="user", content=[TextBlock(text="Hello")])]
    payload = t.build_payload(messages, [], "")
    # No system message when empty
    assert payload["messages"][0] == {"role": "user", "content": "Hello"}


def test_build_payload_assistant_with_tool_calls() -> None:
    t = OpenAITransport(model=OPENAI_MODELS["gpt-4.1-mini"], api="chat")
    messages = [
        Message(
            role="assistant",
            content=[
                TextBlock(text="Let me check."),
                ToolUseBlock(id="call_1", name="get_weather", input={"location": "Paris"}),
            ],
        ),
    ]
    payload = t.build_payload(messages, [], "")
    msg = payload["messages"][0]
    assert msg["role"] == "assistant"
    assert msg["content"] == "Let me check."
    assert len(msg["tool_calls"]) == 1
    tc = msg["tool_calls"][0]
    assert tc["id"] == "call_1"
    assert tc["type"] == "function"
    assert tc["function"]["name"] == "get_weather"
    assert json.loads(tc["function"]["arguments"]) == {"location": "Paris"}


def test_build_payload_tool_results() -> None:
    t = OpenAITransport(model=OPENAI_MODELS["gpt-4.1-mini"], api="chat")
    messages = [
        Message(
            role="user",
            content=[
                ToolResultBlock(tool_use_id="call_1", content="22C"),
            ],
        ),
    ]
    payload = t.build_payload(messages, [], "")
    msg = payload["messages"][0]
    assert msg["role"] == "tool"
    assert msg["tool_call_id"] == "call_1"
    assert msg["content"] == "22C"
    # No preceding assistant tool_use in this turn — nothing to resolve the name to.
    assert "name" not in msg


def test_build_payload_tool_result_carries_name() -> None:
    """A tool message must carry the tool `name` (resolved from the preceding
    assistant tool_use) so strict backends like Kimi K3 can bind it."""
    t = OpenAITransport(model=OPENAI_MODELS["gpt-4.1-mini"], api="chat")
    messages = [
        Message(role="assistant", content=[ToolUseBlock(id="call_1", name="get_weather", input={})]),
        Message(role="user", content=[ToolResultBlock(tool_use_id="call_1", content="22C")]),
    ]
    payload = t.build_payload(messages, [], "")
    tool_msg = payload["messages"][-1]
    assert tool_msg["role"] == "tool"
    assert tool_msg["tool_call_id"] == "call_1"
    assert tool_msg["name"] == "get_weather"


def test_build_payload_tool_result_with_image() -> None:
    """Tool results containing ImageBlocks should inject a follow-up user message with image_url parts."""
    t = OpenAITransport(model=OPENAI_MODELS["gpt-4.1-mini"], api="chat")
    img_data = b"\x89PNG\r\n\x1a\nfake"
    messages = [
        Message(
            role="user",
            content=[
                ToolResultBlock(
                    tool_use_id="call_img",
                    content=[
                        TextBlock(text="Image file: photo.png"),
                        ImageBlock(media_type="image/png", data=img_data),
                    ],
                ),
            ],
        ),
    ]
    payload = t.build_payload(messages, [], "")
    msgs = payload["messages"]
    # First: the tool message with text only
    assert msgs[0]["role"] == "tool"
    assert msgs[0]["tool_call_id"] == "call_img"
    assert msgs[0]["content"] == "Image file: photo.png"
    # Second: a user message with the injected image
    assert msgs[1]["role"] == "user"
    parts = msgs[1]["content"]
    assert len(parts) == 2
    assert parts[0]["type"] == "text"
    assert "call_img" in parts[0]["text"]
    assert parts[1]["type"] == "image_url"
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_build_payload_tool_result_no_image_no_injection() -> None:
    """Text-only tool results should NOT inject a user message."""
    t = OpenAITransport(model=OPENAI_MODELS["gpt-4.1-mini"], api="chat")
    messages = [
        Message(
            role="user",
            content=[ToolResultBlock(tool_use_id="call_1", content="plain text")],
        ),
    ]
    payload = t.build_payload(messages, [], "")
    msgs = payload["messages"]
    assert len(msgs) == 1
    assert msgs[0]["role"] == "tool"


def test_build_payload_tool_schema() -> None:
    t = OpenAITransport(model=OPENAI_MODELS["gpt-4.1-mini"], api="chat")
    tool: Tool[Any] = Tool(name="get_weather", description="Get weather", handler=get_weather)
    payload = t.build_payload([], [tool], "")
    assert len(payload["tools"]) == 1
    fn = payload["tools"][0]
    assert fn["type"] == "function"
    assert fn["function"]["name"] == "get_weather"
    assert fn["function"]["description"] == "Get weather"
    params = fn["function"]["parameters"]
    assert "title" not in params
    assert "location" in params["properties"]


def test_build_payload_uses_model_spec_max_tokens() -> None:
    t = OpenAITransport(model=ModelSpec(id="custom-model", max_output_tokens=4096), api="chat")
    payload = t.build_payload([], [], "")
    assert payload["max_completion_tokens"] == 4096


def test_build_payload_image_block() -> None:
    t = OpenAITransport(model=OPENAI_MODELS["gpt-4.1-mini"], api="chat")
    img_data = b"\x89PNG\r\n\x1a\nfake"
    messages = [
        Message(
            role="user",
            content=[
                TextBlock(text="What is in this image?"),
                ImageBlock(media_type="image/png", data=img_data),
            ],
        ),
    ]
    payload = t.build_payload(messages, [], "")
    msg = payload["messages"][0]
    assert msg["role"] == "user"
    assert isinstance(msg["content"], list)
    assert len(msg["content"]) == 2
    assert msg["content"][0] == {"type": "text", "text": "What is in this image?"}
    img_part = msg["content"][1]
    assert img_part["type"] == "image_url"
    assert img_part["image_url"]["url"].startswith("data:image/png;base64,")


def test_build_payload_image_only() -> None:
    t = OpenAITransport(model=OPENAI_MODELS["gpt-4.1-mini"], api="chat")
    img_data = b"\xff\xd8\xff\xe0fake-jpeg"
    messages = [
        Message(role="user", content=[ImageBlock(media_type="image/jpeg", data=img_data)]),
    ]
    payload = t.build_payload(messages, [], "")
    msg = payload["messages"][0]
    assert isinstance(msg["content"], list)
    assert len(msg["content"]) == 1
    assert msg["content"][0]["type"] == "image_url"
    assert msg["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_build_payload_text_only_stays_string() -> None:
    """Text-only user messages should remain plain strings, not arrays."""
    t = OpenAITransport(model=OPENAI_MODELS["gpt-4.1-mini"], api="chat")
    messages = [Message(role="user", content=[TextBlock(text="Hello")])]
    payload = t.build_payload(messages, [], "")
    assert payload["messages"][0]["content"] == "Hello"


def test_build_payload_system_message_in_history() -> None:
    """System messages in history are passed through as role=system."""
    t = OpenAITransport(model=OPENAI_MODELS["gpt-4.1-mini"], api="chat")
    messages = [
        Message(role="system", content=[TextBlock(text="You are concise.")]),
        Message(role="user", content=[TextBlock(text="Hello")]),
    ]
    payload = t.build_payload(messages, [], "")
    msgs = payload["messages"]
    system_msgs = [m for m in msgs if m["role"] == "system"]
    assert len(system_msgs) == 1
    assert system_msgs[0]["content"] == "You are concise."


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


async def test_http_401(
    fake_server: tuple[FakeOpenAIServer, str],
    transport: OpenAITransport,
    caplog: pytest.LogCaptureFixture,
) -> None:
    server, _ = fake_server
    server.status_code = 401
    server.error_body = '{"error": "invalid api key"}'

    with (
        caplog.at_level(logging.ERROR, logger="axio_transport_openai"),
        pytest.raises(StreamError, match="401"),
    ):
        await _collect(transport.stream([], [], ""))

    assert any(r.levelno == logging.ERROR and "401" in r.message for r in caplog.records)


async def test_http_500(fake_server: tuple[FakeOpenAIServer, str], transport: OpenAITransport) -> None:
    server, _ = fake_server
    server.status_code = 500
    server.error_body = "Internal Server Error"

    with pytest.raises(StreamError, match="500"):
        await _collect(transport.stream([], [], ""))


# ---------------------------------------------------------------------------
# Authorization header
# ---------------------------------------------------------------------------


async def test_auth_header_sent(fake_server: tuple[FakeOpenAIServer, str]) -> None:
    server, base_url = fake_server
    server.responses.append(_text_chunks("ok"))
    async with aiohttp.ClientSession() as session:
        t = OpenAITransport(
            base_url=base_url,
            api_key="sk-secret",
            model=OPENAI_MODELS["gpt-4.1-mini"],
            session=session,
            api="chat",
        )
        await _collect(t.stream([], [], ""))
    assert len(server.received_payloads) == 1
    assert server.received_payloads[0]["model"] == "gpt-4.1-mini"


# ---------------------------------------------------------------------------
# ModelRegistry
# ---------------------------------------------------------------------------

_SPEC_A = ModelSpec(
    id="alpha-1",
    context_window=100,
    max_output_tokens=50,
    capabilities=frozenset({Capability.text, Capability.vision}),
    input_cost=5.0,
    output_cost=20.0,
)
_SPEC_B = ModelSpec(
    id="alpha-2",
    context_window=200,
    max_output_tokens=100,
    capabilities=frozenset({Capability.text, Capability.tool_use}),
    input_cost=1.0,
    output_cost=4.0,
)
_SPEC_C = ModelSpec(
    id="beta-1",
    context_window=300,
    max_output_tokens=150,
    capabilities=frozenset({Capability.text, Capability.vision, Capability.tool_use}),
    input_cost=10.0,
    output_cost=2.0,
)


def _sample_registry() -> ModelRegistry:
    return ModelRegistry([_SPEC_A, _SPEC_B, _SPEC_C])


def test_registry_get() -> None:
    r = _sample_registry()
    assert r.get("alpha-1") == _SPEC_A
    assert r.get("missing") is None


def test_registry_getitem() -> None:
    r = _sample_registry()
    assert r["beta-1"] == _SPEC_C


def test_registry_getitem_missing() -> None:
    r = _sample_registry()
    with pytest.raises(KeyError):
        r["missing"]


def test_registry_contains() -> None:
    r = _sample_registry()
    assert "alpha-1" in r
    assert "missing" not in r


def test_registry_len() -> None:
    r = _sample_registry()
    assert len(r) == 3


def test_registry_iter() -> None:
    r = _sample_registry()
    assert list(r) == [_SPEC_A, _SPEC_B, _SPEC_C]  # type: ignore[comparison-overlap]


def test_registry_setitem() -> None:
    r = ModelRegistry()
    r["new"] = _SPEC_A
    assert r["new"] == _SPEC_A
    assert len(r) == 1


def test_registry_by_prefix() -> None:
    r = _sample_registry()
    sub = r.by_prefix("alpha")
    assert isinstance(sub, ModelRegistry)
    assert sub.ids() == ["alpha-1", "alpha-2"]


def test_registry_by_prefix_empty() -> None:
    r = _sample_registry()
    sub = r.by_prefix("gamma")
    assert len(sub) == 0


def test_registry_by_capability_single() -> None:
    r = _sample_registry()
    sub = r.by_capability(Capability.vision)
    assert sorted(sub.ids()) == ["alpha-1", "beta-1"]


def test_registry_by_capability_multiple() -> None:
    r = _sample_registry()
    sub = r.by_capability(Capability.vision, Capability.tool_use)
    assert sub.ids() == ["beta-1"]


def test_registry_chaining() -> None:
    r = _sample_registry()
    sub = r.by_prefix("alpha").by_capability(Capability.vision)
    assert sub.ids() == ["alpha-1"]


def test_registry_ids() -> None:
    r = _sample_registry()
    assert r.ids() == ["alpha-1", "alpha-2", "beta-1"]


def test_registry_eq() -> None:
    a = ModelRegistry([_SPEC_A])
    b = ModelRegistry([_SPEC_A])
    assert a == b
    assert a != ModelRegistry([_SPEC_B])


def test_registry_eq_dict() -> None:
    r = ModelRegistry([_SPEC_A])
    assert r == {"alpha-1": _SPEC_A}


def test_registry_repr() -> None:
    r = ModelRegistry()
    assert repr(r) == "ModelRegistry({})"


def test_registry_delitem() -> None:
    r = _sample_registry()
    del r["alpha-1"]
    assert "alpha-1" not in r
    assert len(r) == 2


def test_registry_delitem_missing() -> None:
    r = _sample_registry()
    with pytest.raises(KeyError):
        del r["missing"]


def test_registry_setitem_rejects_non_spec() -> None:
    r = ModelRegistry()
    with pytest.raises(ValueError, match="ModelSpec"):
        r["bad"] = "not a spec"  # type: ignore[assignment]


def test_registry_search_single_term() -> None:
    r = _sample_registry()
    sub = r.search("alpha")
    assert isinstance(sub, ModelRegistry)
    assert len(sub) == 2
    assert "alpha-1" in sub
    assert "alpha-2" in sub


def test_registry_search_multiple_terms() -> None:
    r = _sample_registry()
    sub = r.search("alpha", "1")
    assert list(sub) == [_SPEC_A]  # type: ignore[comparison-overlap]


def test_registry_search_no_match() -> None:
    r = _sample_registry()
    sub = r.search("gamma")
    assert len(sub) == 0


def test_registry_search_chaining() -> None:
    r = _sample_registry()
    sub = r.search("alpha").by_capability(Capability.vision)
    assert list(sub) == [_SPEC_A]  # type: ignore[comparison-overlap]


def test_registry_mutable_mapping_protocol() -> None:
    r = _sample_registry()
    assert set(r.keys()) == {"alpha-1", "alpha-2", "beta-1"}
    assert _SPEC_A in r.values()
    assert ("alpha-1", _SPEC_A) in r.items()


def test_registry_by_cost_ascending() -> None:
    r = _sample_registry()
    ordered = r.by_cost()
    assert ordered.ids() == ["alpha-2", "alpha-1", "beta-1"]


def test_registry_by_cost_descending() -> None:
    r = _sample_registry()
    ordered = r.by_cost(desc=True)
    assert ordered.ids() == ["beta-1", "alpha-1", "alpha-2"]


def test_registry_by_cost_output() -> None:
    r = _sample_registry()
    ordered = r.by_cost(output=True)
    # output_cost: beta-1=2.0, alpha-2=4.0, alpha-1=20.0
    assert ordered.ids() == ["beta-1", "alpha-2", "alpha-1"]


def test_registry_by_cost_output_desc() -> None:
    r = _sample_registry()
    ordered = r.by_cost(output=True, desc=True)
    assert ordered.ids() == ["alpha-1", "alpha-2", "beta-1"]


def test_registry_by_cost_chaining() -> None:
    r = _sample_registry()
    cheap_alpha = r.by_prefix("alpha").by_cost()
    assert cheap_alpha.ids() == ["alpha-2", "alpha-1"]


def test_model_spec_cost_defaults() -> None:
    spec = ModelSpec(id="test")
    assert spec.input_cost is None
    assert spec.output_cost is None


def test_openai_model_transport_contract() -> None:
    assert_static_model_transport_contract(OpenAITransport())


def test_openai_models_have_costs() -> None:
    for model_id, spec in OPENAI_MODELS.items():
        assert spec.input_cost is not None and spec.input_cost > 0, f"{model_id} has no input_cost"
        assert spec.output_cost is not None and spec.output_cost > 0, f"{model_id} has no output_cost"


def test_openai_models_cheapest_first() -> None:
    ordered = OPENAI_MODELS.by_cost()
    costs = [spec.input_cost for spec in ordered.values() if spec.input_cost is not None]
    assert costs == sorted(costs)


# ---------------------------------------------------------------------------
# ThinkTagParser
# ---------------------------------------------------------------------------


class TestThinkTagParser:
    def test_plain_text_no_tags(self) -> None:
        p = ThinkTagParser()
        assert p.feed("hello world") == [("text", "hello world")]

    def test_full_think_then_answer(self) -> None:
        p = ThinkTagParser()
        result = p.feed("<think>reasoning</think>answer")
        assert result == [("reasoning", "reasoning"), ("text", "answer")]

    def test_open_tag_split_across_chunks(self) -> None:
        p = ThinkTagParser()
        assert p.feed("<thi") == []
        assert p.feed("nk>hello") == [("reasoning", "hello")]

    def test_close_tag_split_across_chunks(self) -> None:
        p = ThinkTagParser()
        result1 = p.feed("<think>reasoning")
        assert result1 == [("reasoning", "reasoning")]
        result2 = p.feed("</thi")
        assert result2 == []
        result3 = p.feed("nk>answer")
        assert result3 == [("text", "answer")]

    def test_empty_think_block(self) -> None:
        p = ThinkTagParser()
        result = p.feed("<think></think>answer")
        assert result == [("text", "answer")]

    def test_think_block_no_answer(self) -> None:
        p = ThinkTagParser()
        result = p.feed("<think>just reasoning</think>")
        assert result == [("reasoning", "just reasoning")]

    def test_flush_emits_buffered_partial(self) -> None:
        p = ThinkTagParser()
        assert p.feed("<thi") == []
        result = p.flush()
        assert result == [("text", "<thi")]

    def test_flush_emits_reasoning_in_progress(self) -> None:
        p = ThinkTagParser()
        # "partial" is emitted eagerly since it can't be a tag prefix
        result = p.feed("<think>partial")
        assert result == [("reasoning", "partial")]
        # Nothing left to flush
        assert p.flush() == []

    def test_flush_emits_buffered_reasoning_partial_tag(self) -> None:
        """When buffer ends with a partial close tag, flush emits it as reasoning."""
        p = ThinkTagParser()
        result1 = p.feed("<think>data")
        assert result1 == [("reasoning", "data")]
        result2 = p.feed("</thi")
        # "</thi" is buffered as potential close tag
        assert result2 == []
        flushed = p.flush()
        assert flushed == [("reasoning", "</thi")]

    def test_flush_empty(self) -> None:
        p = ThinkTagParser()
        assert p.flush() == []

    def test_incremental_streaming(self) -> None:
        """Simulate real streaming: tags arrive char-by-char."""
        p = ThinkTagParser()
        all_results: list[tuple[str, str]] = []
        for ch in "<think>Hmm let me think</think>42":
            all_results.extend(p.feed(ch))
        all_results.extend(p.flush())
        reasoning = "".join(t for k, t in all_results if k == "reasoning")
        text = "".join(t for k, t in all_results if k == "text")
        assert reasoning == "Hmm let me think"
        assert text == "42"

    def test_newlines_around_tags(self) -> None:
        p = ThinkTagParser()
        result = p.feed("<think>\nreasoning\n</think>\nanswer")
        assert result == [("reasoning", "\nreasoning\n"), ("text", "\nanswer")]

    def test_malformed_tag_not_treated_as_think(self) -> None:
        """A space inside '<thi nk>' must not be parsed as an opening tag."""
        p = ThinkTagParser()
        result = p.feed("<thi nk>some content</think>")
        # No think tag opened, so everything is plain text (including the bad close tag)
        text = "".join(t for _, t in result)
        assert "some content" in text
        assert not any(k == "reasoning" for k, _ in result)

    def test_multiple_think_blocks(self) -> None:
        """Two sequential <think>...</think> blocks separated by text."""
        p = ThinkTagParser()
        result = p.feed("<think>first</think>middle<think>second</think>end")
        kinds = [k for k, _ in result]
        texts = {k: "".join(t for k2, t in result if k2 == k) for k in set(kinds)}
        assert texts.get("reasoning", "") == "firstsecond"
        assert texts.get("text", "") == "middleend"


# ---------------------------------------------------------------------------
# SSE integration: reasoning deltas
# ---------------------------------------------------------------------------


def _think_text_chunks(think: str, answer: str) -> str:
    """Build SSE with <think>...</think> wrapped content followed by answer."""
    content = f"<think>{think}</think>{answer}"
    lines = ""
    for ch in content:
        lines += _sse_chunk({"choices": [{"index": 0, "delta": {"content": ch}, "finish_reason": None}]})
    lines += _sse_chunk({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    lines += _sse_chunk({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 20}})
    lines += _sse_done()
    return lines


async def test_sse_reasoning_then_text(
    fake_server: tuple[FakeOpenAIServer, str],
    transport: OpenAITransport,
) -> None:
    server, _ = fake_server
    server.responses.append(_think_text_chunks("let me think", "42"))

    events = await _collect(transport.stream([], [], ""))

    reasoning = [e for e in events if isinstance(e, ReasoningDelta)]
    text = [e for e in events if isinstance(e, TextDelta)]
    assert "".join(e.delta for e in reasoning) == "let me think"
    assert "".join(e.delta for e in text) == "42"

    ends = [e for e in events if isinstance(e, IterationEnd)]
    assert ends[0].stop_reason == StopReason.end_turn


# ---------------------------------------------------------------------------
# Embedding API
# ---------------------------------------------------------------------------


async def test_embed_returns_vectors(
    fake_server: tuple[FakeOpenAIServer, str],
    transport: OpenAITransport,
) -> None:
    server, _ = fake_server
    server.embedding_responses.append(
        {
            "object": "list",
            "data": [
                {"object": "embedding", "index": 1, "embedding": [0.2, 0.3]},
                {"object": "embedding", "index": 0, "embedding": [0.1, 0.4]},
            ],
            "model": "gpt-4.1-mini",
            "usage": {"prompt_tokens": 5, "total_tokens": 5},
        }
    )

    result = await transport.embed(["hello", "world"])
    assert len(result) == 2
    # Sorted by index: index 0 first, index 1 second
    assert result[0] == [0.1, 0.4]
    assert result[1] == [0.2, 0.3]


async def test_embed_sends_correct_payload(
    fake_server: tuple[FakeOpenAIServer, str],
    transport: OpenAITransport,
) -> None:
    server, _ = fake_server
    await transport.embed(["test input"])
    assert len(server.received_embedding_payloads) == 1
    payload = server.received_embedding_payloads[0]
    assert payload["model"] == "gpt-4.1-mini"
    assert payload["input"] == ["test input"]


async def test_embed_error_raises(
    fake_server: tuple[FakeOpenAIServer, str],
    transport: OpenAITransport,
) -> None:
    server, _ = fake_server
    server.embedding_status = 400
    server.embedding_error = "Bad request"

    with pytest.raises(StreamError, match="400"):
        await transport.embed(["test"])


# ---------------------------------------------------------------------------
# Retry with Retry-After header
# ---------------------------------------------------------------------------


async def test_stream_429_uses_retry_after_header(
    fake_server: tuple[FakeOpenAIServer, str],
    transport: OpenAITransport,
) -> None:
    """429 with Retry-After header → retries and succeeds."""
    server, _ = fake_server
    server._status_sequence = [429, 200]
    server._error_headers_sequence = [{"Retry-After": "0"}]
    server.error_body = "Rate limited"
    server.responses.append(_text_chunks("ok"))

    events = await _collect(transport.stream([], [], ""))
    text_deltas = [e for e in events if isinstance(e, TextDelta)]
    assert "".join(e.delta for e in text_deltas) == "ok"
    assert len(server.received_payloads) == 2


async def test_stream_429_exhausts_retries(
    fake_server: tuple[FakeOpenAIServer, str],
    transport: OpenAITransport,
) -> None:
    """429 on all attempts → raises StreamError."""
    server, _ = fake_server
    server.status_code = 429
    server.error_body = "Rate limited"
    server.error_headers = {"Retry-After": "0"}

    with pytest.raises(StreamError, match="429"):
        await _collect(transport.stream([], [], ""))
    assert len(server.received_payloads) == 10


async def test_stream_500_retries_without_retry_after(
    fake_server: tuple[FakeOpenAIServer, str],
    transport: OpenAITransport,
) -> None:
    """500 without Retry-After header → falls back to exponential backoff and succeeds."""
    server, _ = fake_server
    server._status_sequence = [500, 200]
    server.error_body = "Internal Server Error"
    server.responses.append(_text_chunks("recovered"))

    events = await _collect(transport.stream([], [], ""))
    text_deltas = [e for e in events if isinstance(e, TextDelta)]
    assert "".join(e.delta for e in text_deltas) == "recovered"


async def test_embed_429_retries_with_retry_after(
    fake_server: tuple[FakeOpenAIServer, str],
    transport: OpenAITransport,
) -> None:
    """embed() retries on 429 using Retry-After header."""
    server, _ = fake_server
    server._embedding_status_sequence = [429, 200]
    server._embedding_error_headers_sequence = [{"Retry-After": "0"}]
    server.embedding_error = "Rate limited"

    result = await transport.embed(["hello"])
    assert len(result) == 1
    assert len(server.received_embedding_payloads) == 2


async def test_embed_429_exhausts_retries(
    fake_server: tuple[FakeOpenAIServer, str],
    transport: OpenAITransport,
) -> None:
    """embed() 429 on all attempts → raises StreamError."""
    server, _ = fake_server
    server.embedding_status = 429
    server.embedding_error = "Rate limited"
    server.embedding_error_headers = {"Retry-After": "0"}

    with pytest.raises(StreamError, match="429"):
        await transport.embed(["test"])
    assert len(server.received_embedding_payloads) == 10


async def test_embed_500_retries_and_recovers(
    fake_server: tuple[FakeOpenAIServer, str],
    transport: OpenAITransport,
) -> None:
    """embed() retries on 500 and succeeds on second attempt."""
    server, _ = fake_server
    server._embedding_status_sequence = [500, 200]
    server.embedding_error = "Internal Server Error"

    result = await transport.embed(["hello"])
    assert len(result) == 1
    assert len(server.received_embedding_payloads) == 2


# ---------------------------------------------------------------------------
# Tool call: id + arguments in the same delta (vLLM/Nebius pattern)
# ---------------------------------------------------------------------------


async def test_tool_call_args_in_first_chunk(
    fake_server: tuple[FakeOpenAIServer, str],
    transport: OpenAITransport,
) -> None:
    """When id, name, AND arguments arrive in the same SSE delta, arguments must not be dropped."""
    server, _ = fake_server
    args = json.dumps({"directory": "."})

    # Single delta with id + name + arguments (vLLM/Nebius style)
    sse = _sse_chunk(
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_vllm_1",
                                "type": "function",
                                "function": {"name": "list_files", "arguments": args},
                            }
                        ],
                    },
                    "finish_reason": None,
                }
            ],
        }
    )
    sse += _sse_chunk({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})
    sse += _sse_chunk({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5}})
    sse += _sse_done()

    server.responses.append(sse)
    events = await _collect(transport.stream([], [], ""))

    starts = [e for e in events if isinstance(e, ToolUseStart)]
    assert len(starts) == 1
    assert starts[0].tool_use_id == "call_vllm_1"
    assert starts[0].name == "list_files"

    deltas = [e for e in events if isinstance(e, ToolInputDelta)]
    assert len(deltas) == 1
    assert deltas[0].tool_use_id == "call_vllm_1"
    assert deltas[0].partial_json == args


# ---------------------------------------------------------------------------
# SSE buffer flush: last data line lacks trailing \n
# ---------------------------------------------------------------------------


async def test_sse_buffer_flush(
    fake_server: tuple[FakeOpenAIServer, str],
    transport: OpenAITransport,
) -> None:
    """A final usage chunk arrives when the stream ends it properly, and not when it is cut."""
    server, _ = fake_server
    usage = json.dumps({"choices": [], "usage": {"prompt_tokens": 42, "completion_tokens": 7}})
    head = _sse_chunk({"choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}]})
    head += _sse_chunk({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})

    server.responses.append(head + f"data: {usage}\n\n")
    events = await _collect(transport.stream([], [], ""))

    assert "".join(e.delta for e in events if isinstance(e, TextDelta)) == "hi"
    ends = [e for e in events if isinstance(e, IterationEnd)]
    assert len(ends) == 1
    assert ends[0].usage == Usage(42, 7)

    # The same chunk with nothing terminating it is a frame the connection was cut inside. The
    # format discards it: trusted, a truncated turn reads as a finished one.
    server.responses.append(head + f"data: {usage}")
    cut = await _collect(transport.stream([], [], ""))

    assert [e.usage for e in cut if isinstance(e, IterationEnd)] == [Usage(0, 0)]
    assert ends[0].stop_reason == StopReason.end_turn


# ---------------------------------------------------------------------------
# extra_params
# ---------------------------------------------------------------------------


async def test_extra_params_sent_in_payload(
    fake_server: tuple[FakeOpenAIServer, str],
) -> None:
    server, base_url = fake_server
    server.responses.append(_text_chunks("ok"))

    async with aiohttp.ClientSession() as session:
        t = OpenAITransport(
            base_url=base_url,
            api_key="test-key",
            model=OPENAI_MODELS["gpt-4.1-mini"],
            session=session,
            extra_params={"enable_thinking": True, "thinking_budget": 512},
            api="chat",
        )
        await _collect(t.stream([], [], ""))

    payload = server.received_payloads[0]
    assert payload["enable_thinking"] is True
    assert payload["thinking_budget"] == 512


async def test_extra_params_override_payload_field(
    fake_server: tuple[FakeOpenAIServer, str],
) -> None:
    server, base_url = fake_server
    server.responses.append(_text_chunks("ok"))

    async with aiohttp.ClientSession() as session:
        t = OpenAITransport(
            base_url=base_url,
            api_key="test-key",
            model=OPENAI_MODELS["gpt-4.1-mini"],
            session=session,
            extra_params={"max_completion_tokens": 42},
            api="chat",
        )
        await _collect(t.stream([], [], ""))

    assert server.received_payloads[0]["max_completion_tokens"] == 42


def test_extra_params_default_is_proxy() -> None:
    t = OpenAITransport(api_key="k")
    assert isinstance(t.extra_params, MappingProxyType)
    assert len(t.extra_params) == 0


def test_extra_params_dict_converted_to_proxy() -> None:
    t = OpenAITransport(api_key="k", extra_params={"x": 1})
    assert isinstance(t.extra_params, MappingProxyType)
    assert t.extra_params["x"] == 1


def test_extra_params_proxy_is_immutable() -> None:
    t = OpenAITransport(api_key="k", extra_params={"x": 1})
    with pytest.raises(TypeError):
        t.extra_params["x"] = 2  # type: ignore[index]


def test_extra_params_to_dict_round_trip() -> None:
    t = OpenAITransport(api_key="k", extra_params={"enable_thinking": True})
    d = t.to_dict()
    assert d["extra_params"] == {"enable_thinking": True}

    t2 = OpenAITransport.from_dict(d)
    assert isinstance(t2.extra_params, MappingProxyType)
    assert t2.extra_params["enable_thinking"] is True


def test_extra_params_empty_omitted_from_dict() -> None:
    t = OpenAITransport(api_key="k")
    assert "extra_params" not in t.to_dict()


# ---------------------------------------------------------------------------
# What the chunk carries beyond content and tool calls
# ---------------------------------------------------------------------------


class TestNothingIsDropped:
    async def test_reasoning_arrives_as_a_field_and_not_only_as_think_tags(
        self, fake_server: tuple[FakeOpenAIServer, str], transport: OpenAITransport
    ) -> None:
        """This transport sends enable_thinking, so it asks for reasoning.

        OpenRouter and vLLM answer in `reasoning`, DeepSeek in `reasoning_content`. Neither was
        read, so on those providers the reasoning was requested, billed and thrown away; only the
        <think> tags of a third dialect ever arrived.
        """
        server, _ = fake_server
        body = _sse_chunk({"choices": [{"index": 0, "delta": {"reasoning": "weighing "}}]})
        body += _sse_chunk({"choices": [{"index": 0, "delta": {"reasoning_content": "options"}}]})
        body += _sse_chunk({"choices": [{"index": 0, "delta": {"content": "answer"}, "finish_reason": "stop"}]})
        body += _sse_done()
        server.responses.append(body)

        events = await _collect(transport.stream([], [], ""))

        assert [e.delta for e in events if isinstance(e, ReasoningDelta)] == ["weighing ", "options"]
        assert [e.delta for e in events if isinstance(e, TextDelta)] == ["answer"]

    async def test_a_refusal_is_its_own_event(
        self, fake_server: tuple[FakeOpenAIServer, str], transport: OpenAITransport
    ) -> None:
        server, _ = fake_server
        body = _sse_chunk({"choices": [{"index": 0, "delta": {"refusal": "I cannot help with that"}}]})
        body += _sse_chunk({"choices": [{"index": 0, "delta": {}, "finish_reason": "content_filter"}]})
        body += _sse_done()
        server.responses.append(body)

        events = await _collect(transport.stream([], [], ""))

        refusals = [e for e in events if isinstance(e, Refusal)]
        assert [r.text for r in refusals] == ["I cannot help with that"]
        assert [e for e in events if isinstance(e, IterationEnd)][0].stop_reason == StopReason.refusal

    async def test_the_model_that_answered_is_reported(
        self, fake_server: tuple[FakeOpenAIServer, str], transport: OpenAITransport
    ) -> None:
        # A gateway routes and falls back, so the model that answered prices differently from the
        # one that was asked for.
        server, _ = fake_server
        body = _sse_chunk({"id": "chatcmpl-7", "model": "served-by-something-else", "choices": []})
        body += _sse_chunk({"choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": "stop"}]})
        body += _sse_done()
        server.responses.append(body)

        events = await _collect(transport.stream([], [], ""))

        starts = [e for e in events if isinstance(e, IterationStart)]
        assert [(s.id, s.model) for s in starts] == [("chatcmpl-7", "served-by-something-else")]

    async def test_the_candidates_beyond_the_first_are_forwarded(
        self, fake_server: tuple[FakeOpenAIServer, str], transport: OpenAITransport
    ) -> None:
        # n>1 asks for several answers and only the first is read. The rest used to vanish.
        server, _ = fake_server
        body = _sse_chunk(
            {
                "choices": [
                    {"index": 0, "delta": {"content": "first"}},
                    {"index": 1, "delta": {"content": "second"}},
                ]
            }
        )
        body += _sse_chunk({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        body += _sse_done()
        server.responses.append(body)

        events = await _collect(transport.stream([], [], ""))

        forwarded = [e for e in events if isinstance(e, ProviderEvent) and e.kind == "choice"]
        assert [e.index for e in forwarded] == [1]
        assert forwarded[0].data["delta"]["content"] == "second"


class TestGPT56Family:
    """Sizes and prices as OpenAI publishes them, one model page each."""

    def test_the_tiers_are_registered_with_their_published_sizes(self) -> None:
        for model_id in ("gpt-5.6", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna"):
            spec = OPENAI_MODELS[model_id]
            assert spec.context_window == 1_050_000, model_id
            assert spec.max_output_tokens == 128_000, model_id

    def test_the_tiers_differ_only_in_price(self) -> None:
        prices = {
            m: (OPENAI_MODELS[m].input_cost, OPENAI_MODELS[m].output_cost)
            for m in ("gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna")
        }
        assert prices == {
            "gpt-5.6-sol": (5.0, 30.0),
            "gpt-5.6-terra": (2.0, 12.0),
            "gpt-5.6-luna": (0.20, 1.20),
        }

    def test_the_bare_alias_prices_as_the_tier_it_routes_to(self) -> None:
        # The published alias routes to Sol, so a cost estimate must not differ from Sol's.
        alias, sol = OPENAI_MODELS["gpt-5.6"], OPENAI_MODELS["gpt-5.6-sol"]
        assert (alias.input_cost, alias.output_cost) == (sol.input_cost, sol.output_cost)
        assert alias.context_window == sol.context_window

    def test_the_security_tier_has_its_own_smaller_window(self) -> None:
        spec = OPENAI_MODELS["gpt-5.6-cyber"]
        assert spec.context_window == 400_000
        assert (spec.input_cost, spec.output_cost) == (12.50, 75.0)

    def test_every_tier_reasons_and_sees(self) -> None:
        for model_id in ("gpt-5.6", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna", "gpt-5.6-cyber"):
            caps = OPENAI_MODELS[model_id].capabilities
            assert Capability.reasoning in caps and Capability.vision in caps, model_id
            assert Capability.tool_use in caps, model_id


class TestReasoningEffortWithTools:
    """/v1/chat/completions refuses function tools beside any reasoning effort but "none"."""

    @staticmethod
    def _tool() -> Tool[Any]:
        return Tool(name="get_weather", description="", handler=get_weather)

    def test_a_reasoning_model_with_tools_is_told_not_to_reason(self) -> None:
        # A reasoning model reasons by default, so without this the request fails with a 400 that
        # names a parameter the caller never sent.
        t = OpenAITransport(model=OPENAI_MODELS["gpt-5.6-luna"], api="chat")
        payload = t.build_payload([], [self._tool()], "")
        assert payload["reasoning_effort"] == "none"

    def test_a_reasoning_model_with_no_tools_is_left_alone(self) -> None:
        t = OpenAITransport(model=OPENAI_MODELS["gpt-5.6-luna"], api="chat")
        assert "reasoning_effort" not in t.build_payload([], [], "")

    def test_a_model_that_does_not_reason_is_left_alone(self) -> None:
        t = OpenAITransport(model=OPENAI_MODELS["gpt-4.1-mini"], api="chat")
        assert "reasoning_effort" not in t.build_payload([], [self._tool()], "")

    def test_the_caller_decides_when_the_caller_has_said_so(self) -> None:
        t = OpenAITransport(model=OPENAI_MODELS["gpt-5.6-sol"], api="chat", extra_params={"reasoning_effort": "high"})
        assert t.build_payload([], [self._tool()], "")["reasoning_effort"] == "high"


# ---------------------------------------------------------------------------
# /v1/responses — the endpoint that takes tools and reasoning together
# ---------------------------------------------------------------------------


def _responses_sse(*payloads: dict[str, Any]) -> str:
    return "".join(f"data: {json.dumps(p)}\n\n" for p in payloads) + "data: [DONE]\n\n"


class TestResponsesEndpoint:
    async def test_the_request_goes_to_responses_and_carries_input_items(
        self, fake_server: tuple[FakeOpenAIServer, str]
    ) -> None:
        """The system prompt is `instructions` here, and the turn is `input` items, not messages."""
        server, base_url = fake_server
        server.responses.append(
            _responses_sse(
                {"type": "response.output_text.delta", "delta": "hi"},
                {"type": "response.completed", "response": {"status": "completed", "usage": {}}},
            )
        )
        async with aiohttp.ClientSession() as session:
            transport = OpenAITransport(
                api="responses", base_url=base_url, api_key="k", model=OPENAI_MODELS["gpt-5.6-sol"], session=session
            )
            events = await _collect(
                transport.stream([Message(role="user", content=[TextBlock(text="hello")])], [], "be brief")
            )

        sent = server.received_payloads[0]
        assert "messages" not in sent, "the chat shape was sent to the responses endpoint"
        assert sent["instructions"] == "be brief"
        assert sent["input"][0]["content"][0] == {"type": "input_text", "text": "hello"}
        assert sent["store"] is False
        assert [e.delta for e in events if isinstance(e, TextDelta)] == ["hi"]

    async def test_tools_travel_without_being_told_not_to_reason(
        self, fake_server: tuple[FakeOpenAIServer, str]
    ) -> None:
        # The whole reason for the move: /v1/chat/completions refuses this pair outright.
        server, base_url = fake_server
        server.responses.append(
            _responses_sse({"type": "response.completed", "response": {"status": "completed", "usage": {}}})
        )
        async with aiohttp.ClientSession() as session:
            transport = OpenAITransport(
                api="responses", base_url=base_url, api_key="k", model=OPENAI_MODELS["gpt-5.6-luna"], session=session
            )
            await _collect(transport.stream([], [Tool(name="get_weather", description="", handler=get_weather)], ""))

        sent = server.received_payloads[0]
        assert "reasoning_effort" not in sent, "the chat-endpoint workaround leaked into responses"
        assert sent["tools"][0]["name"] == "get_weather"
        assert sent["parallel_tool_calls"] is True

    async def test_a_tool_call_reads_back_as_one(self, fake_server: tuple[FakeOpenAIServer, str]) -> None:
        server, base_url = fake_server
        server.responses.append(
            _responses_sse(
                {
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {"type": "function_call", "id": "item_1", "call_id": "call_1", "name": "get_weather"},
                },
                {
                    "type": "response.function_call_arguments.delta",
                    "item_id": "item_1",
                    "output_index": 0,
                    "delta": '{"city":',
                },
                {"type": "response.completed", "response": {"status": "completed", "usage": {}}},
            )
        )
        async with aiohttp.ClientSession() as session:
            transport = OpenAITransport(
                api="responses", base_url=base_url, api_key="k", model=OPENAI_MODELS["gpt-5.6"], session=session
            )
            events = await _collect(transport.stream([], [], ""))

        starts = [e for e in events if isinstance(e, ToolUseStart)]
        deltas = [e for e in events if isinstance(e, ToolInputDelta)]
        assert [(s.tool_use_id, s.name) for s in starts] == [("call_1", "get_weather")]
        assert [(d.tool_use_id, d.partial_json) for d in deltas] == [("call_1", '{"city":')]

    def test_the_compatible_dialects_stay_on_chat_completions(self) -> None:
        # They point at servers that implement /v1/chat/completions and not /v1/responses.
        from axio_transport_openai.custom import OpenAICompatibleTransport
        from axio_transport_openai.nebius import NebiusTransport
        from axio_transport_openai.openrouter import OpenRouterTransport

        # Read off instances: with slots=True the class attribute is a descriptor, not the default.
        assert OpenAITransport(model=OPENAI_MODELS["gpt-5.6"]).api == "responses"
        for cls in (OpenAICompatibleTransport, NebiusTransport, OpenRouterTransport):
            assert cls(model=OPENAI_MODELS["gpt-4.1-mini"]).api == "chat", cls.__name__


class TestExtraParamsMergeTools:
    """A caller adding a hosted tool must not lose the functions the agent has to dispatch."""

    @staticmethod
    def _tool() -> Tool[Any]:
        return Tool(name="get_weather", description="", handler=get_weather)

    def test_a_hosted_tool_is_added_beside_the_functions_on_responses(self) -> None:
        t = OpenAITransport(model=OPENAI_MODELS["gpt-5.6"], extra_params={"tools": [{"type": "web_search"}]})
        tools = t.build_payload([], [self._tool()], "")["tools"]
        assert [tool.get("name") or tool["type"] for tool in tools] == ["get_weather", "web_search"]

    def test_a_hosted_tool_is_added_beside_the_functions_on_chat(self) -> None:
        t = OpenAITransport(
            model=OPENAI_MODELS["gpt-4.1-mini"], api="chat", extra_params={"tools": [{"type": "web_search"}]}
        )
        tools = t.build_payload([], [self._tool()], "")["tools"]
        assert [tool.get("function", {}).get("name") or tool["type"] for tool in tools] == [
            "get_weather",
            "web_search",
        ]

    def test_a_redeclared_function_replaces_the_generated_one(self) -> None:
        # The caller said it last, so the caller's version is the one that goes.
        mine = {"type": "function", "name": "get_weather", "description": "mine", "parameters": {}}
        t = OpenAITransport(model=OPENAI_MODELS["gpt-5.6"], extra_params={"tools": [mine]})
        assert t.build_payload([], [self._tool()], "")["tools"] == [mine]

    def test_everything_else_in_extra_params_still_simply_wins(self) -> None:
        t = OpenAITransport(model=OPENAI_MODELS["gpt-5.6"], extra_params={"store": True, "temperature": 0.2})
        payload = t.build_payload([], [], "")
        assert payload["store"] is True and payload["temperature"] == 0.2


def test_a_reasoning_model_asks_for_its_reasoning_back() -> None:
    # store=False means the provider keeps nothing, so without this there is nothing to replay and
    # the model starts every round without the reasoning it had already done.
    t = OpenAITransport(model=OPENAI_MODELS["gpt-5.6-sol"])
    assert t.build_payload([], [], "")["include"] == ["reasoning.encrypted_content"]
    assert t.build_payload([], [], "")["store"] is False


def test_a_model_that_does_not_reason_asks_for_nothing_extra() -> None:
    t = OpenAITransport(model=OPENAI_MODELS["gpt-4.1-mini"])
    assert "include" not in t.build_payload([], [], "")


def test_the_package_declares_what_it_imports() -> None:
    """A wheel installed on its own must not fail on the first import.

    In a workspace every sibling is present, so an undeclared dependency is invisible here and
    shows up only as ModuleNotFoundError for whoever installs the published package.
    """
    import ast
    import pathlib
    import re
    import tomllib

    root = pathlib.Path(__file__).resolve().parent.parent
    meta = tomllib.loads((root / "pyproject.toml").read_text())
    declared = {re.split(r"[<>=\[ ]", d)[0] for d in meta["project"]["dependencies"]}
    declared.add(meta["project"]["name"])

    imported: set[str] = set()
    for module in (root / "src").rglob("*.py"):
        for node in ast.walk(ast.parse(module.read_text())):
            # Guarded imports are optional integrations and are deliberately not declared.
            if isinstance(node, ast.Import):
                imported |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported.add(node.module.split(".")[0])

    siblings = {name.replace("_", "-") for name in imported if name.startswith("axio")}
    assert siblings - declared == set(), f"imported and not declared: {sorted(siblings - declared)}"


class TestEndpointSurvivesSaving:
    def test_a_saved_endpoint_comes_back(self) -> None:
        # Left out of to_dict, a transport told to use chat completions came back speaking
        # /v1/responses, which the server it points at may not implement at all.
        saved = OpenAITransport(model=OPENAI_MODELS["gpt-4.1-mini"], api="chat").to_dict()
        assert saved["api"] == "chat"
        assert OpenAITransport.from_dict(saved).api == "chat"

    def test_the_default_endpoint_round_trips_too(self) -> None:
        saved = OpenAITransport(model=OPENAI_MODELS["gpt-5.6"]).to_dict()
        assert OpenAITransport.from_dict(saved).api == "responses"

    def test_a_config_with_no_endpoint_takes_the_default_of_its_own_class(self) -> None:
        # An omitted field means "use the default". Hard-coded to chat completions here, a real
        # OpenAI transport was repointed at the endpoint that refuses tools beside reasoning.
        from axio_transport_openai.custom import OpenAICompatibleTransport

        assert OpenAITransport.from_dict({"name": "x", "models": []}).api == "responses"
        # A compatible server rarely implements /v1/responses, so its subclass says chat itself.
        assert OpenAICompatibleTransport.from_dict({"name": "x", "models": []}).api == "chat"

    @pytest.mark.parametrize("cls", [OpenAITransport, OpenAICompatibleTransport, NebiusTransport])
    def test_the_endpoint_cannot_be_passed_by_position(self, cls: type[OpenAITransport]) -> None:
        # Inserted as a positional field it swallowed base_url, and a caller using positional
        # arguments got a request URL built from its API key with no Authorization header. The
        # subclasses redeclare the field, so each one has to be checked.
        transport = cls("MyServer", "http://localhost:8000/v1", "sk-x")
        assert (transport.name, transport.base_url, transport.api_key) == (
            "MyServer",
            "http://localhost:8000/v1",
            "sk-x",
        )
        # Unset, the endpoint follows base_url: a local server is not OpenAI's own host.
        assert transport.api == "chat"


class TestWhichEndpointIsAssumed:
    """Unset, the endpoint follows base_url. Only OpenAI's own host publishes /v1/responses."""

    @pytest.mark.parametrize(
        ("base_url", "expected"),
        [
            ("https://api.openai.com/v1", "responses"),
            ("http://localhost:8000/v1", "chat"),
            ("https://openrouter.ai/api/v1", "chat"),
            ("https://api.openai.com.evil.test/v1", "chat"),
        ],
    )
    def test_a_compatible_server_is_not_assumed_to_publish_responses(self, base_url: str, expected: str) -> None:
        # Defaulted to /v1/responses regardless, a transport aimed at a local vLLM asked for an
        # endpoint that answers 404.
        assert OpenAITransport(base_url=base_url, api_key="k").api == expected

    def test_the_caller_still_decides(self) -> None:
        assert OpenAITransport(base_url="http://localhost:8000/v1", api="responses").api == "responses"
        assert OpenAITransport(base_url="https://api.openai.com/v1", api="chat").api == "chat"

    def test_a_saved_endpoint_outranks_the_url(self) -> None:
        built = OpenAITransport.from_dict({"name": "x", "base_url": "https://api.openai.com/v1", "api": "chat"})
        assert built.api == "chat"


async def test_a_stream_cut_after_it_delivered_events_is_not_retried(
    fake_server: tuple[FakeOpenAIServer, str],
) -> None:
    # Retried, the transport re-POSTs and replays what the caller already consumed: the same tool
    # call was dispatched twice and its text was stored twice.
    server, base_url = fake_server
    call = {
        "choices": [
            {
                "index": 0,
                "delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "w", "arguments": "{}"}}]},
            }
        ]
    }
    server.responses.append(f"data: {json.dumps(call)}\n\n")  # no finish_reason: the stream is cut

    async with aiohttp.ClientSession() as session:
        transport = OpenAITransport(
            base_url=base_url, api_key="k", api="chat", session=session, max_retries=3, retry_base_delay=0.01
        )
        seen: list[str] = []
        with pytest.raises(StreamError):
            async for event in transport.stream([], [], ""):
                if isinstance(event, ToolUseStart):
                    seen.append(event.tool_use_id)

    assert seen == ["c1"], "the call reached the caller once"
    assert len(server.received_payloads) == 1, "the request was not sent again"


class TestWhoTakesNoReasoning:
    """`reasoning_effort="none"` is not a value every reasoning model accepts."""

    @pytest.mark.parametrize("model_id", ["gpt-5.1", "gpt-5.4", "gpt-5.6-sol"])
    def test_a_model_that_takes_it_gets_it_beside_tools(self, model_id: str) -> None:
        transport = OpenAITransport(model=OPENAI_MODELS[model_id], api="chat")

        payload = transport.build_payload([], [self._tool()], "")

        assert payload["reasoning_effort"] == "none"

    @pytest.mark.parametrize("model_id", ["o3", "o4-mini", "gpt-5"])
    def test_a_model_that_refuses_it_is_not_sent_it(self, model_id: str) -> None:
        # The o-series takes low, medium and high only, so "none" is the 400 the override exists
        # to prevent. gpt-5 predates the value.
        transport = OpenAITransport(model=OPENAI_MODELS[model_id], api="chat")

        payload = transport.build_payload([], [self._tool()], "")

        assert "reasoning_effort" not in payload

    def test_the_caller_still_decides(self) -> None:
        transport = OpenAITransport(
            model=OPENAI_MODELS["gpt-5.6"], api="chat", extra_params={"reasoning_effort": "high"}
        )

        assert transport.build_payload([], [self._tool()], "")["reasoning_effort"] == "high"

    @staticmethod
    def _tool() -> Tool[Any]:
        async def get_weather(location: str) -> str:
            return "sunny"

        return Tool(name="get_weather", description="w", handler=get_weather)


class TestTheTokenSlices:
    """The slices inside the totals, which decide what the caller is billed."""

    async def test_the_chat_path_reports_every_slice(self, fake_server: tuple[FakeOpenAIServer, str]) -> None:
        # Zeroing all three passed every test in this package: no chat fixture carried the details
        # objects at all, so an entire billing dimension went unchecked.
        server, base_url = fake_server
        sse = _sse_chunk({"choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}]})
        sse += _sse_chunk({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        sse += _sse_chunk(
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 300,
                    "prompt_tokens_details": {"cached_tokens": 800, "cache_write_tokens": 50},
                    "completion_tokens_details": {"reasoning_tokens": 120},
                },
            }
        )
        server.responses.append(sse)

        async with aiohttp.ClientSession() as session:
            transport = OpenAITransport(base_url=base_url, api_key="k", api="chat", session=session)
            events = await _collect(transport.stream([], [], ""))

        usage = [e for e in events if isinstance(e, IterationEnd)][0].usage
        assert (usage.input_tokens, usage.output_tokens) == (1000, 300)
        assert (usage.cache_read_tokens, usage.cache_write_tokens) == (800, 50)
        assert usage.reasoning_tokens == 120

    async def test_the_slices_are_inside_the_totals_this_provider_reports(
        self, fake_server: tuple[FakeOpenAIServer, str]
    ) -> None:
        # OpenAI counts the cache inside prompt_tokens, unlike Anthropic. Read as outside, an
        # uncached prompt is reported at a fraction of what it cost.
        server, base_url = fake_server
        sse = _sse_chunk({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        sse += _sse_chunk(
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 300,
                    "prompt_tokens_details": {"cached_tokens": 800},
                    "completion_tokens_details": {"reasoning_tokens": 120},
                },
            }
        )
        server.responses.append(sse)

        async with aiohttp.ClientSession() as session:
            transport = OpenAITransport(base_url=base_url, api_key="k", api="chat", session=session)
            events = await _collect(transport.stream([], [], ""))

        usage = [e for e in events if isinstance(e, IterationEnd)][0].usage
        assert usage.uncached_input_tokens == 200
        assert usage.answer_tokens == 180


class TestAnAssistantTurnTheApiWillTake:
    """Chat Completions refuses a message carrying neither content nor tool_calls."""

    def test_a_turn_of_nothing_but_reasoning_still_carries_content(self) -> None:
        # Reasoning has no place in a chat message, so a turn cut mid-thought was replayed as
        # {"role": "assistant"} and every later request on that session failed.
        turn = Message(role="assistant", content=[ReasoningBlock(text="thinking hard", signature="s")])

        sent = _chat_messages([turn], "")

        assert sent == [{"role": "assistant", "content": ""}]

    def test_a_turn_with_only_calls_does_not_gain_an_empty_content(self) -> None:
        turn = Message(role="assistant", content=[ToolUseBlock(id="c1", name="f", input={})])

        assert "content" not in _chat_messages([turn], "")[0]


class TestAskingForTheReasoningSummary:
    """The API generates a summary only when the request asks for one."""

    def test_a_reasoning_model_asks_for_it(self) -> None:
        # Only `include: reasoning.encrypted_content` was sent, which is the opaque proof for the
        # next request. Nothing asked for text a reader can see, so a thinking model streamed no
        # thinking at all.
        payload = OpenAITransport(model=OPENAI_MODELS["gpt-5.6-terra"]).build_payload([], [], "")

        assert payload["reasoning"] == {"summary": "auto"}
        assert payload["include"] == ["reasoning.encrypted_content"]

    def test_a_model_that_does_not_reason_asks_for_nothing(self) -> None:
        assert "reasoning" not in OpenAITransport(model=OPENAI_MODELS["gpt-4o"]).build_payload([], [], "")

    def test_the_caller_chooses_how_much(self) -> None:
        transport = OpenAITransport(model=OPENAI_MODELS["gpt-5.6-terra"], reasoning_summary="detailed")

        assert transport.build_payload([], [], "")["reasoning"] == {"summary": "detailed"}

    async def test_the_summary_it_streams_back_reaches_the_caller(
        self, fake_server: tuple[FakeOpenAIServer, str]
    ) -> None:
        server, base_url = fake_server
        server.responses.append(
            _responses_sse(
                {"type": "response.reasoning_summary_text.delta", "delta": "weighing it", "output_index": 0},
                {"type": "response.output_text.delta", "delta": "42", "output_index": 1},
                {"type": "response.completed", "response": {"status": "completed", "usage": {}}},
            )
        )

        async with aiohttp.ClientSession() as session:
            transport = OpenAITransport(
                base_url=base_url, api_key="k", api="responses", model=OPENAI_MODELS["gpt-5.6-terra"], session=session
            )
            events = await _collect(transport.stream([], [], ""))

        assert [e.delta for e in events if isinstance(e, ReasoningDelta)] == ["weighing it"]
        assert [e.delta for e in events if isinstance(e, TextDelta)] == ["42"]

    async def test_the_responses_path_reports_every_slice_too(self, fake_server: tuple[FakeOpenAIServer, str]) -> None:
        # The chat path had no fixture carrying the details objects; neither did this one. Read as
        # zero, a turn that spent most of its output on reasoning looks like a cheap one.
        server, base_url = fake_server
        server.responses.append(
            _responses_sse(
                {"type": "response.output_text.delta", "delta": "hi", "output_index": 0},
                {
                    "type": "response.completed",
                    "response": {
                        "status": "completed",
                        "usage": {
                            "input_tokens": 100,
                            "output_tokens": 300,
                            "input_tokens_details": {"cached_tokens": 40},
                            "output_tokens_details": {"reasoning_tokens": 250},
                        },
                    },
                },
            )
        )

        async with aiohttp.ClientSession() as session:
            transport = OpenAITransport(
                base_url=base_url, api_key="k", api="responses", model=OPENAI_MODELS["gpt-5.6-terra"], session=session
            )
            events = await _collect(transport.stream([], [], ""))

        usage = [e for e in events if isinstance(e, IterationEnd)][0].usage
        assert (usage.reasoning_tokens, usage.cache_read_tokens) == (250, 40)
        assert usage.answer_tokens == 50


class TestASavedSessionResumesAsItWasSaved:
    def test_the_selected_model_comes_back(self) -> None:
        # The registry alone said which models exist, never which one was chosen, so a restored
        # session resumed on the class default beside a history another model had written.
        saved = OpenAITransport(model=OPENAI_MODELS["gpt-5.6"]).to_dict()

        assert OpenAITransport.from_dict(saved).model.id == "gpt-5.6"

    def test_a_model_missing_from_the_saved_registry_is_reported(self, caplog: pytest.LogCaptureFixture) -> None:
        saved = OpenAITransport(model=OPENAI_MODELS["gpt-5.6"]).to_dict()
        saved["models"] = [m for m in saved["models"] if m["id"] != "gpt-5.6"]

        with caplog.at_level(logging.WARNING):
            restored = OpenAITransport.from_dict(saved)

        assert restored.model.id == OpenAITransport().model.id
        assert any("gpt-5.6" in record.getMessage() for record in caplog.records)

    def test_a_model_named_by_a_partial_config_is_found_in_the_class_registry(self) -> None:
        # `_saved` exists so a hand-written settings dict can omit what it wants the default for.
        # Resolved only against a saved registry, such a dict named a model and lost it.
        restored = OpenAITransport.from_dict({"name": "x", "model": "gpt-5.6"})

        assert restored.model.id == "gpt-5.6"

    def test_the_retry_policy_comes_back(self) -> None:
        # Dropped, a deliberately conservative policy reverted to ten attempts five seconds apart.
        saved = OpenAITransport(max_retries=2, retry_base_delay=0.5).to_dict()

        restored = OpenAITransport.from_dict(saved)

        assert (restored.max_retries, restored.retry_base_delay) == (2, 0.5)

    @pytest.mark.parametrize("key,value", [("max_retries", "soon"), ("retry_base_delay", None)])
    def test_a_number_that_will_not_read_takes_the_default(self, key: str, value: object) -> None:
        # Every neighbouring field degrades to a default; these two raised, so one unreadable
        # value in a saved config failed the whole session restore.
        saved = OpenAITransport(max_retries=2, retry_base_delay=0.5).to_dict()
        saved[key] = value

        restored = OpenAITransport.from_dict(saved)

        assert getattr(restored, key) == getattr(OpenAITransport(), key)

    def test_an_empty_credential_saved_on_purpose_is_not_filled_in_from_the_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A local server that needs no auth saves an empty key. Read as falsy, the restored
        # session reached whatever endpoint the restoring process happened to export.
        monkeypatch.setenv("OPENAI_API_KEY", "sk-someone-elses")
        monkeypatch.setenv("OPENAI_BASE_URL", "https://elsewhere.example/v1")
        saved = OpenAITransport(api_key="", base_url="", api="chat").to_dict()

        restored = OpenAITransport.from_dict(saved)

        assert (restored.api_key, restored.base_url) == ("", "")

    def test_a_partial_config_still_takes_the_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # An omitted key means "use the default", which is what a settings dict written by hand is.
        monkeypatch.setenv("OPENAI_API_KEY", "sk-mine")

        assert OpenAITransport.from_dict({"name": "x", "models": []}).api_key == "sk-mine"


async def test_last_request_is_separate_from_session_totals(
    fake_server: tuple[FakeOpenAIServer, str], transport: OpenAITransport
) -> None:
    server, _ = fake_server
    context = MemoryContextStore()
    agent = Agent(system="", transport=transport)
    for _ in range(2):
        server.responses.append(_text_chunks("ok"))
        assert await agent.run("hello", context) == "ok"
    state = await context.get_context_usage()
    assert state.last_usage == Usage(10, 5)
    assert state.requested_model == transport.model.id
    assert state.used_tokens == 15
    assert await context.get_usage() == Usage(20, 10)
