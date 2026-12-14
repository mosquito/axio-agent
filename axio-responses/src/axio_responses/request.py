"""Building a Responses request: instructions, input items, and tool declarations."""

from __future__ import annotations

import base64
import json
import logging
from typing import Any, Final

from axio.blocks import (
    AudioBlock,
    ImageBlock,
    ProviderBlock,
    ReasoningBlock,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    VideoBlock,
    proof,
    replayable,
)
from axio.messages import Message
from axio.schema import strip_title
from axio.tool import Tool
from axio.types import StopReason

logger = logging.getLogger(__name__)

#: What this protocol is called wherever its name is written: on the proofs it issues, on the
#: items it expects back, and on the events it forwards. The Codex transport speaks this same
#: protocol, so its turns say "openai" too rather than naming a fifth provider.
PROVIDER: Final = "openai"

STOP_REASONS: dict[str, StopReason] = {
    "completed": StopReason.end_turn,
    "end_turn": StopReason.end_turn,
    "stop": StopReason.end_turn,
    "max_output_tokens": StopReason.max_tokens,
    "length": StopReason.max_tokens,
    "cancelled": StopReason.cancelled,
    "content_filter": StopReason.refusal,
}


def convert_tools(tools: list[Tool[Any]]) -> list[dict[str, Any]]:
    """Convert axio Tool list to Responses API function tool dicts."""
    return [
        {
            "type": "function",
            "name": tool.name,
            "description": tool.description,
            "parameters": strip_title(tool.input_schema),
        }
        for tool in tools
    ]


def audio_input(block: AudioBlock) -> dict[str, str]:
    media = {"audio/mp3": "audio/mpeg", "audio/mpga": "audio/mpeg", "audio/m4a": "audio/mp4"}.get(
        block.media_type, block.media_type
    )
    if media not in ("audio/wav", "audio/mpeg", "audio/mp4", "audio/ogg", "audio/webm"):
        raise ValueError(f"Unsupported audio format {media}. Use a WAV file for raw PCM.")
    prefix = f"data:{media};base64,"
    if len(prefix) + 4 * ((len(block.data) + 2) // 3) > 50 * 1024**2:
        raise ValueError("The audio data URL exceeds 50 MiB.")
    return {"type": "input_audio", "audio_url": prefix + base64.b64encode(block.data).decode("ascii")}


def video_reference(file_id: str) -> ProviderBlock:
    """Refer to a video in the OpenAI Files API."""
    if not isinstance(file_id, str) or not file_id.strip():
        raise ValueError("A video file ID is required.")
    return ProviderBlock(
        provider=PROVIDER,
        kind="input_video_reference",
        data={"type": "input_video_reference", "execution": "server", "file_id": file_id},
    )


def tool_output(
    content: str | list[TextBlock | ImageBlock | AudioBlock | VideoBlock], *, audio: bool = False
) -> str | list[dict[str, Any]]:
    """Send supported media and describe other media in text."""
    if isinstance(content, str):
        return content
    parts: list[dict[str, Any]] = []
    for block in content:
        if isinstance(block, TextBlock):
            parts.append({"type": "input_text", "text": block.text})
        elif isinstance(block, ImageBlock):
            encoded = base64.b64encode(block.data).decode("ascii")
            parts.append({"type": "input_image", "image_url": f"data:{block.media_type};base64,{encoded}"})
        elif isinstance(block, AudioBlock) and audio:
            parts.append(audio_input(block))
        elif isinstance(block, (AudioBlock, VideoBlock)):
            parts.append({"type": "input_text", "text": f"[{block.media_type}, which this API takes no part for]"})
    # An empty list would say the tool returned nothing at all.
    return parts or ""


def _flush_text(items: list[dict[str, Any]], parts: list[dict[str, Any]]) -> None:
    """Emit the assistant text collected so far, keeping it in the order the turn stored it.

    The text goes back as a plain string. An ``output_text`` part belongs to an output message,
    which the API requires to carry ``id``, ``type`` and ``status`` as well; sent without them it
    matches no input item the API defines.

    Inserted at an index counted back from the tail instead, the text moved behind a call it
    introduced whenever reasoning was stored after that call.
    """
    if parts:
        items.append({"role": "assistant", "content": "".join(part["text"] for part in parts)})
        parts.clear()


def convert_messages(
    messages: list[Message], system: str, *, audio: bool = False, video: bool = False
) -> tuple[str, list[dict[str, Any]]]:
    """Convert axio Message list to Responses API input array.

    Returns (instructions, input_items).
    """
    items: list[dict[str, Any]] = []

    for msg in messages:
        if msg.role == "user":
            # Every result in the turn, whatever else it carries beside them.
            tool_results = [b for b in msg.content if isinstance(b, ToolResultBlock)]
            if tool_results:
                for tr in tool_results:
                    items.append(
                        {
                            "type": "function_call_output",
                            "call_id": tr.tool_use_id,
                            "output": tool_output(tr.content, audio=audio),
                        }
                    )
            rest = [b for b in msg.content if not isinstance(b, ToolResultBlock)]
            if rest:
                content_parts: list[dict[str, Any]] = []
                for b in rest:
                    if isinstance(b, TextBlock):
                        content_parts.append({"type": "input_text", "text": b.text})
                    elif isinstance(b, ImageBlock):
                        encoded = base64.b64encode(b.data).decode("ascii")
                        data_uri = f"data:{b.media_type};base64,{encoded}"
                        content_parts.append({"type": "input_image", "image_url": data_uri})
                    elif isinstance(b, AudioBlock):
                        if not audio:
                            raise ValueError("This model does not accept audio input.")
                        content_parts.append(audio_input(b))
                    elif isinstance(b, VideoBlock):
                        raise ValueError("Upload the video and use video_reference(file_id).")
                    elif isinstance(b, ProviderBlock) and b.provider == PROVIDER and b.kind == "input_video_reference":
                        if not video:
                            raise ValueError("This model does not accept video references.")
                        content_parts.append(video_reference(b.data.get("file_id", "")).data)
                if content_parts:
                    items.append({"role": "user", "content": content_parts})

        elif msg.role == "system":
            # A system message inside the history, not the prompt carried in ``instructions``.
            text = "".join(b.text for b in msg.content if isinstance(b, TextBlock))
            if text:
                items.append({"role": "system", "content": [{"type": "input_text", "text": text}]})

        elif msg.role == "assistant":
            content_parts_a: list[dict[str, Any]] = []
            for b in msg.content:
                if isinstance(b, ReasoningBlock):
                    # `id` and `summary` are required beside the proof. The flush follows that test,
                    # or a dropped block splits one run of text in two. `proof` leaves out what
                    # another provider issued: sent here it is not encrypted content at all.
                    if b.id and (encrypted := proof(b, PROVIDER)):
                        _flush_text(items, content_parts_a)
                        items.append(
                            {
                                "type": "reasoning",
                                "id": b.id,
                                "encrypted_content": encrypted,
                                "summary": [],
                            }
                        )
                    else:
                        logger.debug("Dropping a reasoning block with no encrypted content to replay")
                elif isinstance(b, ProviderBlock):
                    # Back exactly as it arrived. This API keeps no copy of the turn, so an item
                    # from a tool it ran itself is only in the request if we put it there.
                    if replayable(b, PROVIDER):
                        _flush_text(items, content_parts_a)
                        items.append(dict(b.data))
                elif isinstance(b, TextBlock):
                    content_parts_a.append({"type": "output_text", "text": b.text})
                elif isinstance(b, ToolUseBlock):
                    _flush_text(items, content_parts_a)
                    items.append(
                        {
                            "type": "function_call",
                            "call_id": b.id,
                            "name": b.name,
                            "arguments": json.dumps(b.input),
                            "status": "completed",
                        }
                    )
            _flush_text(items, content_parts_a)

    # A call the history has no result for. The API pairs the two by call_id, and the model reads
    # them in order, so the stand-in goes where the result would have been.
    answered = {i["call_id"] for i in items if i.get("type") == "function_call_output"}
    placed: list[dict[str, Any]] = []
    for item in items:
        placed.append(item)
        if item.get("type") != "function_call" or item.get("call_id") in answered:
            continue
        call_id = item.get("call_id", "")
        # As we go: a call_id appearing twice took a stand-in each time.
        answered.add(call_id)
        logger.warning("Synthesizing placeholder output for orphan function_call: call_id=%s", call_id)
        placed.append(
            {
                "type": "function_call_output",
                "call_id": call_id,
                "output": "[Tool was not executed - context was interrupted or compacted]",
            }
        )
    items = placed

    # Once, over the whole array. The API refuses a reasoning item with nothing after it, and only
    # the last item has nothing after it. Trimmed per turn, reasoning that the next turn's own
    # items follow was dropped from the middle of the conversation.
    while items and items[-1].get("type") == "reasoning":
        logger.debug("Dropping a trailing reasoning item, which has no following item")
        items.pop()

    return system, items
