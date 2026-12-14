from __future__ import annotations

import pytest
from axio.blocks import AudioBlock, ProviderBlock, VideoBlock
from axio.messages import Message
from axio_responses import video_reference

from axio_transport_openai import OPENAI_MODELS, OpenAITransport


def test_astra_hosted_tools_and_history() -> None:
    model = OPENAI_MODELS["gpt-6.3-astra"]
    assert (model.context_window, model.max_output_tokens) == (1_050_000, 128_000)
    assert (model.input_cost, model.output_cost) == (8, 40)
    reasoning = {"effort": "persistent"}
    transport = OpenAITransport(model=model, api="responses", extra_params={"reasoning": reasoning})
    history = [
        Message("user", [video_reference("file-123"), AudioBlock("audio/wav", b"abc")]),
        Message(
            "assistant",
            [
                ProviderBlock("openai", kind, {"type": kind, "call_id": "c"})
                for kind in ("video_read_call", "video_read_call_output")
            ],
        ),
    ]
    payload = transport.build_payload(history, [], "")
    assert payload["tools"] == [{"type": "video_read", "execution": "server"}, {"type": "clock"}]
    assert payload["reasoning"] == {"experimental": {"persistent": {"deadline": "24h"}}}
    assert reasoning == {"effort": "persistent"}
    assert payload["input"][0]["content"] == [
        {"type": "input_video_reference", "execution": "server", "file_id": "file-123"},
        {"type": "input_audio", "audio_url": "data:audio/wav;base64,YWJj"},
    ]
    assert [item["type"] for item in payload["input"][1:]] == ["video_read_call", "video_read_call_output"]
    assert "tools" not in OpenAITransport(model=model, api="responses").build_payload([], [], "")


def test_astra_rejects_invalid_media() -> None:
    transport = OpenAITransport(model=OPENAI_MODELS["gpt-6.3-astra"], api="responses")
    with pytest.raises(ValueError, match="WAV"):
        transport.build_payload([Message("user", [AudioBlock("audio/pcm", b"abc")])], [], "")
    with pytest.raises(ValueError, match="video_reference"):
        transport.build_payload([Message("user", [VideoBlock("video/mp4", b"abc")])], [], "")
    with pytest.raises(ValueError, match="file ID"):
        video_reference(" ")
