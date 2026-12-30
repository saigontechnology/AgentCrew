"""Thinking blocks with unverifiable signatures must not reach the Anthropic API."""

from AgentCrew.modules.anthropic.service import AnthropicService


def _service() -> AnthropicService:
    return AnthropicService.__new__(AnthropicService)


def _thinking(sig="sig", text="thought"):
    block = {"type": "thinking", "thinking": text}
    if sig is not None:
        block["signature"] = sig
    return block


def _types(claude_msgs, idx):
    return [b["type"] for b in claude_msgs[idx]["content"]]


def test_unsigned_thinking_is_dropped():
    msgs = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": [_thinking(sig=None), {"type": "text", "text": "answer"}],
        },
    ]
    out = _service()._convert_internal_format(msgs)
    assert _types(out, 1) == ["text"]


def test_thinking_before_latest_user_message_is_dropped():
    msgs = [
        {"role": "user", "content": "q1"},
        {
            "role": "assistant",
            "content": [_thinking(), {"type": "text", "text": "a1"}],
        },
        {"role": "user", "content": "q2"},
    ]
    out = _service()._convert_internal_format(msgs)
    assert _types(out, 1) == ["text"]


def test_signed_thinking_in_current_tool_turn_is_kept():
    msgs = [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": [_thinking(), {"type": "text", "text": "calling"}],
            "tool_calls": [{"id": "t1", "name": "x", "arguments": {}}],
        },
        {"role": "tool", "tool_call_id": "t1", "content": "ok"},
    ]
    out = _service()._convert_internal_format(msgs)
    assert _types(out, 1) == ["thinking", "text", "tool_use"]
    assert out[1]["content"][0]["signature"] == "sig"


def test_thinking_only_assistant_message_gets_placeholder_text():
    msgs = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": [_thinking(sig=None)]},
    ]
    out = _service()._convert_internal_format(msgs)
    assert out[1]["content"] == [{"type": "text", "text": "(empty)"}]


def test_input_messages_are_not_mutated():
    block = _thinking(sig=None)
    msgs = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": [block, {"type": "text", "text": "a"}]},
    ]
    _service()._convert_internal_format(msgs)
    assert msgs[1]["content"][0] is block


def _refusal_chunk(**message_fields):
    from types import SimpleNamespace

    message = SimpleNamespace(stop_reason="refusal", **message_fields)
    return SimpleNamespace(type="message_stop", message=message)


def test_refusal_error_includes_category_reason_and_message_id():
    from types import SimpleNamespace

    import pytest

    chunk = _refusal_chunk(
        id="msg_123",
        stop_details=SimpleNamespace(category="cyber", explanation="blocked topic"),
    )
    with pytest.raises(ValueError) as exc:
        _service().process_stream_chunk(chunk, "", [])
    text = str(exc.value)
    assert text.startswith("Request has been refused.")
    assert "category: cyber" in text
    assert "reason: blocked topic" in text
    assert "message id: msg_123" in text


def test_refusal_error_without_details_keeps_original_text():
    import pytest

    with pytest.raises(ValueError) as exc:
        _service().process_stream_chunk(_refusal_chunk(), "", [])
    assert str(exc.value) == (
        "Request has been refused. Please create new conversation or "
        "rollback to older message."
    )
