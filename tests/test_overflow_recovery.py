"""Regression tests for Gemini tool-call count overhead and reactive overflow recovery."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from amplifier_core import ChatRequest, Message
from amplifier_core.llm_errors import ContextLengthError
from google.genai import errors as genai_errors

from amplifier_module_provider_gemini import (
    _TOOL_PART_COUNT_RESERVE,
    GeminiProvider,
    _parse_context_overflow_counts,
)


def _neon_provider(
    *, use_streaming: bool = True, max_output_tokens: int = 65_536
) -> GeminiProvider:
    provider = GeminiProvider(
        api_key="test-key",
        config={"default_model": "gemini-4-neon", "use_streaming": use_streaming},
    )
    provider._model_metadata = {
        "gemini-4-neon": {
            "context_window": 1_048_576,
            "max_output_tokens": max_output_tokens,
            "generation_methods": [
                "generateContent",
                "streamGenerateContent",
                "countTokens",
            ],
        },
        "gemini-3.7-flash": {
            "context_window": 1_048_576,
            "max_output_tokens": 65_536,
            "generation_methods": [
                "generateContent",
                "streamGenerateContent",
                "countTokens",
            ],
        },
    }
    return provider


def _tool_pair_messages(pairs: int) -> list[Message]:
    messages: list[Message] = [Message(role="user", content="Run checks")]
    for i in range(pairs):
        call_id = f"call_{i}"
        messages.append(
            Message(
                role="assistant",
                content=[
                    {
                        "type": "tool_call",
                        "id": call_id,
                        "name": "bash",
                        "input": {"command": f"echo {i}"},
                    }
                ],
            )
        )
        messages.append(
            Message(
                role="tool",
                tool_call_id=call_id,
                name="bash",
                content=f"ok {i}",
            )
        )
    return messages


def _mock_count_transport(
    monkeypatch: pytest.MonkeyPatch, total_tokens: int
) -> None:
    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"totalTokens": total_tokens})
    )
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *, timeout: real_client(timeout=timeout, transport=transport),
    )


@pytest.mark.asyncio
async def test_request_budget_adds_tool_part_reserve_while_preserving_raw_measurement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduce the 46c95de0 Neon 529-tool-pair undercount failure at preflight."""
    _mock_count_transport(monkeypatch, total_tokens=1_046_869)
    provider = _neon_provider()
    request = ChatRequest(
        messages=_tool_pair_messages(529),
        max_output_tokens=1_000,
    )

    decision = await provider.request_budget(request, context_estimate=850_000)

    assert decision is not None
    expected_reserve = 529 * 2 * _TOOL_PART_COUNT_RESERVE
    assert decision["measurement"]["input_tokens"] == 1_046_869
    assert decision["estimated_input_tokens"] == 1_046_869 + expected_reserve
    assert decision["input_limit_tokens"] == 1_047_576
    # Preflight must now recognize the request exceeds Neon's input allowance
    # instead of admitting 1,046,869 <= 1,047,576 and crashing on generateContent.
    assert decision["estimated_input_tokens"] > decision["input_limit_tokens"]
    assert 0 < decision["context_token_budget"] < 850_000


@pytest.mark.asyncio
async def test_request_budget_adds_zero_reserve_without_tool_parts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_count_transport(monkeypatch, total_tokens=92_000)
    provider = _neon_provider()
    request = ChatRequest(
        messages=[Message(role="user", content="hello")],
        max_output_tokens=65_536,
    )

    decision = await provider.request_budget(request, context_estimate=90_000)

    assert decision is not None
    assert decision["estimated_input_tokens"] == 92_000
    assert decision["measurement"]["input_tokens"] == 92_000
    assert decision["context_token_budget"] == 90_000


@pytest.mark.parametrize(
    "text,expected",
    [
        (
            (
                "The input token count exceeds the maximum number of tokens allowed "
                "(1048576); input token count: 1051102."
            ),
            (1_051_102, 1_048_576),
        ),
        (
            "input token count (200000) exceeds maximum number of tokens allowed (128000)",
            (200_000, 128_000),
        ),
        ("The input token count exceeds the maximum number of tokens allowed (100); input token count: 100.", None),
        ("Generic context length exceeded without numbers", None),
        ("", None),
    ],
)
def test_parse_context_overflow_counts(
    text: str, expected: tuple[int, int] | None
) -> None:
    assert _parse_context_overflow_counts(text) == expected


def _overflow_client_error(actual: int = 1_051_102, limit: int = 1_048_576) -> genai_errors.ClientError:
    body = {
        "error": {
            "code": 400,
            "message": (
                f"The input token count exceeds the maximum number of tokens allowed "
                f"({limit}); input token count: {actual}."
            ),
            "status": "INVALID_ARGUMENT",
        }
    }
    return genai_errors.ClientError(400, {"message": json.dumps(body), "status": "Bad Request"})


def _install_failing_client(
    provider: GeminiProvider, exc: Exception, *, streaming: bool
) -> None:
    async def fail_stream(*args: Any, **kwargs: Any):
        raise exc
        yield  # pragma: no cover

    async def fail_non_stream(*args: Any, **kwargs: Any):
        raise exc

    models = SimpleNamespace(
        generate_content_stream=AsyncMock(side_effect=fail_stream)
        if streaming
        else AsyncMock(),
        generate_content=AsyncMock(side_effect=fail_non_stream)
        if not streaming
        else AsyncMock(),
    )
    provider._client = SimpleNamespace(aio=SimpleNamespace(models=models))


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False])
async def test_recover_context_overflow_consumes_exact_gemini_400_feedback(
    streaming: bool,
) -> None:
    provider = _neon_provider(use_streaming=streaming)
    _install_failing_client(provider, _overflow_client_error(), streaming=streaming)
    request = ChatRequest(
        messages=[Message(role="user", content="Status check")],
        max_output_tokens=1_000,
    )

    with pytest.raises(ContextLengthError) as caught:
        await provider.complete(request, extended_thinking=True)

    decision = provider.recover_context_overflow(
        request,
        caught.value,
        context_estimate=850_000,
        request_options={"extended_thinking": True},
    )

    assert decision is not None
    assert decision["estimated_input_tokens"] == 1_051_102
    assert decision["input_limit_tokens"] == 1_047_576  # 1,048,576 - 1,000 on Neon
    assert decision["max_output_tokens"] == 1_000
    assert 0 < decision["context_token_budget"] < 850_000

    # One-shot: cannot be consumed a second time.
    assert (
        provider.recover_context_overflow(
            request,
            caught.value,
            context_estimate=850_000,
            request_options={"extended_thinking": True},
        )
        is None
    )


@pytest.mark.asyncio
async def test_recover_context_overflow_keeps_full_limit_on_non_neon_model() -> None:
    provider = _neon_provider(use_streaming=False)
    provider.default_model = "gemini-3.7-flash"
    _install_failing_client(provider, _overflow_client_error(), streaming=False)
    request = ChatRequest(
        messages=[Message(role="user", content="Status check")],
        max_output_tokens=8_192,
    )

    with pytest.raises(ContextLengthError) as caught:
        await provider.complete(request)

    decision = provider.recover_context_overflow(
        request, caught.value, context_estimate=900_000
    )

    assert decision is not None
    assert decision["input_limit_tokens"] == 1_048_576
    assert decision["estimated_input_tokens"] == 1_051_102
    assert decision["max_output_tokens"] == 8_192
    assert 0 < decision["context_token_budget"] < 900_000


@pytest.mark.asyncio
async def test_recover_context_overflow_rejects_mismatched_request_options_or_owner() -> None:
    provider = _neon_provider(use_streaming=False)
    other = _neon_provider(use_streaming=False)
    _install_failing_client(provider, _overflow_client_error(), streaming=False)
    request = ChatRequest(
        messages=[Message(role="user", content="Original")],
        max_output_tokens=1_000,
    )

    with pytest.raises(ContextLengthError) as caught:
        await provider.complete(request, extended_thinking=True)

    # Wrong provider owner does not consume feedback.
    assert (
        other.recover_context_overflow(
            request,
            caught.value,
            context_estimate=850_000,
            request_options={"extended_thinking": True},
        )
        is None
    )
    # Invalid context_estimate does not consume feedback.
    assert (
        provider.recover_context_overflow(
            request,
            caught.value,
            context_estimate=0,
            request_options={"extended_thinking": True},
        )
        is None
    )
    assert (
        provider.recover_context_overflow(
            request,
            caught.value,
            context_estimate=True,  # type: ignore[arg-type]
            request_options={"extended_thinking": True},
        )
        is None
    )
    # Mismatched options consumes and refuses.
    assert (
        provider.recover_context_overflow(
            request,
            caught.value,
            context_estimate=850_000,
            request_options={"extended_thinking": False},
        )
        is None
    )
    # Even the exact options cannot replay after a refused attempt.
    assert (
        provider.recover_context_overflow(
            request,
            caught.value,
            context_estimate=850_000,
            request_options={"extended_thinking": True},
        )
        is None
    )


@pytest.mark.asyncio
async def test_recover_context_overflow_works_for_redacted_image_requests() -> None:
    provider = _neon_provider(use_streaming=False)
    _install_failing_client(provider, _overflow_client_error(), streaming=False)
    request = ChatRequest(
        messages=[
            Message(
                role="user",
                content=[
                    {"type": "text", "text": "Inspect image"},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "iVBORw0KGgo=",
                        },
                    },
                ],
            )
        ],
        max_output_tokens=1_000,
    )

    with pytest.raises(ContextLengthError) as caught:
        await provider.complete(request)

    # Public error stays redacted, while safe integer counts still enable recovery.
    assert "1051102" not in str(caught.value)
    assert getattr(caught.value, "context_input_tokens", None) == 1_051_102
    assert getattr(caught.value, "context_input_limit", None) == 1_047_576
    decision = provider.recover_context_overflow(
        request, caught.value, context_estimate=850_000
    )
    assert decision is not None
    assert decision["estimated_input_tokens"] == 1_051_102
    assert decision["input_limit_tokens"] == 1_047_576


@pytest.mark.asyncio
async def test_complete_does_not_crash_on_non_json_serializable_metadata() -> None:
    """Best-effort fingerprinting must never break ordinary generation."""
    provider = _neon_provider(use_streaming=False)
    fake_part = SimpleNamespace(
        text="hello", thought=False, thought_signature=None, function_call=None
    )
    fake_response = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(parts=[fake_part]), finish_reason="STOP"
            )
        ],
        usage_metadata=SimpleNamespace(
            prompt_token_count=10,
            candidates_token_count=2,
            total_token_count=12,
            thoughts_token_count=0,
        ),
    )
    models = SimpleNamespace(
        generate_content=AsyncMock(return_value=fake_response),
        generate_content_stream=AsyncMock(),
    )
    provider._client = SimpleNamespace(aio=SimpleNamespace(models=models))
    request = ChatRequest(
        messages=[Message(role="user", content="hi", metadata={"opaque": b"\xff\xfe"})],
        max_output_tokens=1_000,
    )

    response = await provider.complete(request)
    assert response.content[0].text == "hello"


@pytest.mark.asyncio
async def test_recover_context_overflow_refused_after_visible_stream_text_emitted() -> None:
    """Once visible streaming text has escaped, overflow recovery must not replay."""
    provider = _neon_provider(use_streaming=True)
    provider.coordinator = SimpleNamespace(hooks=SimpleNamespace(emit=AsyncMock()))  # type: ignore[assignment]
    text_chunk = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(
                    parts=[
                        SimpleNamespace(
                            text="Partial answer",
                            thought=False,
                            thought_signature=None,
                            function_call=None,
                        )
                    ]
                ),
                finish_reason=None,
            )
        ],
        usage_metadata=None,
    )

    async def stream_then_overflow(*args: Any, **kwargs: Any):
        async def _gen():
            yield text_chunk
            raise _overflow_client_error()

        return _gen()

    models = SimpleNamespace(
        generate_content_stream=AsyncMock(side_effect=stream_then_overflow),
        generate_content=AsyncMock(),
    )
    provider._client = SimpleNamespace(aio=SimpleNamespace(models=models))
    request = ChatRequest(
        messages=[Message(role="user", content="Status check")],
        max_output_tokens=1_000,
    )

    with pytest.raises(ContextLengthError) as caught:
        await provider.complete(request)

    assert caught.value.retryable is False
    assert (
        provider.recover_context_overflow(request, caught.value, context_estimate=850_000)
        is None
    )


@pytest.mark.asyncio
async def test_recover_context_overflow_survives_missing_tool_result_repair() -> None:
    """Missing-tool-result repair must stay aligned with the overflow fingerprint."""
    provider = _neon_provider(use_streaming=False)
    _install_failing_client(provider, _overflow_client_error(), streaming=False)
    request = ChatRequest(
        messages=[
            Message(role="user", content="Run command"),
            Message(
                role="assistant",
                content=[
                    {
                        "type": "tool_call",
                        "id": "call_unanswered",
                        "name": "bash",
                        "input": {"command": "echo hi"},
                    }
                ],
            ),
        ],
        max_output_tokens=1_000,
    )

    with pytest.raises(ContextLengthError) as caught:
        await provider.complete(request)

    decision = provider.recover_context_overflow(
        request, caught.value, context_estimate=850_000
    )
    assert decision is not None
    assert decision["estimated_input_tokens"] == 1_051_102


@pytest.mark.asyncio
async def test_recover_context_overflow_rejects_spoofed_limit_mismatch() -> None:
    """Ignore parsed overflow counts whose limit contradicts known model metadata."""
    provider = _neon_provider(use_streaming=False)
    _install_failing_client(
        provider,
        _overflow_client_error(actual=999_999_999, limit=10),
        streaming=False,
    )
    request = ChatRequest(
        messages=[Message(role="user", content="Status check")],
        max_output_tokens=1_000,
    )

    with pytest.raises(ContextLengthError) as caught:
        await provider.complete(request)

    assert getattr(caught.value, "context_input_tokens", None) is None
    assert (
        provider.recover_context_overflow(request, caught.value, context_estimate=850_000)
        is None
    )


@pytest.mark.asyncio
async def test_google_api_core_invalid_argument_overflow_path() -> None:
    """google.api_core.exceptions.InvalidArgument overflow also enables recovery."""
    api_core_exceptions = pytest.importorskip("google.api_core.exceptions")
    provider = _neon_provider(use_streaming=False)
    _install_failing_client(
        provider,
        api_core_exceptions.InvalidArgument(
            "The input token count exceeds the maximum number of tokens allowed "
            "(1048576); input token count: 1051102."
        ),
        streaming=False,
    )
    request = ChatRequest(
        messages=[Message(role="user", content="Status check")],
        max_output_tokens=1_000,
    )

    with pytest.raises(ContextLengthError) as caught:
        await provider.complete(request)

    assert getattr(caught.value, "context_input_tokens", None) == 1_051_102
    decision = provider.recover_context_overflow(
        request, caught.value, context_estimate=850_000
    )
    assert decision is not None
    assert decision["estimated_input_tokens"] == 1_051_102
    assert decision["input_limit_tokens"] == 1_047_576


@pytest.mark.asyncio
async def test_complete_does_not_execute_or_break_on_throwing_metadata_iterator() -> None:
    """Fingerprinting excludes arbitrary request and message metadata so lazy iterators are untouched."""
    provider = _neon_provider(use_streaming=False)
    _install_failing_client(provider, _overflow_client_error(), streaming=False)

    def _exploding_gen():
        raise RuntimeError("metadata iterator must not be evaluated")
        yield "never"  # pragma: no cover

    msg_iter_called = False

    def _msg_gen():
        nonlocal msg_iter_called
        msg_iter_called = True
        yield "untouched"

    request = ChatRequest(
        messages=[Message(role="user", content="Status check", metadata={"lazy": _msg_gen()})],
        max_output_tokens=1_000,
        metadata={"lazy": _exploding_gen(), "thinking_budget": 128},
    )

    with pytest.raises(ContextLengthError) as caught:
        await provider.complete(request)

    assert msg_iter_called is False
    # Mutating wire-relevant metadata (thinking_budget / include_thoughts) must invalidate feedback.
    mutated = request.model_copy(update={"metadata": {"thinking_budget": 256}})
    assert (
        provider.recover_context_overflow(mutated, caught.value, context_estimate=850_000)
        is None
    )
    # Original request still recovers cleanly.
    decision = provider.recover_context_overflow(
        request, caught.value, context_estimate=850_000
    )
    assert decision is not None
    assert decision["estimated_input_tokens"] == 1_051_102
    assert msg_iter_called is False


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [404, 413])
async def test_non_400_client_error_does_not_attach_overflow_recovery_feedback(
    status_code: int,
) -> None:
    """Only HTTP 400 ClientError attaches automatic overflow recovery feedback."""
    provider = _neon_provider(use_streaming=False)
    err = genai_errors.ClientError(
        status_code,
        {
            "error": {
                "code": status_code,
                "message": (
                    "The input token count exceeds the maximum number of tokens allowed "
                    "(1048576); input token count: 1051102."
                ),
            }
        },
        None,
    )
    _install_failing_client(provider, err, streaming=False)
    request = ChatRequest(
        messages=[Message(role="user", content="Status check")],
        max_output_tokens=1_000,
    )

    with pytest.raises(ContextLengthError) as caught:
        await provider.complete(request)

    assert caught.value.status_code == status_code
    assert (
        provider.recover_context_overflow(request, caught.value, context_estimate=850_000)
        is None
    )
