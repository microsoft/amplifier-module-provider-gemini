"""Shared status errors before the first answer; real SDK, loopback only."""
import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from amplifier_core import llm_errors as errors
from amplifier_core.message_models import ChatRequest, ImageBlock, Message
from google import genai
from google.genai import errors as sdk_errors, types

from amplifier_module_provider_gemini import FunctionCallTruncationError, GeminiProvider
from amplifier_module_provider_gemini._image_input import IMAGE_ERROR


pytestmark = pytest.mark.usefixtures("offline_protocol_catalog")


@asynccontextmanager
async def endpoint(case):
    tasks, sends = set(), []

    async def handle(reader, writer):
        task = asyncio.current_task()
        tasks.add(task)
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            length = next((int(line.split(b":", 1)[1]) for line in head.split(b"\r\n")
                           if line.lower().startswith(b"content-length:")), 0)
            await reader.readexactly(length)
            sends.append(head)
            if case == "closed":
                return
            if case == "no_answer":
                await asyncio.Event().wait()
            status = case if isinstance(case, int) else 200
            headers = b""
            if case == "redirect":
                status = 307
                headers = b"Location: http://127.0.0.1:1/refused\r\n"
                body = b"redirect body"
            elif case == "cut":
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 10000\r\n\r\npartial")
                await writer.drain()
                return
            elif isinstance(case, str) and case.endswith("_error"):
                headers = b"Content-Type: text/event-stream\r\n"
                body = b""
                if case == "heartbeat_error":
                    body += b"data: {}\n\n"
                if case == "text_error":
                    body += b'data: {"candidates":[{"content":{"parts":[{"text":"partial"}],"role":"model"}}]}\n\n'
                body += b'data: {"error":{"code":503,"message":"local unavailable","status":"UNAVAILABLE"}}\n\n'
            else:
                headers = b"Content-Type: application/json\r\nRetry-After: 0\r\n"
                body = json.dumps({"error": {"code": status, "message": "local error", "status": "ERROR"}}).encode()
            writer.write(b"HTTP/1.1 " + str(status).encode() + b" Test\r\n" + headers
                         + b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()
            tasks.discard(task)

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    try:
        yield f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}", sends
    finally:
        server.close()
        pending = list(tasks)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        await server.wait_closed()


@asynccontextmanager
async def provider(url, streaming, backend, *, sdk_attempts=1, module_retries=0):
    p = GeminiProvider(api_key="not-a-real-key", config={
        "max_retries": module_retries, "use_streaming": streaming,
        "min_retry_delay": 0.001, "retry_jitter": False, "max_concurrent_requests": 0,
    })
    http = httpx.AsyncClient(base_url=url, follow_redirects=True) if backend == "httpx" else None
    p._client = genai.Client(api_key="not-a-real-key", vertexai=False, http_options=types.HttpOptions(
        base_url=url, timeout=None, httpx_async_client=http,
        retry_options=types.HttpRetryOptions(attempts=sdk_attempts, initial_delay=0.001, jitter=0),
    ))
    try:
        assert p.client._api_client._use_aiohttp() is (backend == "aiohttp")
        yield p
    finally:
        await p.close()
        if http is not None:
            await http.aclose()


def request():
    return ChatRequest(messages=[Message(role="user", content="hello")])


STATUS = {400: errors.InvalidRequestError, 401: errors.AuthenticationError,
          403: errors.AccessDeniedError, 404: errors.InvalidRequestError,
          429: errors.RateLimitError, 500: errors.ProviderUnavailableError,
          503: errors.ProviderUnavailableError}


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["aiohttp", "httpx"])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("status,expected", STATUS.items())
async def test_real_status_mapping(backend, streaming, status, expected):
    async with endpoint(status) as (url, sends):
        async with provider(url, streaming, backend) as p:
            with pytest.raises(expected) as caught:
                await p.complete(request())
            assert type(caught.value) is expected
            assert caught.value.status_code == status
            assert caught.value.retryable is (status == 429 or status >= 500)
            assert len(sends) == 1
            assert type(caught.value.__cause__) is (sdk_errors.ServerError if status >= 500 else sdk_errors.ClientError)
            if status in (429, 500, 503):
                assert caught.value.retry_after == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["aiohttp", "httpx"])
@pytest.mark.parametrize("case", ["first_error", "heartbeat_error", "text_error"])
@pytest.mark.parametrize("with_hooks", [False, True])
async def test_stream_status_after_any_chunk_translates_to_provider_unavailable(backend, case, with_hooks):
    async with endpoint(case) as (url, sends):
        async with provider(url, True, backend) as p:
            events = []
            if with_hooks:
                async def emit(name, payload):
                    events.append((name, payload))
                p.coordinator = SimpleNamespace(hooks=SimpleNamespace(emit=emit))
            with pytest.raises(errors.ProviderUnavailableError) as caught:
                await p.complete(request())
            assert type(caught.value) is errors.ProviderUnavailableError
            assert caught.value.status_code == 503
            # Once visible text escaped via llm:stream_block_delta to hooks, do not mark retryable.
            assert caught.value.retryable is not (with_hooks and case == "text_error")
            assert type(caught.value.__cause__) is sdk_errors.ServerError
            assert len(sends) == 1  # max_retries=0 -> single attempt
            aborted = [payload for name, payload in events if name == "llm:stream_aborted"]
            assert len(aborted) == (1 if (with_hooks and case == "text_error") else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("backend", ["aiohttp", "httpx"])
@pytest.mark.parametrize("case", ["redirect", "cut", "closed"])
async def test_transport_errors_keep_main_class(streaming, backend, case):
    async with endpoint(case) as (url, sends):
        async with provider(url, streaming, backend) as p:
            with pytest.raises(Exception) as caught:
                await p.complete(request())
            if not streaming:
                assert type(caught.value) is errors.LLMError
            elif backend == "httpx":
                assert type(caught.value) is (httpx.ConnectError if case == "redirect" else httpx.RemoteProtocolError)
            else:
                import aiohttp
                assert type(caught.value) is {"redirect": aiohttp.ClientConnectorError,
                                             "cut": aiohttp.ClientPayloadError,
                                             "closed": aiohttp.ServerDisconnectedError}[case]
            assert len(sends) >= 1


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("backend", ["aiohttp", "httpx"])
async def test_sdk_and_module_retries_keep_their_counts(streaming, backend):
    async with endpoint(503) as (url, sends):
        async with provider(url, streaming, backend, sdk_attempts=2, module_retries=2) as p:
            with pytest.raises(errors.ProviderUnavailableError):
                await p.complete(request())
            assert len(sends) == 6


def image_request():
    return ChatRequest(messages=[Message(role="user", content=[ImageBlock(source={
        "type": "base64", "media_type": "image/png", "data": "bG9jYWw=",
    })])])


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("status,expected", STATUS.items())
async def test_image_status_matches_non_streaming_class_and_retryable(streaming, status, expected):
    p = GeminiProvider(api_key="not-a-real-key", config={"use_streaming": streaming, "max_retries": 0})
    original = (sdk_errors.ServerError if status >= 500 else sdk_errors.ClientError)(
        status, {"error": {"message": "private"}},
    )
    method = "generate_content_stream" if streaming else "generate_content"
    p._client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(**{method: AsyncMock(side_effect=original)})))
    # An injected fake has no SDK route. This test reaches only the private
    # translator; public media admission remains covered by the media tests.
    p._client_uses_canonical_developer_route = True
    p._count_route_client = p._client
    with pytest.raises(expected) as caught:
        await p._complete_chat_request(image_request(), validate_media=lambda stage: None)
    assert type(caught.value) is expected
    assert caught.value.status_code == status
    assert caught.value.retryable is (status == 429 or status >= 500)
    assert str(caught.value) == IMAGE_ERROR
    assert "private" not in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["aiohttp", "httpx"])
@pytest.mark.parametrize("status,expected", [
    (400, errors.InvalidRequestError),
    (429, errors.RateLimitError),
    (503, errors.ProviderUnavailableError),
])
async def test_image_stream_first_anext_status_error_translates_and_redacts(backend, status, expected, caplog):
    async with endpoint(status) as (url, sends):
        async with provider(url, True, backend) as p:
            events = []

            async def emit(name, payload):
                events.append((name, payload))

            p.coordinator = SimpleNamespace(hooks=SimpleNamespace(emit=emit))
            p._client_uses_canonical_developer_route = True
            p._count_route_client = p._client
            with pytest.raises(expected) as caught:
                await p._complete_chat_request(image_request(), validate_media=lambda stage: None)
            assert type(caught.value) is expected
            assert caught.value.status_code == status
            assert caught.value.retryable is (status in (429, 503))
            assert str(caught.value) == IMAGE_ERROR
            assert "local error" not in str(caught.value)
            assert "bG9jYWw=" not in str(caught.value)
            assert caught.value.__cause__ is None
            assert caught.value.__context__ is None
            assert len(sends) == 1
            if status in (429, 503):
                assert caught.value.retry_after == 0
            error_events = [payload for name, payload in events if name == "llm:response" and payload.get("status") == "error"]
            assert len(error_events) == 1
            assert error_events[0]["error"] == IMAGE_ERROR
            assert "local error" not in caplog.text
            assert "bG9jYWw=" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["aiohttp", "httpx"])
@pytest.mark.parametrize("case", ["first_error", "heartbeat_error", "text_error"])
async def test_image_stream_status_after_any_chunk_translates_and_redacts(backend, case, caplog):
    async with endpoint(case) as (url, sends):
        async with provider(url, True, backend) as p:
            events = []

            async def emit(name, payload):
                events.append((name, payload))

            p.coordinator = SimpleNamespace(hooks=SimpleNamespace(emit=emit))
            p._client_uses_canonical_developer_route = True
            p._count_route_client = p._client
            with pytest.raises(errors.ProviderUnavailableError) as caught:
                await p._complete_chat_request(image_request(), validate_media=lambda stage: None)
            assert type(caught.value) is errors.ProviderUnavailableError
            assert caught.value.status_code == 503
            assert caught.value.retryable is True
            assert str(caught.value) == IMAGE_ERROR
            assert "local unavailable" not in str(caught.value)
            assert "bG9jYWw=" not in str(caught.value)
            assert caught.value.__cause__ is None
            assert caught.value.__context__ is None
            assert len(sends) == 1
            aborted = [payload for name, payload in events if name == "llm:stream_aborted"]
            assert len(aborted) == (1 if case == "text_error" else 0)
            if aborted:
                assert aborted[0]["error"]["msg"] == IMAGE_ERROR
            assert "local unavailable" not in caplog.text
            assert "bG9jYWw=" not in caplog.text


@pytest.mark.asyncio
async def test_image_stream_rate_limit_respects_retry_after_fail_fast():
    p = GeminiProvider(
        api_key="not-a-real-key",
        config={"use_streaming": True, "max_retries": 0, "max_retry_delay": 60},
    )
    original = sdk_errors.ClientError(429, {"error": {"message": "private quota"}})
    original.response = SimpleNamespace(headers={"Retry-After": "120"})
    p._client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content_stream=AsyncMock(side_effect=original)))
    )
    p._client_uses_canonical_developer_route = True
    p._count_route_client = p._client
    with pytest.raises(errors.RateLimitError) as caught:
        await p._complete_chat_request(image_request(), validate_media=lambda stage: None)
    assert type(caught.value) is errors.RateLimitError
    assert caught.value.status_code == 429
    assert caught.value.retry_after == 120.0
    assert caught.value.retryable is False
    assert str(caught.value) == IMAGE_ERROR
    assert "private" not in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None


@pytest.mark.asyncio
@pytest.mark.parametrize("with_image", [False, True])
async def test_mid_stream_sse_503_recovers_via_retry_with_backoff(with_image, caplog):
    """Mid-stream SSE 503 emits llm:stream_aborted, retries via retry_with_backoff, and succeeds."""
    attempts = 0

    def respond(req):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            body = (
                'data: {"candidates":[{"content":{"parts":[{"text":"partial","thought":true}],"role":"model"}}]}\n\n'
                'data: {"error":{"code":503,"message":"transient secret 503","status":"UNAVAILABLE"}}\n\n'
            )
            return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
        body = (
            'data: {"candidates":[{"content":{"parts":[{"text":"Recovered answer."}],"role":"model"},"finishReason":"STOP"}]}\n\n'
        )
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    p = GeminiProvider(
        api_key="not-a-real-key",
        config={
            "use_streaming": True,
            "max_retries": 2,
            "min_retry_delay": 0.001,
            "retry_jitter": False,
            "max_concurrent_requests": 0,
        },
    )
    events = []

    async def emit(name, payload):
        events.append((name, payload))

    p.coordinator = SimpleNamespace(hooks=SimpleNamespace(emit=emit))
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        p._client = genai.Client(
            api_key="not-a-real-key",
            vertexai=False,
            http_options=types.HttpOptions(
                base_url="http://127.0.0.1:9",
                httpx_async_client=http,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        p._client_uses_canonical_developer_route = True
        p._count_route_client = p._client
        try:
            req = image_request() if with_image else request()
            result = await p._complete_chat_request(req, validate_media=lambda stage: None)
        finally:
            await p.close()

    assert attempts == 2
    assert result.text == "Recovered answer."
    aborted = [payload for name, payload in events if name == "llm:stream_aborted"]
    retries = [payload for name, payload in events if name == "provider:retry"]
    starts = [payload for name, payload in events if name == "llm:stream_block_start"]
    ok_responses = [payload for name, payload in events if name == "llm:response" and payload.get("status") == "ok"]
    assert len(aborted) == 1
    assert len(retries) == 1
    assert retries[0]["error_type"] == "ProviderUnavailableError"
    assert retries[0]["attempt"] == 1
    assert len(ok_responses) == 1
    # Retry starts a fresh stream request_id distinct from the aborted attempt.
    assert len({s["request_id"] for s in starts}) == 2
    assert aborted[0]["request_id"] == starts[0]["request_id"]
    if with_image:
        assert aborted[0]["error"]["msg"] == IMAGE_ERROR
        assert retries[0]["error_message"] == IMAGE_ERROR
        assert [payload for name, payload in events if name == "llm:stream_block_delta"] == []
        assert "transient secret 503" not in json.dumps(events)
        assert "transient secret 503" not in caplog.text
        assert "bG9jYWw=" not in json.dumps(events)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_mode", ["sse_503", "chunk_timeout"])
async def test_visible_text_delta_blocks_automatic_streaming_retry(failure_mode):
    """Once visible text escapes via llm:stream_block_delta, mid-stream 503/timeout does not replay."""
    attempts = 0

    class TextThenFailStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"candidates":[{"content":{"parts":[{"text":"Answer: "}],"role":"model"}}]}\n\n'
            if failure_mode == "sse_503":
                yield b'data: {"error":{"code":503,"message":"unavailable","status":"UNAVAILABLE"}}\n\n'
            else:
                await asyncio.sleep(1.0)

    def respond(req):
        nonlocal attempts
        attempts += 1
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=TextThenFailStream())

    p = GeminiProvider(
        api_key="not-a-real-key",
        config={
            "use_streaming": True,
            "max_retries": 2,
            "min_retry_delay": 0.001,
            "retry_jitter": False,
            "max_concurrent_requests": 0,
            "timeout": 0.05 if failure_mode == "chunk_timeout" else None,
        },
    )
    events = []

    async def emit(name, payload):
        events.append((name, payload))

    p.coordinator = SimpleNamespace(hooks=SimpleNamespace(emit=emit))
    expected = errors.ProviderUnavailableError if failure_mode == "sse_503" else errors.LLMTimeoutError
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        p._client = genai.Client(
            api_key="not-a-real-key",
            vertexai=False,
            http_options=types.HttpOptions(
                base_url="http://127.0.0.1:9",
                httpx_async_client=http,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        try:
            with pytest.raises(expected) as caught:
                await p.complete(request())
        finally:
            await p.close()

    assert type(caught.value) is expected
    assert caught.value.retryable is False
    assert attempts == 1
    assert [payload for name, payload in events if name == "provider:retry"] == []
    assert len([payload for name, payload in events if name == "llm:stream_aborted"]) == 1
    deltas = [payload for name, payload in events if name == "llm:stream_block_delta"]
    assert len(deltas) == 1
    assert deltas[0]["text"] == "Answer: "


@pytest.mark.asyncio
async def test_already_translated_rate_limit_error_fails_fast_on_streaming(monkeypatch):
    """Pre-translated RateLimitError with retry_after > max_delay fails fast without sleeping."""
    sleeps = AsyncMock()
    monkeypatch.setattr("amplifier_core.utils.retry.asyncio.sleep", sleeps)
    p = GeminiProvider(
        api_key="not-a-real-key",
        config={
            "use_streaming": True,
            "max_retries": 2,
            "max_retry_delay": 60.0,
            "min_retry_delay": 0.001,
            "retry_jitter": False,
            "max_concurrent_requests": 0,
        },
    )
    rate_err = errors.RateLimitError("quota exceeded", provider="gemini", status_code=429, retryable=True, retry_after=120.0)
    method = AsyncMock(side_effect=rate_err)
    p._client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content_stream=method)))

    with pytest.raises(errors.RateLimitError) as caught:
        await p.complete(request())
    assert caught.value is rate_err
    assert caught.value.retryable is False
    assert method.await_count == 1
    sleeps.assert_not_awaited()


@pytest.mark.asyncio
async def test_in_stream_400_is_not_retried_and_in_stream_429_retries_and_recovers():
    """In-stream 400 fails immediately with one abort; in-stream 429 after thinking retries and succeeds."""
    # Case 1: in-stream 400 after thinking -> no retry
    calls_400 = 0

    def respond_400(req):
        nonlocal calls_400
        calls_400 += 1
        body = (
            'data: {"candidates":[{"content":{"parts":[{"text":"think","thought":true}],"role":"model"}}]}\n\n'
            'data: {"error":{"code":400,"message":"bad request","status":"INVALID_ARGUMENT"}}\n\n'
        )
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    p = GeminiProvider(
        api_key="not-a-real-key",
        config={"use_streaming": True, "max_retries": 2, "min_retry_delay": 0.001, "retry_jitter": False, "max_concurrent_requests": 0},
    )
    events_400 = []

    async def emit_400(name, payload):
        events_400.append((name, payload))

    p.coordinator = SimpleNamespace(hooks=SimpleNamespace(emit=emit_400))
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond_400)) as http:
        p._client = genai.Client(
            api_key="not-a-real-key",
            vertexai=False,
            http_options=types.HttpOptions(base_url="http://127.0.0.1:9", httpx_async_client=http, retry_options=types.HttpRetryOptions(attempts=1)),
        )
        try:
            with pytest.raises(errors.InvalidRequestError) as caught:
                await p.complete(request())
        finally:
            await p.close()
    assert calls_400 == 1
    assert caught.value.retryable is False
    assert len([d for n, d in events_400 if n == "llm:stream_aborted"]) == 1
    assert [d for n, d in events_400 if n == "provider:retry"] == []

    # Case 2: in-stream 429 after thinking -> retries and recovers
    calls_429 = 0

    def respond_429(req):
        nonlocal calls_429
        calls_429 += 1
        if calls_429 == 1:
            body = (
                'data: {"candidates":[{"content":{"parts":[{"text":"think","thought":true}],"role":"model"}}]}\n\n'
                'data: {"error":{"code":429,"message":"rate limited","status":"RESOURCE_EXHAUSTED"}}\n\n'
            )
            return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
        body = 'data: {"candidates":[{"content":{"parts":[{"text":"ok after 429"}],"role":"model"},"finishReason":"STOP"}]}\n\n'
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    p2 = GeminiProvider(
        api_key="not-a-real-key",
        config={"use_streaming": True, "max_retries": 2, "min_retry_delay": 0.001, "retry_jitter": False, "max_concurrent_requests": 0},
    )
    events_429 = []

    async def emit_429(name, payload):
        events_429.append((name, payload))

    p2.coordinator = SimpleNamespace(hooks=SimpleNamespace(emit=emit_429))
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond_429)) as http:
        p2._client = genai.Client(
            api_key="not-a-real-key",
            vertexai=False,
            http_options=types.HttpOptions(base_url="http://127.0.0.1:9", httpx_async_client=http, retry_options=types.HttpRetryOptions(attempts=1)),
        )
        try:
            result = await p2.complete(request())
        finally:
            await p2.close()
    assert calls_429 == 2
    assert result.text == "ok after 429"
    assert len([d for n, d in events_429 if n == "llm:stream_aborted"]) == 1
    assert len([d for n, d in events_429 if n == "provider:retry"]) == 1


@pytest.mark.asyncio
async def test_mid_stream_503_exhaustion_after_thinking_emits_expected_counts():
    """Exhausting max_retries=2 on thinking+SSE-503 emits 3 aborts, 2 retries, and 1 error llm:response."""
    calls = 0

    def respond(req):
        nonlocal calls
        calls += 1
        body = (
            'data: {"candidates":[{"content":{"parts":[{"text":"thinking","thought":true}],"role":"model"}}]}\n\n'
            'data: {"error":{"code":503,"message":"still unavailable","status":"UNAVAILABLE"}}\n\n'
        )
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    p = GeminiProvider(
        api_key="not-a-real-key",
        config={"use_streaming": True, "max_retries": 2, "min_retry_delay": 0.001, "retry_jitter": False, "max_concurrent_requests": 0},
    )
    events = []

    async def emit(name, payload):
        events.append((name, payload))

    p.coordinator = SimpleNamespace(hooks=SimpleNamespace(emit=emit))
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        p._client = genai.Client(
            api_key="not-a-real-key",
            vertexai=False,
            http_options=types.HttpOptions(base_url="http://127.0.0.1:9", httpx_async_client=http, retry_options=types.HttpRetryOptions(attempts=1)),
        )
        try:
            with pytest.raises(errors.ProviderUnavailableError) as caught:
                await p.complete(request())
        finally:
            await p.close()

    assert calls == 3
    assert caught.value.status_code == 503
    assert caught.value.retryable is True
    assert len([d for n, d in events if n == "llm:stream_aborted"]) == 3
    assert len([d for n, d in events if n == "provider:retry"]) == 2
    assert len([d for n, d in events if n == "llm:response" and d.get("status") == "error"]) == 1


@pytest.mark.asyncio
async def test_streaming_retry_revalidates_media_witness():
    """Streaming retries re-run validate_media('transport') before dispatching attempt 2."""
    validations = []

    def validate(stage):
        validations.append(stage)
        if len(validations) > 1:
            raise errors.InvalidRequestError("Gemini session media validation refused", provider="gemini")

    p = GeminiProvider(
        api_key="not-a-real-key",
        config={
            "use_streaming": True,
            "max_retries": 2,
            "min_retry_delay": 0.001,
            "retry_jitter": False,
            "max_concurrent_requests": 0,
        },
    )
    original = sdk_errors.ServerError(503, {"error": {"message": "private 503"}})
    method = AsyncMock(side_effect=original)
    p._client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content_stream=method)))
    p._client_uses_canonical_developer_route = True
    p._count_route_client = p._client

    with pytest.raises(errors.InvalidRequestError) as caught:
        await p._complete_chat_request(image_request(), validate_media=validate)
    assert validations == ["transport", "transport"]
    assert method.await_count == 1
    assert caught.value.retryable is False
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None


@pytest.mark.asyncio
async def test_image_request_function_call_truncation_keeps_class_and_redacts():
    """MAX_TOKENS + tool_calls on an image request raises FunctionCallTruncationError(retryable=False) with redaction."""
    p = GeminiProvider(
        api_key="not-a-real-key",
        config={"use_streaming": True, "max_retries": 2, "min_retry_delay": 0.001, "retry_jitter": False},
    )

    async def stream():
        yield SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(
                        parts=[SimpleNamespace(function_call=SimpleNamespace(name="edit_file", args={"x": 1}))]
                    ),
                    finish_reason="MAX_TOKENS",
                )
            ],
            usage_metadata=None,
        )

    method = AsyncMock(side_effect=lambda **kwargs: stream())
    p._client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content_stream=method)))
    p._client_uses_canonical_developer_route = True
    p._count_route_client = p._client

    with pytest.raises(FunctionCallTruncationError) as caught:
        await p._complete_chat_request(image_request(), validate_media=lambda stage: None)
    assert type(caught.value) is FunctionCallTruncationError
    assert caught.value.retryable is False
    assert str(caught.value) == IMAGE_ERROR
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    assert method.await_count == 1
