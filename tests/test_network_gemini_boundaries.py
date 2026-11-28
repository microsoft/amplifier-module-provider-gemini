"""The optional aiohttp boundary and media no-replay contract."""
import asyncio
import errno
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
import pytest
from amplifier_core import llm_errors as errors
from amplifier_core.message_models import ChatRequest, ImageBlock, Message
from google import genai
from google.genai import types

from amplifier_module_provider_gemini import GeminiProvider
from amplifier_module_provider_gemini import _network_errors as network
from .test_network_errors import endpoint, failing_provider, local_only_sockets, request  # noqa: F401 - pytest fixture


def connector_error():
    key = SimpleNamespace(host="127.0.0.1", port=9, is_ssl=False, ssl=True)
    return aiohttp.ClientConnectorError(key, OSError(errno.ECONNREFUSED, "local refused"))


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_aiohttp_headers_then_payload_failure_keeps_old_class(streaming):
    tasks = set()
    async def handle(reader, writer):
        task = asyncio.current_task()
        tasks.add(task)
        try:
            await reader.read(65536)
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 10000\r\n\r\npartial-answer")
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()
            tasks.discard(task)

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    p = GeminiProvider(api_key="not-a-real-key", config={"max_retries": 0, "use_streaming": streaming})
    p._client = genai.Client(api_key="not-a-real-key", vertexai=False, http_options=types.HttpOptions(
        base_url=f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}",
        retry_options=types.HttpRetryOptions(attempts=1),
    ))
    try:
        assert p.client._api_client._use_aiohttp()
        with pytest.raises(Exception) as caught:
            await asyncio.wait_for(p.complete(request()), 10)
        assert type(caught.value) is (aiohttp.ClientPayloadError if streaming else errors.LLMError)
    finally:
        await p.close()
        server.close()
        await asyncio.gather(*list(tasks), return_exceptions=True)
        await server.wait_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_aiohttp_socket_timeout_is_not_reclassified_by_transport_helper(streaming):
    # SocketTimeoutError inherits asyncio.TimeoutError. The pre-existing module
    # deadline handler already makes it LLMTimeoutError; the new helper must not
    # claim it proves connection establishment rather than a body read.
    with network.observe_response():
        assert network.transport_error_class(aiohttp.SocketTimeoutError("body read")) is None
        assert network.transport_error_class(aiohttp.ServerTimeoutError("unknown phase")) is None
        assert network.transport_error_class(connector_error()) is None  # Unknown client.
    async with endpoint("no_answer") as url:
        p = GeminiProvider(api_key="not-a-real-key", config={"max_retries": 0, "use_streaming": streaming})
        p._client = genai.Client(api_key="not-a-real-key", vertexai=False, http_options=types.HttpOptions(
            base_url=url, retry_options=types.HttpRetryOptions(attempts=1),
        ))
        try:
            with network.observe_response():
                network.watch_response(p.client)
                assert network.transport_error_class(connector_error()) is errors.NetworkError
                assert network.transport_error_class(aiohttp.ConnectionTimeoutError("connect only")) is errors.LLMTimeoutError
            method = "generate_content_stream" if streaming else "generate_content"
            setattr(p.client.aio.models, method, AsyncMock(side_effect=aiohttp.SocketTimeoutError("body read")))
            with pytest.raises(errors.LLMTimeoutError):
                await p.complete(request())
        finally:
            await p.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_hidden_aiohttp_client_keeps_old_class(streaming):
    from .test_network_boundary import HiddenClient

    async with endpoint("refused") as url:
        p = GeminiProvider(api_key="not-a-real-key", config={"use_streaming": streaming, "max_retries": 0})
        p._client = genai.Client(api_key="not-a-real-key", vertexai=False, http_options=types.HttpOptions(
            base_url=url, retry_options=types.HttpRetryOptions(attempts=1),
        ))
        p._client = HiddenClient(p.client)
        try:
            with pytest.raises(Exception) as caught:
                await p.complete(request())
            assert type(caught.value) is (aiohttp.ClientConnectorError if streaming else errors.LLMError)
        finally:
            await p.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("with_hooks", [False, True])
async def test_chunk_guard_without_httpx_observer(with_hooks):
    # Aiohttp has no HTTPX response hook. A received chunk is independently
    # sufficient to prohibit promotion, even if a later operation reports a
    # typed connector failure. This fails if ONLY chunk_received is removed.
    async with endpoint("refused") as url:
        p = GeminiProvider(api_key="not-a-real-key", config={"use_streaming": True, "max_retries": 0})
        p._client = genai.Client(api_key="not-a-real-key", vertexai=False, http_options=types.HttpOptions(base_url=url))
        original = connector_error()
        async def chunks():
            yield SimpleNamespace(candidates=[])  # Heartbeat, no display output.
            raise original
        p.client.aio.models.generate_content_stream = AsyncMock(return_value=chunks())
        if with_hooks:
            from .test_network_errors import Hooks
            p.coordinator = SimpleNamespace(hooks=Hooks())
        try:
            with pytest.raises(aiohttp.ClientConnectorError) as caught:
                await p.complete(request())
            assert caught.value is original
        finally:
            await p.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("case", ["dns", "sdk_timeout"])
async def test_image_request_keeps_nonretryable_base_error(streaming, case):
    image = ChatRequest(messages=[Message(role="user", content=[ImageBlock(source={
        "type": "base64", "media_type": "image/png", "data": "bG9jYWwtcHJpdmF0ZS1pbWFnZQ==",
    })])])
    async with failing_provider(case, streaming) as p:
        # Exercise the classifier directly; loopback routes correctly do not
        # qualify a vendor media capability. No route qualification is claimed.
        with pytest.raises(errors.LLMError) as caught:
            await p._complete_chat_request(image, validate_media=lambda stage: None)
        assert type(caught.value) is errors.LLMError
        assert caught.value.retryable is False
        assert caught.value.__cause__ is None
        assert "bG9jYWw" not in str(caught.value)
