"""Choice B: aiohttp, redirects and image-bearing retry parity with main."""
import asyncio
import errno
import importlib.util
from contextlib import asynccontextmanager
from pathlib import Path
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

spec = importlib.util.spec_from_file_location("gemini_matrix3", Path(__file__).with_name("test_network_errors.py"))
matrix = importlib.util.module_from_spec(spec)
spec.loader.exec_module(matrix)
local_only_sockets = matrix.local_only_sockets


@asynccontextmanager
async def aiohttp_provider(url, streaming):
    p = GeminiProvider(api_key="not-a-real-key", config={"use_streaming": streaming, "max_retries": 0, "max_concurrent_requests": 0})
    p._client = genai.Client(api_key="not-a-real-key", vertexai=False, http_options=types.HttpOptions(
        base_url=url, retry_options=types.HttpRetryOptions(attempts=1)))
    try:
        assert p.client._api_client._use_aiohttp()
        yield p
    finally:
        await p.close()


@asynccontextmanager
async def redirect_provider(streaming):
    tasks, sends = set(), []
    async with matrix.endpoint("refused") as refused:
        async def handle(reader, writer):
            task = asyncio.current_task()
            tasks.add(task)
            try:
                headers = await reader.readuntil(b"\r\n\r\n")
                length = next((int(line.split(b":", 1)[1]) for line in headers.split(b"\r\n") if line.lower().startswith(b"content-length:")), 0)
                await reader.readexactly(length)
                sends.append(headers)
                body = b"redirect-response-body"
                writer.write(b"HTTP/1.1 307 Temporary Redirect\r\nLocation: " + refused.encode() + b"/next\r\nContent-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()
                tasks.discard(task)
        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        try:
            async with aiohttp_provider(url, streaming) as p:
                yield p, sends
        finally:
            server.close()
            pending = list(tasks)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            await server.wait_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_aiohttp_redirect_connector_error_keeps_old_class(streaming):
    async with redirect_provider(streaming) as (p, sends):
        with pytest.raises(Exception) as caught:
            await asyncio.wait_for(p.complete(matrix.request()), 15)
        assert type(caught.value) is (aiohttp.ClientConnectorError if streaming else errors.LLMError)
        assert len(sends) in {1, 2}  # The SDK's inner retry varies by version.


@pytest.mark.asyncio
async def test_aiohttp_proxy_failure_is_never_promoted():
    key = SimpleNamespace(host="127.0.0.1", port=9, is_ssl=False, ssl=True)
    proxy_error = aiohttp.ClientProxyConnectionError(key, OSError(errno.ECONNREFUSED, "local proxy"))
    async with matrix.endpoint("refused") as url:
        async with aiohttp_provider(url, True) as p:
            with network.observe_response():
                network.watch_response(p.client)
                assert not network.observation_confirmed()
                assert network.transport_error_class(proxy_error) is None
                assert network.transport_error_class(aiohttp.ClientConnectorError(key, proxy_error)) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("failure", ["connect", "module_timeout"])
async def test_image_main_retry_count_and_class(streaming, failure, monkeypatch):
    image = ChatRequest(messages=[Message(role="user", content=[ImageBlock(source={
        "type": "base64", "media_type": "image/png", "data": "bG9jYWw=",
    })])])
    async with matrix.failing_provider("dns", streaming, max_retries=2) as p:
        calls = []
        async def fail(**kwargs):
            calls.append(kwargs)
            if failure == "module_timeout":
                raise TimeoutError("module deadline")
            raise matrix.httpx.ConnectError("local loss")
        method = "generate_content_stream" if streaming else "generate_content"
        setattr(p.client.aio.models, method, fail)
        monkeypatch.setattr("amplifier_core.utils.retry.asyncio.sleep", AsyncMock())
        with pytest.raises(errors.LLMError) as caught:
            await p._complete_chat_request(image, validate_media=lambda stage: None)
        expected = errors.LLMTimeoutError if failure == "module_timeout" else errors.LLMError
        assert type(caught.value) is expected
        # main's asyncio deadline handler is retryable in BOTH modes; a raw
        # streaming image connection error is the nonretryable base class.
        assert caught.value.retryable is (failure == "module_timeout" or not streaming)
        assert len(calls) == (1 if streaming else 3)
