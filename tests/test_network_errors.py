"""Generation failures through the real SDK; never use a vendor endpoint."""

import asyncio
import socket
import ssl
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import httpcore
import pytest
from amplifier_core import llm_errors as errors
from amplifier_core.message_models import ChatRequest, Message
from google import genai
from google.genai import errors as sdk_errors, types

from amplifier_module_provider_gemini import GeminiProvider


@pytest.fixture(autouse=True)
def local_only_sockets(monkeypatch):
    connect = socket.socket.connect

    def guarded(sock, address):
        if sock.family != getattr(socket, "AF_UNIX", None):
            assert address[0] == "127.0.0.1", "non-local test connection refused"
        return connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", guarded)


class Hooks:
    def __init__(self):
        self.events = []

    async def emit(self, event, data):
        self.events.append((event, data))


@asynccontextmanager
async def endpoint(mode):
    tasks = set()

    async def handle(reader, writer):
        task = asyncio.current_task()
        tasks.add(task)
        try:
            await reader.read(65536)
            if mode == "no_answer":
                await asyncio.Event().wait()
        finally:
            writer.close()
            await writer.wait_closed()
            tasks.discard(task)

    if mode == "refused":
        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", 0))
            port = reserved.getsockname()[1]
        # Darwin can blackhole a bound, non-listening socket. Close it before
        # connecting so this row measures refusal rather than an OS timeout.
        yield f"http://127.0.0.1:{port}"
        return
    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    try:
        yield f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    finally:
        server.close()
        pending = list(tasks)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        await server.wait_closed()


def request():
    return ChatRequest(messages=[Message(role="user", content="hello")])


def failure_transport(case):
    if case in {"dns", "tls", "certificate", "proxy", "sdk_timeout"}:
        transport = httpx.AsyncHTTPTransport()

        async def connect_tcp(*args, **kwargs):
            if case == "proxy":
                raise httpcore.ProxyError("proxy failed")
            if case == "dns":
                raise httpcore.ConnectError("DNS failed") from socket.gaierror(-2, "test DNS")
            if case in {"tls", "certificate"}:
                cause = ssl.SSLCertVerificationError("test certificate") if case == "certificate" else ssl.SSLError("test TLS")
                try:
                    raise cause
                except ssl.SSLError as exc:
                    raise httpcore.ConnectError("TLS failed") from exc
            raise httpcore.ReadTimeout("SDK read timed out")

        transport._pool._network_backend = SimpleNamespace(connect_tcp=connect_tcp)
        return transport
    def send(req):
        if case == "dns":
            raise httpx.ConnectError("DNS failed", request=req) from socket.gaierror(-2, "test DNS")
        if case == "tls":
            raise httpx.ConnectError("TLS failed", request=req) from ssl.SSLError("test TLS")
        if case == "sdk_timeout":
            raise httpx.ReadTimeout("SDK read timed out", request=req)
        if case == "invalid_url":
            raise httpx.InvalidURL("invalid URL")
        if case == "proxy":
            raise httpx.ProxyError("proxy failed", request=req)
        status = {"5xx": 500, "overloaded": 503, "rate_limit": 429, "auth": 401}[case]
        return httpx.Response(status, json={"error": {
            "message": "test failure", "status": "UNAVAILABLE", "code": status,
        }}, request=req)
    return httpx.MockTransport(send)


@asynccontextmanager
async def provider(url, streaming=False, *, transport=None, sdk_timeout=None, **config):
    p = GeminiProvider(api_key="not-a-real-key", config={
        "use_streaming": streaming, "max_retries": 0,
        "max_concurrent_requests": 0, **config,
    })
    # An explicit client also avoids environment-selected Vertex/default routes.
    async with httpx.AsyncClient(transport=transport) as http:
        p._client = genai.Client(api_key="not-a-real-key", vertexai=False, http_options=types.HttpOptions(
            base_url=url, httpx_async_client=http, timeout=sdk_timeout,
            retry_options=types.HttpRetryOptions(attempts=1),
        ))
        try:
            yield p
        finally:
            await p.close()


@asynccontextmanager
async def failing_provider(case, streaming=False, **config):
    if case in {"refused", "closed", "module_timeout", "sdk_no_answer"}:
        mode = "no_answer" if case in {"module_timeout", "sdk_no_answer"} else case
        async with endpoint(mode) as url:
            async with provider(url, streaming, timeout=0.1 if case == "module_timeout" else 30,
                                sdk_timeout=100 if case == "sdk_no_answer" else None, **config) as p:
                yield p
        return
    url = "ftp://127.0.0.1" if case == "unsupported_protocol" else "http://127.0.0.1:9"
    async with provider(url, streaming, transport=None if case == "unsupported_protocol" else failure_transport(case), **config) as p:
        yield p


CASES = {
    "refused": (errors.NetworkError, errors.NetworkError),
    "closed": (errors.NetworkError, errors.NetworkError),
    "dns": (errors.NetworkError, errors.NetworkError),
    "tls": (errors.NetworkError, errors.NetworkError),
    "certificate": (errors.LLMError, httpx.ConnectError),
    "proxy": (errors.LLMError, httpx.ProxyError),
    "sdk_timeout": (errors.LLMTimeoutError, errors.LLMTimeoutError),
    "sdk_no_answer": (errors.LLMTimeoutError, errors.LLMTimeoutError),
    "module_timeout": (errors.LLMTimeoutError, errors.LLMTimeoutError),
    "unsupported_protocol": (errors.LLMError, httpx.UnsupportedProtocol),
    "invalid_url": (errors.LLMError, httpx.InvalidURL),
    "5xx": (errors.ProviderUnavailableError, sdk_errors.ServerError),
    "overloaded": (errors.ProviderUnavailableError, sdk_errors.ServerError),
    "rate_limit": (errors.RateLimitError, sdk_errors.ClientError),
    "auth": (errors.AuthenticationError, sdk_errors.ClientError),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True], ids=["complete", "stream"])
@pytest.mark.parametrize("case,expected", CASES.items())
async def test_failure_matrix(case, expected, streaming):
    async with failing_provider(case, streaming) as p:
        hooks = Hooks()
        p.coordinator = SimpleNamespace(hooks=hooks)
        with pytest.raises(Exception) as caught:
            await p.complete(request())
        error = caught.value
        expected_type = expected[int(streaming)]
        assert type(error) is expected_type
        assert getattr(error, "retryable", None) is ((case != "auth") if issubclass(expected_type, errors.LLMError) else None)
        if isinstance(error, errors.LLMError):
            assert error.provider == "gemini"
            assert error.model is None
            assert error.__cause__ is not None
        events = [data for name, data in hooks.events if name == "llm:response"]
        assert len(events) == 1
        assert set(events[0]) == {"provider", "model", "status", "duration_ms", "error"}
        assert events[0]["error"] == (str(error) or f"{type(error.__cause__).__name__}: (no message)")
        if case in {"refused", "closed", "dns", "tls", "sdk_timeout", "sdk_no_answer"}:
            expected_message = str(error.__cause__)
            if not streaming and not expected_message:
                expected_message = f"{type(error.__cause__).__name__}: (no message)"
            assert str(error) == expected_message


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["dns", "tls", "sdk_timeout", "unsupported_protocol", "invalid_url", "5xx", "overloaded", "rate_limit", "auth"])
@pytest.mark.parametrize("streaming", [False, True])
async def test_retry_count_and_delays_unchanged(case, streaming, monkeypatch):
    sleeps = AsyncMock()
    monkeypatch.setattr("amplifier_core.utils.retry.asyncio.sleep", sleeps)
    async with failing_provider(case, streaming, max_retries=2, min_retry_delay=0.01, retry_jitter=False) as p:
        hooks = Hooks()
        p.coordinator = SimpleNamespace(hooks=hooks)
        with pytest.raises(Exception):
            await p.complete(request())
    retries = [data for name, data in hooks.events if name == "provider:retry"]
    assert [data["attempt"] for data in retries] == ([] if streaming or case == "auth" else [1, 2])
    assert [call.args[0] for call in sleeps.await_args_list] == ([] if streaming or case == "auth" else [0.01, 0.02])


@pytest.mark.asyncio
@pytest.mark.parametrize("transport_error", [httpx.ReadError, httpx.ReadTimeout])
@pytest.mark.parametrize("with_hooks", [False, True])
async def test_stream_failure_after_chunk_keeps_prior_class(transport_error, with_hooks):
    original = transport_error("peer lost")

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"candidates":[{"content":{"parts":[{"text":"partial"}],"role":"model"}}]}\n\n'
            raise original

    def send(req):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Body(), request=req)

    async with provider("http://127.0.0.1:9", True, transport=httpx.MockTransport(send)) as p:
        if with_hooks:
            p.coordinator = SimpleNamespace(hooks=Hooks())
        with pytest.raises(Exception) as caught:
            await p.complete(request())
        assert caught.value is original


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("case", ["refused", "closed", "module_timeout"])
async def test_optional_aiohttp_local_failures(case, streaming):
    import aiohttp
    mode = "no_answer" if case == "module_timeout" else case
    async with endpoint(mode) as url:
        p = GeminiProvider(api_key="not-a-real-key", config={
            "use_streaming": streaming, "max_retries": 0,
            "max_concurrent_requests": 0, "timeout": 0.1 if case == "module_timeout" else 30,
        })
        p._client = genai.Client(api_key="not-a-real-key", vertexai=False, http_options=types.HttpOptions(
            base_url=url, timeout=None, retry_options=types.HttpRetryOptions(attempts=1),
        ))
        try:
            with pytest.raises(Exception) as caught:
                await p.complete(request())
            expected = errors.LLMTimeoutError if case == "module_timeout" else (
                aiohttp.ClientConnectorError if case == "refused" and streaming else
                aiohttp.ServerDisconnectedError if streaming else errors.LLMError
            )
            assert type(caught.value) is expected
            assert getattr(caught.value, "retryable", True) is True
        finally:
            await p.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("transport_error", [httpx.ReadError, httpx.ReadTimeout])
async def test_failure_reading_response_body_is_not_promoted(streaming, transport_error):
    original = transport_error("response body lost")

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            if not streaming:
                yield b'{"candidates":['
            raise original

    def send(req):
        return httpx.Response(200, stream=Body(), request=req)

    async with provider("http://127.0.0.1:9", streaming, transport=httpx.MockTransport(send)) as p:
        with pytest.raises(Exception) as caught:
            await p.complete(request())
        assert type(caught.value) is (transport_error if streaming else errors.LLMError)
        if streaming:
            assert caught.value is original


@pytest.mark.asyncio
async def test_response_observation_is_task_and_attempt_local():
    from amplifier_module_provider_gemini._network_errors import (
        _received_headers, observe_response, response_received,
    )
    ready, done = asyncio.Event(), asyncio.Event()

    async def received():
        with observe_response():
            await asyncio.create_task(_received_headers(None))
            ready.set()
            await done.wait()
            assert response_received()
        assert not response_received()

    async def not_received():
        await ready.wait()
        with observe_response():
            assert not response_received()
            done.set()

    await asyncio.gather(received(), not_received())