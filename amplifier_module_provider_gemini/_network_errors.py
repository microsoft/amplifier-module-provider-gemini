"""Typed pre-answer transport failures, not configuration or HTTP errors."""

from contextlib import contextmanager
from contextvars import ContextVar

import httpx
from amplifier_core.llm_errors import LLMTimeoutError, NetworkError

try:
    import aiohttp  # The Google SDK can select this optional async transport.
except ImportError:
    aiohttp = None

_response_state = ContextVar("gemini_response_state", default=None)


async def _received_headers(response):
    state = _response_state.get()
    if state is not None:
        state["received"] = True


def watch_response(client):
    http_client = getattr(getattr(client, "_api_client", None), "_async_httpx_client", None)
    if isinstance(http_client, httpx.AsyncClient):
        hooks = http_client.event_hooks.setdefault("response", [])
        if _received_headers not in hooks:
            hooks.append(_received_headers)


@contextmanager
def observe_response():
    # Keep the observation per attempt, including nested wait_for tasks.
    token = _response_state.set({"received": False})
    try:
        yield
    finally:
        _response_state.reset(token)


def response_received():
    state = _response_state.get()
    return state is not None and state["received"]


def transport_error_class(error):
    if isinstance(error, httpx.TimeoutException):
        return LLMTimeoutError
    if isinstance(error, (httpx.NetworkError, httpx.RemoteProtocolError)):
        return NetworkError
    if aiohttp is not None:
        # ServerTimeoutError is also a ClientConnectionError: test it first.
        if isinstance(error, aiohttp.ServerTimeoutError):
            return LLMTimeoutError
        if isinstance(error, aiohttp.ClientConnectionError):
            return NetworkError
    # In particular, UnsupportedProtocol and InvalidURL stay on the old path.
    return None