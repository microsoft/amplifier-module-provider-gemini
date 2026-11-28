"""Typed pre-answer transport failures, not configuration or HTTP errors."""

from contextlib import contextmanager
from contextvars import ContextVar
import ssl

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
    api = getattr(client, "_api_client", None)
    # Google may keep an unused HTTPX client while dispatching with aiohttp.
    uses_aiohttp = getattr(api, "_use_aiohttp", None)
    if not callable(uses_aiohttp):
        return
    if uses_aiohttp():
        state = _response_state.get()
        options = getattr(api, "_http_options", None)
        if state is not None and options is not None and options.aiohttp_client is None:
            # This proves the SDK selected its own aiohttp connection path,
            # NOT that response reads are observable. Only connector-specific
            # failures may use this fact; caller-supplied sessions are unknown.
            state["aiohttp_selected"] = True
        return
    http_client = getattr(api, "_async_httpx_client", None)
    if isinstance(http_client, httpx.AsyncClient):
        hooks = http_client.event_hooks.setdefault("response", [])
        hooks[:] = [_received_headers, *(h for h in hooks if h is not _received_headers)]
        state = _response_state.get()
        if state is not None:
            state["client"] = http_client


def observation_confirmed():
    state = _response_state.get()
    client = state.get("client") if state is not None else None
    if not isinstance(client, httpx.AsyncClient):
        return False
    hooks = client.event_hooks.get("response", [])
    if not hooks or hooks[0] is not _received_headers:
        return False
    for method in ("send", "_send_handling_auth", "_send_handling_redirects", "_send_single_request"):
        if getattr(getattr(client, method, None), "__func__", None) is not getattr(httpx.AsyncClient, method):
            return False
    transports = [client._transport, *client._mounts.values()]
    return all(t is None or (
        type(t) is httpx.AsyncHTTPTransport and not getattr(t._pool, "_http2", True)
    ) for t in transports)


def certificate_failure(error):
    seen = set()
    pending = [error]
    while pending:
        error = pending.pop()
        if error is None or id(error) in seen:
            continue
        seen.add(id(error))
        if isinstance(error, ssl.SSLCertVerificationError):
            return True
        pending.extend((error.__cause__, error.__context__))
    return False


@contextmanager
def observe_response():
    # Keep the observation per attempt, including nested wait_for tasks.
    token = _response_state.set({"received": False, "client": None, "aiohttp_selected": False})
    try:
        yield
    finally:
        _response_state.reset(token)


def response_received():
    state = _response_state.get()
    return state is not None and state["received"]


def transport_error_class(error):
    if certificate_failure(error) or response_received():
        return None
    if observation_confirmed():
        if isinstance(error, httpx.TimeoutException):
            return LLMTimeoutError
        if isinstance(error, (httpx.NetworkError, httpx.RemoteProtocolError)):
            return NetworkError
    state = _response_state.get()
    if aiohttp is not None and state is not None and state.get("aiohttp_selected"):
        # No aiohttp response observer: only exceptions specific to connection
        # establishment prove that no response arrived. Read/disconnect/general
        # ServerTimeoutError are unknown and keep their old class.
        if isinstance(error, aiohttp.ConnectionTimeoutError):
            return LLMTimeoutError
        if isinstance(error, aiohttp.ClientConnectorError) and not isinstance(error, aiohttp.ClientProxyConnectionError):
            return NetworkError
    # In particular, UnsupportedProtocol and InvalidURL stay on the old path.
    return None