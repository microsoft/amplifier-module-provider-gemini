"""Typed pre-answer transport failures, not configuration or HTTP errors."""

from contextlib import contextmanager
from contextvars import ContextVar
import ssl
from weakref import WeakSet

import httpx
from amplifier_core.llm_errors import LLMTimeoutError, NetworkError

_response_state = ContextVar("gemini_response_state", default=None)
_installed = WeakSet()
_CLIENT_TYPES = (httpx.AsyncClient,)
try:
    from google.genai._api_client import AsyncHttpxClient

    _CLIENT_TYPES += (AsyncHttpxClient,)
except (ImportError, AttributeError):
    pass


def _client_module(client):
    if type(client) not in _CLIENT_TYPES:
        return None
    return httpx


async def _received_headers(response):
    state = _response_state.get()
    if state is not None:
        state["received"] = True


def watch_response(client):
    try:
        api = client._api_client
        # Choice B: no aiohttp promotion, including after redirects.
        if api._use_aiohttp():
            return
        http_client = api._async_httpx_client
        if _client_module(http_client) is None:
            return
        hooks = http_client.event_hooks.setdefault("response", [])
        if http_client not in _installed:
            _installed.add(http_client)
            hooks.insert(0, _received_headers)
        state = _response_state.get()
        if state is not None:
            state["client"] = http_client
    except Exception:
        return


def observation_confirmed():
    try:
        state = _response_state.get()
        client = state.get("client") if state is not None else None
        module = _client_module(client)
        if module is None or client not in _installed:
            return False
        hooks = client.event_hooks.get("response", [])
        if not hooks or hooks[0] is not _received_headers:
            return False
        if client.auth is not None or client.event_hooks.get("request"):
            return False
        transports = [client._transport, *client._mounts.values()]
        return all(t is None or (
            type(t) is module.AsyncHTTPTransport and not t._pool._http2
        ) for t in transports)
    except Exception:
        return False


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
    token = _response_state.set({"received": False, "client": None})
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
    # In particular, UnsupportedProtocol and InvalidURL stay on the old path.
    return None