"""Typed pre-answer transport failures, not configuration or HTTP errors."""

import httpx
from amplifier_core.llm_errors import LLMTimeoutError, NetworkError

try:
    import aiohttp  # The Google SDK can select this optional async transport.
except ImportError:
    aiohttp = None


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