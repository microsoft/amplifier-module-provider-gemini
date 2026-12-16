"""Bounded retry and TokenCountError classification tests for Gemini countTokens."""

import asyncio
import inspect
import json
from typing import Any

import httpx
import pytest
from amplifier_core import llm_errors as core_llm_errors
from amplifier_core.llm_errors import (
    AccessDeniedError,
    AuthenticationError,
    LLMTimeoutError,
    ProviderUnavailableError,
    RateLimitError,
)

import amplifier_module_provider_gemini as gemini_module
from amplifier_module_provider_gemini import (
    GeminiProvider,
    TokenCountError,
)
from tests.test_native_count import (
    _budget_provider,
    _count_transport,
    _refuse_count,
    _request,
    _unavailable_events,
)

pytestmark = pytest.mark.usefixtures("offline_protocol_catalog")


@pytest.fixture
def delays(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    recorded: list[float] = []

    async def fake_sleep(delay: float) -> None:
        recorded.append(delay)

    monkeypatch.setattr(gemini_module.asyncio, "sleep", fake_sleep)
    return recorded


def test_request_budget_explicitly_accepts_require_measurement_keyword() -> None:
    """Strict loop callers probe inspect.signature for a named require_measurement param."""
    param = inspect.signature(GeminiProvider.request_budget).parameters.get(
        "require_measurement"
    )
    assert param is not None
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is False


def test_count_attempt_timeout_caps_default_and_honors_tighter_config() -> None:
    default_provider = GeminiProvider(api_key="fixture")
    assert default_provider._count_timeout == 600.0
    assert default_provider._count_attempt_timeout() == 30.0

    tight_provider = GeminiProvider(api_key="fixture", config={"timeout": 5})
    assert tight_provider._count_timeout == 5
    assert tight_provider._count_attempt_timeout() == 5.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failures",
    [
        [httpx.ConnectError("reset"), httpx.RemoteProtocolError("eof")],
        [httpx.ReadTimeout("slow")],
        [httpx.Response(503, json={"error": {"message": "unavailable"}})],
        [
            httpx.Response(429, json={"error": {"message": "rate limited"}}),
            httpx.Response(500, json={"error": {"message": "internal"}}),
        ],
    ],
    ids=["transport-errors", "read-timeout", "http-503", "429-then-500"],
)
async def test_transient_count_failures_retry_and_recover(
    monkeypatch: pytest.MonkeyPatch,
    delays: list[float],
    failures: list[Any],
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls <= len(failures):
            outcome = failures[calls - 1]
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome
        return httpx.Response(200, json={"totalTokens": 321})

    _count_transport(monkeypatch, handler)
    provider, coordinator = _budget_provider()

    decision = await provider.request_budget(
        _request(), context_estimate=400, require_measurement=True
    )
    assert decision is not None
    assert decision["measurement"]["input_tokens"] == 321
    assert calls == len(failures) + 1
    assert delays == [float(2**i) for i in range(len(failures))]
    assert _unavailable_events(coordinator) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exc", "expected_category"),
    [
        (httpx.ConnectError("SECRET-connect-detail"), "connection"),
        (httpx.RemoteProtocolError("SECRET-eof-detail"), "connection"),
        (httpx.ReadTimeout("SECRET-read-timeout"), "timeout"),
        (httpx.ConnectTimeout("SECRET-connect-timeout"), "timeout"),
        (TimeoutError("SECRET-asyncio-timeout"), "timeout"),
    ],
    ids=["connect", "remote-protocol", "read-timeout", "connect-timeout", "timeout-error"],
)
async def test_exhausted_transport_failure_raises_classified_token_count_error(
    monkeypatch: pytest.MonkeyPatch,
    delays: list[float],
    exc: BaseException,
    expected_category: str,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise exc

    _count_transport(monkeypatch, handler)
    provider, coordinator = _budget_provider()

    with pytest.raises(TokenCountError) as caught:
        await provider.request_budget(
            _request(), context_estimate=400, require_measurement=True
        )

    err = caught.value
    assert (type(err).__module__, type(err).__name__) == (
        "amplifier_module_provider_gemini",
        "TokenCountError",
    )
    assert err.provider == "gemini"
    assert err.retryable is False
    assert err.context_count_unavailable is True
    assert err.__cause__ is None and err.__context__ is None
    assert err.count_failure == {
        "category": expected_category,
        "retryable": True,
        "attempts": 3,
    }
    assert calls == 3
    assert delays == [1.0, 2.0]

    events = _unavailable_events(coordinator)
    assert len(events) == 1
    assert events[0] == {
        "provider": "gemini",
        "method": "developer.countTokens",
        "reason": "http_error",
        "count_failure": {
            "category": expected_category,
            "retryable": True,
            "attempts": 3,
        },
    }
    assert events[0]["count_failure"] is not err.count_failure
    assert "SECRET" not in str(err) + json.dumps(err.count_failure) + json.dumps(events[0])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "category", "retryable"),
    [
        (408, "timeout", True),
        (429, "rate_limit", True),
        (500, "service", True),
        (503, "service", True),
        (400, "invalid_request", False),
        (401, "authentication", False),
        (403, "permission", False),
        (404, "invalid_request", False),
    ],
)
async def test_http_status_classification_and_retry_budget(
    monkeypatch: pytest.MonkeyPatch,
    delays: list[float],
    status: int,
    category: str,
    retryable: bool,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            status,
            headers={"x-goog-request-id": "req-safe_123"},
            json={"error": {"message": "SECRET-server-body"}},
        )

    _count_transport(monkeypatch, handler)
    provider, coordinator = _budget_provider()

    with pytest.raises(TokenCountError) as caught:
        await provider.request_budget(
            _request(), context_estimate=400, require_measurement=True
        )

    expected_attempts = 3 if retryable else 1
    err = caught.value
    assert calls == expected_attempts
    assert delays == ([1.0, 2.0] if retryable else [])
    assert err.retryable is False
    assert err.context_count_unavailable is retryable
    assert err.count_failure == {
        "category": category,
        "retryable": retryable,
        "httpStatus": status,
        "attempts": expected_attempts,
        "requestId": "req-safe_123",
    }
    events = _unavailable_events(coordinator)
    assert len(events) == 1
    assert events[0]["reason"] == "http_error"
    assert events[0]["http_status"] == status
    assert events[0]["count_failure"] == err.count_failure
    assert events[0]["count_failure"] is not err.count_failure
    assert "SECRET" not in str(err) + json.dumps(err.count_failure) + json.dumps(events[0])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, text="not-json"),
        httpx.Response(200, json={}),
        httpx.Response(200, json={"totalTokens": "bad"}),
        httpx.Response(200, json={"totalTokens": -5}),
        httpx.Response(200, json={"totalTokens": True}),
    ],
    ids=["non-json", "missing", "string", "negative", "bool"],
)
async def test_malformed_response_fails_without_retry_as_invalid_response(
    monkeypatch: pytest.MonkeyPatch,
    delays: list[float],
    response: httpx.Response,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return response

    _count_transport(monkeypatch, handler)
    provider, coordinator = _budget_provider()

    with pytest.raises(TokenCountError) as caught:
        await provider.request_budget(
            _request(), context_estimate=400, require_measurement=True
        )

    assert calls == 1
    assert delays == []
    err = caught.value
    assert err.retryable is False
    assert err.context_count_unavailable is False
    assert err.count_failure == {
        "category": "invalid_response",
        "retryable": False,
        "attempts": 1,
    }
    events = _unavailable_events(coordinator)
    assert len(events) == 1
    assert events[0]["reason"] == "invalid_response"
    assert "http_status" not in events[0]
    assert events[0]["count_failure"] == err.count_failure


@pytest.mark.asyncio
async def test_retry_after_header_honored_within_bound(
    monkeypatch: pytest.MonkeyPatch,
    delays: list[float],
) -> None:
    calls = 0

    def bounded_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"retry-after": "4"}, json={})
        if calls == 2:
            return httpx.Response(429, headers={"retry-after-ms": "1500"}, json={})
        return httpx.Response(200, json={"totalTokens": 77})

    _count_transport(monkeypatch, bounded_handler)
    provider, _ = _budget_provider()
    decision = await provider.request_budget(
        _request(), context_estimate=400, require_measurement=True
    )
    assert decision is not None and decision["measurement"]["input_tokens"] == 77
    assert delays == [4.0, 2.0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "header_value",
    ["60", "Wed, 21 Oct 2026 07:28:00 GMT"],
    ids=["excessive-seconds", "http-date"],
)
async def test_retry_after_header_stops_retries_when_excessive_or_unparseable(
    monkeypatch: pytest.MonkeyPatch,
    delays: list[float],
    header_value: str,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(429, headers={"retry-after": header_value}, json={})

    _count_transport(monkeypatch, handler)
    provider, _ = _budget_provider()
    with pytest.raises(TokenCountError) as caught:
        await provider.request_budget(
            _request(), context_estimate=400, require_measurement=True
        )
    assert calls == 1
    assert delays == []
    assert caught.value.count_failure == {
        "category": "rate_limit",
        "retryable": True,
        "httpStatus": 429,
        "attempts": 1,
    }


@pytest.mark.asyncio
async def test_optional_caller_returns_none_after_retries_and_emits_count_failure(
    monkeypatch: pytest.MonkeyPatch,
    delays: list[float],
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ConnectError("transient disconnect")

    _count_transport(monkeypatch, handler)
    provider, coordinator = _budget_provider()

    result = await provider.request_budget(_request(), context_estimate=400)
    assert result is None
    assert calls == 3
    assert delays == [1.0, 2.0]
    events = _unavailable_events(coordinator)
    assert len(events) == 1
    assert events[0]["reason"] == "http_error"
    assert events[0]["count_failure"] == {
        "category": "connection",
        "retryable": True,
        "attempts": 3,
    }


@pytest.mark.asyncio
async def test_preflight_failures_raise_classified_token_count_error_when_strict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _refuse_count(monkeypatch, "preflight failure must not reach countTokens")

    keyless, coordinator = _budget_provider()
    keyless._api_key = None
    with pytest.raises(TokenCountError) as caught:
        await keyless.request_budget(
            _request(), context_estimate=400, require_measurement=True
        )
    assert caught.value.count_failure == {"category": "authentication", "retryable": False}
    assert caught.value.context_count_unavailable is False
    assert _unavailable_events(coordinator) == [
        {
            "provider": "gemini",
            "method": "developer.countTokens",
            "reason": "unsupported_route",
        }
    ]

    bad_model, coordinator2 = _budget_provider()
    with pytest.raises(TokenCountError) as caught2:
        await bad_model.request_budget(
            _request(),
            context_estimate=400,
            model="gemini-9.9-unverified",
            require_measurement=True,
        )
    assert caught2.value.count_failure == {"category": "invalid_request", "retryable": False}
    assert _unavailable_events(coordinator2) == [
        {
            "provider": "gemini",
            "method": "developer.countTokens",
            "reason": "unsupported_model",
        }
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("catalog_error", "expected_category", "expected_retryable", "expected_status"),
    [
        (LLMTimeoutError("slow", provider="gemini", retryable=True), "timeout", True, None),
        (RateLimitError("429", provider="gemini", status_code=429, retryable=True), "rate_limit", True, 429),
        (AuthenticationError("401", provider="gemini", status_code=401, retryable=False), "authentication", False, 401),
        (AccessDeniedError("403", provider="gemini", status_code=403, retryable=False), "permission", False, 403),
        (ProviderUnavailableError("cdn-403", provider="gemini", status_code=403, retryable=True), "service", True, 403),
        (ProviderUnavailableError("503", provider="gemini", status_code=503, retryable=True), "service", True, 503),
    ],
)
async def test_catalog_failure_classification_when_strict(
    monkeypatch: pytest.MonkeyPatch,
    catalog_error: Exception,
    expected_category: str,
    expected_retryable: bool,
    expected_status: int | None,
) -> None:
    _refuse_count(monkeypatch, "catalog failure must not reach countTokens")
    provider, coordinator = _budget_provider()

    async def fail_catalog() -> dict[str, dict[str, Any]]:
        raise catalog_error

    monkeypatch.setattr(provider, "_model_catalog", fail_catalog)

    with pytest.raises(TokenCountError) as caught:
        await provider.request_budget(
            _request(), context_estimate=400, require_measurement=True
        )

    expected: dict[str, Any] = {
        "category": expected_category,
        "retryable": expected_retryable,
    }
    if expected_status is not None:
        expected["httpStatus"] = expected_status
    assert caught.value.count_failure == expected
    assert caught.value.context_count_unavailable is expected_retryable
    assert _unavailable_events(coordinator) == [
        {
            "provider": "gemini",
            "method": "developer.countTokens",
            "reason": "model_metadata_unavailable",
        }
    ]


@pytest.mark.asyncio
async def test_catalog_network_error_classifies_as_connection_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    network_error_cls = getattr(core_llm_errors, "NetworkError", None)
    if network_error_cls is None:
        pytest.skip("amplifier-core build predates NetworkError")
    _refuse_count(monkeypatch, "catalog failure must not reach countTokens")
    provider, _ = _budget_provider()

    async def fail_catalog() -> dict[str, dict[str, Any]]:
        raise network_error_cls("offline", provider="gemini", retryable=True)

    monkeypatch.setattr(provider, "_model_catalog", fail_catalog)

    with pytest.raises(TokenCountError) as caught:
        await provider.request_budget(
            _request(), context_estimate=400, require_measurement=True
        )
    assert caught.value.count_failure == {"category": "connection", "retryable": True}
    assert caught.value.context_count_unavailable is True


@pytest.mark.asyncio
async def test_media_revocation_during_count_retry_backoff_is_not_retried_or_masked(
    monkeypatch: pytest.MonkeyPatch,
    delays: list[float],
) -> None:
    class _MediaRevoked(RuntimeError):
        pass

    guard_calls = 0
    http_calls = 0

    def guard(stage: str) -> None:
        nonlocal guard_calls
        guard_calls += 1
        # Call 1: request_budget entry; Call 2: attempt 1; Call 3: attempt 2 (revoked!)
        if guard_calls >= 3:
            raise _MediaRevoked("revoked during backoff")

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        raise httpx.ConnectError("transient")

    _count_transport(monkeypatch, handler)
    provider, coordinator = _budget_provider()
    monkeypatch.setattr(provider, "_media_attempt_guard", lambda request, options: guard)

    with pytest.raises(_MediaRevoked):
        await provider.request_budget(
            _request(), context_estimate=400, require_measurement=True
        )

    assert http_calls == 1
    assert delays == [1.0]
    assert _unavailable_events(coordinator) == []


@pytest.mark.asyncio
async def test_cancellation_during_count_retry_backoff_propagates_without_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeping = asyncio.Event()
    release = asyncio.Event()

    async def blocking_sleep(delay: float) -> None:
        sleeping.set()
        await release.wait()

    monkeypatch.setattr(gemini_module.asyncio, "sleep", blocking_sleep)
    _count_transport(
        monkeypatch, lambda request: (_ for _ in ()).throw(httpx.ConnectError("drop"))
    )
    provider, coordinator = _budget_provider()

    task = asyncio.create_task(
        provider.request_budget(
            _request(), context_estimate=400, require_measurement=True
        )
    )
    await asyncio.wait_for(sleeping.wait(), timeout=1.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert _unavailable_events(coordinator) == []


@pytest.mark.asyncio
async def test_unsafe_request_id_header_is_dropped_from_count_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            headers={"x-request-id": "https://secret@example.com/bad"},
            json={"error": {"message": "bad"}},
        )

    _count_transport(monkeypatch, handler)
    provider, coordinator = _budget_provider()

    with pytest.raises(TokenCountError) as caught:
        await provider.request_budget(
            _request(), context_estimate=400, require_measurement=True
        )
    assert caught.value.count_failure == {
        "category": "invalid_request",
        "retryable": False,
        "httpStatus": 400,
        "attempts": 1,
    }
    events = _unavailable_events(coordinator)
    assert len(events) == 1
    assert "requestId" not in events[0]["count_failure"]
    assert "secret@example.com" not in json.dumps(events[0])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exc", "expected_category", "expected_reason"),
    [
        (httpx.DecodingError("SECRET-bad-gzip"), "invalid_response", "invalid_response"),
        (httpx.LocalProtocolError("SECRET-bad-header"), "invalid_request", "http_error"),
        (httpx.UnsupportedProtocol("SECRET-scheme"), "invalid_request", "http_error"),
        (httpx.TooManyRedirects("SECRET-loop"), "invalid_request", "http_error"),
    ],
    ids=["decoding", "local-protocol", "unsupported-protocol", "redirects"],
)
async def test_non_transient_httpx_errors_fail_immediately_without_retry(
    monkeypatch: pytest.MonkeyPatch,
    delays: list[float],
    exc: BaseException,
    expected_category: str,
    expected_reason: str,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise exc

    _count_transport(monkeypatch, handler)
    provider, coordinator = _budget_provider()

    with pytest.raises(TokenCountError) as caught:
        await provider.request_budget(
            _request(), context_estimate=400, require_measurement=True
        )

    err = caught.value
    assert calls == 1
    assert delays == []
    assert err.retryable is False
    assert err.context_count_unavailable is False
    assert err.count_failure == {
        "category": expected_category,
        "retryable": False,
        "attempts": 1,
    }
    events = _unavailable_events(coordinator)
    assert len(events) == 1
    assert events[0]["reason"] == expected_reason
    assert events[0]["count_failure"] == err.count_failure
    assert "SECRET" not in str(err) + json.dumps(err.count_failure) + json.dumps(events[0])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "expected_category", "expected_retryable", "expected_attempts"),
    [
        (
            {
                "error": {
                    "code": 429,
                    "message": "SECRET-billing-disabled",
                    "status": "RESOURCE_EXHAUSTED",
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                            "reason": "BILLING_DISABLED",
                        }
                    ],
                }
            },
            "quota",
            False,
            1,
        ),
        (
            {
                "error": {
                    "code": 429,
                    "message": "SECRET-daily-quota",
                    "status": "RESOURCE_EXHAUSTED",
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                            "violations": [
                                {
                                    "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"
                                }
                            ],
                        }
                    ],
                }
            },
            "quota",
            False,
            1,
        ),
        (
            {
                "error": {
                    "code": 429,
                    "message": "SECRET-per-minute",
                    "status": "RESOURCE_EXHAUSTED",
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                            "violations": [
                                {
                                    "quotaId": "GenerateRequestsPerMinutePerProjectPerModel"
                                }
                            ],
                        }
                    ],
                }
            },
            "rate_limit",
            True,
            3,
        ),
        (
            {
                "error": {
                    "code": 429,
                    "message": "SECRET-free-tier-rpm",
                    "status": "RESOURCE_EXHAUSTED",
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                            "violations": [
                                {
                                    "quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"
                                }
                            ],
                        }
                    ],
                }
            },
            "rate_limit",
            True,
            3,
        ),
        (
            {
                "error": {
                    "code": 429,
                    "message": "SECRET-free-tier-tpm",
                    "status": "RESOURCE_EXHAUSTED",
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                            "violations": [
                                {
                                    "quotaId": "GenerateContentInputTokensPerModelPerMinute-FreeTier"
                                }
                            ],
                        }
                    ],
                }
            },
            "rate_limit",
            True,
            3,
        ),
    ],
    ids=[
        "billing-disabled",
        "daily-free-tier",
        "per-minute-rate-limit",
        "free-tier-per-minute-rpm",
        "free-tier-per-minute-tpm",
    ],
)
async def test_429_distinguishes_confirmed_hard_quota_from_transient_rate_limit(
    monkeypatch: pytest.MonkeyPatch,
    delays: list[float],
    body: dict[str, Any],
    expected_category: str,
    expected_retryable: bool,
    expected_attempts: int,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(429, json=body)

    _count_transport(monkeypatch, handler)
    provider, coordinator = _budget_provider()

    with pytest.raises(TokenCountError) as caught:
        await provider.request_budget(
            _request(), context_estimate=400, require_measurement=True
        )

    err = caught.value
    assert calls == expected_attempts
    assert delays == ([1.0, 2.0] if expected_retryable else [])
    assert err.retryable is False
    assert err.context_count_unavailable is expected_retryable
    assert err.count_failure == {
        "category": expected_category,
        "retryable": expected_retryable,
        "httpStatus": 429,
        "attempts": expected_attempts,
    }
    events = _unavailable_events(coordinator)
    assert len(events) == 1
    assert "SECRET" not in str(err) + json.dumps(err.count_failure) + json.dumps(events[0])


@pytest.mark.asyncio
async def test_catalog_quota_exceeded_error_classifies_as_quota(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    quota_cls = getattr(core_llm_errors, "QuotaExceededError", None)
    if quota_cls is None:
        pytest.skip("amplifier-core build predates QuotaExceededError")
    _refuse_count(monkeypatch, "catalog failure must not reach countTokens")
    provider, _ = _budget_provider()

    async def fail_catalog() -> dict[str, dict[str, Any]]:
        raise quota_cls("exhausted", provider="gemini", status_code=429, retryable=False)

    monkeypatch.setattr(provider, "_model_catalog", fail_catalog)

    with pytest.raises(TokenCountError) as caught:
        await provider.request_budget(
            _request(), context_estimate=400, require_measurement=True
        )
    assert caught.value.count_failure == {
        "category": "quota",
        "retryable": False,
        "httpStatus": 429,
    }
    assert caught.value.context_count_unavailable is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "guard_exc",
    [ValueError("guard-value-error"), TimeoutError("guard-timeout")],
    ids=["value-error", "timeout-error"],
)
async def test_media_guard_exceptions_are_never_caught_or_retried_as_count_failures(
    monkeypatch: pytest.MonkeyPatch,
    delays: list[float],
    guard_exc: Exception,
) -> None:
    guard_calls = 0
    http_calls = 0

    def guard(stage: str) -> None:
        nonlocal guard_calls
        guard_calls += 1
        if guard_calls >= 3:
            raise guard_exc

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        raise httpx.ConnectError("transient")

    _count_transport(monkeypatch, handler)
    provider, coordinator = _budget_provider()
    monkeypatch.setattr(provider, "_media_attempt_guard", lambda request, options: guard)

    with pytest.raises(type(guard_exc)):
        await provider.request_budget(
            _request(), context_estimate=400, require_measurement=True
        )

    assert http_calls == 1
    assert delays == [1.0]
    assert _unavailable_events(coordinator) == []


@pytest.mark.asyncio
async def test_retryable_then_terminal_stops_at_terminal_attempt(
    monkeypatch: pytest.MonkeyPatch,
    delays: list[float],
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, json={})
        return httpx.Response(400, json={})

    _count_transport(monkeypatch, handler)
    provider, _ = _budget_provider()

    with pytest.raises(TokenCountError) as caught:
        await provider.request_budget(
            _request(), context_estimate=400, require_measurement=True
        )
    assert calls == 2
    assert delays == [1.0]
    assert caught.value.count_failure == {
        "category": "invalid_request",
        "retryable": False,
        "httpStatus": 400,
        "attempts": 2,
    }


@pytest.mark.asyncio
async def test_retry_after_ms_takes_precedence_over_retry_after(
    monkeypatch: pytest.MonkeyPatch,
    delays: list[float],
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                429, headers={"retry-after-ms": "2500", "retry-after": "60"}, json={}
            )
        return httpx.Response(200, json={"totalTokens": 55})

    _count_transport(monkeypatch, handler)
    provider, _ = _budget_provider()
    decision = await provider.request_budget(
        _request(), context_estimate=400, require_measurement=True
    )
    assert decision is not None and decision["measurement"]["input_tokens"] == 55
    assert delays == [2.5]


@pytest.mark.asyncio
async def test_real_asyncio_timeout_expires_stalled_count_transport(
    monkeypatch: pytest.MonkeyPatch,
    delays: list[float],
) -> None:
    calls = 0
    real_client = httpx.AsyncClient

    async def stalled_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        await asyncio.Event().wait()
        return httpx.Response(200, json={"totalTokens": 1})

    def client_factory(*, timeout: float) -> httpx.AsyncClient:
        return real_client(
            timeout=timeout, transport=httpx.MockTransport(stalled_handler)
        )

    monkeypatch.setattr(httpx, "AsyncClient", client_factory)
    provider, coordinator = _budget_provider()
    provider._count_timeout = 0.02

    with pytest.raises(TokenCountError) as caught:
        await provider.request_budget(
            _request(), context_estimate=400, require_measurement=True
        )
    assert calls == 3
    assert delays == [1.0, 2.0]
    assert caught.value.count_failure == {
        "category": "timeout",
        "retryable": True,
        "attempts": 3,
    }
    assert caught.value.context_count_unavailable is True
    assert len(_unavailable_events(coordinator)) == 1


@pytest.mark.asyncio
async def test_cancellation_during_active_post_propagates_without_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    in_flight = asyncio.Event()
    real_client = httpx.AsyncClient

    async def hanging_handler(request: httpx.Request) -> httpx.Response:
        in_flight.set()
        await asyncio.Event().wait()
        return httpx.Response(200, json={"totalTokens": 1})

    def client_factory(*, timeout: float) -> httpx.AsyncClient:
        return real_client(
            timeout=timeout, transport=httpx.MockTransport(hanging_handler)
        )

    monkeypatch.setattr(httpx, "AsyncClient", client_factory)
    provider, coordinator = _budget_provider()

    task = asyncio.create_task(
        provider.request_budget(
            _request(), context_estimate=400, require_measurement=True
        )
    )
    await asyncio.wait_for(in_flight.wait(), timeout=1.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert _unavailable_events(coordinator) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("require_measurement", [False, True], ids=["optional", "strict"])
async def test_httpx_client_init_value_error_stays_sanitized_without_retry(
    monkeypatch: pytest.MonkeyPatch,
    delays: list[float],
    require_measurement: bool,
) -> None:
    calls = 0

    def broken_client_factory(*, timeout: float) -> httpx.AsyncClient:
        nonlocal calls
        calls += 1
        raise ValueError("SECRET-unsupported-proxy-scheme://user:pass@proxy")

    monkeypatch.setattr(httpx, "AsyncClient", broken_client_factory)
    provider, coordinator = _budget_provider()

    if require_measurement:
        with pytest.raises(TokenCountError) as caught:
            await provider.request_budget(
                _request(), context_estimate=400, require_measurement=True
            )
        err = caught.value
        assert err.retryable is False
        assert err.context_count_unavailable is False
        assert err.__cause__ is None and err.__context__ is None
        assert err.count_failure == {
            "category": "invalid_request",
            "retryable": False,
            "attempts": 1,
        }
        assert "SECRET" not in str(err) + json.dumps(err.count_failure)
    else:
        assert (
            await provider.request_budget(
                _request(), context_estimate=400, require_measurement=False
            )
            is None
        )

    assert calls == 1
    assert delays == []
    events = _unavailable_events(coordinator)
    assert len(events) == 1
    assert events[0] == {
        "provider": "gemini",
        "method": "developer.countTokens",
        "reason": "http_error",
        "count_failure": {
            "category": "invalid_request",
            "retryable": False,
            "attempts": 1,
        },
    }
    assert "SECRET" not in json.dumps(events[0])


@pytest.mark.asyncio
async def test_httpx_proxy_error_retries_as_connection(
    monkeypatch: pytest.MonkeyPatch,
    delays: list[float],
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ProxyError("SECRET-proxy-connect-failed")

    _count_transport(monkeypatch, handler)
    provider, coordinator = _budget_provider()

    with pytest.raises(TokenCountError) as caught:
        await provider.request_budget(
            _request(), context_estimate=400, require_measurement=True
        )
    assert calls == 3
    assert delays == [1.0, 2.0]
    assert caught.value.count_failure == {
        "category": "connection",
        "retryable": True,
        "attempts": 3,
    }
    assert caught.value.context_count_unavailable is True
    assert "SECRET" not in json.dumps(_unavailable_events(coordinator))
