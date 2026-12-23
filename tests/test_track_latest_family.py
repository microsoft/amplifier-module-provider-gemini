"""Tests for Track-latest family glob resolution and family_tracks metadata."""

from __future__ import annotations

import asyncio
from collections import deque
import json
from typing import Any

import httpx
import pytest
import pytest_asyncio
from google import genai
from google.genai import types
from amplifier_core.llm_errors import (
    ContextLengthError,
    InvalidRequestError,
    LLMError,
)
from amplifier_core.message_models import ChatRequest, Message

from amplifier_module_provider_gemini import (
    GeminiProvider,
    TokenCountError,
    mount,
)
from amplifier_module_provider_gemini._model_listing import (
    chat_eligible_model_ids,
    is_chat_eligible_record,
    is_model_pattern,
    resolve_model_pattern,
)
from tests.test_session_media import _image, _text, rig  # noqa: F401


def _request(text: str = "hello", **kwargs: Any) -> ChatRequest:
    return ChatRequest(messages=[Message(role="user", content=text)], **kwargs)


def _model_record(
    name: str,
    *,
    input_limit: int = 1_048_576,
    output_limit: int = 65_536,
    methods: list[str] | None = None,
    omit_methods: bool = False,
    **extra: Any,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "name": name,
        "inputTokenLimit": input_limit,
        "outputTokenLimit": output_limit,
        **extra,
    }
    if not omit_methods:
        record["supportedGenerationMethods"] = (
            methods
            if methods is not None
            else ["generateContent", "streamGenerateContent", "countTokens"]
        )
    return record


def _generate_payload(text: str = "ok") -> dict[str, Any]:
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": text}]},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 12,
            "candidatesTokenCount": 4,
            "totalTokenCount": 16,
        },
    }


class _FakeHooks:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def emit(self, event: str, data: dict[str, Any]) -> None:
        self.events.append((event, data))


class _MountCoordinator:
    def __init__(self) -> None:
        self.hooks = _FakeHooks()
        self.mounted: dict[str, dict[str, Any]] = {}
        self.contributors: list[tuple[str, str, Any]] = []

    async def mount(self, kind: str, component: Any, *, name: str) -> None:
        self.mounted.setdefault(kind, {})[name] = component

    def register_contributor(self, channel: str, name: str, callback: Any) -> None:
        self.contributors.append((channel, name, callback))


class _MockGeminiWire:
    """Offline HTTP transport for real google-genai + countTokens endpoints."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, vertex: bool = False) -> None:
        monkeypatch.setattr("os.environ", {})
        self.vertex = vertex
        self.model_requests: list[httpx.Request] = []
        self.generate_requests: list[tuple[str, dict[str, Any]]] = []
        self.count_requests: list[tuple[str, dict[str, Any]]] = []
        self.model_responses: deque[Any] = deque()
        self.generate_responses: deque[Any] = deque()
        self.count_responses: deque[Any] = deque()
        self._model_hook: Any = None
        self._real_async_client = httpx.AsyncClient
        self._transport = httpx.MockTransport(self._handle)
        self._sdk_http = self._real_async_client(
            transport=self._transport, trust_env=False
        )
        self._sync_http = httpx.Client(
            transport=httpx.MockTransport(self._forbid_sync), trust_env=False
        )

        real_sdk = genai.Client

        def _make_sdk(*args: Any, http_options: Any = None, **kwargs: Any) -> Any:
            if http_options is None:
                http_options = types.HttpOptions()
            opts = http_options.model_copy(
                update={
                    "httpx_client": self._sync_http,
                    "httpx_async_client": self._sdk_http,
                    "retry_options": types.HttpRetryOptions(attempts=1),
                }
            )
            if self.vertex:
                kwargs["vertexai"] = True
                opts = opts.model_copy(update={"api_version": "v1"})
            return real_sdk(*args, http_options=opts, **kwargs)

        def _make_httpx_async(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
            return self._real_async_client(
                *args,
                **{
                    **kwargs,
                    "transport": httpx.MockTransport(self._handle),
                    "trust_env": False,
                },
            )

        async def _no_aiohttp(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("No real network transport allowed in offline tests")

        monkeypatch.setattr(genai, "Client", _make_sdk)
        monkeypatch.setattr(httpx, "AsyncClient", _make_httpx_async)
        monkeypatch.setattr("aiohttp.ClientSession._request", _no_aiohttp)

    @staticmethod
    def _forbid_sync(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"Unexpected sync HTTP request: {request.method} {request.url}")

    @staticmethod
    def _coerce(item: Any) -> httpx.Response:
        if isinstance(item, Exception):
            raise item
        if isinstance(item, httpx.Response):
            return item
        return httpx.Response(200, json=item)

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        assert "*" not in path, f"Raw glob wildcard leaked to URL path: {path}"
        if request.method == "GET" and (
            path.endswith("/models") or path.endswith("/publishers/google/models")
        ):
            self.model_requests.append(request)
            if self._model_hook is not None:
                await self._model_hook(request)
            assert self.model_responses, f"Unexpected GET {path} with no queued response"
            return self._coerce(self.model_responses.popleft())
        if request.method == "POST" and path.endswith(":countTokens"):
            body = json.loads(request.content.decode("utf-8"))
            self.count_requests.append((path, body))
            assert self.count_responses, f"Unexpected POST {path} with no queued response"
            return self._coerce(self.count_responses.popleft())
        if request.method == "POST" and (
            path.endswith(":generateContent") or path.endswith(":streamGenerateContent")
        ):
            body = json.loads(request.content.decode("utf-8"))
            self.generate_requests.append((path, body))
            if self.generate_responses:
                return self._coerce(self.generate_responses.popleft())
            return httpx.Response(200, json=_generate_payload())
        raise AssertionError(f"Unexpected HTTP request: {request.method} {request.url}")

    async def aclose(self) -> None:
        await self._sdk_http.aclose()
        self._sync_http.close()


@pytest_asyncio.fixture
async def gemini_wire(monkeypatch: pytest.MonkeyPatch):
    wire = _MockGeminiWire(monkeypatch)
    try:
        yield wire
    finally:
        await wire.aclose()


# ---------------------------------------------------------------------------
# 1. Pure helpers: is_model_pattern, chat eligibility, resolve_model_pattern
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model_id", "expected"),
    [
        ("gemini-*-flash", True),
        ("gemini-*-flash-lite", True),
        ("gemini-*-neon", True),
        ("gemini-*-pro", True),
        ("gemini-3.?-flash", True),
        ("gemini-[34].*-flash", True),
        ("publishers/google/models/gemini-*-neon", True),
        ("gemini-3.8-flash", False),
        ("gemini-4-neon", False),
        ("publishers/google/models/gemini-3.8-flash", False),
        ("", False),
    ],
)
def test_is_model_pattern(model_id: str, expected: bool) -> None:
    assert is_model_pattern(model_id) is expected


@pytest.mark.parametrize(
    ("pattern", "candidates", "expected"),
    [
        # Numeric major.minor version ordering (3.10 > 3.9, 4 > 3.8)
        (
            "gemini-*-flash",
            ["gemini-3.8-flash", "gemini-3.9-flash", "gemini-3.10-flash", "gemini-2.5-flash"],
            "gemini-3.10-flash",
        ),
        (
            "gemini-*-neon",
            ["gemini-4-neon", "gemini-4.5-neon", "gemini-5-neon"],
            "gemini-5-neon",
        ),
        # Stable outranks preview/exp at the same version
        (
            "gemini-*-flash",
            ["gemini-3.8-flash-preview", "gemini-3.8-flash-exp", "gemini-3.8-flash"],
            "gemini-3.8-flash",
        ),
        (
            "gemini-*-neon",
            ["gemini-4-neon-preview", "gemini-4-neon"],
            "gemini-4-neon",
        ),
        # Higher numeric version outranks lower-version stable (rule 1 > rule 2)
        (
            "gemini-*-pro",
            ["gemini-2.5-pro", "gemini-3.1-pro-preview"],
            "gemini-3.1-pro-preview",
        ),
        (
            "gemini-*-flash",
            ["gemini-3.8-flash", "gemini-3.9-flash-preview"],
            "gemini-3.9-flash-preview",
        ),
        # Undated alias outranks dated and numbered stamps of same version & stability
        (
            "gemini-*-flash",
            ["gemini-3.8-flash-2026-10-01", "gemini-3.8-flash-001", "gemini-3.8-flash"],
            "gemini-3.8-flash",
        ),
        (
            "gemini-*-flash",
            ["gemini-3.8-flash-preview-09-2026", "gemini-3.8-flash-preview"],
            "gemini-3.8-flash-preview",
        ),
        (
            "gemini-*-neon",
            ["gemini-4-neon-2026-12-01", "gemini-4-neon"],
            "gemini-4-neon",
        ),
        # Highest stamp wins when only stamped variants exist
        (
            "gemini-*-flash",
            ["gemini-3.8-flash-2026-09-30", "gemini-3.8-flash-2026-10-01"],
            "gemini-3.8-flash-2026-10-01",
        ),
        (
            "gemini-*-pro",
            ["gemini-4-pro-preview-12-2026", "gemini-4-pro-preview-01-2027"],
            "gemini-4-pro-preview-01-2027",
        ),
        (
            "gemini-*-pro",
            ["gemini-2.5-pro-exp-03-25", "gemini-2.5-pro-exp-05-20"],
            "gemini-2.5-pro-exp-05-20",
        ),
        (
            "gemini-*-flash",
            ["gemini-3.8-flash-001", "gemini-3.8-flash-002"],
            "gemini-3.8-flash-002",
        ),
        # Flash excludes flash-lite (including preview/dated flash-lite variants)
        (
            "gemini-*-flash",
            [
                "gemini-3.5-flash-lite",
                "gemini-3.1-flash-lite-preview",
                "gemini-4-flash-lite-2026-12-01",
                "gemini-3.8-flash",
            ],
            "gemini-3.8-flash",
        ),
        (
            "gemini-*-flash",
            ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite-preview"],
            None,
        ),
        # Flash-Lite matches flash-lite variants and ignores regular flash
        (
            "gemini-*-flash-lite",
            ["gemini-3.8-flash", "gemini-2.5-flash-lite", "gemini-3.5-flash-lite"],
            "gemini-3.5-flash-lite",
        ),
        (
            "gemini-*-flash-lite",
            ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite-preview"],
            "gemini-3.1-flash-lite-preview",
        ),
        # Vertex AI publishers/google/models/ prefix matched transparently & preserved
        (
            "gemini-*-neon",
            [
                "publishers/google/models/gemini-4-neon-preview",
                "publishers/google/models/gemini-4-neon",
            ],
            "publishers/google/models/gemini-4-neon",
        ),
        (
            "gemini-*-pro",
            [
                "publishers/google/models/gemini-2.5-pro",
                "publishers/google/models/gemini-3.1-pro-preview",
            ],
            "publishers/google/models/gemini-3.1-pro-preview",
        ),
        (
            "publishers/google/models/gemini-*-flash",
            [
                "gemini-3.9-flash",
                "publishers/google/models/gemini-3.8-flash",
            ],
            "publishers/google/models/gemini-3.8-flash",
        ),
        # Media / non-chat models are always excluded
        (
            "gemini-*-*",
            [
                "gemini-3-pro-image-preview",
                "gemini-3.1-flash-image-preview",
                "gemini-4-neon-image",
                "gemini-3.5-flash-lite-preview-tts",
                "gemini-2.5-flash-native-audio-preview",
                "gemini-4-video",
                "gemini-4-embedding",
                "imagen-3.0-generate-001",
                "veo-3",
                "gemini-3.8-flash",
            ],
            "gemini-3.8-flash",
        ),
        (
            "gemini-*-image*",
            ["gemini-3-pro-image-preview", "gemini-2.5-flash-image"],
            None,
        ),
        # ? and [] wildcards work
        (
            "gemini-3.?-flash",
            ["gemini-3.7-flash", "gemini-3.8-flash", "gemini-3.10-flash"],
            "gemini-3.8-flash",
        ),
        (
            "gemini-[23].*-pro",
            ["gemini-2.5-pro", "gemini-3.1-pro-preview", "gemini-4-pro"],
            "gemini-3.1-pro-preview",
        ),
        # Mid-string -preview- tokens (e.g. -preview-customtools) rank below stable
        (
            "gemini-*-pro*",
            ["gemini-3.1-pro-preview-customtools", "gemini-3.1-pro"],
            "gemini-3.1-pro",
        ),
        (
            "gemini-*-pro*",
            ["gemini-3.1-pro-preview-customtools", "gemini-3.1-pro-001"],
            "gemini-3.1-pro-001",
        ),
        (
            "gemini-*-pro*",
            ["gemini-3.1-pro-preview-customtools", "gemini-3.1-pro-2026-05-01"],
            "gemini-3.1-pro-2026-05-01",
        ),
        (
            "gemini-*-pro*",
            ["gemini-3.1-pro-preview-customtools", "gemini-3.1-pro-preview"],
            "gemini-3.1-pro-preview",
        ),
        (
            "gemini-*-pro",
            ["gemini-3.1-pro-preview-customtools"],
            None,
        ),
        # Case-insensitive matching preserves original candidate casing
        (
            "GEMINI-*-FLASH",
            ["Gemini-3.8-Flash"],
            "Gemini-3.8-Flash",
        ),
        # Pattern strings inside candidates are ignored; empty/unmatched return None
        ("gemini-*-flash", ["gemini-*-flash"], None),
        ("gemini-*-nonexistent", ["gemini-3.8-flash", "gemini-4-neon"], None),
        ("", ["gemini-3.8-flash"], None),
    ],
)
def test_resolve_model_pattern_ranking_and_filtering(
    pattern: str, candidates: list[str], expected: str | None
) -> None:
    assert resolve_model_pattern(pattern, candidates) == expected
    assert resolve_model_pattern(pattern, list(reversed(candidates))) == expected


def test_chat_eligible_record_filtering() -> None:
    records = [
        {"id": "gemini-4-neon", "generation_methods": ["generateContent"]},
        {"id": "gemini-4-hydrogen", "generation_methods": ["streamGenerateContent"]},
        {"id": "gemini-4-argon", "generation_methods": ["countTokens"]},
        {"id": "gemini-3.8-flash", "generation_methods": ["embedContent"]},
        {"id": "gemini-3.5-flash-lite", "generation_methods": []},
        {"id": "gemini-4-neon-image", "generation_methods": ["generateContent"]},
        {"id": "gemini-3.5-flash-lite-preview-tts", "generation_methods": ["generateContent"]},
        {"id": "gemini-2.5-flash-native-audio-preview", "generation_methods": ["generateContent"]},
        {"id": "text-embedding-004"},
        {"id": "veo-3"},
        {"id": "imagen-3"},
        # Vertex records often omit generation_methods: accept recognized chat
        # families only, never arbitrary unknown non-media publisher models.
        {"id": "publishers/google/models/gemini-4-carbon"},
        {"id": "publishers/google/models/gemini-4-argon"},
        {"id": "publishers/google/models/gemini-3.5-flash-lite"},
        {"id": "publishers/google/models/gemini-3-pro-image-preview"},
        {"id": "publishers/google/models/gemini-4-unknown"},
        {"id": "publishers/google/models/gemma-3-27b-it"},
        {"id": "publishers/google/models/text-bison-001"},
        {"id": "custom-publisher-model"},
    ]
    assert is_chat_eligible_record(records[0]) is True
    assert is_chat_eligible_record(records[2]) is False
    assert is_chat_eligible_record(records[5]) is False
    assert is_chat_eligible_record({"id": "publishers/google/models/gemini-4-unknown"}) is False
    assert is_chat_eligible_record({"id": "publishers/google/models/gemma-3-27b-it"}) is False
    assert is_chat_eligible_record({"id": "publishers/google/models/text-bison-001"}) is False
    assert is_chat_eligible_record({"id": "custom-publisher-model"}) is False
    assert chat_eligible_model_ids(records) == (
        "gemini-4-neon",
        "gemini-4-hydrogen",
        "publishers/google/models/gemini-4-carbon",
        "publishers/google/models/gemini-4-argon",
        "publishers/google/models/gemini-3.5-flash-lite",
    )


# ---------------------------------------------------------------------------
# 2. get_model_list_info()["family_tracks"]: static vs live transitions
# ---------------------------------------------------------------------------


def test_get_model_list_info_static_family_tracks_before_discovery() -> None:
    provider = GeminiProvider(api_key=None)
    info = provider.get_model_list_info()
    assert provider._client is None
    assert info["family_tracks"] == [
        {
            "id": "gemini-*-neon",
            "family": "neon",
            "display_name": "Latest Neon",
            "resolved_model": "gemini-4-neon",
            "source": "static",
        },
        {
            "id": "gemini-*-hydrogen",
            "family": "hydrogen",
            "display_name": "Latest Hydrogen",
            "resolved_model": "gemini-4-hydrogen",
            "source": "static",
        },
        {
            "id": "gemini-*-carbon",
            "family": "carbon",
            "display_name": "Latest Carbon",
            "resolved_model": "gemini-4-carbon",
            "source": "static",
        },
        {
            "id": "gemini-*-argon",
            "family": "argon",
            "display_name": "Latest Argon",
            "resolved_model": "gemini-4-argon",
            "source": "static",
        },
        {
            "id": "gemini-*-flash",
            "family": "flash",
            "display_name": "Latest Flash",
            "resolved_model": "gemini-3.8-flash",
            "source": "static",
        },
        {
            "id": "gemini-*-flash-lite",
            "family": "flash-lite",
            "display_name": "Latest Flash-Lite",
            "resolved_model": "gemini-3.5-flash-lite",
            "source": "static",
        },
    ]
    # Unmatched static track (pro) must be omitted, never emitted with None/empty
    assert all(
        isinstance(t["resolved_model"], str) and t["resolved_model"]
        for t in info["family_tracks"]
    )
    assert "gemini-*-pro" not in {t["id"] for t in info["family_tracks"]}

    # Returned list/dicts are fresh copies (mutation cannot poison provider state)
    info["family_tracks"][0]["resolved_model"] = "mutated"
    info["family_tracks"].clear()
    assert len(provider.get_model_list_info()["family_tracks"]) == 6
    assert (
        provider.get_model_list_info()["family_tracks"][0]["resolved_model"]
        == "gemini-4-neon"
    )


@pytest.mark.asyncio
async def test_family_tracks_transitions_to_live_and_ignores_user_list_filters(
    gemini_wire: _MockGeminiWire,
) -> None:
    gemini_wire.model_responses.append(
        {
            "models": [
                _model_record("models/gemini-4.5-neon"),
                _model_record("models/gemini-3.9-flash"),
                _model_record("models/gemini-3.9-flash-preview"),
                _model_record("models/gemini-2.5-pro"),
                _model_record("models/gemini-3.1-pro-preview"),
                # Media & non-chat models must be excluded from family_tracks
                _model_record("models/gemini-4-hydrogen-image"),
                _model_record("models/gemini-4-carbon", methods=["countTokens"]),
                _model_record("models/gemini-3.5-flash-lite-preview-tts"),
            ]
        }
    )
    provider = GeminiProvider(api_key="fixture-key", config={"max_retries": 0})
    try:
        # Narrow user filter must still only affect list_models() return value
        listed = await provider.list_models(filters={"include": ["gemini-2.5-pro"]})
        assert [m.id for m in listed] == ["gemini-2.5-pro"]

        tracks = provider.get_model_list_info()["family_tracks"]
        assert tracks == [
            {
                "id": "gemini-*-neon",
                "family": "neon",
                "display_name": "Latest Neon",
                "resolved_model": "gemini-4.5-neon",
                "source": "live",
            },
            {
                "id": "gemini-*-flash",
                "family": "flash",
                "display_name": "Latest Flash",
                "resolved_model": "gemini-3.9-flash",
                "source": "live",
            },
            {
                "id": "gemini-*-pro",
                "family": "pro",
                "display_name": "Latest Pro",
                "resolved_model": "gemini-3.1-pro-preview",
                "source": "live",
            },
        ]
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_failed_list_models_clears_stale_live_family_tracks(
    gemini_wire: _MockGeminiWire,
) -> None:
    gemini_wire.model_responses.append(
        {"models": [_model_record("models/gemini-5-neon"), _model_record("models/gemini-3.1-pro-preview")]}
    )
    gemini_wire.model_responses.append(
        httpx.Response(503, json={"error": {"message": "service unavailable"}})
    )
    provider = GeminiProvider(
        api_key="fixture-key", config={"max_retries": 0, "retry_jitter": False}
    )
    try:
        await provider.list_models()
        live_tracks = {t["id"]: t for t in provider.get_model_list_info()["family_tracks"]}
        assert live_tracks["gemini-*-neon"]["resolved_model"] == "gemini-5-neon"
        assert live_tracks["gemini-*-neon"]["source"] == "live"
        assert live_tracks["gemini-*-pro"]["resolved_model"] == "gemini-3.1-pro-preview"

        with pytest.raises(LLMError):
            await provider.list_models()

        # Stale live tracks must not linger after a failed refresh
        after_tracks = {t["id"]: t for t in provider.get_model_list_info()["family_tracks"]}
        assert after_tracks["gemini-*-neon"]["resolved_model"] == "gemini-4-neon"
        assert after_tracks["gemini-*-neon"]["source"] == "static"
        assert "gemini-*-pro" not in after_tracks
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_empty_live_discovery_omits_all_family_tracks_without_static_fabrication(
    gemini_wire: _MockGeminiWire,
) -> None:
    gemini_wire.model_responses.append({"models": []})
    provider = GeminiProvider(api_key="fixture-key", config={"max_retries": 0})
    try:
        assert await provider.list_models() == []
        assert provider.get_model_list_info()["family_tracks"] == []
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_vertex_live_discovery_preserves_prefix_in_family_tracks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wire = _MockGeminiWire(monkeypatch, vertex=True)
    wire.model_responses.append(
        {
            "publisherModels": [
                _model_record(
                    "publishers/google/models/gemini-4-neon", omit_methods=True
                ),
                _model_record(
                    "publishers/google/models/gemini-3.8-flash", omit_methods=True
                ),
                _model_record(
                    "publishers/google/models/gemini-3-pro-image-preview",
                    omit_methods=True,
                ),
            ]
        }
    )
    provider = GeminiProvider(api_key="fixture-key", config={"max_retries": 0})
    try:
        await provider.list_models(filters={})
        tracks = {t["id"]: t for t in provider.get_model_list_info()["family_tracks"]}
        assert tracks["gemini-*-neon"] == {
            "id": "gemini-*-neon",
            "family": "neon",
            "display_name": "Latest Neon",
            "resolved_model": "publishers/google/models/gemini-4-neon",
            "source": "live",
        }
        assert tracks["gemini-*-flash"] == {
            "id": "gemini-*-flash",
            "family": "flash",
            "display_name": "Latest Flash",
            "resolved_model": "publishers/google/models/gemini-3.8-flash",
            "source": "live",
        }
        assert "gemini-*-pro" not in tracks
    finally:
        await provider.close()
        await wire.aclose()


# ---------------------------------------------------------------------------
# 3. mount() pinning and zero-network concrete guarantee
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mount_pins_glob_default_from_live_discovery_and_reuses_catalog(
    gemini_wire: _MockGeminiWire,
) -> None:
    gemini_wire.model_responses.append(
        {
            "models": [
                _model_record(
                    "models/gemini-3.9-flash", input_limit=250_000, output_limit=32_000
                ),
                _model_record("models/gemini-3.8-flash"),
            ]
        }
    )
    coordinator = _MountCoordinator()
    cleanup = await mount(
        coordinator,  # type: ignore[arg-type]
        config={
            "api_key": "fixture-key",
            "default_model": "gemini-*-flash",
            "use_streaming": False,
            "max_retries": 0,
        },
    )
    assert cleanup is not None
    try:
        provider: GeminiProvider = coordinator.mounted["providers"]["gemini"]
        assert provider.default_model == "gemini-3.9-flash"
        assert len(gemini_wire.model_requests) == 1

        info = provider.get_info()
        assert info.defaults["model"] == "gemini-3.9-flash"
        assert info.defaults["context_window"] == 250_000
        assert info.defaults["max_output_tokens"] == 32_000

        # First complete() must reuse the already-fetched catalog without another GET
        await provider.complete(_request())
        assert len(gemini_wire.model_requests) == 1
        assert len(gemini_wire.generate_requests) == 1
        assert gemini_wire.generate_requests[0][0].endswith(
            "/models/gemini-3.9-flash:generateContent"
        )
    finally:
        await cleanup()


@pytest.mark.asyncio
async def test_mount_outage_does_not_pin_static_fallback_and_recovers_on_first_chat(
    gemini_wire: _MockGeminiWire,
) -> None:
    gemini_wire.model_responses.append(
        httpx.Response(503, json={"error": {"message": "temporary outage"}})
    )
    gemini_wire.model_responses.append(
        {
            "models": [
                _model_record("models/gemini-3.8-flash"),
                _model_record("models/gemini-4.2-flash"),
            ]
        }
    )
    coordinator = _MountCoordinator()
    cleanup = await mount(
        coordinator,  # type: ignore[arg-type]
        config={
            "api_key": "fixture-key",
            "default_model": "gemini-*-flash",
            "use_streaming": False,
            "max_retries": 3,
        },
    )
    assert cleanup is not None
    try:
        provider: GeminiProvider = coordinator.mounted["providers"]["gemini"]
        # Best-effort mount discovery uses 0 retries (1 GET total) and does NOT
        # permanently pin the stale static fallback.
        assert len(gemini_wire.model_requests) == 1
        assert provider.default_model == "gemini-*-flash"
        assert provider._resolved_model_patterns == {}
        assert provider.get_info().defaults["model"] == "gemini-3.8-flash"
        assert provider.get_model_list_info()["family_tracks"][0]["source"] == "static"
        # Mount failure must NOT poison _model_metadata_error for later requests
        assert provider._model_metadata is None
        assert provider._model_metadata_error is None

        # First real chat discovers the live catalog and resolves/pins gemini-4.2-flash
        await provider.complete(_request("hello after outage"))
        assert len(gemini_wire.model_requests) == 2
        assert len(gemini_wire.generate_requests) == 1
        assert gemini_wire.generate_requests[0][0].endswith(
            "/models/gemini-4.2-flash:generateContent"
        )
        assert provider._resolved_model_patterns == {"gemini-*-flash": "gemini-4.2-flash"}
        assert provider.get_info().defaults["model"] == "gemini-4.2-flash"

        # Subsequent turns stay pinned without another discovery call
        await provider.complete(_request("turn 2"))
        assert len(gemini_wire.model_requests) == 2
        assert gemini_wire.generate_requests[1][0].endswith(
            "/models/gemini-4.2-flash:generateContent"
        )
    finally:
        await cleanup()


@pytest.mark.asyncio
async def test_mount_with_concrete_default_model_makes_zero_network_calls(
    gemini_wire: _MockGeminiWire,
) -> None:
    coordinator = _MountCoordinator()
    cleanup = await mount(
        coordinator,  # type: ignore[arg-type]
        config={
            "api_key": "fixture-key",
            "default_model": "gemini-3.8-flash",
            "use_streaming": False,
        },
    )
    assert cleanup is not None
    try:
        provider: GeminiProvider = coordinator.mounted["providers"]["gemini"]
        assert provider.default_model == "gemini-3.8-flash"
        assert provider._client is None
        assert provider._model_metadata is None
        assert gemini_wire.model_requests == []
        assert gemini_wire.generate_requests == []
    finally:
        await cleanup()


@pytest.mark.asyncio
async def test_mount_with_unmatched_pattern_fails_closed_on_complete(
    gemini_wire: _MockGeminiWire,
) -> None:
    gemini_wire.model_responses.append(
        {"models": [_model_record("models/gemini-3.8-flash")]}
    )
    coordinator = _MountCoordinator()
    cleanup = await mount(
        coordinator,  # type: ignore[arg-type]
        config={
            "api_key": "fixture-key",
            "default_model": "gemini-*-nonexistent",
            "use_streaming": False,
            "max_retries": 0,
        },
    )
    assert cleanup is not None
    try:
        provider: GeminiProvider = coordinator.mounted["providers"]["gemini"]
        assert provider.default_model == "gemini-*-nonexistent"
        assert "request_budget" not in provider.get_info().capabilities

        with pytest.raises(InvalidRequestError) as exc_info:
            await provider.complete(_request())
        assert exc_info.value.retryable is False
        assert exc_info.value.status_code == 400
        assert exc_info.value.provider == "gemini"
        assert gemini_wire.generate_requests == []
    finally:
        await cleanup()


# ---------------------------------------------------------------------------
# 4. Lazy resolution on complete(), session pinning, coalescing, fail-closed
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_lazy_resolution_on_complete_pins_model_for_session_lifetime(
    gemini_wire: _MockGeminiWire,
) -> None:
    gemini_wire.model_responses.append(
        {
            "models": [
                _model_record("models/gemini-3.9-flash", input_limit=500_000, output_limit=16_000),
                _model_record("models/gemini-4-neon", input_limit=1_000_000, output_limit=65_536),
            ]
        }
    )
    # Later list_models() advertises a newer Flash release
    gemini_wire.model_responses.append(
        {
            "models": [
                _model_record("models/gemini-3.10-flash"),
                _model_record("models/gemini-3.9-flash"),
                _model_record("models/gemini-4-neon"),
            ]
        }
    )
    provider = GeminiProvider(
        api_key="fixture-key",
        config={
            "default_model": "gemini-*-flash",
            "use_streaming": False,
            "max_retries": 0,
        },
    )
    try:
        await provider.complete(_request("turn 1"))
        assert len(gemini_wire.model_requests) == 1
        assert gemini_wire.generate_requests[0][0].endswith(
            "/models/gemini-3.9-flash:generateContent"
        )
        assert gemini_wire.generate_requests[0][1]["generationConfig"]["maxOutputTokens"] == 16_000

        # Per-call glob override reuses live discovery with zero extra GET calls
        await provider.complete(_request("turn 2"), model="gemini-*-neon")
        assert len(gemini_wire.model_requests) == 1
        assert gemini_wire.generate_requests[1][0].endswith(
            "/models/gemini-4-neon:generateContent"
        )

        # Explicit list_models() refreshes family_tracks to 3.10...
        await provider.list_models()
        tracks = {t["id"]: t for t in provider.get_model_list_info()["family_tracks"]}
        assert tracks["gemini-*-flash"]["resolved_model"] == "gemini-3.10-flash"

        # ...but already-pinned session pattern stays on 3.9 for conversation stability!
        await provider.complete(_request("turn 3"))
        assert gemini_wire.generate_requests[2][0].endswith(
            "/models/gemini-3.9-flash:generateContent"
        )
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_concurrent_first_complete_calls_coalesce_to_one_discovery(
    gemini_wire: _MockGeminiWire,
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def _slow_discovery(_request: httpx.Request) -> None:
        started.set()
        await release.wait()

    gemini_wire._model_hook = _slow_discovery
    gemini_wire.model_responses.append(
        {"models": [_model_record("models/gemini-3.9-flash")]}
    )
    provider = GeminiProvider(
        api_key="fixture-key",
        config={
            "default_model": "gemini-*-flash",
            "use_streaming": False,
            "max_retries": 0,
        },
    )
    try:
        tasks = [
            asyncio.create_task(provider.complete(_request(f"req-{i}")))
            for i in range(4)
        ]
        await asyncio.wait_for(started.wait(), timeout=2.0)
        release.set()
        await asyncio.gather(*tasks)

        assert len(gemini_wire.model_requests) == 1
        assert len(gemini_wire.generate_requests) == 4
        assert all(
            path.endswith("/models/gemini-3.9-flash:generateContent")
            for path, _ in gemini_wire.generate_requests
        )
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_cancelled_first_pattern_discovery_allows_subsequent_retry(
    gemini_wire: _MockGeminiWire,
) -> None:
    started = asyncio.Event()
    block = asyncio.Event()

    async def _hook(_request: httpx.Request) -> None:
        started.set()
        await block.wait()

    gemini_wire._model_hook = _hook
    gemini_wire.model_responses.append(
        {"models": [_model_record("models/gemini-3.9-flash")]}
    )
    gemini_wire.model_responses.append(
        {"models": [_model_record("models/gemini-3.9-flash")]}
    )
    provider = GeminiProvider(
        api_key="fixture-key", config={"default_model": "gemini-*-flash", "max_retries": 0}
    )
    try:
        first = asyncio.create_task(
            provider._resolve_model_pattern_async("gemini-*-flash")
        )
        await asyncio.wait_for(started.wait(), timeout=2.0)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first

        # Cancellation must not permanently mark discovery as attempted
        gemini_wire._model_hook = None
        resolved = await provider._resolve_model_pattern_async("gemini-*-flash")
        assert resolved == "gemini-3.9-flash"
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_fail_closed_when_live_catalog_lacks_requested_family(
    gemini_wire: _MockGeminiWire,
) -> None:
    # Live discovery returns ONLY flash — neon is absent even though it's in static catalog!
    gemini_wire.model_responses.append(
        {"models": [_model_record("models/gemini-3.8-flash")]}
    )
    provider = GeminiProvider(
        api_key="fixture-key",
        config={"default_model": "gemini-3.8-flash", "use_streaming": False, "max_retries": 0},
    )
    try:
        with pytest.raises(InvalidRequestError) as exc_info:
            await provider.complete(_request(), model="gemini-*-neon")
        assert exc_info.value.retryable is False
        assert exc_info.value.status_code == 400
        assert exc_info.value.provider == "gemini"
        assert exc_info.value.model == "gemini-*-neon"
        assert gemini_wire.generate_requests == []
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_concrete_model_ids_never_rewritten_and_zero_extra_discovery(
    gemini_wire: _MockGeminiWire,
) -> None:
    gemini_wire.model_responses.append(
        {
            "models": [
                _model_record("models/gemini-3.7-flash"),
                _model_record("models/gemini-3.9-flash"),
            ]
        }
    )
    provider = GeminiProvider(
        api_key="fixture-key",
        config={
            "default_model": "gemini-3.7-flash",
            "use_streaming": False,
            "max_retries": 0,
        },
    )
    try:
        assert provider.get_info().defaults["model"] == "gemini-3.7-flash"
        await provider.complete(_request())
        await provider.complete(_request(), model="gemini-3.7-flash")
        assert len(gemini_wire.model_requests) == 1
        assert [path for path, _ in gemini_wire.generate_requests] == [
            "/v1beta/models/gemini-3.7-flash:generateContent",
            "/v1beta/models/gemini-3.7-flash:generateContent",
        ]
    finally:
        await provider.close()


# ---------------------------------------------------------------------------
# 5. request_budget(), sync helpers, overflow recovery, close()
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_request_budget_resolves_pattern_and_applies_neon_shared_window(
    gemini_wire: _MockGeminiWire,
) -> None:
    gemini_wire.model_responses.append(
        {
            "models": [
                _model_record(
                    "models/gemini-4-neon", input_limit=10_000, output_limit=2_000
                )
            ]
        }
    )
    gemini_wire.count_responses.append({"totalTokens": 300})
    coordinator = _MountCoordinator()
    provider = GeminiProvider(
        api_key="fixture-key",
        config={"default_model": "gemini-*-neon", "max_retries": 0},
        coordinator=coordinator,  # type: ignore[arg-type]
    )
    try:
        budget = await provider.request_budget(_request(), context_estimate=500)
        assert budget is not None
        # gemini-4-neon reserves max_output_tokens from its shared window
        assert budget["max_output_tokens"] == 2_000
        assert budget["input_limit_tokens"] == 8_000
        assert budget["measurement"]["input_tokens"] == 300
        assert len(gemini_wire.model_requests) == 1
        assert len(gemini_wire.count_requests) == 1
        assert gemini_wire.count_requests[0][0] == "/v1beta/models/gemini-4-neon:countTokens"
        assert (
            gemini_wire.count_requests[0][1]["generateContentRequest"]["model"]
            == "models/gemini-4-neon"
        )
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_request_budget_fails_closed_for_unmatched_pattern(
    gemini_wire: _MockGeminiWire,
) -> None:
    gemini_wire.model_responses.append(
        {"models": [_model_record("models/gemini-3.8-flash")]}
    )
    coordinator = _MountCoordinator()
    provider = GeminiProvider(
        api_key="fixture-key",
        config={"default_model": "gemini-*-unknown", "max_retries": 0},
        coordinator=coordinator,  # type: ignore[arg-type]
    )
    try:
        assert await provider.request_budget(_request(), context_estimate=400) is None
        assert gemini_wire.count_requests == []
        with pytest.raises(TokenCountError) as exc_info:
            await provider.request_budget(
                _request(), context_estimate=400, require_measurement=True
            )
        assert exc_info.value.count_failure["category"] == "invalid_request"
        assert exc_info.value.count_failure["retryable"] is False
        assert gemini_wire.count_requests == []
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_request_budget_vertex_route_refuses_pattern_before_discovery(
    gemini_wire: _MockGeminiWire, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    provider = GeminiProvider(
        api_key="fixture-key",
        config={"default_model": "gemini-*-flash", "max_retries": 0},
    )
    try:
        assert await provider.request_budget(_request(), context_estimate=400) is None
        assert gemini_wire.model_requests == []
        assert gemini_wire.count_requests == []
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_sync_lookup_surfaces_resolve_patterns_without_network(
    gemini_wire: _MockGeminiWire,
) -> None:
    gemini_wire.model_responses.append(
        {
            "models": [
                _model_record(
                    "models/gemini-4-neon", input_limit=99_999, output_limit=4_321
                ),
            ]
        }
    )
    provider = GeminiProvider(
        api_key="fixture-key",
        config={"default_model": "gemini-*-neon", "max_retries": 0},
    )
    try:
        # Cold sync lookups never hit the network
        assert provider.get_info().defaults["model"] == "gemini-4-neon"
        assert provider._client is None
        assert gemini_wire.model_requests == []

        # Media support resolves pattern synchronously
        media_support = provider.get_media_request_support_for_request(
            request=_request(), model="gemini-*-neon"
        )
        assert media_support["positions"] == [{"message_index": 0, "role": "user"}]

        # Unmatched pattern fails closed synchronously in _build_request_plan()
        with pytest.raises(InvalidRequestError) as exc_info:
            provider._build_request_plan(_request(), model="gemini-*-nonexistent")
        assert exc_info.value.retryable is False

        # After live discovery, _model_limits / _count_limits / get_info resolve via live ID
        await provider.list_models()
        limits = provider._model_limits("gemini-*-neon")
        assert limits is not None
        assert (limits.context_window, limits.max_output_tokens) == (99_999, 4_321)
        assert provider._count_limits("gemini-*-neon") == limits
        assert provider.get_info().defaults["context_window"] == 99_999
        assert provider.get_info().defaults["max_output_tokens"] == 4_321
        assert provider._model_limits("gemini-*-nonexistent") is None
        assert provider._count_limits("gemini-*-nonexistent") is None
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_context_overflow_recovery_works_with_pattern_options(
    gemini_wire: _MockGeminiWire,
) -> None:
    gemini_wire.model_responses.append(
        {
            "models": [
                _model_record(
                    "models/gemini-3.8-flash", input_limit=100_000, output_limit=8_000
                )
            ]
        }
    )
    gemini_wire.generate_responses.append(
        httpx.Response(
            400,
            json={
                "error": {
                    "code": 400,
                    "message": "The input token count (120000) exceeds the maximum number of tokens allowed (100000).",
                    "status": "INVALID_ARGUMENT",
                }
            },
        )
    )
    provider = GeminiProvider(
        api_key="fixture-key",
        config={"default_model": "gemini-3.8-flash", "use_streaming": False, "max_retries": 0},
    )
    try:
        req = _request("oversized")
        opts = {"model": "gemini-*-flash"}
        with pytest.raises(ContextLengthError) as exc_info:
            await provider.complete(req, request_options=opts)

        recovery = provider.recover_context_overflow(
            req,
            exc_info.value,
            context_estimate=120_000,
            request_options=opts,
        )
        assert recovery is not None
        assert recovery["input_limit_tokens"] == 100_000
        assert recovery["context_token_budget"] < 120_000
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_close_resets_live_discovery_snapshot(
    gemini_wire: _MockGeminiWire,
) -> None:
    gemini_wire.model_responses.append(
        {"models": [_model_record("models/gemini-5-neon")]}
    )
    provider = GeminiProvider(api_key="fixture-key", config={"max_retries": 0})
    await provider.list_models()
    assert provider.get_model_list_info()["family_tracks"] == [
        {
            "id": "gemini-*-neon",
            "family": "neon",
            "display_name": "Latest Neon",
            "resolved_model": "gemini-5-neon",
            "source": "live",
        }
    ]
    await provider.close()
    after = {t["id"]: t for t in provider.get_model_list_info()["family_tracks"]}
    assert after["gemini-*-neon"]["source"] == "static"
    assert after["gemini-*-neon"]["resolved_model"] == "gemini-4-neon"


# ---------------------------------------------------------------------------
# 6. Regression tests: session media, empty catalog, streaming, Vertex
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.usefixtures("offline_protocol_catalog")
@pytest.mark.parametrize("mode", ["explicit_option", "unpinned_default"])
async def test_session_media_request_budget_with_glob_preserves_witness(
    rig,  # noqa: F811
    mode: str,
) -> None:
    request = _text(marked=True)
    request.messages[-1].content.append(_image())
    if mode == "explicit_option":
        opts = {"model": "gemini-*-flash"}
        rig.cap.prepare(request, opts)
        budget = await rig.provider.request_budget(
            request, context_estimate=100, request_options=opts
        )
        assert opts == {"model": "gemini-*-flash"}
    else:
        rig.provider.default_model = "gemini-*-flash"
        rig.cap.prepare(request)
        budget = await rig.provider.request_budget(request, context_estimate=100)
    assert budget is not None
    assert budget["measurement"]["input_tokens"] == 12
    assert rig.cap.calls == ["count", "count"]
    assert len(rig.sent) == 1
    assert rig.sent[0]["generateContentRequest"]["model"] == "models/gemini-3.8-flash"


@pytest.mark.asyncio
async def test_vertex_unknown_publisher_model_without_methods_excluded_from_live_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wire = _MockGeminiWire(monkeypatch, vertex=True)
    wire.model_responses.append(
        {
            "publisherModels": [
                _model_record(
                    "publishers/google/models/gemini-4-neon", omit_methods=True
                ),
                _model_record(
                    "publishers/google/models/gemini-9-unknown-widget",
                    omit_methods=True,
                ),
                _model_record(
                    "publishers/google/models/text-bison-001", omit_methods=True
                ),
            ]
        }
    )
    provider = GeminiProvider(
        api_key="fixture-key",
        config={"default_model": "gemini-*-neon", "use_streaming": False, "max_retries": 0},
    )
    try:
        # Unfiltered list_models() still preserves raw publisher records
        unfiltered = await provider.list_models(filters={})
        assert {m.id for m in unfiltered} == {
            "publishers/google/models/gemini-4-neon",
            "publishers/google/models/gemini-9-unknown-widget",
            "publishers/google/models/text-bison-001",
        }
        # Chat-eligible live snapshot excludes unknown models lacking generation_methods
        assert provider._discovered_chat_models == (
            "publishers/google/models/gemini-4-neon",
        )
        with pytest.raises(InvalidRequestError) as exc_info:
            await provider.complete(_request(), model="gemini-*-unknown-widget")
        assert exc_info.value.retryable is False
        assert exc_info.value.status_code == 400
        assert wire.generate_requests == []
    finally:
        await provider.close()
        await wire.aclose()


@pytest.mark.asyncio
async def test_empty_live_catalog_fails_closed_in_complete_and_request_budget(
    gemini_wire: _MockGeminiWire,
) -> None:
    gemini_wire.model_responses.append({"models": []})
    coordinator = _MountCoordinator()
    provider = GeminiProvider(
        api_key="fixture-key",
        config={
            "default_model": "gemini-*-flash",
            "use_streaming": False,
            "max_retries": 0,
        },
        coordinator=coordinator,  # type: ignore[arg-type]
    )
    try:
        with pytest.raises(InvalidRequestError) as exc_info:
            await provider.complete(_request())
        assert exc_info.value.retryable is False
        assert exc_info.value.status_code == 400
        assert exc_info.value.provider == "gemini"
        assert exc_info.value.model == "gemini-*-flash"
        assert gemini_wire.generate_requests == []

        assert await provider.request_budget(_request(), context_estimate=400) is None
        assert gemini_wire.count_requests == []

        with pytest.raises(TokenCountError) as budget_exc:
            await provider.request_budget(
                _request(), context_estimate=400, require_measurement=True
            )
        assert budget_exc.value.count_failure["category"] == "invalid_request"
        assert budget_exc.value.count_failure["retryable"] is False
        assert gemini_wire.count_requests == []
        assert len(gemini_wire.model_requests) == 1
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_streaming_complete_resolves_glob_pattern(
    gemini_wire: _MockGeminiWire,
) -> None:
    gemini_wire.model_responses.append(
        {"models": [_model_record("models/gemini-3.9-flash")]}
    )
    sse_body = (
        f"data: {json.dumps(_generate_payload('streamed ok'))}\n\n"
    )
    gemini_wire.generate_responses.append(
        httpx.Response(
            200,
            text=sse_body,
            headers={"content-type": "text/event-stream"},
        )
    )
    provider = GeminiProvider(
        api_key="fixture-key",
        config={
            "default_model": "gemini-*-flash",
            "use_streaming": True,
            "max_retries": 0,
        },
    )
    try:
        response = await provider.complete(_request("stream please"))
        assert response.content[0].text == "streamed ok"
        assert len(gemini_wire.model_requests) == 1
        assert len(gemini_wire.generate_requests) == 1
        assert gemini_wire.generate_requests[0][0].endswith(
            "/models/gemini-3.9-flash:streamGenerateContent"
        )
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_vertex_complete_resolves_glob_pattern_and_preserves_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wire = _MockGeminiWire(monkeypatch, vertex=True)
    wire.model_responses.append(
        {
            "publisherModels": [
                _model_record(
                    "publishers/google/models/gemini-4-neon", omit_methods=True
                ),
            ]
        }
    )
    provider = GeminiProvider(
        api_key="fixture-key",
        config={
            "default_model": "gemini-*-neon",
            "use_streaming": False,
            "max_retries": 0,
        },
    )
    try:
        response = await provider.complete(_request("hello vertex"))
        assert response.content[0].text == "ok"
        assert len(wire.model_requests) == 1
        assert len(wire.generate_requests) == 1
        assert wire.generate_requests[0][0].endswith(
            "/publishers/google/models/gemini-4-neon:generateContent"
        )
    finally:
        await provider.close()
        await wire.aclose()
