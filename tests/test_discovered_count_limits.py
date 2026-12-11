"""New model budgets use authentic discovery at an offline HTTP boundary."""

import asyncio
import json
import os

import httpx
import pytest
import pytest_asyncio
from google import genai
from amplifier_core.message_models import ChatRequest, Message

from amplifier_module_provider_gemini import GeminiProvider
from tests.test_native_count import _RecordingCoordinator, _unavailable_events


# Not a supported real model: exercise discovery independently of exact
# documented entries such as Neon, whose shared window takes precedence.
MODEL = "gemini-99-synthetic-discovery-fixture"


def descriptor(**changes):
    # Synthetic limits deliberately differ from the old uniform fallback.
    return {
        "name": "models/" + MODEL,
        "inputTokenLimit": 3210,
        "outputTokenLimit": 123,
        "supportedGenerationMethods": ["generateContent", "countTokens"],
        **changes,
    }


@pytest_asyncio.fixture
async def catalog(monkeypatch):
    monkeypatch.setattr(os, "environ", {})
    sent = []
    replies = [{"models": [descriptor()]}]

    async def receive(request):
        sent.append(request)
        assert request.url.host == "generativelanguage.googleapis.com"
        assert request.headers["x-goog-api-key"] == "fixture-key"
        if request.method == "GET":
            assert request.url.path == "/v1beta/models"
            reply = replies.pop(0)
            if isinstance(reply, asyncio.Event):
                reply.set()
                await asyncio.Future()
            return httpx.Response(200, json=reply)
        assert request.method == "POST"
        assert request.url.path in {
            f"/v1beta/models/{MODEL}:countTokens",
            "/v1beta/models/gemini-4-neon:countTokens",
        }
        return httpx.Response(200, json={"totalTokens": 100})

    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(receive)
    sdk_http = real_client(transport=transport, trust_env=False)

    def no_sync_request(request):
        raise AssertionError("Discovery and counting must use the async transport")

    sync_http = httpx.Client(transport=httpx.MockTransport(no_sync_request), trust_env=False)
    real_sdk = genai.Client

    def sdk(*args, http_options, **kwargs):
        options = http_options.model_copy(update={
            "httpx_client": sync_http, "httpx_async_client": sdk_http,
        })
        return real_sdk(*args, http_options=options, **kwargs)

    monkeypatch.setattr(genai, "Client", sdk)

    async def no_aiohttp(*args, **kwargs):
        raise AssertionError("No network transport is allowed in this fixture")

    monkeypatch.setattr("aiohttp.ClientSession._request", no_aiohttp)

    def client(*args, **kwargs):
        return real_client(*args, **{
            **kwargs, "transport": httpx.MockTransport(receive), "trust_env": False,
        })

    monkeypatch.setattr(httpx, "AsyncClient", client)
    provider = GeminiProvider(api_key="fixture-key", config={
        "default_model": MODEL, "max_retries": 0,
    }, coordinator=_RecordingCoordinator())
    try:
        yield provider, sent, replies
    finally:
        await provider.close()
        await sdk_http.aclose()
        sync_http.close()


def request():
    return ChatRequest(messages=[Message(role="user", content="Synthetic count input")])


@pytest.mark.asyncio
async def test_new_model_uses_discovered_limits_for_count_and_same_generation_plan(catalog):
    provider, sent, _ = catalog
    assert "request_budget" not in provider.get_info().capabilities
    result = await provider.request_budget(request(), context_estimate=400)
    assert result is not None
    assert result["input_limit_tokens"] == 3210
    assert result["max_output_tokens"] == 123
    # Discovery supplies a raw input limit, not evidence of a shared window.
    assert provider._count_limits(MODEL).shared_context_window is False
    assert result["measurement"]["input_tokens"] == 100
    assert [call.method for call in sent] == ["GET", "POST"]
    counted = json.loads(sent[1].content)["generateContentRequest"]
    assert counted["model"] == "models/" + MODEL
    assert counted["generationConfig"]["maxOutputTokens"] == 123
    assert provider._build_request_plan(request()).config.max_output_tokens == 123
    assert "request_budget" in provider.get_info().capabilities
    assert provider.get_info().defaults["context_window"] == 3210
    assert provider.default_model == MODEL
    assert _unavailable_events(provider.coordinator) == []
    other = GeminiProvider(api_key="another-fixture-key", config={"default_model": MODEL})
    assert "request_budget" not in other.get_info().capabilities
    # Counting reuses this provider's discovery without another inventory call.
    assert await provider.request_budget(request(), context_estimate=400)
    assert [call.method for call in sent] == ["GET", "POST", "POST"]


@pytest.mark.asyncio
@pytest.mark.parametrize("output", [None, 321], ids=["default", "explicit"])
async def test_neon_documented_shared_window_survives_catalog_refresh(catalog, output):
    """Do not replace Neon's documented semantics with raw discovery defaults."""
    provider, sent, replies = catalog
    provider.default_model = "gemini-4-neon"
    assert "request_budget:provider_count" in provider.get_info().capabilities
    assert sent == []
    # Deliberately contradictory metadata distinguishes exact-table precedence.
    replies[:] = [{"models": [descriptor(name="models/gemini-4-neon")]}]
    listed = await provider.list_models(filters={})
    assert listed[0].context_window == 3210  # Listing still reflects the API.
    assert provider._count_limits("gemini-4-neon").shared_context_window is True
    req = request()
    req.max_output_tokens = output
    before = req.model_dump()
    reserved = 65_536 if output is None else output
    result = await provider.request_budget(req, context_estimate=400)
    assert result["input_limit_tokens"] == 1_048_576 - reserved
    assert result["max_output_tokens"] == reserved
    counted = json.loads(sent[-1].content)["generateContentRequest"]
    assert counted["model"] == "models/gemini-4-neon"
    assert counted["generationConfig"]["maxOutputTokens"] == reserved
    assert provider._build_request_plan(req).config.max_output_tokens == reserved
    # Revocation still removes discovered entries, not documented model facts.
    replies.append({"models": []})
    await provider.list_models(filters={})
    refreshed = await provider.request_budget(req, context_estimate=400)
    assert refreshed == result
    assert provider.get_info().defaults["context_window"] == 1_048_576
    assert provider.get_info().defaults["max_output_tokens"] == 65_536
    assert req.model_dump() == before
    assert [call.method for call in sent] == ["GET", "POST", "GET", "POST"]
    assert _unavailable_events(provider.coordinator) == []


@pytest.mark.asyncio
async def test_ordinary_listing_supplies_count_metadata_and_refresh_revokes_it(catalog):
    provider, sent, replies = catalog
    listed = await provider.list_models(filters={})
    assert listed[0].context_window == 3210
    assert await provider.request_budget(request(), context_estimate=400)
    assert [call.method for call in sent] == ["GET", "POST"]
    replies.append({"models": [descriptor(inputTokenLimit=9876, outputTokenLimit=456)]})
    await provider.list_models(filters={})
    result = await provider.request_budget(request(), context_estimate=400)
    assert result["input_limit_tokens"] == 9876
    assert result["max_output_tokens"] == 456
    replies.append({"models": []})
    await provider.list_models(filters={})
    assert "request_budget" not in provider.get_info().capabilities
    assert await provider.request_budget(request(), context_estimate=400) is None
    assert [call.method for call in sent] == ["GET", "POST", "GET", "POST", "GET"]
    assert _unavailable_events(provider.coordinator)[-1]["reason"] == "unsupported_model"


@pytest.mark.asyncio
@pytest.mark.parametrize("record,reason", [
    ({"name": "models/another-model"}, "unsupported_model"),
    ({"name": "models/" + MODEL}, "unsupported_model"),
    (descriptor(inputTokenLimit=0), "unsupported_model"),
    (descriptor(outputTokenLimit=0), "unsupported_model"),
    (descriptor(inputTokenLimit=-1), "model_metadata_unavailable"),
    (descriptor(inputTokenLimit=True), "model_metadata_unavailable"),
    (descriptor(outputTokenLimit="123"), "model_metadata_unavailable"),
    (descriptor(supportedGenerationMethods=[]), "unsupported_model"),
    (descriptor(supportedGenerationMethods=["generateContent"]), "unsupported_model"),
    (descriptor(supportedGenerationMethods=["countTokens"]), "unsupported_model"),
    (descriptor(supportedGenerationMethods=[True]), "model_metadata_unavailable"),
])
async def test_missing_invalid_or_unsupported_metadata_never_dispatches_count(catalog, record, reason):
    provider, sent, replies = catalog
    replies[:] = [{"models": [record]}]
    assert await provider.request_budget(request(), context_estimate=400) is None
    assert [call.method for call in sent] == ["GET"]
    assert "request_budget" not in provider.get_info().capabilities
    assert _unavailable_events(provider.coordinator) == [{
        "provider": "gemini", "method": "developer.countTokens", "reason": reason,
    }]


@pytest.mark.asyncio
async def test_failed_refresh_does_not_retain_previous_admission(catalog):
    from amplifier_core.llm_errors import LLMError

    provider, sent, replies = catalog
    await provider.list_models(filters={})
    replies.append({"unrecognized": "response"})
    with pytest.raises(LLMError):
        await provider.list_models(filters={})
    assert "request_budget" not in provider.get_info().capabilities
    replies.append({"models": []})
    assert await provider.request_budget(request(), context_estimate=400) is None
    assert all(call.method == "GET" for call in sent)


@pytest.mark.asyncio
async def test_cancelled_discovery_does_not_count_or_generate(catalog):
    provider, sent, replies = catalog
    started = asyncio.Event()
    replies[:] = [started]
    task = asyncio.create_task(provider.request_budget(request(), context_estimate=400))
    await asyncio.wait_for(started.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert [call.method for call in sent] == ["GET"]
    assert _unavailable_events(provider.coordinator) == []


@pytest.mark.asyncio
async def test_other_routes_refuse_before_metadata_or_count(catalog, monkeypatch):
    provider, sent, _ = catalog
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    assert await provider.request_budget(request(), context_estimate=400) is None
    assert sent == []


@pytest.mark.asyncio
async def test_explicit_output_setting_is_preserved(catalog):
    provider, sent, _ = catalog
    result = await provider.request_budget(request(), context_estimate=400, max_tokens=77)
    assert result["max_output_tokens"] == 77
    assert provider._build_request_plan(request(), max_tokens=77).config.max_output_tokens == 77
    assert json.loads(sent[-1].content)["generateContentRequest"]["generationConfig"]["maxOutputTokens"] == 77


@pytest.mark.asyncio
async def test_in_flight_count_uses_its_original_limit_snapshot(catalog, monkeypatch):
    provider, _, replies = catalog
    count = provider._count_request_tokens

    async def refresh_during_count(*args, **kwargs):
        result = await count(*args, **kwargs)
        replies.append({"models": [descriptor(inputTokenLimit=9876)]})
        await provider.list_models(filters={})
        return result

    monkeypatch.setattr(provider, "_count_request_tokens", refresh_during_count)
    result = await provider.request_budget(request(), context_estimate=400)
    assert result["input_limit_tokens"] == 3210
    assert provider.get_info().defaults["context_window"] == 9876


@pytest.mark.asyncio
async def test_effective_model_does_not_borrow_provider_default_limits(catalog):
    provider, sent, _ = catalog
    provider.default_model = "gemini-3.8-flash"
    result = await provider.request_budget(request(), context_estimate=400, model=MODEL)
    assert result["input_limit_tokens"] == 3210
    assert result["max_output_tokens"] == 123
    assert provider.default_model == "gemini-3.8-flash"
    assert provider._build_request_plan(request(), model=MODEL).config.max_output_tokens == 123
    assert json.loads(sent[-1].content)["generateContentRequest"]["model"] == "models/" + MODEL
