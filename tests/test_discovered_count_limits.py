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
            if isinstance(reply, tuple):
                started, release, reply = reply
                started.set()
                await release.wait()
            if isinstance(reply, httpx.Response):
                return reply
            return httpx.Response(200, json=reply)
        assert request.method == "POST"
        if request.url.path == f"/v1beta/models/{MODEL}:countTokens":
            return httpx.Response(200, json={"totalTokens": 100})
        assert request.url.path == f"/v1beta/models/{MODEL}:generateContent"
        return httpx.Response(200, json={
            "candidates": [{"content": {"role": "model", "parts": [{"text": "offline"}]},
                            "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 1,
                              "totalTokenCount": 101},
        })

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
        "default_model": MODEL, "max_retries": 0, "use_streaming": False,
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
    assert "request_budget" in provider.get_info().capabilities
    assert "context_window" not in provider.get_info().defaults
    assert provider._client is None
    result = await provider.request_budget(request(), context_estimate=400)
    assert result is not None
    assert result["input_limit_tokens"] == 3210
    assert result["max_output_tokens"] == 123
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
    assert "request_budget" in other.get_info().capabilities
    assert "context_window" not in other.get_info().defaults
    # Counting reuses this provider's discovery without another inventory call.
    assert await provider.request_budget(request(), context_estimate=400)
    assert [call.method for call in sent] == ["GET", "POST", "POST"]


@pytest.mark.asyncio
@pytest.mark.parametrize("window,output,override", [
    (1_048_576, 65_536, None),
    (1_048_576, 65_536, 256),
    (3210, 123, None),
    (3210, 123, 77),
])
async def test_neon_reserves_merged_output_from_exact_discovered_window(
    catalog, monkeypatch, window, output, override
):
    # This synthetic response establishes no Google availability or entitlement.
    monkeypatch.setitem(globals(), "MODEL", "gemini-4-neon")
    provider, sent, replies = catalog
    provider.default_model = MODEL
    replies[:] = [{"models": [descriptor(inputTokenLimit=window, outputTokenLimit=output)]}]
    options = {} if override is None else {"max_tokens": override}
    cap = output if override is None else override
    original = request()
    encoded = original.model_dump_json()
    decision = await provider.request_budget(original, context_estimate=400, request_options=options)

    assert decision["input_limit_tokens"] == window - cap
    assert decision["max_output_tokens"] == cap
    assert decision["measurement"]["input_tokens"] == 100
    assert decision["input_limit_tokens"] + cap == window
    assert provider.get_info().defaults["context_window"] == window
    assert provider.get_info().defaults["max_output_tokens"] == output
    assert original.model_dump_json() == encoded
    await provider.complete(original, **options)
    assert [call.method for call in sent] == ["GET", "POST", "POST"]
    counted = json.loads(sent[1].content)["generateContentRequest"]
    assert counted.pop("model") == "models/" + MODEL
    assert counted == json.loads(sent[2].content)
    assert counted["generationConfig"]["maxOutputTokens"] == cap


@pytest.mark.asyncio
@pytest.mark.parametrize("cap", [3210, 4000])
async def test_neon_output_exhausting_discovered_window_refuses_before_count(catalog, monkeypatch, cap):
    monkeypatch.setitem(globals(), "MODEL", "gemini-4-neon")
    provider, sent, replies = catalog
    provider.default_model = MODEL
    replies[:] = [{"models": [descriptor()]}]
    assert await provider.request_budget(request(), context_estimate=400, max_tokens=cap) is None
    assert [call.method for call in sent] == ["GET"]
    assert _unavailable_events(provider.coordinator)[-1]["reason"] == "invalid_output_limit"


@pytest.mark.asyncio
async def test_neon_shared_window_uses_request_local_snapshot(catalog, monkeypatch):
    monkeypatch.setitem(globals(), "MODEL", "gemini-4-neon")
    provider, sent, replies = catalog
    provider.default_model = MODEL
    replies[:] = [{"models": [descriptor()]}]
    original_count = provider._count_request_tokens

    async def refresh_during_count(*args, **kwargs):
        result = await original_count(*args, **kwargs)
        replies.append({"models": [descriptor(inputTokenLimit=9876, outputTokenLimit=456)]})
        await provider.list_models(filters={})
        return result

    monkeypatch.setattr(provider, "_count_request_tokens", refresh_during_count)
    decision = await provider.request_budget(request(), context_estimate=400)
    assert decision["input_limit_tokens"] == 3210 - 123
    assert decision["max_output_tokens"] == 123
    assert provider.get_info().defaults["context_window"] == 9876
    assert provider.get_info().defaults["max_output_tokens"] == 456
    assert [call.method for call in sent] == ["GET", "POST", "GET"]


@pytest.mark.asyncio
@pytest.mark.parametrize("record", [None, {}, {"inputTokenLimit": 3210}, {"outputTokenLimit": 123}])
async def test_neon_does_not_reintroduce_static_limits_when_discovery_is_incomplete(
    catalog, monkeypatch, record
):
    monkeypatch.setitem(globals(), "MODEL", "gemini-4-neon")
    provider, sent, replies = catalog
    provider.default_model = MODEL
    rows = [] if record is None else [{
        "name": "models/" + MODEL,
        "supportedGenerationMethods": ["generateContent", "countTokens"],
        **record,
    }]
    replies[:] = [{"models": rows}]
    assert await provider.request_budget(request(), context_estimate=400) is None
    assert [call.method for call in sent] == ["GET"]
    assert "context_window" not in provider.get_info().defaults
    assert "max_output_tokens" not in provider.get_info().defaults


@pytest.mark.asyncio
async def test_neon_shared_allowance_reports_native_oversize(catalog, monkeypatch):
    monkeypatch.setitem(globals(), "MODEL", "gemini-4-neon")
    provider, _, replies = catalog
    provider.default_model = MODEL
    replies[:] = [{"models": [descriptor(inputTokenLimit=150, outputTokenLimit=60)]}]
    decision = await provider.request_budget(request(), context_estimate=400)
    assert decision["measurement"]["input_tokens"] == 100
    assert decision["input_limit_tokens"] == 90
    assert decision["estimated_input_tokens"] > decision["input_limit_tokens"]
    assert 0 < decision["context_token_budget"] < 400


@pytest.mark.asyncio
@pytest.mark.parametrize("source,expected", [("config", 91), ("request", 77), ("extra", 66)])
async def test_neon_reserve_follows_final_generation_option_precedence(catalog, monkeypatch, source, expected):
    monkeypatch.setitem(globals(), "MODEL", "gemini-4-neon")
    provider, sent, replies = catalog
    provider.default_model = MODEL
    provider.max_tokens = 91
    replies[:] = [{"models": [descriptor()]}]
    candidate = request()
    options = {}
    if source in {"request", "extra"}:
        candidate.max_output_tokens = 77
        options["max_tokens"] = 88
    if source == "extra":
        provider.extra_request_params = {"max_output_tokens": 66}
    result = await provider.request_budget(candidate, context_estimate=400, request_options=options)
    assert result["max_output_tokens"] == expected
    assert result["input_limit_tokens"] == 3210 - expected
    await provider.complete(candidate, **options)
    counted = json.loads(sent[1].content)["generateContentRequest"]
    counted.pop("model")
    assert counted == json.loads(sent[2].content)
    assert counted["generationConfig"]["maxOutputTokens"] == expected


@pytest.mark.asyncio
async def test_neon_count_equal_to_shared_allowance_fits(catalog, monkeypatch):
    monkeypatch.setitem(globals(), "MODEL", "gemini-4-neon")
    provider, _, replies = catalog
    provider.default_model = MODEL
    replies[:] = [{"models": [descriptor(inputTokenLimit=160, outputTokenLimit=60)]}]
    result = await provider.request_budget(request(), context_estimate=400)
    assert result["measurement"]["input_tokens"] == result["input_limit_tokens"] == 100
    assert result["context_token_budget"] == 400


@pytest.mark.asyncio
async def test_discovered_neon_suffix_does_not_infer_shared_window(catalog, monkeypatch):
    monkeypatch.setitem(globals(), "MODEL", "gemini-4-neon-unqualified-suffix")
    provider, _, replies = catalog
    provider.default_model = MODEL
    replies[:] = [{"models": [descriptor()]}]
    result = await provider.request_budget(request(), context_estimate=400)
    assert result["input_limit_tokens"] == 3210
    assert result["max_output_tokens"] == 123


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
    assert "context_window" not in provider.get_info().defaults
    # A failed snapshot is reused too: no repeated metadata requests per call.
    for _ in range(3):
        assert await provider.request_budget(request(), context_estimate=400) is None
        with pytest.raises(LLMError):
            await provider.complete(request())
    assert [call.method for call in sent] == ["GET", "GET"]
    replies.append({"models": [descriptor(inputTokenLimit=9876)]})
    await provider.list_models(filters={})
    result = await provider.request_budget(request(), context_estimate=400)
    assert result["input_limit_tokens"] == 9876
    assert [call.method for call in sent] == ["GET", "GET", "GET", "POST"]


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


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["generation", "count"])
async def test_cold_then_repeated_generation_and_count_share_one_discovery(catalog, first):
    provider, sent, _ = catalog
    if first == "generation":
        await provider.complete(request())
    else:
        assert await provider.request_budget(request(), context_estimate=400)
    for _ in range(3):
        assert await provider.request_budget(request(), context_estimate=400)
        await provider.complete(request())
    assert sum(call.method == "GET" for call in sent) == 1
    for call in sent:
        if call.method != "POST":
            continue
        body = json.loads(call.content)
        if call.url.path.endswith(":countTokens"):
            body = body["generateContentRequest"]
        assert body["generationConfig"]["maxOutputTokens"] == 123
    assert provider.default_model == MODEL


@pytest.mark.asyncio
async def test_concurrent_cold_generation_and_count_coalesce_discovery(catalog):
    provider, sent, replies = catalog
    started, release = asyncio.Event(), asyncio.Event()
    replies[:] = [(started, release, {"models": [descriptor()]})]
    first = asyncio.create_task(provider.complete(request()))
    await asyncio.wait_for(started.wait(), timeout=1)
    all_started = asyncio.Event()
    callers = 0

    async def count():
        nonlocal callers
        callers += 1
        if callers == 4:
            all_started.set()
        return await provider.request_budget(request(), context_estimate=400)

    others = [asyncio.create_task(count()) for _ in range(4)]
    await asyncio.wait_for(all_started.wait(), timeout=1)
    release.set()
    responses = await asyncio.gather(first, *others)
    assert all(result["input_limit_tokens"] == 3210 for result in responses[1:])
    assert sum(call.method == "GET" for call in sent) == 1
    assert sum(call.url.path.endswith(":generateContent") for call in sent) == 1
    assert sum(call.url.path.endswith(":countTokens") for call in sent) == 4


@pytest.mark.asyncio
async def test_generation_limits_do_not_require_counting_capability(catalog):
    provider, sent, replies = catalog
    replies[:] = [{"models": [descriptor(supportedGenerationMethods=["generateContent"])]}]
    await provider.complete(request())
    assert provider.get_info().defaults["context_window"] == 3210
    assert provider.get_info().defaults["max_output_tokens"] == 123
    assert "request_budget" not in provider.get_info().capabilities
    assert await provider.request_budget(request(), context_estimate=400) is None
    assert [call.method for call in sent] == ["GET", "POST"]
    assert json.loads(sent[-1].content)["generationConfig"]["maxOutputTokens"] == 123


@pytest.mark.asyncio
async def test_empty_inventory_does_not_invent_generation_limits(catalog):
    provider, sent, replies = catalog
    replies[:] = [{"models": []}]
    await provider.complete(request())
    await provider.complete(request())
    assert [call.method for call in sent] == ["GET", "POST", "POST"]
    assert "maxOutputTokens" not in json.loads(sent[-1].content)["generationConfig"]
    assert "context_window" not in provider.get_info().defaults
    assert "max_output_tokens" not in provider.get_info().defaults
    assert provider.default_model == MODEL


@pytest.mark.asyncio
async def test_cold_generation_discovery_failure_retries_only_on_explicit_refresh(catalog):
    from amplifier_core.llm_errors import LLMError

    provider, sent, replies = catalog
    replies[:] = [httpx.Response(503, json={"error": {"message": "offline failure"}})]
    with pytest.raises(LLMError):
        await provider.complete(request())
    assert await provider.request_budget(request(), context_estimate=400) is None
    with pytest.raises(LLMError):
        await provider.complete(request())
    assert [call.method for call in sent] == ["GET"]
    replies.append({"models": [descriptor()]})
    await provider.list_models(filters={})
    await provider.complete(request())
    assert [call.method for call in sent] == ["GET", "GET", "POST"]


@pytest.mark.asyncio
async def test_close_discards_the_old_client_catalog(catalog, monkeypatch):
    provider, sent, _ = catalog
    assert await provider.request_budget(request(), context_estimate=400)
    await provider.close()
    assert "context_window" not in provider.get_info().defaults
    assert provider._model_metadata is None
    # A new client may use another endpoint. Its first async operation must not
    # reuse a previous client's limits or failure; the transport itself is closed.
    discoveries = []

    async def next_client_catalog():
        discoveries.append(True)
        return [{"id": MODEL, "context_window": 9876, "max_output_tokens": 456,
                 "generation_methods": ["generateContent", "countTokens"]}]

    monkeypatch.setattr(provider, "_fetch_discovery_models", next_client_catalog)
    result = await provider.request_budget(request(), context_estimate=400)
    assert result["input_limit_tokens"] == 9876
    assert result["max_output_tokens"] == 456
    assert discoveries == [True]
    assert [call.method for call in sent] == ["GET", "POST", "POST"]
