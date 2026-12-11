"""Synchronous provider information exposes exact discovered limits only."""

import httpx
import pytest

from amplifier_core.message_models import ChatRequest, Message
from amplifier_module_provider_gemini import GeminiProvider
from tests.test_model_discovery import provider_at


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    monkeypatch.setattr("os.environ", {})


def record(model="gemini-3.8-flash", **metadata):
    return {
        "name": "models/" + model,
        "inputTokenLimit": 12345,
        "outputTokenLimit": 678,
        "supportedGenerationMethods": ["generateContent", "countTokens"],
        **metadata,
    }


def request():
    return ChatRequest(messages=[Message(role="user", content="Synthetic input")])


@pytest.mark.parametrize("model", [
    "gemini-3.8-flash", "gemini-3.8-flash-dated", "gemini-future-model",
])
def test_cold_info_has_no_invented_limits_and_keeps_async_budget_reachable(
    monkeypatch, model,
):
    def no_client(*args, **kwargs):
        raise AssertionError("Synchronous information must not construct an SDK client")

    monkeypatch.setattr("google.genai.Client", no_client)
    provider = GeminiProvider(api_key="fixture-key", config={"default_model": model})
    info = provider.get_info()

    assert info.defaults["model"] == model
    assert not {"context_window", "max_output_tokens", "max_tokens"} & info.defaults.keys()
    assert {"request_budget", "request_budget:provider_count"} <= set(info.capabilities)
    assert provider.max_tokens is None
    assert provider._client is None
    assert provider._model_metadata is None


@pytest.mark.asyncio
@pytest.mark.parametrize("selected,expected", [
    ("gemini-3.8-flash", (12345, 678)),
    ("gemini-3.8-flash-dated", (9876, 321)),
])
async def test_info_and_generation_defaults_follow_exact_discovered_model(selected, expected):
    rows = [record(), record("gemini-3.8-flash-dated", inputTokenLimit=9876, outputTokenLimit=321)]
    async with provider_at(
        lambda _: httpx.Response(200, json={"models": rows}),
        config={"default_model": selected},
    ) as (provider, sent):
        await provider.list_models(filters={})
        info = provider.get_info()
        assert info.defaults["model"] == selected
        assert info.defaults["context_window"] == expected[0]
        assert info.defaults["max_output_tokens"] == expected[1]
        assert info.defaults["max_tokens"] == expected[1]
        assert provider._build_request_plan(request()).config.max_output_tokens == expected[1]
        info.defaults["context_window"] = 1
        assert provider.get_info().defaults["context_window"] == expected[0]
        assert len(sent) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("selected", ["gemini-3.8-flash-unlisted", "gemini-future-model"])
async def test_missing_exact_record_does_not_borrow_known_prefix_or_default(selected):
    async with provider_at(
        lambda _: httpx.Response(200, json={"models": [record()]}),
        config={"default_model": selected},
    ) as (provider, sent):
        await provider.list_models(filters={})
        assert not {"context_window", "max_output_tokens", "max_tokens"} & provider.get_info().defaults.keys()
        assert provider._build_request_plan(request()).config.max_output_tokens is None
        assert len(sent) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata", [
    {},
    {"inputTokenLimit": 12345},
    {"outputTokenLimit": 678},
    {"inputTokenLimit": 0, "outputTokenLimit": 678},
    {"inputTokenLimit": 12345, "outputTokenLimit": 0},
])
async def test_incomplete_or_zero_limits_remain_unknown(metadata):
    row = {"name": "models/gemini-3.8-flash", **metadata}
    async with provider_at(
        lambda _: httpx.Response(200, json={"models": [row]}),
    ) as (provider, sent):
        await provider.list_models(filters={})
        assert not {"context_window", "max_output_tokens", "max_tokens"} & provider.get_info().defaults.keys()
        assert provider._build_request_plan(request()).config.max_output_tokens is None
        assert len(sent) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["max_output_tokens", "max_tokens"])
async def test_explicit_output_config_survives_discovery(key):
    async with provider_at(
        lambda _: httpx.Response(200, json={"models": [record()]}),
        config={key: 99},
    ) as (provider, sent):
        assert provider.get_info().defaults["max_output_tokens"] == 99
        assert "context_window" not in provider.get_info().defaults
        await provider.list_models(filters={})
        assert provider.get_info().defaults["context_window"] == 12345
        assert provider.get_info().defaults["max_output_tokens"] == 99
        assert provider._build_request_plan(request()).config.max_output_tokens == 99
        assert provider.max_tokens == 99
        assert len(sent) == 1


@pytest.mark.asyncio
async def test_invalid_output_config_uses_discovery_without_becoming_an_override():
    async with provider_at(
        lambda _: httpx.Response(200, json={"models": [record()]}),
        config={"max_output_tokens": "not-a-number"},
    ) as (provider, sent):
        assert provider.max_tokens is None
        assert "max_output_tokens" not in provider.get_info().defaults
        await provider.list_models(filters={})
        assert provider.get_info().defaults["max_output_tokens"] == 678
        assert provider._build_request_plan(request()).config.max_output_tokens == 678
        assert provider.max_tokens is None
        assert len(sent) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("methods,counting", [
    (["generateContent"], False),
    (["generateContent", "countTokens"], True),
])
async def test_generation_limits_do_not_require_native_count_support(methods, counting):
    async with provider_at(
        lambda _: httpx.Response(200, json={"models": [
            record(supportedGenerationMethods=methods),
        ]}),
        host="generativelanguage.googleapis.com",
    ) as (provider, sent):
        # The fixture binds the actual canonical endpoint above; establish the
        # same route witness the provider records when constructing its client.
        provider._count_route_client = provider._client
        provider._client_uses_canonical_developer_route = True
        await provider.list_models(filters={})
        info = provider.get_info()
        assert info.defaults["context_window"] == 12345
        assert info.defaults["max_output_tokens"] == 678
        assert provider._build_request_plan(request()).config.max_output_tokens == 678
        assert ("request_budget" in info.capabilities) is counting
        assert len(sent) == 1
