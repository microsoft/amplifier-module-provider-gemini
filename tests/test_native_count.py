"""Developer REST countTokens coverage for the shared Gemini request plan."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

import httpx
import pytest
from amplifier_core.message_models import (
    ChatRequest,
    ImageBlock,
    Message,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    ToolSpec,
)

from amplifier_module_provider_gemini import (
    GeminiProvider,
    _GeminiRequestPlan,
    _count_system_instruction_content,
)


@pytest.fixture(autouse=True)
def empty_discovery_inventory(monkeypatch):
    """These count-only cases have no discovered models or live metadata I/O."""
    async def fetch(self):
        return []

    monkeypatch.setattr(GeminiProvider, "_fetch_discovery_models", fetch)


def _provider(*, use_streaming: bool = False) -> GeminiProvider:
    return GeminiProvider(
        api_key="test-key",
        config={
            "default_model": "gemini-3.7-flash",
            "max_retries": 0,
            "use_streaming": use_streaming,
            "extra_request_params": {
                "cached_content": "cachedContents/unit-test",
                "safety_settings": [
                    {
                        "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                        "threshold": "BLOCK_ONLY_HIGH",
                    }
                ],
                "tool_config": {"function_calling_config": {"mode": "ANY"}},
                "top_p": 0.5,
            },
        },
    )


def _request() -> ChatRequest:
    signature = base64.b64encode(b"thought-signature").decode("ascii")
    return ChatRequest(
        messages=[
            Message(role="system", content="System instructions"),
            Message(role="developer", content="Developer instructions"),
            Message(
                role="user",
                content=[
                    TextBlock(text="Use the attachment."),
                    ImageBlock(
                        source={
                            "type": "base64",
                            "media_type": "image/png",
                            "data": base64.b64encode(
                                b"not-a-real-image"
                            ).decode("ascii"),
                        }
                    ),
                ],
            ),
            Message(
                role="assistant",
                content=[
                    ThinkingBlock(
                        thinking="reasoning",
                        signature=signature,
                        thinking_provenance={"version": 1, "provider": "gemini"},
                    ),
                    ToolCallBlock(
                        id="call-1",
                        name="lookup",
                        input={"query": "native count"},
                        thinking_provenance={"version": 1, "provider": "gemini"},
                    ),
                ],
                tool_calls=[
                    {
                        "id": "call-1",
                        "name": "lookup",
                        "arguments": {"query": "native count"},
                        "signature": signature,
                        "thinking_provenance": {"version": 1, "provider": "gemini"},
                    }
                ],
            ),
            Message(
                role="tool",
                name="lookup",
                tool_call_id="call-1",
                content="tool result",
            ),
        ],
        tools=[
            ToolSpec(
                name="lookup",
                description="Look up a value",
                parameters={
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            )
        ],
        max_output_tokens=321,
        reasoning_effort="low",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True], ids=["nonstream", "stream"])
async def test_count_projection_matches_the_real_sdk_generation_body(
    streaming: bool,
) -> None:
    """The count body is built from the same public plan the SDK sends."""
    from google import genai
    from google.genai import types

    sent: list[dict[str, Any]] = []

    def receive(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"role": "model", "parts": [{"text": "OK"}]}}
                ],
                "usageMetadata": {
                    "promptTokenCount": 1,
                    "candidatesTokenCount": 1,
                    "totalTokenCount": 2,
                },
            },
        )

    provider = _provider(use_streaming=streaming)
    request = _request()
    plan = provider._build_request_plan(request)
    count_body = provider._count_request_payload(plan)["generateContentRequest"]
    # The nested model is asserted against a literal resource name, not against
    # anything the production projection computed, so a wrong prefix or a
    # dropped field cannot be self-confirming.
    assert count_body.pop("model") == "models/gemini-3.7-flash"
    # Aside from protobuf's documented MIME-field alias, removing the
    # count-only model field must leave exactly the SDK's generation body.
    expected = count_body
    assert "automaticFunctionCalling" not in expected
    assert expected["systemInstruction"]["parts"] == [{"text": "System instructions"}]
    assert expected["tools"][0]["functionDeclarations"][0]["name"] == "lookup"
    assert [
        part.get("thoughtSignature") for part in expected["contents"][2]["parts"]
    ] == [base64.b64encode(b"thought-signature").decode("ascii")] * 2
    client = genai.Client(
        api_key="test-key",
        http_options=types.HttpOptions(
            base_url="https://unit.test/",
            async_client_args={"transport": httpx.MockTransport(receive)},
        ),
    )
    provider._client = client
    # Explicitly bind this controlled SDK fixture to the existing route witness.
    # An arbitrary injected client alone is not Developer-route qualification.
    provider._count_route_client = client
    provider._client_uses_canonical_developer_route = True
    try:
        await provider.complete(request)
        assert expected["contents"][1]["parts"][1]["inlineData"]["mimeType"] == "image/png"
        # google-genai 1.56 emits mimeType; 2.25 emits mime_type. Normalize only
        # native media fields, never keys inside function arguments/results.
        for content in sent[0]["contents"] + [sent[0]["systemInstruction"]]:
            for part in content.get("parts", []):
                for field in ("inlineData", "fileData"):
                    media = part.get(field)
                    if isinstance(media, dict) and "mime_type" in media:
                        media["mimeType"] = media.pop("mime_type")
        assert sent == [expected]
    finally:
        await client.aio.aclose()
        client.close()


@pytest.mark.asyncio
async def test_request_budget_normalizes_plain_system_and_developer_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plain system/developer text reaches countTokens as valid content."""
    sent: list[dict[str, Any]] = []
    real_client = httpx.AsyncClient

    def client_factory(*, timeout: float) -> httpx.AsyncClient:
        return real_client(
            timeout=timeout,
            transport=httpx.MockTransport(
                lambda request: sent.append(json.loads(request.content))
                or httpx.Response(200, json={"totalTokens": 100})
            ),
        )

    monkeypatch.setattr(httpx, "AsyncClient", client_factory)

    assert await _provider().request_budget(
        ChatRequest(
            messages=[
                Message(role="system", content="System instructions"),
                Message(role="developer", content="Developer instructions"),
                Message(role="user", content="User request"),
            ],
            max_output_tokens=321,
        ),
        context_estimate=400,
    )
    payload = sent[0]["generateContentRequest"]
    assert payload["systemInstruction"] == {
        "parts": [{"text": "System instructions"}],
        "role": "user",
    }
    assert payload["contents"][0] == {
        "role": "user",
        "parts": [{"text": "<context_file>\nDeveloper instructions\n</context_file>"}],
    }


def test_system_instruction_normalization_accepts_public_part_content_and_list() -> None:
    """The projection supports the public instruction representations."""
    from google.genai import types

    part = types.Part(text="Part instruction")
    content = types.Content(role="user", parts=[part])

    assert _count_system_instruction_content(part, types).parts == [part]
    assert _count_system_instruction_content(part, types).role == "user"
    assert _count_system_instruction_content(content, types) is content
    roleless_content = types.Content(parts=[part])
    assert _count_system_instruction_content(roleless_content, types) is roleless_content
    assert roleless_content.role is None
    assert _count_system_instruction_content(
        ["First instruction", part], types
    ).model_dump(exclude_none=True) == {
        "parts": [{"text": "First instruction"}, {"text": "Part instruction"}],
        "role": "user",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("instruction", [object(), [object()]])
async def test_request_budget_returns_unavailable_for_unsupported_system_instruction(
    monkeypatch: pytest.MonkeyPatch, instruction: object
) -> None:
    """Unsupported public forms must not raise or reach countTokens."""
    provider = _provider()
    plan = provider._build_request_plan(
        ChatRequest(messages=[Message(role="user", content="User request")])
    )
    plan.config.system_instruction = instruction
    monkeypatch.setattr(
        provider,
        "_build_request_plan",
        lambda *_args, **_kwargs: _GeminiRequestPlan(
            model=plan.model,
            contents=plan.contents,
            config=plan.config,
            count_unsupported_reason=plan.count_unsupported_reason,
        ),
    )

    def no_count_client(*, timeout: float) -> httpx.AsyncClient:
        raise AssertionError("unsupported request must not reach countTokens")

    monkeypatch.setattr(httpx, "AsyncClient", no_count_client)

    assert (
        await provider.request_budget(
            ChatRequest(messages=[Message(role="user", content="User request")]),
            context_estimate=400,
        )
        is None
    )


def test_direct_keywords_override_released_request_options() -> None:
    provider = _provider()

    options = provider._merge_request_options(
        {"model": "gemini-2.5-flash", "max_tokens": 100},
        {"max_tokens": 200},
    )

    assert options == {"model": "gemini-2.5-flash", "max_tokens": 200}


@pytest.mark.asyncio
async def test_request_budget_posts_full_request_and_keeps_input_limit_raw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[httpx.Request] = []
    transport = httpx.MockTransport(
        lambda request: sent.append(request)
        or httpx.Response(200, json={"totalTokens": 100})
    )
    real_client = httpx.AsyncClient

    def client_factory(*, timeout: float) -> httpx.AsyncClient:
        return real_client(timeout=timeout, transport=transport)

    monkeypatch.setattr(httpx, "AsyncClient", client_factory)
    provider = _provider()

    decision = await provider.request_budget(_request(), context_estimate=400)

    assert decision == {
        "estimated_input_tokens": 100,
        "input_limit_tokens": 1_048_576,
        "context_token_budget": 400,
        "max_output_tokens": 321,
        "measurement": {
            "kind": "provider_count",
            "source": "gemini.developer.countTokens",
            "input_tokens": 100,
        },
    }
    assert len(sent) == 1
    assert sent[0].url == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-3.7-flash:countTokens"
    )
    assert sent[0].headers["x-goog-api-key"] == "test-key"
    posted = json.loads(sent[0].content)["generateContentRequest"]
    assert posted["cachedContent"] == "cachedContents/unit-test"
    # The endpoint above and this nested field must name the same model.
    assert posted["model"] == "models/gemini-3.7-flash"


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True], ids=["nonstream", "stream"])
async def test_neon_native_count_matches_complete_sdk_request(
    monkeypatch: pytest.MonkeyPatch, streaming: bool
) -> None:
    """Exercise actual count and SDK sends, not just the projection helper."""
    from google import genai
    from google.genai import types

    counted: list[dict[str, Any]] = []
    generated: list[dict[str, Any]] = []
    response = {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": "OK"}]},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 100,
            "candidatesTokenCount": 1,
            "totalTokenCount": 101,
        },
    }

    def receive(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path.endswith(":countTokens"):
            assert request.url.path == "/v1beta/models/gemini-4-neon:countTokens"
            counted.append(body["generateContentRequest"])
            return httpx.Response(200, json={"totalTokens": 100})
        assert request.url.path == (
            "/v1beta/models/gemini-4-neon:"
            + ("streamGenerateContent" if streaming else "generateContent")
        )
        generated.append(body)
        if streaming:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=f"data: {json.dumps(response)}\n\n",
            )
        return httpx.Response(200, json=response)

    provider = GeminiProvider(
        api_key="test-key",
        config={
            "default_model": "gemini-4-neon",
            "use_streaming": streaming,
            "max_retries": 0,
            "extra_request_params": {
                "tool_config": {"function_calling_config": {"mode": "AUTO"}},
                "top_p": 0.5,
            },
        },
    )
    coordinator = _RecordingCoordinator()
    provider.coordinator = coordinator  # type: ignore[assignment]
    assert "request_budget:provider_count" in provider.get_info().capabilities
    assert provider._client is None
    client = genai.Client(
        api_key="test-key",
        http_options=types.HttpOptions(
            async_client_args={"transport": httpx.MockTransport(receive)},
        ),
    )
    provider._client = client
    # Explicit controlled route witness, not permission for arbitrary injection.
    provider._count_route_client = client
    provider._client_uses_canonical_developer_route = True
    _count_transport(monkeypatch, receive)
    request = _request()
    before = request.model_dump()
    try:
        decision = await provider.request_budget(request, context_estimate=400)
        assert decision is not None
        assert decision["measurement"]["kind"] == "provider_count"
        assert decision["estimated_input_tokens"] == 100
        assert decision["input_limit_tokens"] == 1_048_576 - 321
        assert len(counted) == 1 and generated == []
        assert request.model_dump() == before
        await provider.complete(request)
        assert len(generated) == 1
        body = counted[0]
        assert body.pop("model") == "models/gemini-4-neon"
        assert body["systemInstruction"]["parts"] == [{"text": "System instructions"}]
        assert body["tools"][0]["functionDeclarations"][0]["name"] == "lookup"
        assert body["contents"][0]["parts"][0]["text"] == (
            "<context_file>\nDeveloper instructions\n</context_file>"
        )
        assert body["contents"][-1]["parts"][0]["functionResponse"]["name"] == "lookup"
        assert body["generationConfig"]["maxOutputTokens"] == 321
        # Normalize only the documented native image MIME alias, not user JSON.
        for content in generated[0]["contents"]:
            for part in content.get("parts", []):
                media = part.get("inlineData")
                if isinstance(media, dict) and "mime_type" in media:
                    media["mimeType"] = media.pop("mime_type")
        assert body == generated[0]
        assert request.model_dump() == before
        assert _unavailable_events(coordinator) == []
    finally:
        await client.aio.aclose()
        client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("offset", [-1, 0, 1], ids=["below", "at", "above"])
@pytest.mark.parametrize(
    ("config", "request_output", "options", "reserved"),
    [
        ({}, None, {}, 65_536),
        ({"max_output_tokens": 8192}, None, {}, 8192),
        ({"max_output_tokens": 8192}, 321, {}, 321),
        ({}, None, {"max_tokens": 4096}, 4096),
        ({"extra_request_params": {"max_output_tokens": 16384}}, 321, {}, 16384),
        ({"max_output_tokens": 262_144}, None, {}, 262_144),
    ],
    ids=["default", "config", "request", "options", "extra-wins", "explicit-long-cap"],
)
async def test_neon_shared_window_reserves_actual_planned_output(
    monkeypatch: pytest.MonkeyPatch,
    config: dict[str, Any],
    request_output: int | None,
    options: dict[str, Any],
    reserved: int,
    offset: int,
) -> None:
    input_limit = 1_048_576 - reserved
    sent: list[dict[str, Any]] = []

    def receive(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["generateContentRequest"])
        return httpx.Response(
            200, json={"totalTokens": input_limit + offset, "cachedContentTokenCount": 50}
        )

    _count_transport(monkeypatch, receive)
    provider = GeminiProvider(
        api_key="test-key", config={"default_model": "gemini-4-neon", **config}
    )
    request = ChatRequest(
        messages=[Message(role="user", content="Count the complete request.")],
        max_output_tokens=request_output,
    )
    decision = await provider.request_budget(
        request, context_estimate=1_000_000, request_options=options
    )
    assert decision is not None
    assert decision["input_limit_tokens"] == input_limit
    assert decision["max_output_tokens"] == reserved
    assert decision["estimated_input_tokens"] == input_limit + offset
    assert decision["measurement"]["input_tokens"] == input_limit + offset
    if offset <= 0:
        assert decision["context_token_budget"] == 1_000_000
    else:
        assert 0 < decision["context_token_budget"] < 1_000_000
    assert len(sent) == 1
    assert sent[0]["generationConfig"]["maxOutputTokens"] == reserved
    assert provider._client is None


@pytest.mark.asyncio
async def test_neon_request_model_override_uses_shared_not_default_model_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _count_transport(monkeypatch, _ok_count)
    provider = GeminiProvider(
        api_key="test-key", config={"default_model": "gemini-3.7-flash"}
    )
    request = ChatRequest(
        messages=[Message(role="user", content="Hi")], max_output_tokens=321
    )
    decision = await provider.request_budget(
        request, context_estimate=400, request_options={"model": "gemini-4-neon"}
    )
    assert decision is not None
    assert decision["input_limit_tokens"] == 1_048_255
    # Switching back must preserve the legacy separate input limit.
    legacy = await provider.request_budget(request, context_estimate=400)
    assert legacy is not None
    assert legacy["input_limit_tokens"] == 1_048_576


@pytest.mark.asyncio
@pytest.mark.parametrize("output", [1_048_576, 1_048_577])
async def test_neon_output_consuming_entire_window_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, output: int
) -> None:
    _refuse_count(monkeypatch, "impossible output reservation must not count")
    provider = GeminiProvider(
        api_key="test-key",
        config={"default_model": "gemini-4-neon", "max_output_tokens": output},
    )
    coordinator = _RecordingCoordinator()
    provider.coordinator = coordinator  # type: ignore[assignment]
    assert (
        await provider.request_budget(
            ChatRequest(messages=[Message(role="user", content="Hi")]),
            context_estimate=400,
        )
        is None
    )
    assert _unavailable_events(coordinator)[0]["reason"] == "invalid_output_limit"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    [
        "gemini-4-neon-preview",
        "gemini-4-neon-2026-11",
        "gemini-4-neon-other",
        "gemini-4-unknown",
    ],
)
async def test_neon_does_not_grant_unknown_alias_counting(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    _refuse_count(monkeypatch, "unverified model must not count")
    provider = GeminiProvider(api_key="test-key", config={"default_model": model})
    assert "request_budget:provider_count" not in provider.get_info().capabilities
    assert (
        await provider.request_budget(
            ChatRequest(messages=[Message(role="user", content="Hi")]),
            context_estimate=400,
        )
        is None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["gemini-3.7-flash", "gemini-4-neon"])
async def test_request_budget_returns_unavailable_for_malformed_count(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
) -> None:
    real_client = httpx.AsyncClient

    def client_factory(*, timeout: float) -> httpx.AsyncClient:
        return real_client(
            timeout=timeout,
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json={})),
        )

    monkeypatch.setattr(httpx, "AsyncClient", client_factory)

    provider = GeminiProvider(api_key="test-key", config={"default_model": model})
    assert await provider.request_budget(_request(), context_estimate=400) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra_request_params",
    [
        {"response_schema": {"type": "object"}},
        {"cached_content": "short-cache-id"},
        {"system_instruction": "overridden instruction"},
        {"tools": []},
        {"thinking_config": {"thinking_budget": 1, "thinking_level": "low"}},
    ],
)
async def test_request_budget_does_not_silently_drop_unsupported_config(
    monkeypatch: pytest.MonkeyPatch,
    extra_request_params: dict[str, Any],
) -> None:
    provider = _provider()
    provider.extra_request_params = extra_request_params

    def no_count_client(*, timeout: float) -> httpx.AsyncClient:
        raise AssertionError("unsupported request must not reach countTokens")

    monkeypatch.setattr(httpx, "AsyncClient", no_count_client)

    assert await provider.request_budget(_request(), context_estimate=400) is None


@pytest.mark.asyncio
async def test_unknown_effective_model_returns_no_native_admission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_count_client(*, timeout: float) -> httpx.AsyncClient:
        raise AssertionError("unknown model must not reach countTokens")

    monkeypatch.setattr(httpx, "AsyncClient", no_count_client)
    provider = _provider()

    assert (
        await provider.request_budget(
            _request(),
            context_estimate=400,
            model="gemini-9.9-unverified",
        )
        is None
    )


@pytest.mark.asyncio
async def test_request_budget_repairs_only_its_private_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_client = httpx.AsyncClient

    def client_factory(*, timeout: float) -> httpx.AsyncClient:
        return real_client(
            timeout=timeout,
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, json={"totalTokens": 100})
            ),
        )

    monkeypatch.setattr(httpx, "AsyncClient", client_factory)
    provider = _provider()
    request = ChatRequest(
        messages=[
            Message(
                role="assistant",
                content=[
                    ToolCallBlock(id="missing", name="lookup", input={"query": "x"})
                ],
                tool_calls=[
                    {
                        "id": "missing",
                        "name": "lookup",
                        "arguments": {"query": "x"},
                    }
                ],
            ),
            Message(role="user", content="Continue"),
        ]
    )

    assert await provider.request_budget(request, context_estimate=400)
    assert len(request.messages) == 2
    assert "missing" not in provider._repaired_tool_ids


@pytest.mark.asyncio
async def test_request_budget_cancellation_does_not_dispatch_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    real_client = httpx.AsyncClient

    async def receive(request: httpx.Request) -> httpx.Response:
        started.set()
        await release.wait()
        return httpx.Response(200, json={"totalTokens": 100})

    def client_factory(*, timeout: float) -> httpx.AsyncClient:
        return real_client(timeout=timeout, transport=httpx.MockTransport(receive))

    monkeypatch.setattr(httpx, "AsyncClient", client_factory)
    provider = _provider()
    task = asyncio.create_task(
        provider.request_budget(_request(), context_estimate=400)
    )
    started_wait = asyncio.create_task(started.wait())
    done, _ = await asyncio.wait(
        {task, started_wait}, timeout=1, return_when=asyncio.FIRST_COMPLETED
    )
    if task in done:
        started_wait.cancel()
        await asyncio.gather(started_wait, return_exceptions=True)
        await task
    if not started_wait.done():
        started_wait.cancel()
        task.cancel()
        await asyncio.gather(started_wait, task, return_exceptions=True)
        pytest.fail("countTokens did not dispatch within one second")
    assert started.is_set(), "countTokens did not dispatch within one second"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert provider._client is None


def test_only_developer_api_instances_advertise_native_counting() -> None:
    capabilities = _provider().get_info().capabilities
    assert "request_budget" in capabilities
    assert "request_budget:provider_count" in capabilities

    no_key = GeminiProvider(api_key=None).get_info().capabilities
    unknown = GeminiProvider(
        api_key="test-key",
        config={"default_model": "gemini-9.9-unverified"},
    ).get_info().capabilities
    assert "request_budget" not in no_key
    assert "request_budget:provider_count" not in no_key
    assert "request_budget" not in unknown
    assert "request_budget:provider_count" not in unknown


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("environment", "counting_available"),
    [
        ({}, True),
        ({"GOOGLE_GEMINI_BASE_URL": "https://alternate.example/"}, False),
        ({"GOOGLE_GEMINI_BASE_URL": ""}, True),
        ({"GOOGLE_GENAI_USE_VERTEXAI": "TRUE"}, False),
        ({"GOOGLE_GENAI_USE_VERTEXAI": "TrUe"}, False),
        ({"GOOGLE_GENAI_USE_VERTEXAI": "1"}, False),
        ({"GOOGLE_GENAI_USE_VERTEXAI": "false"}, True),
        ({"GOOGLE_GENAI_USE_VERTEXAI": ""}, True),
        ({"GOOGLE_GENAI_USE_VERTEXAI": "yes"}, True),
        (
            {
                "GOOGLE_GENAI_USE_ENTERPRISE": "false",
                "GOOGLE_GENAI_USE_VERTEXAI": "true",
            },
            True,
        ),
        (
            {
                "GOOGLE_GENAI_USE_ENTERPRISE": "TRUE",
                "GOOGLE_GENAI_USE_VERTEXAI": "false",
            },
            False,
        ),
    ],
    ids=[
        "canonical-developer",
        "custom-base-url",
        "empty-base-url",
        "vertex-upper-true",
        "vertex-mixed-true",
        "vertex-one",
        "vertex-false",
        "vertex-empty",
        "vertex-other-false",
        "enterprise-false-wins",
        "enterprise-true-wins",
    ],
)
async def test_native_count_advertisement_and_dispatch_follow_sdk_route_environment(
    monkeypatch: pytest.MonkeyPatch,
    environment: dict[str, str],
    counting_available: bool,
) -> None:
    """Neither advertisement nor HTTP can claim a route the SDK would not use."""
    for name in (
        "GOOGLE_GEMINI_BASE_URL",
        "GOOGLE_GENAI_USE_ENTERPRISE",
        "GOOGLE_GENAI_USE_VERTEXAI",
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    sent: list[httpx.Request] = []
    real_client = httpx.AsyncClient

    def client_factory(*, timeout: float) -> httpx.AsyncClient:
        return real_client(
            timeout=timeout,
            transport=httpx.MockTransport(
                lambda request: sent.append(request)
                or httpx.Response(200, json={"totalTokens": 100})
            ),
        )

    monkeypatch.setattr(httpx, "AsyncClient", client_factory)
    provider = _provider()

    assert ("request_budget" in provider.get_info().capabilities) is counting_available
    assert (
        await provider.request_budget(_request(), context_estimate=400) is not None
    ) is counting_available
    assert len(sent) == int(counting_available)
    assert provider._client is None


@pytest.mark.asyncio
async def test_initialized_noncanonical_client_stays_uncountable_after_environment_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The provider records its own client's route instead of rereading later env."""
    monkeypatch.delenv("GOOGLE_GEMINI_BASE_URL", raising=False)
    monkeypatch.delenv("GOOGLE_GENAI_USE_ENTERPRISE", raising=False)
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    provider = _provider()
    client = provider.client
    assert client.vertexai is True
    monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)

    def no_count_client(*, timeout: float) -> httpx.AsyncClient:
        raise AssertionError("noncanonical generation client must not reach countTokens")

    monkeypatch.setattr(httpx, "AsyncClient", no_count_client)
    try:
        assert "request_budget" not in provider.get_info().capabilities
        assert await provider.request_budget(_request(), context_estimate=400) is None
    finally:
        await client.aio.aclose()
        client.close()


@pytest.mark.asyncio
async def test_injected_client_with_unknown_route_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No public SDK base_url means an injected client cannot prove canonical."""
    provider = _provider()
    provider._client = object()

    def no_count_client(*, timeout: float) -> httpx.AsyncClient:
        raise AssertionError("unknown injected client must not reach countTokens")

    monkeypatch.setattr(httpx, "AsyncClient", no_count_client)

    assert "request_budget" not in provider.get_info().capabilities
    assert await provider.request_budget(_request(), context_estimate=400) is None


@pytest.mark.asyncio
async def test_replaced_client_cannot_inherit_a_canonical_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A route snapshot belongs to its client, not every later injected client."""
    for name in (
        "GOOGLE_GEMINI_BASE_URL",
        "GOOGLE_GENAI_USE_ENTERPRISE",
        "GOOGLE_GENAI_USE_VERTEXAI",
    ):
        monkeypatch.delenv(name, raising=False)
    provider = _provider()
    client = provider.client
    assert client.vertexai is False
    assert "request_budget:provider_count" in provider.get_info().capabilities
    provider._client = object()

    def no_count_client(*, timeout: float) -> httpx.AsyncClient:
        raise AssertionError("a replacement client must not inherit count eligibility")

    monkeypatch.setattr(httpx, "AsyncClient", no_count_client)
    try:
        assert "request_budget" not in provider.get_info().capabilities
        assert await provider.request_budget(_request(), context_estimate=400) is None
    finally:
        provider._client = client
        await provider.close()

    # Reinjecting the old closed client must not restore its discarded stamp.
    provider._client = client
    assert "request_budget" not in provider.get_info().capabilities

# ===========================================================================
# provider:request_budget_unavailable -- the reason behind a None budget
# ===========================================================================


class _RecordingHooks:
    """Minimal hooks double matching the fixture shape used elsewhere."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def emit(self, name: str, payload: dict[str, Any]) -> None:
        self.events.append((name, payload))


class _RaisingHooks(_RecordingHooks):
    """A diagnostic subscriber that fails the way a broken one would."""

    async def emit(self, name: str, payload: dict[str, Any]) -> None:
        await super().emit(name, payload)
        raise RuntimeError("diagnostic hook exploded")


class _RecordingCoordinator:
    def __init__(self, hooks: _RecordingHooks | None = None) -> None:
        self.hooks = hooks or _RecordingHooks()


def _unavailable_events(coordinator: Any) -> list[dict[str, Any]]:
    return [
        payload
        for name, payload in coordinator.hooks.events
        if name == "provider:request_budget_unavailable"
    ]


def _count_transport(monkeypatch: pytest.MonkeyPatch, handler: Any) -> None:
    """Route this provider's own countTokens client through *handler*."""
    real_client = httpx.AsyncClient

    def client_factory(*, timeout: float) -> httpx.AsyncClient:
        return real_client(timeout=timeout, transport=httpx.MockTransport(handler))

    monkeypatch.setattr(httpx, "AsyncClient", client_factory)


def _refuse_count(monkeypatch: pytest.MonkeyPatch, why: str) -> None:
    def no_count_client(*, timeout: float) -> httpx.AsyncClient:
        raise AssertionError(why)

    monkeypatch.setattr(httpx, "AsyncClient", no_count_client)


def _ok_count(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"totalTokens": 100})


def _budget_provider() -> tuple[GeminiProvider, Any]:
    provider = _provider()
    coordinator = _RecordingCoordinator()
    provider.coordinator = coordinator  # type: ignore[assignment]
    return provider, coordinator


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["gemini-3.7-flash", "gemini-4-neon"])
@pytest.mark.parametrize("with_image", [False, True], ids=["text-only", "image"])
@pytest.mark.parametrize(
    ("extra_request_params", "counting_available"),
    [
        ({}, True),
        ({"http_options": None}, True),
        ({"http_options": {}}, False),
        ({"http_options": {"timeout": 1000}}, False),
        ({"http_options": {"headers": {"x-fixture": "private-value"}}}, False),
        ({"http_options": {"api_version": "v1"}}, False),
        ({"http_options": {"base_url": "https://private.invalid/"}}, False),
        ({"http_options": {"extra_body": {"private-field": "private-value"}}}, False),
    ],
    ids=[
        "absent",
        "null",
        "empty",
        "timeout",
        "headers",
        "api-version",
        "base-url",
        "extra-body",
    ],
)
async def test_http_options_gate_count_advertisement_and_dispatch_for_all_requests(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    with_image: bool,
    extra_request_params: dict[str, Any],
    counting_available: bool,
    model: str,
) -> None:
    """A fixed REST counter cannot qualify arbitrary SDK transport overrides."""
    for name in (
        "GOOGLE_GEMINI_BASE_URL",
        "GOOGLE_GENAI_USE_ENTERPRISE",
        "GOOGLE_GENAI_USE_VERTEXAI",
    ):
        monkeypatch.delenv(name, raising=False)
    sent: list[httpx.Request] = []

    def receive(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json={"totalTokens": 100})

    _count_transport(monkeypatch, receive)
    provider = GeminiProvider(
        api_key="test-key",
        config={
            "default_model": model,
            "extra_request_params": extra_request_params,
        },
    )
    coordinator = _RecordingCoordinator()
    provider.coordinator = coordinator  # type: ignore[assignment]
    request = (
        _request()
        if with_image
        else ChatRequest(
            messages=[Message(role="user", content="Count this text.")],
            max_output_tokens=321,
        )
    )
    before = request.model_dump()

    with caplog.at_level("DEBUG"):
        capabilities = provider.get_info().capabilities
        decision = await provider.request_budget(request, context_estimate=400)

    for capability in ("request_budget", "request_budget:provider_count"):
        assert (capability in capabilities) is counting_available
    assert provider._client is None  # Advertisement/count must not start generation.
    assert request.model_dump() == before
    assert len(sent) == int(counting_available)
    if counting_available:
        assert decision is not None
        assert decision["estimated_input_tokens"] == 100
        assert decision["measurement"] == {
            "kind": "provider_count",
            "source": "gemini.developer.countTokens",
            "input_tokens": 100,
        }
        assert sent[0].url == (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:countTokens"
        )
        assert sent[0].headers["x-goog-api-key"] == "test-key"
        body = json.loads(sent[0].content)["generateContentRequest"]
        assert body["model"] == f"models/{model}"
        if with_image:
            assert (
                body["contents"][1]["parts"][1]["inlineData"]["mimeType"] == "image/png"
            )
        else:
            assert body["contents"] == [
                {"role": "user", "parts": [{"text": "Count this text."}]}
            ]
        assert _unavailable_events(coordinator) == []
    else:
        assert decision is None
        assert _unavailable_events(coordinator) == [
            {
                "provider": "gemini",
                "method": "developer.countTokens",
                "model": model,
                "reason": "unsupported_route",
            }
        ]
    diagnostics = json.dumps(coordinator.hooks.events) + caplog.text
    assert "private.invalid" not in diagnostics
    assert "private-value" not in diagnostics


@pytest.mark.asyncio
async def test_successful_count_emits_no_unavailable_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A working count is not a diagnostic event."""
    _count_transport(monkeypatch, _ok_count)
    provider, coordinator = _budget_provider()

    assert await provider.request_budget(_request(), context_estimate=400)
    assert _unavailable_events(coordinator) == []


@pytest.mark.asyncio
async def test_model_override_moves_endpoint_and_nested_model_together(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The count URL and the nested count model always name one model."""
    sent: list[httpx.Request] = []

    def receive(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json={"totalTokens": 100})

    _count_transport(monkeypatch, receive)
    provider, _ = _budget_provider()

    assert await provider.request_budget(
        _request(), context_estimate=400, model="gemini-2.5-flash"
    )
    assert sent[0].url == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-2.5-flash:countTokens"
    )
    body = json.loads(sent[0].content)["generateContentRequest"]
    assert body["model"] == "models/gemini-2.5-flash"


@pytest.mark.asyncio
async def test_unsupported_model_reports_unsupported_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _refuse_count(monkeypatch, "unknown model must not reach countTokens")
    provider, coordinator = _budget_provider()

    assert (
        await provider.request_budget(
            _request(), context_estimate=400, model="gemini-9.9-unverified"
        )
        is None
    )
    events = _unavailable_events(coordinator)
    assert len(events) == 1
    assert events[0] == {
        "provider": "gemini",
        "method": "developer.countTokens",
        "reason": "unsupported_model",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("with_hooks", [True, False])
@pytest.mark.parametrize(
    "model",
    [
        "SYNTHETIC-PRIVATE-MODEL-VALUE",
        "https://unit.test/SYNTHETIC-PRIVATE-MODEL-VALUE",
        "gemini-3.8-flash-SYNTHETIC-PRIVATE-MODEL-VALUE",
    ],
    ids=["printable", "url", "known-prefix-with-private-suffix"],
)
async def test_unknown_model_text_is_not_published(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    with_hooks: bool,
    model: str,
) -> None:
    # Prefix-compatible aliases may pass limit lookup. A route rejection keeps
    # this test offline while exercising the same diagnostic sanitization.
    monkeypatch.delenv("GOOGLE_GENAI_USE_ENTERPRISE", raising=False)
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    _refuse_count(monkeypatch, "a rejected route must not reach countTokens")
    provider, coordinator = _budget_provider()
    if not with_hooks:
        provider.coordinator = None
    with caplog.at_level("DEBUG"):
        decision = await provider.request_budget(
            _request(), context_estimate=400, model=model
        )
    assert decision is None
    events = _unavailable_events(coordinator)
    if with_hooks:
        assert len(events) == 1
        assert "model" not in events[0]
    else:
        assert "countTokens unavailable" in caplog.text
    assert model not in json.dumps(events)
    assert "SYNTHETIC-PRIVATE-MODEL-VALUE" not in caplog.text


@pytest.mark.asyncio
async def test_unsupported_route_reports_unsupported_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "GOOGLE_GEMINI_BASE_URL",
        "GOOGLE_GENAI_USE_ENTERPRISE",
        "GOOGLE_GENAI_USE_VERTEXAI",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    _refuse_count(monkeypatch, "noncanonical route must not reach countTokens")
    provider, coordinator = _budget_provider()

    assert await provider.request_budget(_request(), context_estimate=400) is None
    events = _unavailable_events(coordinator)
    assert len(events) == 1
    assert events[0]["reason"] == "unsupported_route"
    assert events[0]["model"] == "gemini-3.7-flash"


@pytest.mark.asyncio
async def test_missing_credential_reports_unsupported_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No usable Developer credential is a route fact, not a model fact."""
    _refuse_count(monkeypatch, "a keyless provider must not reach countTokens")
    provider, coordinator = _budget_provider()
    provider._api_key = None

    assert await provider.request_budget(_request(), context_estimate=400) is None
    events = _unavailable_events(coordinator)
    assert len(events) == 1
    assert events[0]["reason"] == "unsupported_route"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra_request_params",
    [{"tools": []}, {"response_schema": {"type": "object"}}],
    ids=["extra-tools", "response-schema"],
)
async def test_unprojectable_plan_reports_request_projection_unavailable(
    monkeypatch: pytest.MonkeyPatch, extra_request_params: dict[str, Any]
) -> None:
    _refuse_count(monkeypatch, "unprojectable plan must not reach countTokens")
    provider, coordinator = _budget_provider()
    provider.extra_request_params = extra_request_params

    assert await provider.request_budget(_request(), context_estimate=400) is None
    events = _unavailable_events(coordinator)
    assert len(events) == 1
    assert events[0]["reason"] == "request_projection_unavailable"


@pytest.mark.asyncio
async def test_unbuildable_plan_reports_request_plan_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _refuse_count(monkeypatch, "an unbuildable plan must not reach countTokens")
    provider, coordinator = _budget_provider()

    def explode(*_args: Any, **_kwargs: Any) -> Any:
        raise ValueError("secret-bearing plan failure")

    monkeypatch.setattr(provider, "_build_request_plan", explode)

    assert await provider.request_budget(_request(), context_estimate=400) is None
    events = _unavailable_events(coordinator)
    assert len(events) == 1
    assert events[0]["reason"] == "request_plan_unavailable"


@pytest.mark.asyncio
async def test_invalid_output_limit_reports_invalid_output_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _refuse_count(monkeypatch, "an invalid output limit must not reach countTokens")
    provider, coordinator = _budget_provider()

    assert (
        await provider.request_budget(
            ChatRequest(messages=[Message(role="user", content="Hi")]),
            context_estimate=400,
            max_tokens=0,
        )
        is None
    )
    events = _unavailable_events(coordinator)
    assert len(events) == 1
    assert events[0]["reason"] == "invalid_output_limit"


@pytest.mark.asyncio
async def test_http_status_reports_http_error_with_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _count_transport(
        monkeypatch,
        lambda request: httpx.Response(400, json={"error": {"message": "nope"}}),
    )
    provider, coordinator = _budget_provider()

    assert await provider.request_budget(_request(), context_estimate=400) is None
    events = _unavailable_events(coordinator)
    assert len(events) == 1
    assert events[0]["reason"] == "http_error"
    assert events[0]["http_status"] == 400


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [{}, {"totalTokens": "many"}, {"totalTokens": -1}, {"totalTokens": True}],
    ids=["missing", "string", "negative", "bool"],
)
async def test_malformed_count_reports_invalid_response(
    monkeypatch: pytest.MonkeyPatch, payload: dict[str, Any]
) -> None:
    _count_transport(monkeypatch, lambda request: httpx.Response(200, json=payload))
    provider, coordinator = _budget_provider()

    assert await provider.request_budget(_request(), context_estimate=400) is None
    events = _unavailable_events(coordinator)
    assert len(events) == 1
    assert events[0]["reason"] == "invalid_response"
    assert "http_status" not in events[0]


@pytest.mark.asyncio
async def test_missing_coordinator_still_states_the_same_reason(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """With no hooks channel the reason is still visible -- as a warning."""
    _refuse_count(monkeypatch, "unknown model must not reach countTokens")
    provider = _provider()
    provider.coordinator = None

    with caplog.at_level("WARNING"):
        assert (
            await provider.request_budget(
                _request(), context_estimate=400, model="gemini-9.9-unverified"
            )
            is None
        )
    assert any("unsupported_model" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_failing_diagnostic_hook_does_not_become_a_product_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A broken subscriber must not turn a None count into a raised error."""
    _refuse_count(monkeypatch, "unknown model must not reach countTokens")
    provider = _provider()
    hooks = _RaisingHooks()
    provider.coordinator = _RecordingCoordinator(hooks)  # type: ignore[assignment]

    assert (
        await provider.request_budget(
            _request(), context_estimate=400, model="gemini-9.9-unverified"
        )
        is None
    )
    assert len(hooks.events) == 1


@pytest.mark.asyncio
async def test_failing_diagnostic_hook_does_not_spoil_a_successful_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _count_transport(monkeypatch, _ok_count)
    provider = _provider()
    provider.coordinator = _RecordingCoordinator(_RaisingHooks())  # type: ignore[assignment]

    decision = await provider.request_budget(_request(), context_estimate=400)
    assert decision is not None
    assert decision["estimated_input_tokens"] == 100


@pytest.mark.asyncio
async def test_cancelled_count_propagates_without_emitting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def receive(request: httpx.Request) -> httpx.Response:
        started.set()
        await release.wait()
        return httpx.Response(200, json={"totalTokens": 100})

    _count_transport(monkeypatch, receive)
    provider, coordinator = _budget_provider()

    task = asyncio.create_task(
        provider.request_budget(_request(), context_estimate=400)
    )
    await asyncio.wait_for(started.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert _unavailable_events(coordinator) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    [object(), 123, "gemini-unknown model", "gemini-" + "x" * 200],
    ids=["object", "int", "whitespace", "overlong"],
)
async def test_unsafe_model_values_are_omitted_from_telemetry(
    monkeypatch: pytest.MonkeyPatch, model: Any
) -> None:
    """Arbitrary caller-supplied model input is never serialized into an event."""
    _refuse_count(monkeypatch, "an unsupported model must not reach countTokens")
    provider, coordinator = _budget_provider()

    assert (
        await provider.request_budget(_request(), context_estimate=400, model=model)
        is None
    )
    events = _unavailable_events(coordinator)
    assert len(events) == 1
    assert events[0]["reason"] == "unsupported_model"
    assert "model" not in events[0]


@pytest.mark.asyncio
async def test_diagnostics_carry_no_secret_payload_or_exception_text(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Seeded secrets must appear in neither the event nor the log record."""
    secret = "SEEDED-API-KEY-8f3a21"
    payload_marker = "SEEDED-PROMPT-CONTENT-4b19de"
    exception_marker = "SEEDED-EXCEPTION-TEXT-77c0aa"

    def explode(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(exception_marker)

    _count_transport(monkeypatch, explode)
    provider = _provider()
    provider._api_key = secret
    coordinator = _RecordingCoordinator()
    provider.coordinator = coordinator  # type: ignore[assignment]

    with caplog.at_level("DEBUG"):
        assert (
            await provider.request_budget(
                ChatRequest(
                    messages=[Message(role="user", content=payload_marker)],
                    max_output_tokens=321,
                ),
                context_estimate=400,
            )
            is None
        )

    events = _unavailable_events(coordinator)
    assert len(events) == 1
    assert events[0]["reason"] == "http_error"
    serialized = json.dumps(events[0])
    logged = "\n".join(record.getMessage() for record in caplog.records)
    for marker in (secret, payload_marker, exception_marker):
        assert marker not in serialized
        assert marker not in logged
