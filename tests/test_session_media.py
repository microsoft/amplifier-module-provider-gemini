"""Request-scoped session-media admission, with all transports kept offline."""

from __future__ import annotations

import json
import base64
import socket
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from amplifier_core.llm_errors import InvalidRequestError, ProviderUnavailableError
from amplifier_core.utils.retry import RetryConfig
from google import genai
from amplifier_core.message_models import (
    ChatRequest, ImageBlock, Message, TextBlock, ToolCallBlock, ToolResultBlock,
)
from google.genai import types

from amplifier_module_provider_gemini import GeminiProvider


pytestmark = pytest.mark.usefixtures("offline_protocol_catalog")

NAMESPACE = "experimental.media.v1"
MODEL = "gemini-3.7-flash"


def _text(*, marked=False):
    return ChatRequest(
        messages=[
            Message(role="system", content="Synthetic system instruction"),
            Message(
                role="user",
                content=[TextBlock(text="Synthetic text request")],
                metadata={NAMESPACE: {"refs": []}} if marked else {},
            ),
        ],
        max_output_tokens=32,
    )


def _image():
    return ImageBlock(
        source={"type": "base64", "media_type": "image/png", "data": "cGl4ZWxz"}
    )


class _Capability:
    """Structural double: identity and content/options binding, never a bool stub."""

    enabled = True

    def __init__(self):
        self.prepared = {}
        self.calls = []

    def prepare(self, request, options=None):
        self.prepared[id(request)] = (
            request, request.model_dump(), dict(options or {})
        )

    def validate(self, request, *, purpose, request_options):
        self.calls.append(purpose)
        bound, snapshot, options = self.prepared[id(request)]
        if (
            bound is not request
            or snapshot != request.model_dump()
            or options != request_options
        ):
            raise ValueError("synthetic invalid private projection")
        return {"valid": True}


class _Hooks:
    def __init__(self):
        self.callback = lambda: None

    async def emit(self, name, payload):
        if name == "llm:request":
            self.callback()


@pytest.fixture
def rig(monkeypatch):
    """No real sockets or SDK clients; count uses an in-process HTTP transport."""
    def no_network(*args, **kwargs):
        raise AssertionError("session-media tests must never open a network connection")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    sdk_client_factory = genai.Client
    monkeypatch.setattr("google.genai.Client", no_network)
    for key in (
        "GOOGLE_GEMINI_BASE_URL", "GOOGLE_GENAI_USE_VERTEXAI",
        "GOOGLE_GENAI_USE_ENTERPRISE",
    ):
        monkeypatch.delenv(key, raising=False)

    sent = []
    callbacks = SimpleNamespace(before_count=lambda: None)
    real_client = httpx.AsyncClient

    def count_client(*, timeout):
        callbacks.before_count()
        return real_client(
            timeout=timeout,
            transport=httpx.MockTransport(
                lambda request: sent.append(json.loads(request.content))
                or httpx.Response(200, json={"totalTokens": 12})
            ),
        )

    monkeypatch.setattr(httpx, "AsyncClient", count_client)
    response = types.GenerateContentResponse(
        candidates=[
            types.Candidate(content=types.Content(parts=[types.Part(text="OK")]))
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=12, candidates_token_count=1, total_token_count=13
        ),
    )

    async def chunks():
        yield response

    models = SimpleNamespace(
        generate_content=AsyncMock(return_value=response),
        generate_content_stream=AsyncMock(side_effect=lambda **kwargs: chunks()),
    )
    client = SimpleNamespace(aio=SimpleNamespace(models=models))
    cap = _Capability()
    coordinator = SimpleNamespace(
        capability=cap, hooks=_Hooks(),
    )
    coordinator.get_capability = lambda name: (
        coordinator.capability if name == NAMESPACE else None
    )
    provider = GeminiProvider(
        api_key="synthetic-key",
        config={"default_model": MODEL, "max_retries": 0},
    )
    provider.coordinator = coordinator
    provider._client = client
    provider._count_route_client = client
    provider._client_uses_canonical_developer_route = True
    return SimpleNamespace(
        provider=provider, cap=cap, coordinator=coordinator, models=models, sent=sent,
        callbacks=callbacks,
        sdk_client_factory=sdk_client_factory, http_client_factory=real_client,
    )


async def _invoke(rig, request, operation):
    if operation == "budget":
        result = await rig.provider.request_budget(request, context_estimate=100)
        assert result["measurement"]["input_tokens"] == 12
        assert result["estimated_input_tokens"] >= 12
    else:
        rig.provider.use_streaming = operation == "stream"
        result = await rig.provider.complete(request)
        assert result.content[0].text == "OK"
    return result


def _assert_not_sent(rig):
    assert rig.sent == []
    rig.models.generate_content.assert_not_called()
    rig.models.generate_content_stream.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["budget", "complete", "stream"])
@pytest.mark.parametrize("capability", ["enabled", "disabled", "unbound"])
async def test_plain_text_does_not_require_a_media_witness(rig, operation, capability):
    if capability == "disabled":
        rig.cap.enabled = False
    if capability == "unbound":
        rig.coordinator.capability = None
    request = _text()
    before = request.model_dump()
    await _invoke(rig, request, operation)
    assert request.model_dump() == before
    assert rig.cap.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["budget", "complete", "stream"])
@pytest.mark.parametrize("shape", ["marked", "warning"])
async def test_prepared_media_is_validated_at_both_boundaries(rig, operation, shape):
    request = _text(marked=True)
    if shape == "warning":
        request.messages[-1].content = [
            TextBlock(text="[Image unavailable: synthetic missing bytes; no pixels supplied]")
        ]
    else:
        request.messages[-1].content.append(_image())
    rig.cap.prepare(request)
    await _invoke(rig, request, operation)
    purpose = "count" if operation == "budget" else "transport"
    assert rig.cap.calls == [purpose, purpose]


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["budget", "complete", "stream"])
@pytest.mark.parametrize("shape", ["marked", "malformed-marker"])
async def test_unprepared_media_is_refused_before_transport(rig, operation, shape):
    request = _text(marked=True)
    if shape == "malformed-marker":
        request.messages[-1].metadata[NAMESPACE] = None
    with pytest.raises(InvalidRequestError):
        await _invoke(rig, request, operation)
    _assert_not_sent(rig)


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["budget", "complete", "stream"])
@pytest.mark.parametrize("prepared", [False, True])
async def test_disabled_bound_capability_refuses_marked_media(rig, operation, prepared):
    request = _text(marked=True)
    request.messages[-1].content.append(_image())
    if prepared:
        rig.cap.prepare(request)
    rig.cap.enabled = False
    with pytest.raises(InvalidRequestError):
        await _invoke(rig, request, operation)
    _assert_not_sent(rig)
    assert rig.cap.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["budget", "complete", "stream"])
@pytest.mark.parametrize("change", ["copy", "mutate", "options", "disabled", "replaced"])
async def test_prepared_request_cannot_lose_identity_or_binding(rig, operation, change):
    request = _text(marked=True)
    rig.cap.prepare(request)
    if change == "copy":
        request = request.model_copy(deep=True)
    elif change == "mutate":
        request.messages[-1].content[0].text = "changed"
    elif change == "options":
        rig.cap.prepare(request, {"temperature": 0.25})
    elif change == "disabled":
        rig.cap.enabled = False
    elif change == "replaced":
        rig.coordinator.capability = _Capability()
    with pytest.raises(InvalidRequestError):
        await _invoke(rig, request, operation)
    _assert_not_sent(rig)


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["budget", "complete", "stream"])
@pytest.mark.parametrize(
    "change", ["marker-removal", "capability-removal", "capability-replaced", "content", "binding"]
)
async def test_hook_changes_are_revalidated_before_send(rig, operation, change):
    request = _text(marked=True)
    rig.cap.prepare(request)

    def mutate():
        if change == "marker-removal":
            request.messages[-1].metadata.clear()
        elif change == "capability-removal":
            rig.coordinator.capability = None
        elif change == "capability-replaced":
            replacement = _Capability()
            replacement.prepare(request)
            rig.coordinator.capability = replacement
        elif change == "content":
            request.messages[-1].content[0].text = "changed"
        else:
            rig.cap.prepared.clear()

    rig.coordinator.hooks.callback = mutate
    rig.callbacks.before_count = mutate
    with pytest.raises(InvalidRequestError):
        await _invoke(rig, request, operation)
    _assert_not_sent(rig)


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["budget", "complete", "stream"])
async def test_text_cannot_acquire_unprepared_media_before_send(rig, operation):
    request = _text()

    def mutate():
        request.messages[-1].metadata[NAMESPACE] = {"refs": []}

    rig.coordinator.hooks.callback = mutate
    rig.callbacks.before_count = mutate
    with pytest.raises(InvalidRequestError):
        await _invoke(rig, request, operation)
    _assert_not_sent(rig)


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["budget", "complete", "stream"])
async def test_media_shaped_tool_json_is_not_an_image_input(rig, operation):
    request = _text()
    request.messages += [
        Message(role="assistant", content=[
            ToolCallBlock(
                id="call", name="inspect_schema",
                input={"example": {"type": "image", "inlineData": "ordinary JSON"}},
            )
        ]),
        Message(role="tool", tool_call_id="call", name="inspect_schema",
                content='{"type": "image", "inlineData": "ordinary text"}'),
    ]
    await _invoke(rig, request, operation)
    assert rig.cap.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["budget", "complete", "stream"])
@pytest.mark.parametrize("envelope", [False, True])
async def test_unprepared_marked_tool_images_cannot_bypass_the_guard(rig, operation, envelope):
    request = _text()
    content = [_image()]
    if envelope:
        content = [
            ToolResultBlock(
                tool_call_id="call",
                output={"success": True, "output": [_image().model_dump()]},
            )
        ]
    request.messages.append(
        Message(
            role="tool",
            tool_call_id="call",
            name="lookup",
            content=content,
            metadata={NAMESPACE: {"refs": []}},
        )
    )
    with pytest.raises(InvalidRequestError):
        await _invoke(rig, request, operation)
    _assert_not_sent(rig)


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["budget", "complete", "stream"])
@pytest.mark.parametrize("capability", ["enabled", "disabled", "unbound"])
@pytest.mark.parametrize("model", [MODEL, "gemini-4-neon"])
@pytest.mark.parametrize("role", ["user", "tool"])
async def test_ordinary_inline_images_do_not_require_a_media_witness(
    rig, operation, capability, model, role
):
    rig.provider.default_model = model
    if capability == "disabled":
        rig.cap.enabled = False
    elif capability == "unbound":
        rig.coordinator.capability = None
    request = _text()
    if role == "tool":
        request.messages += [
            Message(role="assistant", content=[
                ToolCallBlock(id="call", name="lookup", input={})
            ]),
            Message(
                role="tool", tool_call_id="call", name="lookup",
                content=[TextBlock(text="before"), _image(), TextBlock(text="after")],
            ),
        ]
    else:
        request.messages[-1].content.append(_image())
    await _invoke(rig, request, operation)
    assert rig.cap.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["budget", "complete", "stream"])
@pytest.mark.parametrize(
    "invalid", [None, False, {"valid": False}, {"valid": 1}, {"valid": "true"}, "raises"]
)
async def test_invalid_validator_results_are_sanitized(rig, operation, invalid, caplog):
    request = _text(marked=True)
    secret = "SYNTHETIC-PRIVATE-VALIDATOR-EXCEPTION"

    def validate(*args, **kwargs):
        if invalid == "raises":
            raise ValueError(secret)
        return invalid

    rig.cap.validate = validate
    with pytest.raises(InvalidRequestError) as caught:
        await _invoke(rig, request, operation)
    assert str(caught.value) == "Gemini session media validation refused"
    assert secret not in caplog.text
    assert caught.value.__context__ is None
    _assert_not_sent(rig)


@pytest.mark.asyncio
async def test_buffered_retry_revalidates_mutated_projection(rig):
    request = _text(marked=True)
    rig.cap.prepare(request)
    rig.provider._retry_config = RetryConfig(
        max_retries=1, initial_delay=0, max_delay=0, jitter=False
    )

    async def fail_first(**kwargs):
        request.messages[-1].metadata.clear()
        raise ProviderUnavailableError("synthetic transient", retryable=True)

    rig.models.generate_content.side_effect = fail_first
    with pytest.raises(InvalidRequestError):
        await _invoke(rig, request, "complete")
    rig.models.generate_content.assert_awaited_once()
    rig.models.generate_content_stream.assert_not_called()
    assert rig.cap.calls == ["transport", "transport", "transport"]


@pytest.mark.asyncio
async def test_stream_establishment_retry_rejects_mutated_projection(rig):
    """Streaming is retried by its caller, not by the provider's buffered loop."""
    request = _text(marked=True)
    rig.cap.prepare(request)

    async def fail_establishment(**kwargs):
        request.messages[-1].content[0].text = "changed after first dispatch"
        raise ProviderUnavailableError("synthetic transient", retryable=True)

    rig.models.generate_content_stream.side_effect = fail_establishment
    with pytest.raises(ProviderUnavailableError):
        await _invoke(rig, request, "stream")
    with pytest.raises(InvalidRequestError):
        await _invoke(rig, request, "stream")
    rig.models.generate_content_stream.assert_awaited_once()
    rig.models.generate_content.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["budget", "complete", "stream"])
@pytest.mark.parametrize("shape", ["prepared-user", "prepared-tool", "legacy"])
async def test_admitted_image_bytes_reach_native_wire(rig, monkeypatch, operation, shape):
    request = _text(marked=shape != "legacy")
    if shape == "prepared-tool":
        request.messages += [
            Message(role="assistant", content=[
                ToolCallBlock(id="call", name="lookup", input={})
            ]),
            Message(
                role="tool", tool_call_id="call", name="lookup",
                content=[TextBlock(text="before"), _image(), TextBlock(text="after")],
                metadata={NAMESPACE: {"refs": []}},
            ),
        ]
    else:
        request.messages[-1].content.append(_image())
    if shape == "legacy":
        rig.coordinator.capability = None
    else:
        rig.cap.prepare(request)

    wire = []
    client = None
    if operation != "budget":
        def receive(outgoing):
            wire.append(json.loads(outgoing.content))
            response = {
                "candidates": [{"content": {"role": "model", "parts": [{"text": "OK"}]}}],
                "usageMetadata": {
                    "promptTokenCount": 12, "candidatesTokenCount": 1, "totalTokenCount": 13
                },
            }
            if operation == "stream":
                return httpx.Response(
                    200, headers={"content-type": "text/event-stream"},
                    text="data: " + json.dumps(response) + "\n\n",
                )
            return httpx.Response(200, json=response)

        # Use the real SDK serializer over an in-process HTTP transport.
        # Socket guards remain active; neither URL can be contacted.
        monkeypatch.setattr(httpx, "AsyncClient", rig.http_client_factory)
        client = rig.sdk_client_factory(
            api_key="synthetic-key",
            http_options=types.HttpOptions(
                base_url="https://wire.invalid/",
                async_client_args={"transport": httpx.MockTransport(receive)},
            ),
        )
        rig.provider._client = client
        rig.provider._count_route_client = client
        rig.provider._client_uses_canonical_developer_route = True
    try:
        await _invoke(rig, request, operation)
        payload = (
            rig.sent[0]["generateContentRequest"] if operation == "budget" else wire[0]
        )
        blobs = []

        def find_blobs(value):
            if isinstance(value, dict):
                for key, item in value.items():
                    if key in {"inlineData", "inline_data"}:
                        blobs.append(item)
                    else:
                        find_blobs(item)
            elif isinstance(value, list):
                for item in value:
                    find_blobs(item)

        find_blobs(payload)
        assert len(blobs) == 1
        assert blobs[0].get("mimeType", blobs[0].get("mime_type")) == "image/png"
        assert base64.b64decode(blobs[0]["data"], validate=True) == b"pixels"
        if shape == "prepared-tool":
            assert payload["contents"][-1]["parts"][0]["functionResponse"]["name"] == "lookup"
        else:
            assert payload["contents"][-1]["role"] == "user"
        assert len(rig.sent if operation == "budget" else wire) == 1
    finally:
        if client is not None:
            await client.aio.aclose()
            client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["budget", "complete", "stream"])
@pytest.mark.parametrize("shape", ["plain", "prepared", "copied", "warning"])
async def test_real_foundation_private_projection_protocol(rig, operation, shape):
    """Optional cross-layer proof; no Foundation dependency added to the provider."""
    media = pytest.importorskip("amplifier_foundation.session.media")

    class Store:
        session_id = "synthetic-session"
        epoch = 0
        policy = {}
        request_only_verifier = staticmethod(lambda *args, **kwargs: True)

        def __init__(self):
            self._prepared = {}

        def register_prepared(self, prepared):
            self._prepared[id(prepared.request)] = prepared

        def unregister_prepared(self, prepared):
            self._prepared.pop(id(prepared.request), None)

    store = Store()
    if shape == "warning":
        store.request_only_verifier = lambda *args, **kwargs: False
    cap = media.SessionMediaCapability(store, enabled=True)
    rig.coordinator.capability = cap
    request = _text(marked=shape != "plain")
    prepared = None
    if shape != "plain":
        request.messages[-1].content.append(_image())
        prepared = await cap.prepare_request(
            request, provider_identity={
                "provider": "gemini", "account": "synthetic", "generation": 1,
                "media_support": {
                    "v": 2, "positions": [{"message_index": 1, "role": "user"}],
                    "mime_types": ["image/png"],
                },
            },
            model=MODEL, request_options={}, purpose="transport", execution_scope="root",
        )
        request = prepared.request
        if shape == "warning":
            assert all(
                not isinstance(block, ImageBlock)
                for block in request.messages[-1].content
            )
            assert "Image unavailable" in request.messages[-1].content[-1].text
        if shape == "copied":
            request = request.model_copy(deep=True)
    try:
        if shape == "copied":
            with pytest.raises(InvalidRequestError):
                await _invoke(rig, request, operation)
            _assert_not_sent(rig)
        else:
            await _invoke(rig, request, operation)
    finally:
        if prepared is not None:
            prepared.release()
