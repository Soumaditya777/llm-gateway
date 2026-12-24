"""HTTP contract tests for provider adapters using httpx.MockTransport."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from app.providers.anthropic import AnthropicAdapter
from app.providers.base import ChatMessage, ChatRequest, ProviderError, ProviderErrorKind
from app.providers.gemini import GeminiAdapter
from app.providers.ollama import OllamaAdapter
from app.providers.openai import OpenAIAdapter


def make_request(
    model: str = "test-model",
    *,
    messages: list[ChatMessage] | None = None,
    max_tokens: int = 50,
) -> ChatRequest:
    return ChatRequest(
        model=model,
        messages=messages
        or [
            ChatMessage("system", "Be terse."),
            ChatMessage("user", "Hello"),
        ],
        max_tokens=max_tokens,
        temperature=0.25,
        top_p=0.8,
        stop=["STOP"],
        seed=7,
        presence_penalty=0.1,
        frequency_penalty=0.2,
    )


def build(adapter_cls: type, handler, **overrides: Any):
    kwargs: dict[str, Any] = {
        "name": "test-provider",
        "base_url": "http://provider.local",
        "api_key": "sk-test",
        "config": {},
        "connect_timeout": 1.0,
        "read_timeout": 1.0,
        "transport": httpx.MockTransport(handler),
    }
    kwargs.update(overrides)
    return adapter_cls(**kwargs)


def body_json(request: httpx.Request) -> dict[str, Any]:
    return json.loads(request.content.decode("utf-8"))


# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_ollama_chat_payload_and_response() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "message": {"role": "assistant", "content": "hi from ollama"},
                "done": True,
                "done_reason": "length",
                "prompt_eval_count": 11,
                "eval_count": 4,
            },
        )

    adapter = build(
        OllamaAdapter,
        handler,
        config={"keep_alive": "5m", "options": {"num_ctx": 4096, "temperature": 0.9}},
    )
    result = await adapter.chat(make_request())
    await adapter.aclose()

    assert result.content == "hi from ollama"
    assert result.finish_reason == "length"
    assert result.usage is not None
    assert (result.usage.input_tokens, result.usage.output_tokens) == (11, 4)
    assert len(seen) == 1
    assert seen[0].method == "POST"
    assert str(seen[0].url) == "http://provider.local/api/chat"
    payload = body_json(seen[0])
    assert payload["model"] == "test-model"
    assert payload["stream"] is False
    assert payload["keep_alive"] == "5m"
    assert payload["messages"] == [
        {"role": "system", "content": "Be terse."},
        {"role": "user", "content": "Hello"},
    ]
    assert payload["options"]["num_ctx"] == 4096
    assert payload["options"]["num_predict"] == 50
    assert payload["options"]["temperature"] == 0.25  # request overrides provider default
    assert payload["options"]["top_p"] == 0.8
    assert payload["options"]["stop"] == ["STOP"]
    assert payload["options"]["seed"] == 7


@pytest.mark.asyncio
async def test_ollama_stream_ndjson_and_truncation() -> None:
    captured: list[httpx.Request] = []
    lines = "\n".join(
        [
            json.dumps({"message": {"content": "hel"}, "done": False}),
            json.dumps({"message": {"content": "lo"}, "done": False}),
            json.dumps(
                {
                    "message": {"content": ""},
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 8,
                    "eval_count": 3,
                }
            ),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, text=lines)

    adapter = build(OllamaAdapter, handler)
    chunks = [chunk async for chunk in adapter.stream_chat(make_request())]
    assert "".join(c.delta for c in chunks) == "hello"
    assert chunks[-1].finish_reason == "stop"
    assert chunks[-1].usage is not None
    assert (chunks[-1].usage.input_tokens, chunks[-1].usage.output_tokens) == (8, 3)
    assert body_json(captured[0])["stream"] is True

    def truncated(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=json.dumps({"message": {"content": "x"}, "done": False}))

    adapter2 = build(OllamaAdapter, truncated)
    with pytest.raises(ProviderError) as exc_info:
        _ = [chunk async for chunk in adapter2.stream_chat(make_request())]
    assert exc_info.value.kind == ProviderErrorKind.INVALID_RESPONSE
    await adapter.aclose()
    await adapter2.aclose()


@pytest.mark.asyncio
async def test_ollama_http_errors_and_tags_endpoints() -> None:
    status = {"code": 500, "headers": {}}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "test-model"}, {"name": "other"}]})
        return httpx.Response(status["code"], json={"error": "upstream boom"}, headers=status["headers"])

    adapter = build(OllamaAdapter, handler)
    with pytest.raises(ProviderError) as exc_info:
        await adapter.chat(make_request())
    assert exc_info.value.kind == ProviderErrorKind.HTTP_5XX
    assert exc_info.value.message == "upstream boom"
    assert exc_info.value.status_code == 500

    status["code"] = 429
    status["headers"] = {"Retry-After": "7"}
    with pytest.raises(ProviderError) as rate_limited:
        await adapter.chat(make_request())
    assert rate_limited.value.kind == ProviderErrorKind.RATE_LIMITED
    assert rate_limited.value.retry_after_seconds == 7.0

    status["code"] = 401
    status["headers"] = {}
    with pytest.raises(ProviderError) as auth_error:
        await adapter.chat(make_request())
    assert auth_error.value.kind == ProviderErrorKind.AUTH_ERROR

    assert await adapter.health_check() is True
    assert await adapter.list_models() == ["test-model", "other"]
    await adapter.aclose()


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_openai_chat_and_stream_contract() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        payload = body_json(request)
        if payload["stream"]:
            sse = "\n\n".join(
                [
                    'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":"Hi"},"finish_reason":null}]}',
                    'data: {"choices":[{"index":0,"delta":{"content":" there"},"finish_reason":null}]}',
                    'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}',
                    'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}',
                    "data: [DONE]",
                ]
            )
            return httpx.Response(200, text=sse)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-upstream",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hi from OpenAI"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
            },
        )

    adapter = build(OpenAIAdapter, handler, config={"organization": "org-123"})
    result = await adapter.chat(make_request())
    assert result.content == "Hi from OpenAI"
    assert result.finish_reason == "stop"
    assert result.usage is not None
    assert (result.usage.input_tokens, result.usage.output_tokens) == (12, 6)
    assert seen[0].headers["authorization"] == "Bearer sk-test"
    assert seen[0].headers["openai-organization"] == "org-123"
    assert str(seen[0].url) == "http://provider.local/chat/completions"
    payload = body_json(seen[0])
    assert payload["model"] == "test-model"
    assert payload["max_tokens"] == 50
    assert payload["stream"] is False
    assert "stream_options" not in payload
    assert payload["stop"] == ["STOP"]

    chunks = [chunk async for chunk in adapter.stream_chat(make_request())]
    assert "".join(c.delta for c in chunks) == "Hi there"
    assert [c.finish_reason for c in chunks if c.finish_reason] == ["stop"]
    usage_chunks = [c for c in chunks if c.usage is not None]
    assert len(usage_chunks) == 1
    assert (usage_chunks[0].usage.input_tokens, usage_chunks[0].usage.output_tokens) == (10, 5)
    stream_payload = body_json(seen[1])
    assert stream_payload["stream"] is True
    assert stream_payload["stream_options"] == {"include_usage": True}
    await adapter.aclose()


@pytest.mark.asyncio
async def test_openai_errors_and_missing_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            json={"error": {"message": "slow down", "type": "rate_limit_error"}},
            headers={"Retry-After": "3"},
        )

    adapter = build(OpenAIAdapter, handler)
    with pytest.raises(ProviderError) as exc_info:
        await adapter.chat(make_request())
    assert exc_info.value.kind == ProviderErrorKind.RATE_LIMITED
    assert exc_info.value.message == "slow down"
    assert exc_info.value.retry_after_seconds == 3.0
    await adapter.aclose()

    no_key = build(OpenAIAdapter, handler, api_key="")
    with pytest.raises(ProviderError) as missing:
        await no_key.chat(make_request())
    assert missing.value.kind == ProviderErrorKind.AUTH_ERROR
    await no_key.aclose()

    def truncated_stream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text='data: {"choices":[{"index":0,"delta":{"content":"partial"},"finish_reason":null}]}',
        )

    truncated = build(OpenAIAdapter, truncated_stream)
    with pytest.raises(ProviderError) as exc_info:
        _ = [chunk async for chunk in truncated.stream_chat(make_request())]
    assert exc_info.value.kind == ProviderErrorKind.INVALID_RESPONSE
    await truncated.aclose()


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_anthropic_chat_and_stream_contract() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        payload = body_json(request)
        if payload["stream"]:
            events = [
                {
                    "type": "message_start",
                    "message": {"usage": {"input_tokens": 14, "output_tokens": 0}},
                },
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "!"}},
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": 3},
                },
                {"type": "message_stop"},
            ]
            body = "".join(f"event: x\ndata: {json.dumps(event)}\n\n" for event in events)
            return httpx.Response(200, text=body)
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "ignore me"},
                    {"type": "text", "text": "Hi from Anthropic"},
                ],
                "stop_reason": "max_tokens",
                "usage": {"input_tokens": 12, "output_tokens": 6},
            },
        )

    adapter = build(
        AnthropicAdapter,
        handler,
        config={"api_version": "2023-06-01"},
    )
    messages = [
        ChatMessage("system", "Be terse."),
        ChatMessage("user", "Hello"),
        ChatMessage("assistant", "Hi"),
        ChatMessage("user", "Again"),
    ]
    result = await adapter.chat(make_request("claude-test", messages=messages))
    assert result.content == "Hi from Anthropic"
    assert result.finish_reason == "length"
    assert result.usage is not None
    assert (result.usage.input_tokens, result.usage.output_tokens) == (12, 6)

    request = seen[0]
    assert str(request.url) == "http://provider.local/v1/messages"
    assert request.headers["x-api-key"] == "sk-test"
    assert request.headers["anthropic-version"] == "2023-06-01"
    payload = body_json(request)
    assert payload["model"] == "claude-test"
    assert payload["system"] == "Be terse."
    assert payload["max_tokens"] == 50
    assert payload["stream"] is False
    assert payload["messages"] == [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi"},
        {"role": "user", "content": "Again"},
    ]
    assert payload["stop_sequences"] == ["STOP"]

    chunks = [chunk async for chunk in adapter.stream_chat(make_request("claude-test", messages=messages))]
    assert "".join(c.delta for c in chunks) == "Hello!"
    finish = [c for c in chunks if c.finish_reason]
    assert len(finish) == 1 and finish[0].finish_reason == "stop"
    assert finish[0].usage is not None
    assert (finish[0].usage.input_tokens, finish[0].usage.output_tokens) == (14, 3)
    assert body_json(seen[1])["stream"] is True
    await adapter.aclose()


@pytest.mark.asyncio
async def test_anthropic_stream_error_event_and_missing_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        event = {
            "type": "error",
            "error": {"type": "overloaded_error", "message": "Overloaded"},
        }
        return httpx.Response(200, text=f"event: error\ndata: {json.dumps(event)}\n\n")

    adapter = build(AnthropicAdapter, handler)
    with pytest.raises(ProviderError) as exc_info:
        _ = [chunk async for chunk in adapter.stream_chat(make_request())]
    assert exc_info.value.kind == ProviderErrorKind.RATE_LIMITED
    assert exc_info.value.message == "Overloaded"
    await adapter.aclose()

    no_key = build(AnthropicAdapter, handler, api_key="")
    with pytest.raises(ProviderError) as missing:
        await no_key.chat(make_request())
    assert missing.value.kind == ProviderErrorKind.AUTH_ERROR
    await no_key.aclose()


# ---------------------------------------------------------------------------
# Gemini
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_gemini_chat_and_stream_contract() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        payload = body_json(request)
        if ":streamGenerateContent" in request.url.path:
            events = [
                {
                    "candidates": [
                        {
                            "content": {"parts": [{"text": "Hi "}]},
                            "finishReason": None,
                        }
                    ]
                },
                {
                    "candidates": [
                        {
                            "content": {"parts": [{"text": "Gemini"}]},
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 5},
                },
            ]
            return httpx.Response(
                200, text="".join(f"data: {json.dumps(e)}\n\n" for e in events)
            )
        assert payload["contents"]
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"parts": [{"text": "Hi from Gemini"}]},
                        "finishReason": "MAX_TOKENS",
                    }
                ],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 4},
            },
        )

    adapter = build(GeminiAdapter, handler, api_key="gm-key")
    messages = [
        ChatMessage("system", "Be terse."),
        ChatMessage("user", "Hello"),
        ChatMessage("assistant", "Hi"),
        ChatMessage("user", "Again"),
    ]
    result = await adapter.chat(make_request("gemini-2.0-flash", messages=messages))
    assert result.content == "Hi from Gemini"
    assert result.finish_reason == "length"
    assert result.usage is not None
    assert (result.usage.input_tokens, result.usage.output_tokens) == (10, 4)

    request = seen[0]
    assert request.url.path == "/v1beta/models/gemini-2.0-flash:generateContent"
    assert request.url.params["key"] == "gm-key"
    payload = body_json(request)
    assert payload["systemInstruction"] == {"parts": [{"text": "Be terse."}]}
    assert payload["contents"] == [
        {"role": "user", "parts": [{"text": "Hello"}]},
        {"role": "model", "parts": [{"text": "Hi"}]},
        {"role": "user", "parts": [{"text": "Again"}]},
    ]
    assert payload["generationConfig"] == {
        "maxOutputTokens": 50,
        "candidateCount": 1,
        "temperature": 0.25,
        "topP": 0.8,
        "stopSequences": ["STOP"],
    }

    chunks = [chunk async for chunk in adapter.stream_chat(make_request("gemini-2.0-flash"))]
    assert "".join(c.delta for c in chunks) == "Hi Gemini"
    finish = [c for c in chunks if c.finish_reason]
    assert len(finish) == 1 and finish[0].finish_reason == "stop"
    assert finish[0].usage is not None
    assert (finish[0].usage.input_tokens, finish[0].usage.output_tokens) == (9, 5)
    assert seen[1].url.params["alt"] == "sse"
    await adapter.aclose()


@pytest.mark.asyncio
async def test_gemini_invalid_key_is_auth_error_and_models_listing() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={"models": [{"name": "models/gemini-2.0-flash"}, {"name": "models/gemini-1.5"}]},
            )
        return httpx.Response(
            400,
            json={"error": {"message": "API key not valid. Please pass a valid API key."}},
        )

    adapter = build(GeminiAdapter, handler, api_key="bad-key")
    with pytest.raises(ProviderError) as exc_info:
        await adapter.chat(make_request("gemini-2.0-flash"))
    assert exc_info.value.kind == ProviderErrorKind.AUTH_ERROR
    assert await adapter.list_models() == ["gemini-2.0-flash", "gemini-1.5"]
    assert await adapter.health_check() is True
    await adapter.aclose()
