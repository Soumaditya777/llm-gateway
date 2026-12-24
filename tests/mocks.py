"""Deterministic in-process provider adapter used by integration tests."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from app.providers.base import (
    ChatRequest,
    ChatResult,
    ProviderAdapter,
    ProviderError,
    ProviderErrorKind,
    StreamChunk,
    Usage,
)


@dataclass
class ChatScript:
    result: ChatResult | None = None
    error: BaseException | None = None
    delay: float | None = None


@dataclass
class StreamScript:
    chunks: list[StreamChunk] = field(default_factory=list)
    error: BaseException | None = None
    raise_after: int | None = None  # None -> raise before yielding anything
    first_delay: float = 0.0
    chunk_delay: float = 0.0


def ok_chat(
    content: str = "mock response",
    *,
    input_tokens: int | None = 5,
    output_tokens: int | None = 3,
    finish_reason: str = "stop",
    delay: float | None = None,
) -> ChatScript:
    usage = (
        Usage(input_tokens=input_tokens, output_tokens=output_tokens)
        if input_tokens is not None or output_tokens is not None
        else None
    )
    return ChatScript(
        result=ChatResult(content=content, finish_reason=finish_reason, usage=usage),
        delay=delay,
    )


def provider_error(kind: ProviderErrorKind = ProviderErrorKind.HTTP_5XX) -> ProviderError:
    messages = {
        ProviderErrorKind.HTTP_5XX: "upstream exploded",
        ProviderErrorKind.CONNECTION_ERROR: "connection refused",
        ProviderErrorKind.CONNECT_TIMEOUT: "connect timeout",
        ProviderErrorKind.READ_TIMEOUT: "read timeout",
        ProviderErrorKind.CONNECTION_LOST: "connection lost",
        ProviderErrorKind.RATE_LIMITED: "too many requests",
        ProviderErrorKind.AUTH_ERROR: "bad provider key",
        ProviderErrorKind.MODEL_NOT_FOUND: "missing model",
        ProviderErrorKind.BAD_REQUEST: "bad request payload",
        ProviderErrorKind.INVALID_RESPONSE: "invalid provider body",
    }
    return ProviderError(kind, messages.get(kind, "provider failure"))


def ok_stream(
    chunks: list[StreamChunk] | None = None,
    *,
    usage: tuple[int | None, int | None] | None = (6, 4),
) -> StreamScript:
    if chunks is None:
        finish_chunk = StreamChunk(
            delta="",
            finish_reason="stop",
            usage=Usage(usage[0], usage[1]) if usage is not None else None,
        )
        chunks = [StreamChunk(delta="hello "), StreamChunk(delta="world"), finish_chunk]
    return StreamScript(chunks=chunks)


class MockProvider(ProviderAdapter):
    provider_type = "mock"

    def __init__(
        self,
        name: str,
        *,
        chat_scripts: list[ChatScript] | None = None,
        stream_scripts: list[StreamScript] | None = None,
        healthy: bool = True,
        models: list[str] | None = None,
    ) -> None:
        self.name = name
        self.chat_queue: deque[ChatScript] = deque(chat_scripts or [])
        self.stream_queue: deque[StreamScript] = deque(stream_scripts or [])
        self.chat_calls = 0
        self.stream_calls = 0
        self.health_calls = 0
        self.chat_requests: list[ChatRequest] = []
        self.stream_requests: list[ChatRequest] = []
        self.healthy = healthy
        self.models = models or ["llama3.2:1b", "qwen2.5:0.5b"]

    def queue_chat(self, *scripts: ChatScript) -> None:
        self.chat_queue.extend(scripts)

    def queue_stream(self, *scripts: StreamScript) -> None:
        self.stream_queue.extend(scripts)

    async def chat(self, request: ChatRequest) -> ChatResult:
        self.chat_calls += 1
        self.chat_requests.append(request)
        script = self.chat_queue.popleft() if self.chat_queue else ok_chat()
        if script.delay:
            await asyncio.sleep(script.delay)
        if script.error is not None:
            raise script.error
        if script.result is None:
            raise provider_error(ProviderErrorKind.INVALID_RESPONSE)
        return script.result

    async def stream_chat(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        self.stream_calls += 1
        self.stream_requests.append(request)
        script = self.stream_queue.popleft() if self.stream_queue else ok_stream()
        if script.first_delay:
            await asyncio.sleep(script.first_delay)
        if script.error is not None and (script.raise_after is None or script.raise_after <= 0):
            raise script.error
        chunks = script.chunks
        if not chunks and not script.chunks and script.error is None:
            chunks = ok_stream().chunks
        for index, chunk in enumerate(chunks, start=1):
            yield chunk
            if script.chunk_delay:
                await asyncio.sleep(script.chunk_delay)
            if script.error is not None and script.raise_after == index:
                raise script.error
        if script.error is not None and script.raise_after is not None and script.raise_after > len(chunks):
            raise script.error

    async def health_check(self) -> bool:
        self.health_calls += 1
        if not self.healthy:
            raise provider_error(ProviderErrorKind.CONNECTION_ERROR)
        return True

    async def list_models(self) -> list[str]:
        return list(self.models)
