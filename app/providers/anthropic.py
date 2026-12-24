"""Anthropic Messages API adapter."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.providers.base import (
    BaseHTTPProvider,
    ChatRequest,
    ChatResult,
    ProviderError,
    ProviderErrorKind,
    StreamChunk,
    Usage,
    map_httpx_error,
)

_STOP_MAP = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "stop",
    "refusal": "content_filter",
}
_STREAM_ERROR_KINDS = {
    "overloaded_error": ProviderErrorKind.RATE_LIMITED,
    "rate_limit_error": ProviderErrorKind.RATE_LIMITED,
    "api_error": ProviderErrorKind.HTTP_5XX,
    "authentication_error": ProviderErrorKind.AUTH_ERROR,
    "permission_error": ProviderErrorKind.AUTH_ERROR,
    "not_found_error": ProviderErrorKind.MODEL_NOT_FOUND,
    "invalid_request_error": ProviderErrorKind.BAD_REQUEST,
    "request_too_large": ProviderErrorKind.BAD_REQUEST,
}


class AnthropicAdapter(BaseHTTPProvider):
    provider_type = "anthropic"

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise ProviderError(
                ProviderErrorKind.AUTH_ERROR,
                "Provider API key is not configured",
                provider=self.name,
            )
        return {
            "x-api-key": self.api_key,
            "anthropic-version": str(self.config.get("api_version", "2023-06-01")),
        }

    def _payload(self, request: ChatRequest, *, stream: bool) -> dict[str, Any]:
        system_parts: list[str] = []
        conversation: list[dict[str, str]] = []
        for message in request.messages:
            if message.role == "system":
                system_parts.append(message.content)
                continue
            role = "assistant" if message.role == "assistant" else "user"
            if conversation and conversation[-1]["role"] == role:
                conversation[-1]["content"] += "\n\n" + message.content
            else:
                conversation.append({"role": role, "content": message.content})
        if not conversation:
            conversation.append({"role": "user", "content": "(continue)"})
        if conversation[0]["role"] != "user":
            conversation.insert(0, {"role": "user", "content": "(continue)"})

        payload: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_tokens,
            "messages": conversation,
            "stream": stream,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.stop:
            payload["stop_sequences"] = list(request.stop)
        return payload

    async def chat(self, request: ChatRequest) -> ChatResult:
        headers = self._headers()
        try:
            response = await self._client.post(
                self._url("/v1/messages"), json=self._payload(request, stream=False), headers=headers
            )
        except httpx.HTTPError as exc:
            raise map_httpx_error(exc, provider=self.name, model=request.model) from exc
        if response.status_code >= 400:
            raise self._http_error(
                response, response.text, model=request.model, extract_message=self._extract_error_message
            )
        try:
            data = response.json()
            blocks = data.get("content") or []
            content = "".join(
                str(block.get("text", ""))
                for block in blocks
                if isinstance(block, dict) and block.get("type") == "text"
            )
            stop_reason = data.get("stop_reason")
            usage_data = data.get("usage") or {}
            usage = None
            if "input_tokens" in usage_data or "output_tokens" in usage_data:
                usage = Usage(
                    input_tokens=_optional_int(usage_data.get("input_tokens")),
                    output_tokens=_optional_int(usage_data.get("output_tokens")),
                )
        except (ValueError, TypeError, AttributeError) as exc:
            raise ProviderError(
                ProviderErrorKind.INVALID_RESPONSE,
                "Anthropic response was malformed",
                provider=self.name,
                model=request.model,
            ) from exc
        return ChatResult(
            content=content, finish_reason=_STOP_MAP.get(str(stop_reason or "end_turn"), "stop"), usage=usage
        )

    async def stream_chat(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        headers = self._headers()
        try:
            async with self._client.stream(
                "POST",
                self._url("/v1/messages"),
                json=self._payload(request, stream=True),
                headers=headers,
            ) as response:
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", errors="replace")
                    raise self._http_error(
                        response,
                        body,
                        model=request.model,
                        extract_message=self._extract_error_message,
                    )
                input_tokens: int | None = None
                output_tokens: int | None = None
                saw_stop = False
                async for raw_line in response.aiter_lines():
                    line = raw_line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str:
                        continue
                    try:
                        event = json.loads(data_str)
                    except ValueError as exc:
                        raise ProviderError(
                            ProviderErrorKind.INVALID_RESPONSE,
                            "Anthropic stream returned invalid JSON",
                            provider=self.name,
                            model=request.model,
                        ) from exc
                    event_type = event.get("type")
                    if event_type == "error":
                        err = event.get("error") or {}
                        kind = _STREAM_ERROR_KINDS.get(
                            str(err.get("type")), ProviderErrorKind.HTTP_5XX
                        )
                        raise ProviderError(
                            kind,
                            str(err.get("message") or "Anthropic stream error"),
                            provider=self.name,
                            model=request.model,
                        )
                    if event_type == "message_start":
                        usage = (event.get("message") or {}).get("usage") or {}
                        input_tokens = _optional_int(usage.get("input_tokens"))
                    elif event_type == "content_block_delta":
                        delta = event.get("delta") or {}
                        if delta.get("type") == "text_delta" and isinstance(delta.get("text"), str):
                            if delta["text"]:
                                yield StreamChunk(delta=delta["text"])
                    elif event_type == "message_delta":
                        usage = event.get("usage") or {}
                        if "output_tokens" in usage:
                            output_tokens = _optional_int(usage.get("output_tokens"))
                        delta = event.get("delta") or {}
                        stop_reason = delta.get("stop_reason")
                        stream_usage = Usage(input_tokens=input_tokens, output_tokens=output_tokens)
                        yield StreamChunk(
                            finish_reason=_STOP_MAP.get(str(stop_reason or "end_turn"), "stop"),
                            usage=stream_usage if stream_usage.is_complete() else None,
                        )
                    elif event_type == "message_stop":
                        saw_stop = True
                        break
                if not saw_stop:
                    raise ProviderError(
                        ProviderErrorKind.INVALID_RESPONSE,
                        "Anthropic stream ended before message_stop",
                        provider=self.name,
                        model=request.model,
                    )
        except ProviderError:
            raise
        except httpx.HTTPError as exc:
            raise map_httpx_error(exc, provider=self.name, model=request.model) from exc

    async def health_check(self) -> bool:
        await self.list_models()
        return True

    async def list_models(self) -> list[str]:
        headers = self._headers()
        try:
            response = await self._client.get(self._url("/v1/models"), headers=headers)
        except httpx.HTTPError as exc:
            raise map_httpx_error(exc, provider=self.name, model=None) from exc
        if response.status_code >= 400:
            raise self._http_error(
                response, response.text, model=None, extract_message=self._extract_error_message
            )
        try:
            data = response.json()
            return [str(item["id"]) for item in data.get("data", []) if "id" in item]
        except (ValueError, AttributeError, TypeError, KeyError) as exc:
            raise ProviderError(
                ProviderErrorKind.INVALID_RESPONSE, "Anthropic models response was malformed"
            ) from exc

    @staticmethod
    def _extract_error_message(body: str) -> str | None:
        try:
            data = json.loads(body)
            if isinstance(data, dict):
                err = data.get("error")
                if isinstance(err, dict) and err.get("message"):
                    return str(err["message"])
                if data.get("message"):
                    return str(data["message"])
        except (ValueError, TypeError):
            pass
        return body[:300] if body else None


def _optional_int(value: Any) -> int | None:
    return int(value) if value is not None else None
