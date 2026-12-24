"""OpenAI-compatible provider adapter (OpenAI and OpenAI-style endpoints)."""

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

_FINISH_MAP = {"stop": "stop", "length": "length", "content_filter": "content_filter", "tool_calls": "stop"}


class OpenAIAdapter(BaseHTTPProvider):
    provider_type = "openai"

    def _auth_headers(self) -> dict[str, str]:
        if not self.api_key:
            raise ProviderError(
                ProviderErrorKind.AUTH_ERROR,
                "Provider API key is not configured",
                provider=self.name,
            )
        headers = {"Authorization": f"Bearer {self.api_key}"}
        org = self.config.get("organization")
        if org:
            headers["OpenAI-Organization"] = str(org)
        return headers

    def _payload(self, request: ChatRequest, *, stream: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "max_tokens": request.max_tokens,
            "stream": stream,
        }
        for key, value in (
            ("temperature", request.temperature),
            ("top_p", request.top_p),
            ("seed", request.seed),
            ("presence_penalty", request.presence_penalty),
            ("frequency_penalty", request.frequency_penalty),
        ):
            if value is not None:
                payload[key] = value
        if request.stop:
            payload["stop"] = request.stop
        if stream:
            payload["stream_options"] = {"include_usage": True}
        return payload

    async def chat(self, request: ChatRequest) -> ChatResult:
        headers = self._auth_headers()
        try:
            response = await self._client.post(
                self._url("/chat/completions"), json=self._payload(request, stream=False), headers=headers
            )
        except httpx.HTTPError as exc:
            raise map_httpx_error(exc, provider=self.name, model=request.model) from exc
        if response.status_code >= 400:
            raise self._http_error(
                response, response.text, model=request.model, extract_message=self._extract_error_message
            )
        try:
            data = response.json()
            choice = data["choices"][0]
            message = choice["message"]
            content = message.get("content") or ""
            if not isinstance(content, str):
                raise ValueError("content is not a string")
            finish = _FINISH_MAP.get(choice.get("finish_reason") or "stop", "stop")
            usage = self._parse_usage(data.get("usage"))
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ProviderError(
                ProviderErrorKind.INVALID_RESPONSE,
                "OpenAI-compatible response was malformed",
                provider=self.name,
                model=request.model,
            ) from exc
        return ChatResult(content=content, finish_reason=finish, usage=usage)

    async def stream_chat(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        headers = self._auth_headers()
        try:
            async with self._client.stream(
                "POST",
                self._url("/chat/completions"),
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
                saw_done = False
                async for raw_line in response.aiter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        saw_done = True
                        break
                    try:
                        data = json.loads(data_str)
                    except ValueError as exc:
                        raise ProviderError(
                            ProviderErrorKind.INVALID_RESPONSE,
                            "OpenAI-compatible stream returned invalid JSON",
                            provider=self.name,
                            model=request.model,
                        ) from exc
                    if isinstance(data, dict) and data.get("error"):
                        raise ProviderError(
                            ProviderErrorKind.HTTP_5XX,
                            self._extract_error_message(json.dumps(data)) or "Provider stream error",
                            provider=self.name,
                            model=request.model,
                        )
                    choices = data.get("choices") or []
                    usage = self._parse_usage(data.get("usage"))
                    if choices:
                        choice = choices[0] or {}
                        delta = choice.get("delta") or {}
                        content = delta.get("content")
                        finish = choice.get("finish_reason")
                        chunk = StreamChunk(
                            delta=content if isinstance(content, str) else "",
                            finish_reason=_FINISH_MAP.get(finish, finish) if finish else None,
                            usage=usage,
                        )
                        if chunk.is_meaningful():
                            yield chunk
                    elif usage is not None:
                        yield StreamChunk(usage=usage)
                if not saw_done:
                    raise ProviderError(
                        ProviderErrorKind.INVALID_RESPONSE,
                        "OpenAI-compatible stream ended before [DONE]",
                        provider=self.name,
                        model=request.model,
                    )
        except ProviderError:
            raise
        except httpx.HTTPError as exc:
            raise map_httpx_error(exc, provider=self.name, model=request.model) from exc

    async def health_check(self) -> bool:
        headers = self._auth_headers()
        try:
            response = await self._client.get(self._url("/models"), headers=headers)
        except httpx.HTTPError as exc:
            raise map_httpx_error(exc, provider=self.name, model=None) from exc
        if response.status_code >= 400:
            raise self._http_error(
                response, response.text, model=None, extract_message=self._extract_error_message
            )
        return True

    async def list_models(self) -> list[str]:
        headers = self._auth_headers()
        try:
            response = await self._client.get(self._url("/models"), headers=headers)
        except httpx.HTTPError as exc:
            raise map_httpx_error(exc, provider=self.name, model=None) from exc
        if response.status_code >= 400:
            raise self._http_error(
                response, response.text, model=None, extract_message=self._extract_error_message
            )
        try:
            return [str(item["id"]) for item in response.json().get("data", []) if "id" in item]
        except (ValueError, AttributeError, TypeError, KeyError) as exc:
            raise ProviderError(
                ProviderErrorKind.INVALID_RESPONSE, "OpenAI-compatible models response was malformed"
            ) from exc

    @staticmethod
    def _parse_usage(usage: Any) -> Usage | None:
        if not isinstance(usage, dict):
            return None
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
        if prompt is None and completion is None:
            return None
        return Usage(
            input_tokens=int(prompt) if prompt is not None else None,
            output_tokens=int(completion) if completion is not None else None,
        )

    @staticmethod
    def _extract_error_message(body: str) -> str | None:
        try:
            data = json.loads(body)
            err = data.get("error") if isinstance(data, dict) else None
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"])
            if isinstance(err, str):
                return err
        except (ValueError, TypeError):
            pass
        return body[:300] if body else None
