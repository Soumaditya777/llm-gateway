"""Ollama provider adapter (native ``/api/chat`` and ``/api/tags`` endpoints)."""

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


class OllamaAdapter(BaseHTTPProvider):
    provider_type = "ollama"

    async def chat(self, request: ChatRequest) -> ChatResult:
        payload = self._payload(request, stream=False)
        try:
            response = await self._client.post(self._url("/api/chat"), json=payload)
        except httpx.HTTPError as exc:
            raise map_httpx_error(exc, provider=self.name, model=request.model) from exc
        if response.status_code >= 400:
            raise self._http_error(
                response,
                response.text,
                model=request.model,
                extract_message=self._extract_error_message,
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderError(
                ProviderErrorKind.INVALID_RESPONSE,
                "Ollama returned a non-JSON response",
                provider=self.name,
                model=request.model,
            ) from exc

        if not isinstance(data, dict):
            raise ProviderError(
                ProviderErrorKind.INVALID_RESPONSE,
                "Ollama returned an unexpected response shape",
                provider=self.name,
                model=request.model,
            )
        if data.get("error"):
            raise ProviderError(
                ProviderErrorKind.BAD_REQUEST,
                self._extract_error_message(json.dumps(data)) or "Ollama returned an error",
                provider=self.name,
                model=request.model,
            )
        message = data.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ProviderError(
                ProviderErrorKind.INVALID_RESPONSE,
                "Ollama response did not include message.content",
                provider=self.name,
                model=request.model,
            )
        return ChatResult(
            content=message["content"],
            finish_reason=self._map_done_reason(data.get("done_reason")),
            usage=self._extract_usage(data),
        )

    async def stream_chat(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        payload = self._payload(request, stream=True)
        try:
            async with self._client.stream("POST", self._url("/api/chat"), json=payload) as response:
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
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except ValueError as exc:
                        raise ProviderError(
                            ProviderErrorKind.INVALID_RESPONSE,
                            "Ollama stream returned a non-JSON line",
                            provider=self.name,
                            model=request.model,
                        ) from exc
                    if not isinstance(data, dict):
                        raise ProviderError(
                            ProviderErrorKind.INVALID_RESPONSE,
                            "Ollama stream returned an unexpected chunk shape",
                            provider=self.name,
                            model=request.model,
                        )
                    if data.get("error"):
                        raise ProviderError(
                            ProviderErrorKind.HTTP_5XX,
                            self._extract_error_message(json.dumps(data))
                            or "Ollama stream returned an error",
                            provider=self.name,
                            model=request.model,
                        )
                    message = data.get("message") or {}
                    content = message.get("content") if isinstance(message, dict) else None
                    delta = content if isinstance(content, str) else ""
                    if data.get("done"):
                        saw_done = True
                        yield StreamChunk(
                            delta=delta,
                            finish_reason=self._map_done_reason(data.get("done_reason")),
                            usage=self._extract_usage(data),
                        )
                        break
                    if delta:
                        yield StreamChunk(delta=delta)
                if not saw_done:
                    raise ProviderError(
                        ProviderErrorKind.INVALID_RESPONSE,
                        "Ollama stream ended before the done event",
                        provider=self.name,
                        model=request.model,
                    )
        except ProviderError:
            raise
        except httpx.HTTPError as exc:
            raise map_httpx_error(exc, provider=self.name, model=request.model) from exc

    async def health_check(self) -> bool:
        try:
            response = await self._client.get(self._url("/api/tags"))
        except httpx.HTTPError as exc:
            raise map_httpx_error(exc, provider=self.name, model=None) from exc
        if response.status_code >= 400:
            raise self._http_error(
                response, response.text, model=None, extract_message=self._extract_error_message
            )
        return True

    async def list_models(self) -> list[str]:
        try:
            response = await self._client.get(self._url("/api/tags"))
        except httpx.HTTPError as exc:
            raise map_httpx_error(exc, provider=self.name, model=None) from exc
        if response.status_code >= 400:
            raise self._http_error(
                response, response.text, model=None, extract_message=self._extract_error_message
            )
        try:
            data = response.json()
            models = data.get("models", [])
            return [str(m["name"]) for m in models if isinstance(m, dict) and "name" in m]
        except (ValueError, AttributeError, TypeError, KeyError) as exc:
            raise ProviderError(
                ProviderErrorKind.INVALID_RESPONSE,
                "Ollama tags response was malformed",
                provider=self.name,
            ) from exc

    # -- helpers ---------------------------------------------------------
    def _payload(self, request: ChatRequest, *, stream: bool) -> dict[str, Any]:
        options: dict[str, Any] = dict(self.config.get("options") or {})
        for key, value in (
            ("temperature", request.temperature),
            ("top_p", request.top_p),
            ("num_predict", request.max_tokens),
            ("seed", request.seed),
            ("presence_penalty", request.presence_penalty),
            ("frequency_penalty", request.frequency_penalty),
        ):
            if value is not None:
                options[key] = value
        if request.stop:
            options["stop"] = list(request.stop)
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "stream": stream,
            "options": options,
        }
        if self.config.get("keep_alive") is not None:
            payload["keep_alive"] = self.config["keep_alive"]
        return payload

    @staticmethod
    def _extract_usage(data: dict[str, Any]) -> Usage | None:
        prompt = data.get("prompt_eval_count")
        completion = data.get("eval_count")
        if prompt is None and completion is None:
            return None
        return Usage(
            input_tokens=int(prompt) if prompt is not None else None,
            output_tokens=int(completion) if completion is not None else None,
        )

    @staticmethod
    def _map_done_reason(reason: Any) -> str:
        if reason in ("length", "max_tokens"):
            return "length"
        return "stop"

    def _extract_error_message(self, body: str) -> str | None:
        try:
            data = json.loads(body)
            if isinstance(data, dict):
                err = data.get("error")
                if isinstance(err, str):
                    return err
        except (ValueError, TypeError):
            pass
        return body[:300] if body else None
