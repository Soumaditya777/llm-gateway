"""Google Gemini (Generative Language API) adapter."""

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
    http_status_error,
    map_httpx_error,
)

_FINISH_MAP = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
    "BLOCKLIST": "content_filter",
    "PROHIBITED_CONTENT": "content_filter",
    "SPII": "content_filter",
    "MALFORMED_FUNCTION_CALL": "stop",
    "OTHER": "stop",
}


class GeminiAdapter(BaseHTTPProvider):
    provider_type = "gemini"

    @property
    def _api_version(self) -> str:
        return str(self.config.get("api_version", "v1beta"))

    def _require_key(self) -> str:
        if not self.api_key:
            raise ProviderError(
                ProviderErrorKind.AUTH_ERROR,
                "Provider API key is not configured",
                provider=self.name,
            )
        return self.api_key

    @staticmethod
    def _model_path(model: str) -> str:
        return model if model.startswith("models/") else f"models/{model}"

    def _payload(self, request: ChatRequest) -> dict[str, Any]:
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        for message in request.messages:
            if message.role == "system":
                system_parts.append(message.content)
                continue
            role = "model" if message.role == "assistant" else "user"
            if contents and contents[-1]["role"] == role:
                contents[-1]["parts"].append({"text": message.content})
            else:
                contents.append({"role": role, "parts": [{"text": message.content}]})
        if not contents:
            contents.append({"role": "user", "parts": [{"text": "(continue)"}]})

        generation_config: dict[str, Any] = {"maxOutputTokens": request.max_tokens, "candidateCount": 1}
        if request.temperature is not None:
            generation_config["temperature"] = request.temperature
        if request.top_p is not None:
            generation_config["topP"] = request.top_p
        if request.stop:
            generation_config["stopSequences"] = list(request.stop)
        payload: dict[str, Any] = {"contents": contents, "generationConfig": generation_config}
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        return payload

    async def chat(self, request: ChatRequest) -> ChatResult:
        key = self._require_key()
        url = self._url(f"/{self._api_version}/{self._model_path(request.model)}:generateContent")
        try:
            response = await self._client.post(url, params={"key": key}, json=self._payload(request))
        except httpx.HTTPError as exc:
            raise map_httpx_error(exc, provider=self.name, model=request.model) from exc
        if response.status_code >= 400:
            raise self._error(response, response.text, request.model)
        try:
            data = response.json()
            content, finish, usage = self._parse_candidate(data)
        except (ValueError, TypeError, AttributeError, KeyError) as exc:
            raise ProviderError(
                ProviderErrorKind.INVALID_RESPONSE,
                "Gemini response was malformed",
                provider=self.name,
                model=request.model,
            ) from exc
        return ChatResult(content=content, finish_reason=finish, usage=usage)

    async def stream_chat(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        key = self._require_key()
        url = self._url(
            f"/{self._api_version}/{self._model_path(request.model)}:streamGenerateContent"
        )
        try:
            async with self._client.stream(
                "POST", url, params={"key": key, "alt": "sse"}, json=self._payload(request)
            ) as response:
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", errors="replace")
                    raise self._error(response, body, request.model)
                saw_finish = False
                async for raw_line in response.aiter_lines():
                    line = raw_line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str:
                        continue
                    try:
                        data = json.loads(data_str)
                        candidates = data.get("candidates") or []
                        if not candidates:
                            feedback = data.get("promptFeedback") or {}
                            if feedback.get("blockReason"):
                                raise ProviderError(
                                    ProviderErrorKind.BAD_REQUEST,
                                    "Content blocked by provider safety filters",
                                    provider=self.name,
                                    model=request.model,
                                )
                            continue
                        candidate = candidates[0] or {}
                        parts = (candidate.get("content") or {}).get("parts") or []
                        text = "".join(
                            str(part.get("text", ""))
                            for part in parts
                            if isinstance(part, dict) and "text" in part
                        )
                        finish_raw = candidate.get("finishReason")
                        finish = _FINISH_MAP.get(str(finish_raw), "stop") if finish_raw else None
                        usage = self._parse_usage(data.get("usageMetadata"))
                    except ProviderError:
                        raise
                    except (ValueError, TypeError, AttributeError) as exc:
                        raise ProviderError(
                            ProviderErrorKind.INVALID_RESPONSE,
                            "Gemini stream returned a malformed chunk",
                            provider=self.name,
                            model=request.model,
                        ) from exc
                    if finish:
                        saw_finish = True
                    if text or finish or usage is not None:
                        yield StreamChunk(delta=text, finish_reason=finish, usage=usage)
                if not saw_finish:
                    raise ProviderError(
                        ProviderErrorKind.INVALID_RESPONSE,
                        "Gemini stream ended without a finishReason",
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
        key = self._require_key()
        try:
            response = await self._client.get(
                self._url(f"/{self._api_version}/models"), params={"key": key}
            )
        except httpx.HTTPError as exc:
            raise map_httpx_error(exc, provider=self.name, model=None) from exc
        if response.status_code >= 400:
            raise self._error(response, response.text, None)
        try:
            data = response.json()
            names = []
            for item in data.get("models", []):
                name = str(item.get("name", ""))
                names.append(name.removeprefix("models/"))
            return [n for n in names if n]
        except (ValueError, TypeError, AttributeError) as exc:
            raise ProviderError(
                ProviderErrorKind.INVALID_RESPONSE, "Gemini models response was malformed"
            ) from exc

    # -- helpers ---------------------------------------------------------
    def _error(self, response: httpx.Response, body: str, model: str | None) -> ProviderError:
        error = http_status_error(
            response.status_code,
            body,
            provider=self.name,
            model=model,
            extract_message=self._extract_error_message,
            retry_after=response.headers.get("retry-after"),
        )
        # Gemini reports invalid API keys as HTTP 400 INVALID_ARGUMENT.
        if (
            error.kind == ProviderErrorKind.BAD_REQUEST
            and "api key" in error.message.lower()
        ):
            return ProviderError(
                ProviderErrorKind.AUTH_ERROR,
                error.message,
                provider=self.name,
                model=model,
                status_code=response.status_code,
            )
        return error

    def _parse_candidate(self, data: dict[str, Any]) -> tuple[str, str, Usage | None]:
        candidates = data.get("candidates") or []
        if not candidates:
            feedback = data.get("promptFeedback") or {}
            reason = feedback.get("blockReason")
            if reason:
                raise ProviderError(
                    ProviderErrorKind.BAD_REQUEST,
                    "Content blocked by provider safety filters",
                    provider=self.name,
                )
            raise ValueError("no candidates")
        candidate = candidates[0] or {}
        parts = (candidate.get("content") or {}).get("parts") or []
        content = "".join(
            str(part.get("text", "")) for part in parts if isinstance(part, dict) and "text" in part
        )
        finish = _FINISH_MAP.get(str(candidate.get("finishReason") or "STOP"), "stop")
        usage = self._parse_usage(data.get("usageMetadata"))
        return content, finish, usage

    @staticmethod
    def _parse_usage(metadata: Any) -> Usage | None:
        if not isinstance(metadata, dict):
            return None
        prompt = metadata.get("promptTokenCount")
        completion = metadata.get("candidatesTokenCount")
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
