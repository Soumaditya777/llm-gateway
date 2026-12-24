"""OpenAI-compatible chat completion schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core.config import Settings
from app.providers.base import ChatMessage as ProviderChatMessage
from app.providers.base import ChatRequest

_UNSUPPORTED_PARAMS = {
    "tools",
    "functions",
    "tool_choice",
    "logprobs",
    "top_logprobs",
    "audio",
    "modalities",
}


class TextContentPart(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["text"]
    text: str


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: Literal["system", "user", "assistant"]
    content: str | list[TextContentPart]

    @field_validator("role", mode="before")
    @classmethod
    def _normalize_role(cls, value: Any) -> Any:
        if isinstance(value, str) and value == "developer":
            return "system"
        return value

    def text_content(self) -> str:
        if isinstance(self.content, str):
            return self.content
        return "".join(part.text for part in self.content)


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="ignore")

    include_usage: bool = False


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = Field(min_length=1, max_length=128)
    messages: list[ChatMessage] = Field(min_length=1, max_length=500)
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    stop: str | list[str] | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    seed: int | None = None
    presence_penalty: float | None = Field(default=None, ge=-2, le=2)
    frequency_penalty: float | None = Field(default=None, ge=-2, le=2)
    n: int | None = None
    user: str | None = Field(default=None, max_length=256)

    @field_validator("n")
    @classmethod
    def _only_single_choice(cls, value: int | None) -> int | None:
        if value is not None and value != 1:
            raise ValueError("Only n=1 is supported by this gateway.")
        return value

    @field_validator("stop")
    @classmethod
    def _normalize_stop(cls, value: str | list[str] | None) -> list[str]:
        if value is None:
            return []
        stops = [value] if isinstance(value, str) else list(value)
        if len(stops) > 4:
            raise ValueError("At most 4 stop sequences are supported.")
        cleaned = [s for s in stops if s]
        return cleaned

    @model_validator(mode="after")
    def _validate_request(self) -> ChatCompletionRequest:
        if self.max_tokens is not None and self.max_completion_tokens is not None:
            if self.max_tokens != self.max_completion_tokens:
                raise ValueError(
                    "max_tokens and max_completion_tokens were both provided with different values."
                )
        extra = self.model_extra or {}
        for key in _UNSUPPORTED_PARAMS:
            if extra.get(key) is not None:
                raise ValueError(f"Unsupported parameter: '{key}'.")
        return self

    def resolved_max_tokens(self, settings: Settings) -> int:
        requested = self.max_tokens if self.max_tokens is not None else self.max_completion_tokens
        if requested is None:
            return min(settings.default_max_tokens, settings.max_output_tokens_limit)
        if requested > settings.max_output_tokens_limit:
            raise ValueError(
                f"Requested max_tokens ({requested}) exceeds the gateway limit "
                f"({settings.max_output_tokens_limit})."
            )
        return requested

    def to_provider_messages(self) -> list[ProviderChatMessage]:
        return [ProviderChatMessage(role=m.role, content=m.text_content()) for m in self.messages]

    def to_provider_request(self, *, remote_model: str, max_tokens: int) -> ChatRequest:
        return ChatRequest(
            model=remote_model,
            messages=self.to_provider_messages(),
            max_tokens=max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            stop=list(self.stop or []),
            seed=self.seed,
            presence_penalty=self.presence_penalty,
            frequency_penalty=self.frequency_penalty,
        )


class UsageSchema(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class AssistantMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: AssistantMessage
    finish_reason: str


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: UsageSchema


class ModelObject(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str = "llm-gateway"


class ModelListResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelObject]
