from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime | None = None) -> str:
    return (dt or utcnow()).isoformat(timespec="microseconds")


ProviderKind = Literal["openai", "anthropic", "gemini", "ollama", "openai_compatible", "custom"]


class Message(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str
    content: Any = ""
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible chat completion request. Unknown fields are preserved."""

    model_config = ConfigDict(extra="allow")

    model: str = "mi-auto"
    messages: list[Message]
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    stream: bool = False
    stop: list[str] | str | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    response_format: dict[str, Any] | None = None
    user: str | None = None
    # routing extensions (accepted at top level too)
    project: str | None = None
    strategy: str | None = None
    budget_usd: float | None = None
    require_vision: bool = False
    prefer_local: bool | None = None
    min_quality: float | None = None
    routing: dict[str, Any] | None = None

    def text_prompt(self) -> str:
        parts: list[str] = []
        for msg in self.messages:
            if isinstance(msg.content, str):
                parts.append(msg.content)
            elif isinstance(msg.content, list):
                for block in msg.content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        parts.append(str(block.get("text", "")))
        if self.tools:
            parts.append(str(self.tools)[:2000])
        return "\n".join(parts)

    def has_image(self) -> bool:
        for msg in self.messages:
            if isinstance(msg.content, list):
                for block in msg.content:
                    if isinstance(block, dict) and block.get("type") in {"image_url", "image"}:
                        return True
        return False

    def routing_options(self) -> dict[str, Any]:
        opts = dict(self.routing or {})
        for key in ("project", "strategy", "budget_usd", "min_quality", "prefer_local"):
            value = getattr(self, key, None)
            if value is not None:
                opts.setdefault(key, value)
        return opts


class FunctionCall(BaseModel):
    name: str
    arguments: str


class ToolCall(BaseModel):
    id: str
    type: str = "function"
    function: FunctionCall


class AssistantMessage(BaseModel):
    role: str = "assistant"
    content: str | None = None
    tool_calls: list[ToolCall] | None = None


class Choice(BaseModel):
    index: int = 0
    message: AssistantMessage
    finish_reason: str | None = "stop"
    logprobs: None = None


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[Choice]
    usage: Usage
    system_fingerprint: str | None = None
    # routing transparency (non-standard but additive and harmless)
    mi_router: dict[str, Any] | None = None


class ProviderConfig(BaseModel):
    id: str | None = None
    name: str
    kind: ProviderKind
    base_url: str
    api_key_env: str | None = None
    api_key_set: bool = False
    enabled: bool = True
    timeout: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class CapabilityProfile(BaseModel):
    """Quality is per task category, 0..1. Never claims one model is universally best."""

    quality: dict[str, float] = Field(default_factory=dict)
    default_quality: float = 0.6
    context_window: int = 8192
    max_output: int = 4096
    supports_streaming: bool = True
    supports_vision: bool = False
    supports_tools: bool = False
    local: bool = False

    def for_category(self, category: str) -> float:
        return float(self.quality.get(category, self.default_quality))


class Pricing(BaseModel):
    input_per_mtok: float = 0.0
    output_per_mtok: float = 0.0
    cached_input_per_mtok: float | None = None
    currency: str = "USD"


class ModelSpec(BaseModel):
    id: str | None = None
    provider_id: str
    name: str
    display_name: str = ""
    capability: CapabilityProfile = Field(default_factory=CapabilityProfile)
    pricing: Pricing = Field(default_factory=Pricing)
    latency_prior_ms: float = 1500.0
    enabled: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class NormalizedResult(BaseModel):
    text: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = "stop"
    tool_calls: list[dict[str, Any]] | None = None
    raw: dict[str, Any] = Field(default_factory=dict)
    provider_reported_cost: float | None = None


class RoutingRule(BaseModel):
    id: str | None = None
    name: str
    priority: int = 100
    enabled: bool = True
    match_category: str | None = None
    match_keywords: list[str] = Field(default_factory=list)
    match_min_tokens: int | None = None
    match_max_tokens: int | None = None
    force_model: str | None = None
    force_provider: str | None = None
    strategy: str | None = None
    note: str = ""


class Budget(BaseModel):
    project: str
    limit_usd: float
    period: Literal["daily", "monthly"] = "monthly"


class RoutingDecision(BaseModel):
    category: str
    complexity: float
    strategy: str
    chosen_model: str | None
    provider: str | None
    reason: str
    candidates: list[dict[str, Any]] = Field(default_factory=list)
    classification: dict[str, Any] = Field(default_factory=dict)
    applied_rules: list[str] = Field(default_factory=list)
    estimated_cost: float = 0.0
    fallback_chain: list[str] = Field(default_factory=list)
