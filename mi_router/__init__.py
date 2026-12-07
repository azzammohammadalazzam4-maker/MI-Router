"""MI-Router: intelligent model routing between applications and AI providers."""

from .classifier import TaskClassification, classify
from .config import Settings, get_settings
from .db import RouterStore
from .gateway import Gateway, RoutingFailed
from .models import ChatCompletionRequest, Message as ChatMessage
from .providers import build_adapter
from .router import Router, RoutingDecision
from .cost import estimate_cost, estimate_tokens

__version__ = "1.0.0"

__all__ = [
    "TaskClassification",
    "classify",
    "Settings",
    "get_settings",
    "RouterStore",
    "Gateway",
    "RoutingFailed",
    "ChatCompletionRequest",
    "ChatMessage",
    "build_adapter",
    "Router",
    "RoutingDecision",
    "estimate_cost",
    "estimate_tokens",
    "__version__",
]
