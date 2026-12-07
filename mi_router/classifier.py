"""Deterministic request classification.

Rules and weights only - no external model call is required to classify a request,
so routing decisions are reproducible and testable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .models import ChatCompletionRequest

CATEGORIES = [
    "simple_question",
    "summarization",
    "translation",
    "basic_coding",
    "complex_coding",
    "debugging",
    "math_reasoning",
    "research",
    "architecture_design",
    "multimodal",
]

CODE_FENCE = re.compile(r"```")
_TRACEBACK = re.compile(
    r"(traceback|stack trace|exception|error:|errno|segfault|nullpointer|undefined is not|"
    r"TypeError|ValueError|KeyError|ImportError|SyntaxError)", re.IGNORECASE)
_MATH = re.compile(
    r"(prove|derive|integral|derivative|matrix|probability|theorem|equation|calculate|"
    r"simulate|statistic|optimize the following|algorithm complexity)", re.IGNORECASE)
_ARCH = re.compile(
    r"(architecture|design a|system design|trade-?off|scalab|microservice|migration plan|"
    r"schema design|adr|bounded context|tech stack)", re.IGNORECASE)
_RESEARCH = re.compile(
    r"(research|compare|survey|state of the art|literature|benchmark|evaluate options|"
    r"pros and cons)", re.IGNORECASE)
_SUMMARY = re.compile(r"(summari[sz]e|tl;?dr|condense|shorten|abstract of)", re.IGNORECASE)
_TRANSLATE = re.compile(r"(translate|in arabic|in french|in spanish|to english|بالعربية|ترجم)", re.IGNORECASE)
_SIMPLE = re.compile(
    r"(what is|who is|define|meaning of|how do i spell|capital of|convert \d|list \d)", re.IGNORECASE)
_BUILD = re.compile(
    r"(implement|refactor|write\b.*?\b(function|class|module|service|script|test|endpoint)|"
    r"add (a )?feature|create (a|an)|build (a|an)|api endpoint|migration|unit test)", re.IGNORECASE)
_COMPLEX_BUILD = re.compile(
    r"(full|complete|end-to-end|production|from scratch|entire|with tests|and tests|"
    r"multiple files|monorepo)", re.IGNORECASE)

CODE_KEYWORDS = (
    "def ", "class ", "function ", "const ", "import ", "return ", "{", "}", "async ",
    "SELECT ", "docker", "npm ", "pip ", "git ",
)


@dataclass
class TaskClassification:
    category: str
    complexity: float
    signals: list[str] = field(default_factory=list)
    prompt_tokens: int = 0
    expected_output_tokens: int = 512
    needs_vision: bool = False
    needs_tools: bool = False
    needs_long_context: bool = False

    def to_dict(self) -> dict:
        return {
            "category": self.category,
            "complexity": round(self.complexity, 4),
            "signals": self.signals,
            "prompt_tokens": self.prompt_tokens,
            "expected_output_tokens": self.expected_output_tokens,
            "needs_vision": self.needs_vision,
            "needs_tools": self.needs_tools,
            "needs_long_context": self.needs_long_context,
        }


def _looks_like_code(text: str) -> bool:
    if CODE_FENCE.search(text):
        return True
    return sum(1 for kw in CODE_KEYWORDS if kw in text) >= 2


def classify(request: ChatCompletionRequest, prompt_tokens: int | None = None) -> TaskClassification:
    text = request.text_prompt()
    words = len(text.split())
    tokens = prompt_tokens if prompt_tokens is not None else max(1, int(len(text) / 4))
    signals: list[str] = []
    code = _looks_like_code(text)
    has_vision = request.has_image()

    if has_vision:
        signals.append("image content present")

    category = "simple_question"
    if _TRANSLATE.search(text):
        category = "translation"
        signals.append("translation phrasing")
    elif _SUMMARY.search(text):
        category = "summarization"
        signals.append("summarization phrasing")
    elif _TRACEBACK.search(text):
        category = "debugging"
        signals.append("error/traceback vocabulary")
    elif _MATH.search(text):
        category = "math_reasoning"
        signals.append("mathematical/reasoning vocabulary")
    elif _ARCH.search(text):
        category = "architecture_design"
        signals.append("architecture vocabulary")
    elif _RESEARCH.search(text):
        category = "research"
        signals.append("research/comparison vocabulary")
    elif code or _BUILD.search(text):
        if _COMPLEX_BUILD.search(text):
            category = "complex_coding"
            signals.append("multi-part implementation phrasing")
        elif code and (words > 120 or _ARCH.search(text) or "```" in text):
            category = "complex_coding"
            signals.append("multi-block code or long implementation")
        elif words > 250:
            category = "complex_coding"
            signals.append("long implementation request")
        else:
            category = "basic_coding"
            signals.append("code present" if code else "implementation phrasing")
    elif _SIMPLE.search(text) and words < 60:
        category = "simple_question"
        signals.append("short factual question")
    else:
        signals.append("default factual/conversational")

    if has_vision:
        category = "multimodal"

    # complexity: length, reasoning, code, constraints
    length_factor = min(1.0, tokens / 6000.0)
    complexity = 0.15 + 0.45 * length_factor
    if category == "architecture_design":
        complexity += 0.28
        signals.append(f"{category} prior is high complexity")
    elif category in {"complex_coding", "math_reasoning"}:
        complexity += 0.22
        signals.append(f"{category} prior is high complexity")
    if category in {"basic_coding", "debugging", "research"}:
        complexity += 0.1
    if _looks_like_code(text):
        complexity += 0.05
    if request.tools:
        signals.append("tools requested")
    if words > 1500:
        complexity += 0.1
        signals.append("very long prompt")
    if category == "simple_question" and words < 30:
        complexity = min(complexity, 0.25)
    complexity = round(max(0.05, min(1.0, complexity)), 4)

    expected_output = 256
    if category in {"complex_coding", "architecture_design", "research"}:
        expected_output = 1400
    elif category in {"basic_coding", "debugging", "math_reasoning", "summarization"}:
        expected_output = 700
    if request.max_tokens or request.max_completion_tokens:
        expected_output = min(expected_output, int(request.max_tokens or request.max_completion_tokens or expected_output))

    return TaskClassification(
        category=category,
        complexity=complexity,
        signals=signals,
        prompt_tokens=tokens,
        expected_output_tokens=max(64, expected_output),
        needs_vision=bool(request.require_vision or has_vision),
        needs_tools=bool(request.tools),
        needs_long_context=tokens > 16000,
    )
