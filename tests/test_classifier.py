from mi_router.classifier import CATEGORIES, classify
from mi_router.models import ChatCompletionRequest


def req(text: str, **kwargs) -> ChatCompletionRequest:
    return ChatCompletionRequest(messages=[{"role": "user", "content": text}], **kwargs)


def test_simple_question():
    cls = classify(req("What is the capital of Japan?"))
    assert cls.category == "simple_question"
    assert cls.complexity < 0.35


def test_summarization():
    assert classify(req("Summarize this article about caching strategies")).category == "summarization"


def test_translation():
    assert classify(req("Translate this sentence to Arabic")).category == "translation"


def test_basic_coding():
    cls = classify(req("Write a function that reverses a string in Python"))
    assert cls.category == "basic_coding"


def test_complex_coding_long_prompt():
    text = "```python\n" + "\n".join(f"def step_{i}(): return {i}" for i in range(60)) + "\n```\n" \
           "Refactor this module to be async and add tests."
    cls = classify(req(text))
    assert cls.category == "complex_coding"
    assert cls.complexity > 0.4


def test_debugging_traceback():
    cls = classify(req("I get this error:\nTraceback (most recent call last):\nValueError: bad value"))
    assert cls.category == "debugging"
    assert any("error" in s for s in cls.signals)


def test_math_reasoning():
    assert classify(req("Prove that the derivative of x^2 is 2x and compute the integral")).category == "math_reasoning"


def test_architecture_design():
    cls = classify(req("Design a scalable multi-tenant architecture and discuss trade-offs"))
    assert cls.category == "architecture_design"
    assert cls.complexity > 0.4


def test_multimodal():
    request = ChatCompletionRequest(messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "what is in this image"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ],
    }])
    assert classify(request).needs_vision is True
    assert classify(request).category == "multimodal"


def test_tools_requirement_detected():
    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "What's the weather?"}],
        tools=[{"type": "function", "function": {"name": "weather", "parameters": {}}}],
    )
    assert classify(request).needs_tools is True


def test_every_category_is_reachable_and_valid():
    samples = {
        "simple_question": "What is DNS?",
        "summarization": "Summarize this text",
        "translation": "Translate to french",
        "basic_coding": "Write a function to add two numbers",
        "complex_coding": "Implement a full REST service with auth, database, and tests",
        "debugging": "Fix this error: KeyError: 'id'",
        "math_reasoning": "Calculate the eigenvalues of this matrix",
        "research": "Research and compare vector databases",
        "architecture_design": "Design the system architecture for a payments platform",
    }
    for category, text in samples.items():
        cls = classify(req(text))
        assert cls.category == category, (category, cls.category)
        assert cls.category in CATEGORIES
        assert 0 <= cls.complexity <= 1
        assert cls.prompt_tokens > 0
