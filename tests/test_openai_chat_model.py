"""Tests for the OpenAI-compatible chat-model adapter.

Everything here is mocked: no network, no provider account, no model.  The
adapter's contract is the same as the local one - a LangChain message list
in, one answer out, one prompt-log stage recorded - so these tests pin the
request shape, the response parsing and the two stage slots.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

import agent as agent_module
import prompt_log
import pytest
from config import (
    AgentConfig,
    IntentConfig,
    LLMConfig,
    PromptConfig,
    RetrievalConfig,
)
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from openai_chat_model import OpenAICompatibleChatModel


class FakeResponse:
    def __init__(self, payload: dict):
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _model(**overrides) -> OpenAICompatibleChatModel:
    values = {
        "model_name": "test-model",
        "base_url": "http://127.0.0.1:11434/v1",
        "api_key": "secret",
        "max_new_tokens": 123,
        "temperature": 0.1,
        "prompt_stage": "final",
    }
    values.update(overrides)
    return OpenAICompatibleChatModel(**values)


def test_generate_sends_the_messages_and_records_the_stage(monkeypatch):
    calls: list[dict] = []

    def fake_urlopen(request, timeout):
        calls.append({
            "url": request.full_url,
            "headers": dict(request.header_items()),
            "body": json.loads(request.data.decode("utf-8")),
            "timeout": timeout,
        })
        return FakeResponse({
            "choices": [{"message": {"content": "A grounded answer."}}],
            "usage": {"prompt_tokens": 17, "completion_tokens": 9},
        })

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    prompt_log.reset()

    result = _model()._generate([
        SystemMessage(content="SYSTEM"),
        HumanMessage(content="earlier question"),
        AIMessage(content="earlier answer"),
        HumanMessage(content="current question"),
    ])

    assert result.generations[0].message.content == "A grounded answer."
    assert calls[0]["url"] == "http://127.0.0.1:11434/v1/chat/completions"
    assert calls[0]["headers"]["Authorization"] == "Bearer secret"
    assert calls[0]["body"] == {
        "model": "test-model",
        "messages": [
            {"role": "system", "content": "SYSTEM"},
            {"role": "user", "content": "earlier question"},
            {"role": "assistant", "content": "earlier answer"},
            {"role": "user", "content": "current question"},
        ],
        "stream": False,
        "max_tokens": 123,
        "temperature": 0.1,
    }

    record = prompt_log.snapshot()
    assert record["stages"]["final"]["system_prompt"] == "SYSTEM"
    assert record["stages"]["final"]["user_prompt"] == "current question"
    assert record["stages"]["final"]["output"] == "A grounded answer."
    assert record["stages"]["final"]["prompt_tokens"] == 17
    assert record["stages"]["final"]["generated_tokens"] == 9
    assert record["model"] == "test-model"


def test_summarization_uses_its_own_prompt_log_slot(monkeypatch):
    monkeypatch.setattr(
        urllib.request, "urlopen",
        lambda request, timeout: FakeResponse({
            "choices": [{"message": {"content": "Summary."}}],
        }),
    )
    prompt_log.reset()

    _model(
        prompt_stage="summarization",
        max_new_tokens=32,
        temperature=0.0,
    )._generate([SystemMessage(content="S"), HumanMessage(content="Q")])

    stage = prompt_log.snapshot()["stages"]["summarization"]
    assert stage["output"] == "Summary."
    assert stage["system_prompt"] == "S"


def test_a_full_chat_completions_url_is_not_doubled(monkeypatch):
    seen = {}

    def fake_urlopen(request, timeout):
        seen["url"] = request.full_url
        return FakeResponse({
            "choices": [{"message": {"content": "ok"}}],
        })

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    _model(
        base_url="https://example.test/v1/chat/completions",
    )._generate([HumanMessage(content="Q")])

    assert seen["url"] == "https://example.test/v1/chat/completions"


def test_academic_cloud_trailing_slash_reaches_the_right_route(monkeypatch):
    seen = {}

    def fake_urlopen(request, timeout):
        seen["url"] = request.full_url
        return FakeResponse({
            "choices": [{"message": {"content": "ok"}}],
        })

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    _model(
        base_url="https://chat-ai.academiccloud.de/v1/",
    )._generate([HumanMessage(content="Q")])

    assert seen["url"] == (
        "https://chat-ai.academiccloud.de/v1/chat/completions"
    )


def test_a_content_part_list_is_joined(monkeypatch):
    monkeypatch.setattr(
        urllib.request, "urlopen",
        lambda request, timeout: FakeResponse({
            "choices": [{
                "message": {
                    "content": [
                        {"type": "text", "text": "first "},
                        {"type": "text", "text": "second"},
                    ],
                },
            }],
        }),
    )

    result = _model()._generate([HumanMessage(content="Q")])

    assert result.generations[0].message.content == "first second"


def test_reasoning_content_is_the_answer_when_content_is_empty(monkeypatch):
    """DeepSeek V4 returns a reasoning-only turn with ``content`` blank."""
    monkeypatch.setattr(
        urllib.request, "urlopen",
        lambda request, timeout: FakeResponse({
            "choices": [{
                "message": {
                    "content": "   ",
                    "reasoning_content": "The finding means the TR is missing.",
                },
                "finish_reason": "stop",
            }],
        }),
    )
    prompt_log.reset()

    result = _model()._generate([HumanMessage(content="Q")])

    assert result.generations[0].message.content == (
        "The finding means the TR is missing."
    )
    assert prompt_log.snapshot()["stages"]["final"]["output"] == (
        "The finding means the TR is missing."
    )


def test_a_plain_reasoning_field_is_also_accepted(monkeypatch):
    monkeypatch.setattr(
        urllib.request, "urlopen",
        lambda request, timeout: FakeResponse({
            "choices": [{
                "message": {
                    "content": "",
                    "reasoning": "A usable answer.",
                },
                "finish_reason": "stop",
            }],
        }),
    )

    result = _model()._generate([HumanMessage(content="Q")])

    assert result.generations[0].message.content == "A usable answer."


def test_a_truncated_reasoning_turn_is_retried_with_more_room(monkeypatch):
    calls: list[dict] = []
    replies = [
        FakeResponse({
            "choices": [{
                "message": {
                    "content": "",
                    "reasoning_content": "partial thinking",
                },
                "finish_reason": "length",
            }],
        }),
        FakeResponse({
            "choices": [{
                "message": {"content": "finished answer"},
                "finish_reason": "stop",
            }],
        }),
    ]

    def fake_urlopen(request, timeout):
        calls.append(json.loads(request.data.decode("utf-8")))
        return replies.pop(0)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    result = _model()._generate([HumanMessage(content="Q")])

    assert result.generations[0].message.content == "finished answer"
    assert len(calls) == 2
    assert calls[0]["max_tokens"] == 123
    assert calls[1]["max_tokens"] == 246


def test_a_truncated_answer_is_retried_before_it_is_returned(monkeypatch):
    calls: list[dict] = []
    replies = [
        FakeResponse({
            "choices": [{
                "message": {"content": "Problem: this answer stops"},
                "finish_reason": "length",
            }],
        }),
        FakeResponse({
            "choices": [{
                "message": {
                    "content": "Problem: this answer stops in the middle.",
                },
                "finish_reason": "stop",
            }],
        }),
    ]

    def fake_urlopen(request, timeout):
        calls.append(json.loads(request.data.decode("utf-8")))
        return replies.pop(0)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    result = _model()._generate([HumanMessage(content="Q")])

    assert result.generations[0].message.content == (
        "Problem: this answer stops in the middle."
    )
    assert len(calls) == 2
    assert calls[0]["max_tokens"] == 123
    assert calls[1]["max_tokens"] == 246


def test_a_persistently_empty_answer_lists_what_was_tried(monkeypatch):
    calls: list[dict] = []

    def fake_urlopen(request, timeout):
        calls.append(json.loads(request.data.decode("utf-8")))
        return FakeResponse({
            "choices": [{
                "message": {"content": ""},
                "finish_reason": "stop",
            }],
            "usage": {"completion_tokens": 0},
        })

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    with pytest.raises(RuntimeError, match="finish_reason='stop'"):
        _model()._generate([HumanMessage(content="Q")])

    assert len(calls) == 3
    assert [call["max_tokens"] for call in calls] == [123, 246, 492]


def test_no_choices_is_a_clear_error(monkeypatch):
    monkeypatch.setattr(
        urllib.request, "urlopen",
        lambda request, timeout: FakeResponse({"choices": []}),
    )

    with pytest.raises(RuntimeError, match="no answer choices"):
        _model()._generate([HumanMessage(content="Q")])


def test_an_http_error_keeps_the_provider_message(monkeypatch):
    import io

    def fake_urlopen(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url, 401, "Unauthorized", {},
            io.BytesIO(b'{"error": {"message": "Invalid API key"}}'),
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    with pytest.raises(RuntimeError, match="Invalid API key"):
        _model()._generate([HumanMessage(content="Q")])


def test_an_empty_model_is_rejected_before_the_request(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("no request should be attempted")

    monkeypatch.setattr(urllib.request, "urlopen", fail)

    with pytest.raises(ValueError, match="No model is configured"):
        _model(model_name="")._generate([HumanMessage(content="Q")])


def test_classify_does_not_record_a_prompt_stage(monkeypatch):
    monkeypatch.setattr(
        urllib.request, "urlopen",
        lambda request, timeout: FakeResponse({
            "choices": [{"message": {"content": "EXPLAIN"}}],
        }),
    )
    prompt_log.reset()

    answer = _model().classify("SYS", "Classify this")

    assert answer == "EXPLAIN"
    assert prompt_log.snapshot() is None


def test_generate_response_uses_the_same_path(monkeypatch):
    monkeypatch.setattr(
        urllib.request, "urlopen",
        lambda request, timeout: FakeResponse({
            "choices": [{"message": {"content": "legacy answer"}}],
        }),
    )

    answer = _model().generate_response(
        "SYS", "Q?", history=[
            {"role": "user", "content": "h1"},
            {"role": "assistant", "content": "a1"},
        ],
    )

    assert answer == "legacy answer"


def test_agent_uses_the_remote_provider_for_both_stages(monkeypatch):
    class ForbiddenLocalClient:
        def __init__(self, *args, **kwargs):
            raise AssertionError("the local LLM must not be constructed")

    class FakePlanner:
        def __init__(self, llm, retriever, **kwargs):
            self.llm = llm
            self.retriever = retriever
            self.summarizer = kwargs.get("summarizer")
            self.summarization_prompt = kwargs.get("summarization_prompt")

    monkeypatch.setattr(agent_module, "LLMClient", ForbiddenLocalClient)
    monkeypatch.setattr(agent_module, "build_retriever", lambda cfg: object())
    monkeypatch.setattr(agent_module, "KBRetriever", lambda core: core)
    monkeypatch.setattr(agent_module, "Planner", FakePlanner)

    config = AgentConfig(
        llm=LLMConfig(
            provider="openai",
            api_base_url="http://provider.test/v1",
            api_key="token",
            api_model="remote-model",
            max_new_tokens=777,
        ),
        intent=IntentConfig(mode="explain"),
        prompt=PromptConfig(summarization_prompt="STAGE A CUSTOM"),
    )
    built = agent_module.Agent(config=config)

    assert isinstance(built.chat_model, OpenAICompatibleChatModel)
    assert isinstance(built.summarizer_model, OpenAICompatibleChatModel)
    assert built.chat_model.model_name == "remote-model"
    assert built.chat_model.prompt_stage == "final"
    assert built.chat_model.max_new_tokens == 777
    assert built.summarizer_model.prompt_stage == "summarization"
    assert built.summarizer_model.temperature == 0.0
    # The planner receives both remote adapters; Stage A is not silently
    # left on the local backend when the provider is remote.
    assert built.planner.llm is built.chat_model
    assert built.planner.summarizer is built.summarizer_model
    assert built.planner.summarization_prompt == "STAGE A CUSTOM"
    # The legacy flat entry point is the same backend, not a local client.
    assert built.llm is built.chat_model


def test_agent_builds_no_retriever_when_the_knowledge_base_is_off(monkeypatch):
    class ForbiddenLocalClient:
        def __init__(self, *args, **kwargs):
            raise AssertionError("the local LLM must not be constructed")

    class FakePlanner:
        def __init__(self, llm, retriever, **kwargs):
            self.llm = llm
            self.retriever = retriever
            self.summarizer = kwargs.get("summarizer")

    def forbidden(*args, **kwargs):
        raise AssertionError("the knowledge base must not be opened")

    monkeypatch.setattr(agent_module, "LLMClient", ForbiddenLocalClient)
    monkeypatch.setattr(agent_module, "build_retriever", forbidden)
    monkeypatch.setattr(agent_module, "KBRetriever", forbidden)
    monkeypatch.setattr(agent_module, "Planner", FakePlanner)

    config = AgentConfig(
        llm=LLMConfig(
            provider="openai",
            api_base_url="http://provider.test/v1",
            api_key="token",
            api_model="remote-model",
        ),
        retrieval=RetrievalConfig(use_knowledge_base=False),
        intent=IntentConfig(mode="explain"),
    )
    built = agent_module.Agent(config=config)

    assert built.retriever is None
    assert built.kb_retriever is None
    assert built.planner.retriever is None
