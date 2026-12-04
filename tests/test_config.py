"""Tests for the configuration module."""

import json
import os

import pytest

import config as config_module
from config import AgentConfig, RetrievalConfig, load_config, save_config


def test_defaults():
    cfg = load_config(config_file="__no_such_config__.json")  # force defaults
    assert cfg.llm.model_name == "unsloth/Qwen3-1.7B-unsloth-bnb-4bit"
    assert cfg.llm.max_new_tokens == 512
    assert cfg.llm.provider == "local"
    assert cfg.llm.active_model_name == cfg.llm.model_name
    assert cfg.llm.uses_remote_provider is False
    assert cfg.retrieval.use_knowledge_base is True
    assert cfg.retrieval.knowledge_base_dir == "./knowledge-base"
    assert cfg.retrieval.min_best_score == 3.0
    assert cfg.retrieval.lazy_raw_content is True
    assert cfg.retrieval.retriever_type == "embedding"
    assert cfg.retrieval.embedding_model == "BAAI/bge-small-en-v1.5"
    assert cfg.intent.mode == "auto"
    assert cfg.intent.classifier == "llm"
    assert cfg.prompt.system_prompt == ""
    assert cfg.prompt.summarization_prompt == ""
    assert cfg.prompt.include_dataset_structure is True
    assert cfg.prompt.include_file_content is True
    assert cfg.prompt.effective_system_prompt.startswith(
        "# BIDS Assistant — System Prompt"
    )
    assert cfg.prompt.effective_summarization_prompt.startswith(
        "You are the evidence summarizer"
    )


def test_agent_drops_each_optional_evidence_section_independently():
    from agent import Agent
    from config import PromptConfig

    agent = object.__new__(Agent)
    agent.config = AgentConfig(prompt=PromptConfig(
        include_dataset_structure=False,
        include_file_content=False,
    ))

    assert agent._dataset_structure("tree") is None
    assert agent._file_content("digest") is None

    agent.config.prompt.include_dataset_structure = True
    assert agent._dataset_structure("tree") == "tree"
    assert agent._file_content("digest") is None

    agent.config.prompt.include_file_content = True
    assert agent._file_content("digest") == "digest"


def test_a_whitespace_prompt_is_the_builtin_prompt():
    cfg = load_config(config_file="__no_such_config__.json")
    cfg.prompt.system_prompt = "   \n  "
    cfg.prompt.summarization_prompt = "   \n  "
    assert cfg.prompt.effective_system_prompt.lstrip().startswith(
        "# BIDS Assistant — System Prompt"
    )
    assert cfg.prompt.effective_summarization_prompt.startswith(
        "You are the evidence summarizer"
    )


def test_json_file_overrides_defaults(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps({
        "llm": {"model_name": "Qwen/Qwen3-4B", "max_new_tokens": 512},
        "retrieval": {"min_best_score": 5.0, "default_top_k": 5},
    }), encoding="utf-8")
    cfg = load_config(config_file=cfg_file)
    assert cfg.llm.model_name == "Qwen/Qwen3-4B"
    assert cfg.llm.max_new_tokens == 512
    assert cfg.retrieval.min_best_score == 5.0
    assert cfg.retrieval.default_top_k == 5
    # untouched defaults survive
    assert cfg.llm.temperature == 0.2
    assert cfg.retrieval.knowledge_base_dir == "./knowledge-base"


def test_env_overrides_file_and_defaults(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps({"llm": {"max_new_tokens": 256}}), encoding="utf-8")

    monkeypatch.setenv("BIDS_AGENT_LLM_MAX_NEW_TOKENS", "900")
    monkeypatch.setenv("BIDS_AGENT_RETRIEVER_KNOWLEDGE_BASE_DIR", "./my-kb")
    monkeypatch.setenv("BIDS_AGENT_LLM_ENABLE_THINKING", "false")

    cfg = load_config(config_file=cfg_file)
    assert cfg.llm.max_new_tokens == 900       # env beats file
    assert cfg.retrieval.knowledge_base_dir == "./my-kb"
    assert cfg.llm.enable_thinking is False
    assert cfg.llm.model_name == "unsloth/Qwen3-1.7B-unsloth-bnb-4bit"


def test_unknown_keys_ignored(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps({"llm": {"bogus_key": 1}}), encoding="utf-8")
    cfg = load_config(config_file=cfg_file)
    assert not hasattr(cfg.llm, "bogus_key")


def test_missing_config_file_falls_back_to_defaults(tmp_path):
    cfg = load_config(config_file=tmp_path / "nope.json")
    assert cfg.llm.model_name == "unsloth/Qwen3-1.7B-unsloth-bnb-4bit"


def test_module_singleton_is_agent_config():
    assert isinstance(config_module.CONFIG, AgentConfig)
    assert isinstance(config_module.CONFIG.retrieval, RetrievalConfig)


def test_load_in_4bit_default():
    cfg = load_config(config_file="__no_such_config__.json")
    assert cfg.llm.load_in_4bit is False


def test_load_in_4bit_from_env(monkeypatch):
    monkeypatch.setenv("BIDS_AGENT_LLM_LOAD_IN_4BIT", "true")
    cfg = load_config(config_file="__no_such_config__.json")
    assert cfg.llm.load_in_4bit is True


def test_load_in_4bit_from_json(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps({"llm": {"load_in_4bit": True}}), encoding="utf-8")
    cfg = load_config(config_file=cfg_file)
    assert cfg.llm.load_in_4bit is True


def test_save_config_round_trips(tmp_path):
    cfg = load_config(config_file=tmp_path / "missing.json")
    cfg.llm.quantization = "4bit"
    cfg.llm.load_in_4bit = True
    cfg.llm.max_new_tokens = 321
    cfg.llm.provider = "openai"
    cfg.llm.api_base_url = "http://127.0.0.1:11434/v1"
    cfg.llm.api_key = "sk-round-trip"
    cfg.llm.api_model = "qwen2.5:7b"
    cfg.llm.api_timeout = 45.0
    cfg.retrieval.use_knowledge_base = False
    cfg.retrieval.default_top_k = 2
    cfg.retrieval.retriever_type = "embedding"
    cfg.retrieval.embedding_model = "test/embedder"
    cfg.intent.mode = "fix"
    cfg.intent.classifier = "nli"
    cfg.quality.enabled = False
    cfg.prompt.system_prompt = "Custom instructions."
    cfg.prompt.summarization_prompt = "Custom summarization."
    cfg.prompt.include_dataset_structure = False
    cfg.prompt.include_file_content = False

    path = save_config(cfg, config_file=tmp_path / "config.json")

    assert path.exists()
    assert not (tmp_path / "config.json.tmp").exists()  # atomic write cleaned up
    reloaded = load_config(config_file=path)
    assert reloaded.llm.quantization == "4bit"
    assert reloaded.llm.load_in_4bit is True
    assert reloaded.llm.max_new_tokens == 321
    assert reloaded.llm.provider == "openai"
    assert reloaded.llm.api_base_url == "http://127.0.0.1:11434/v1"
    assert reloaded.llm.api_key == "sk-round-trip"
    assert reloaded.llm.api_model == "qwen2.5:7b"
    assert reloaded.llm.api_timeout == pytest.approx(45.0)
    assert reloaded.llm.active_model_name == "qwen2.5:7b"
    assert reloaded.retrieval.use_knowledge_base is False
    assert reloaded.retrieval.default_top_k == 2
    assert reloaded.retrieval.retriever_type == "embedding"
    assert reloaded.retrieval.embedding_model == "test/embedder"
    assert reloaded.intent.mode == "fix"
    assert reloaded.intent.classifier == "nli"
    assert reloaded.quality.enabled is False
    assert reloaded.prompt.system_prompt == "Custom instructions."
    assert reloaded.prompt.summarization_prompt == "Custom summarization."
    assert reloaded.prompt.include_dataset_structure is False
    assert reloaded.prompt.include_file_content is False


def test_save_config_honours_the_config_file_env(tmp_path, monkeypatch):
    target = tmp_path / "custom.json"
    monkeypatch.setenv("BIDS_AGENT_CONFIG_FILE", str(target))

    cfg = load_config(config_file="__no_such_config__.json")
    assert save_config(cfg) == target
    assert target.exists()