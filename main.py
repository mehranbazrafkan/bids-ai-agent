"""
BIDS AI Agent — Flask server.

Endpoints:
  POST /predict          - submit an issue + user prompt, get the agent response
  POST /prompt           - assemble the prompt /predict would send, no generation
  POST /prompt/log       - the same prompt as one plain-text export file
  GET  /config           - current configuration + what hardware it runs on
  PUT  /config           - update configuration (thinking, GPU/CPU, model, etc.)
  GET  /models           - list available LLM model names (+ what is local)
  POST /models/download  - download a model in the background
  POST /models/download/cancel - stop that download, keeping fetched bytes
  GET  /models/download/status - progress of that download, in bytes
  GET  /health           - cheap liveness check (not request-logged)
  GET  /status           - what the process is doing: loading or writing
"""

from __future__ import annotations

import os
import platform
import time
import logging
import warnings
from typing import Any, Dict, List, Optional

# Suppress noisy progress bars and Laya warnings
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", category=RuntimeWarning)

from flask import Flask, Response, jsonify, request

import agent_state
import model_downloads
from agent import Agent
from config import CONFIG, save_config
import prompt_log
from prompt_sections import sections_for_record

# ---------------------------------------------------------------------------
# Logging — keep only our own messages
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("bids_agent")
logger.setLevel(logging.INFO)

# Silence noisy third-party loggers
for noisy_logger in [
    "werkzeug", "httpx", "httpcore", "huggingface_hub", "transformers",
    "retriever", "laya", "filelock",
]:
    logging.getLogger(noisy_logger).setLevel(logging.WARNING)

# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------

app = Flask(__name__)

# Singleton agent (lazy-initialized on first request)
_agent: Optional[Agent] = None


def _get_agent() -> Agent:
    """Lazy-initialize the agent singleton."""
    global _agent
    if _agent is None:
        _agent = Agent()
    return _agent


@app.before_request
def _start_timer():
    """Store request start time for duration logging."""
    request._start_time = time.perf_counter()


@app.after_request
def _log_duration(response):
    """Log request durations, but not health/OpenAI-probe chatter."""
    # A health probe may target /health or the OpenAI-compatible
    # /v1/models discovery endpoint, and a waiting client polls /status
    # several times a second. None of them says anything a log needs to;
    # logging them only hides the requests that matter.
    if (
        request.path in ("/health", "/status")
        or request.path.startswith("/v1/")
    ):
        return response
    duration = time.perf_counter() - getattr(request, "_start_time", 0)
    logger.info(f"{request.method} {request.path} - {response.status_code} - {duration:.2f}s")
    return response


@app.route("/health", methods=["GET"])
def health():
    """Cheap liveness check; not logged and never loads a model."""
    return jsonify({"status": "ok"})


@app.route("/status", methods=["GET"])
def status():
    """What this process is doing, for a client waiting on ``/predict``.

    ``/predict`` blocks until the answer exists, so a desktop app cannot
    tell "reading the checkpoint into memory" from "writing the answer"
    by watching its own request. It polls this instead: ``loading`` is the
    wait before generation, ``generating`` the one it shows a clock for.
    Cheap and read-only — like ``/health``, it never touches the model.
    """
    return jsonify(agent_state.snapshot())


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

def _history_from(data: Any) -> Optional[List[Dict[str, str]]]:
    """Turn whatever arrived under ``history`` into what the planner wants.

    The desktop app keeps its transcript so a follow-up question has the
    earlier ones to stand on, and it sends all of it: a conversation cut
    off part way is a model that has forgotten what it was told. Anything
    malformed — a stray string, a message with no content, a role that
    means nothing here — is dropped rather than passed through to the
    prompt builder.
    """
    raw = data.get("history") if isinstance(data, dict) else None
    if not isinstance(raw, list):
        return None

    out: List[Dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").strip().lower()
        content = str(item.get("content") or "").strip()
        if role not in ("user", "assistant") or not content:
            continue
        out.append({"role": role, "content": content})
    return out or None


#: Ceiling on the two evidence fields, in characters. The desktop app
#: compiles them down before sending (a condensed tree, a file digest),
#: so this is the backstop for anything else that posts here: a prompt
#: is the wrong place to discover a runaway field.
EVIDENCE_LIMIT = 40_000


def _text_from(data: Any, key: str) -> Optional[str]:
    """One optional text field of ``/predict``, or ``None``.

    Absent, blank or not a string all mean the same thing to the
    planner: this request carries no such evidence, and the prompt
    builder leaves its section out rather than printing an empty one.
    """
    value = data.get(key) if isinstance(data, dict) else None
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value:
        return None
    if len(value) > EVIDENCE_LIMIT:
        value = value[:EVIDENCE_LIMIT] + "\n… (truncated by the agent)"
    return value


def _hardware() -> Dict[str, Any]:
    """What PyTorch can generate on — no model is loaded to answer this.

    Asked of the process that will actually do the work. A desktop app
    can see that a card exists; only the agent knows whether its torch
    was built with CUDA and whether it can open the device at all.
    """
    try:
        import torch
    except Exception as exc:                            # pragma: no cover
        return {"backend": "unknown", "detail": str(exc)}

    info: Dict[str, Any] = {
        "backend": "cpu",
        "device_name": "CPU",
        "python": platform.python_version(),
        "torch": str(getattr(torch, "__version__", "") or ""),
        "cpu_cores": int(os.cpu_count() or 0),
    }
    cuda = getattr(getattr(torch, "version", None), "cuda", None)
    if cuda:
        # Present whenever torch was *built* with CUDA, which is not the
        # same as there being a card to use — hence the availability
        # check below deciding the backend.
        info["cuda_version"] = str(cuda)

    if torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(0)
            name = str(props.name)
            total = int(getattr(props, "total_memory", 0) or 0)
        except Exception:                               # pragma: no cover
            name, total = "NVIDIA GPU", 0
        info.update({
            "backend": "cuda",
            "device_name": name,
            "device_count": int(torch.cuda.device_count()),
        })
        if total:
            info["memory_gb"] = round(total / (1024 ** 3), 1)
        return info

    mps = getattr(getattr(torch, "backends", None), "mps", None)
    if mps is not None and mps.is_available():
        info.update({"backend": "mps", "device_name": "Apple GPU"})
        return info

    return info


@app.route("/predict", methods=["POST"])
def predict():
    """Run the agent on the given issue + user prompt and return the response.

    The response reports only what a client needs:
      * ``response`` — the generated answer;
      * ``intent`` — the intent the agent *used* (the router classifies
        once; nothing is re-classified after the fact);
      * ``execution_status`` — ``"not_available"`` when the user
        requested an action, else ``null``;
      * ``classification_source`` — ``"llm"`` / ``"nli"`` / ``"laya"`` when
        the selected model decided, ``"guard"`` when the deterministic
        intent guard resolved the request, ``"configured"`` when
        ``intent.mode`` forced explain/fix, ``"manual"`` when no classifier
        is configured, and ``"fallback"`` when the conservative unclear
        result was used;
      * ``model_load_seconds`` — how long the checkpoint took to read
        before generation began, or ``0.0`` when it was already resident
        (see ``agent_state``).

    Internal diagnostics (retrieval assessments, contract checks, repair
    state) are deliberately not part of the response payload.

    Optional evidence travels as its own fields — ``dataset_structure``
    (a condensed tree of the dataset) and ``file_content`` (a compiled
    digest of the file the finding is on) — and, like ``history``, is
    left out entirely when the client has nothing to send.
    """
    data = request.get_json(force=True)
    if not data or "user_input" not in data or "context" not in data:
        return jsonify({"error": "Missing required fields: user_input, context"}), 400
    user_input = data["user_input"]
    context = data["context"]
    history = _history_from(data)
    dataset_structure = _text_from(data, "dataset_structure")
    file_content = _text_from(data, "file_content")

    # 0.0 unless this request had to read the checkpoint in: the app
    # shows it beside the generation time.
    model_load_seconds = 0.0
    try:
        agent = _get_agent()
        # Each request reports its own record: without this, a request
        # whose model is never called (the clarification shortcut) would
        # show the previous request's log.
        prompt_log.reset()
        result = agent.run(
            user_input=user_input, context=context, history=history,
            dataset_structure=dataset_structure, file_content=file_content,
        )
        # Read before the ``finally``: finish() ends the request and
        # clears the measurement with it. Rounded like the other
        # durations in the response, not to millisecond noise.
        model_load_seconds = round(agent_state.load_seconds(), 3)
    except Exception as exc:
        # Left to Flask this escapes as a bare HTML error page, which the
        # desktop app has nothing better to do than show verbatim — the
        # user reads "The server encountered an internal error" instead of
        # the one line that would tell them what to change. A local,
        # single-user service gains nothing from hiding the reason.
        logger.exception("predict failed")
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500
    finally:
        # Answered, refused or crashed: nothing is being generated any
        # more, and a client polling /status must not be told otherwise.
        agent_state.finish()

    # What the answer was built from and how it was produced: the prompt
    # record (system prompt, user prompt, output) travels under ``log``,
    # the checkpoint and token counts sit beside it. This replaces the
    # old ``prompt_log.txt`` file, which the user had to find by hand.
    record = prompt_log.snapshot()
    if record:
        # What the user reads is not always the model's first draft: the
        # quality gate may repair that draft, or replace it with the
        # grounded template. The record belongs to the answer the app
        # shows, so its output is the final text -- otherwise "Show full
        # data" and the answer it explains would disagree.
        record["output"] = str(result.response or "")
        final_stage = (record.get("stages") or {}).get("final")
        if isinstance(final_stage, dict):
            # Keep the stage detail truthful too: it is the model's draft,
            # which may differ from the gated answer above.
            final_stage.setdefault("draft_output", final_stage.get("output"))
        # The load is part of how the answer was produced: a cold first
        # answer is slow for this reason and for generation. It travels
        # with the record (the app's "Show full data"), not with the
        # line under the message.
        record["model_load_seconds"] = model_load_seconds
        # The flat view is what "Show full data" renders and what the export
        # writes.  It is derived from the two recorded stage prompts, so it
        # cannot drift from the text the model actually saw.
        record["sections"] = sections_for_record(record) or []
    else:
        record = {}
    return jsonify({
        "response": result.response,
        "intent": result.intent,
        "execution_status": result.execution_status,
        "classification_source": result.classification_source,
        "model": record.get("model") or CONFIG.llm.active_model_name,
        "prompt_tokens": record.get("prompt_tokens"),
        "generated_tokens": record.get("generated_tokens"),
        "generation_seconds": record.get("generation_seconds"),
        "model_load_seconds": model_load_seconds,
        "log": record or None,
    })


@app.route("/prompt", methods=["POST"])
def build_prompt():
    """Assemble the prompt ``/predict`` would use, without generating.

    The desktop app's dataset export calls this once per validation
    finding to write the request side of every error and warning. It
    runs the same intent decision, retrieval and prompt rendering as
    ``/predict`` — so the summarization prompt carries the real retrieved
    BIDS knowledge, issue context, dataset structure and file digest, while
    the final prompt carries the summary placeholder and answer rules — and
    stops before the model call. No checkpoint is read and no answer is
    produced; that is what makes exporting a whole dataset cheap.

    Optional evidence travels exactly as it does for ``/predict``:
    ``history``, ``dataset_structure`` and ``file_content`` may be left
    out when there is nothing to send.
    """
    data = request.get_json(force=True)
    if not data or "user_input" not in data or "context" not in data:
        return jsonify({"error": "Missing required fields: user_input, context"}), 400
    try:
        agent = _get_agent()
        record = agent.build_prompt(
            user_input=data["user_input"],
            context=data["context"],
            history=_history_from(data),
            dataset_structure=_text_from(data, "dataset_structure"),
            file_content=_text_from(data, "file_content"),
        )
    except Exception as exc:
        logger.exception("prompt build failed")
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500
    return jsonify(record)


@app.route("/prompt/log", methods=["POST"])
def build_prompt_log():
    """Return one assembled prompt as a plain-text export file.

    This is the file form of ``POST /prompt``: the same intent decision,
    retrieval and system-prompt rendering, with no model call and no
    generated output. The desktop app calls it once per error and warning
    and writes the response to one ``.log`` file per finding.

    The body is the same as ``/prompt``. A two-stage record starts with the
    summarization system and user prompts, then the final system and user
    prompts; there is deliberately no ``[Agent output]`` section.
    """
    data = request.get_json(force=True)
    if not data or "user_input" not in data or "context" not in data:
        return jsonify({"error": "Missing required fields: user_input, context"}), 400
    try:
        agent = _get_agent()
        text = agent.build_prompt_log(
            user_input=data["user_input"],
            context=data["context"],
            history=_history_from(data),
            dataset_structure=_text_from(data, "dataset_structure"),
            file_content=_text_from(data, "file_content"),
        )
    except Exception as exc:
        logger.exception("prompt log build failed")
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500
    return Response(
        text,
        mimetype="text/plain",
        headers={"Content-Disposition": 'inline; filename="prompt.log"'},
    )


@app.route("/config", methods=["GET"])
def get_config():
    """Return the current configuration."""
    llm = CONFIG.llm
    retrieval = CONFIG.retrieval
    return jsonify({
        "llm": {
            "model_name": llm.model_name,
            # Which backend writes the answer, and the model it uses.  The
            # API key itself is not returned: Settings keeps the only copy
            # it needs, and a read-back is not the place to leak a secret.
            "provider": llm.provider,
            "api_base_url": llm.api_base_url,
            "api_model": llm.api_model,
            "api_key_set": bool(str(llm.api_key or "").strip()),
            "api_timeout": llm.api_timeout,
            "active_model": llm.active_model_name,
            "max_new_tokens": llm.max_new_tokens,
            "temperature": llm.temperature,
            "top_p": llm.top_p,
            "top_k": llm.top_k,
            "repetition_penalty": llm.repetition_penalty,
            "enable_thinking": llm.enable_thinking,
            "load_in_4bit": llm.load_in_4bit,
            # The current spelling; ``load_in_4bit`` above is kept in
            # step with it for older readers.
            "quantization": llm.quantization,
            "device_map": llm.device_map,
            "torch_dtype": llm.torch_dtype,
        },
        "retrieval": {
            "use_knowledge_base": retrieval.use_knowledge_base,
            "knowledge_base_dir": retrieval.knowledge_base_dir,
            "min_best_score": retrieval.min_best_score,
            "default_top_k": retrieval.default_top_k,
            "index_raw_content": retrieval.index_raw_content,
            "lazy_raw_content": retrieval.lazy_raw_content,
            # "embedding" (default, vector store) or "lexical" keyword scoring.
            "retriever_type": retrieval.retriever_type,
            "embedding_model": retrieval.embedding_model,
            "embedding_device": retrieval.embedding_device,
            "embedding_pooling": retrieval.embedding_pooling,
            "embedding_max_length": retrieval.embedding_max_length,
            "embedding_batch_size": retrieval.embedding_batch_size,
            "embedding_query_prefix": retrieval.embedding_query_prefix,
            "embedding_min_score": retrieval.embedding_min_score,
            "embedding_candidate_k": retrieval.embedding_candidate_k,
            "vector_store_dir": retrieval.vector_store_dir,
        },
        "intent": {
            # auto = use intent.classifier; explain/fix = force that lane
            # and never call a classifier.
            "mode": CONFIG.intent.mode,
            "classifier": CONFIG.intent.classifier,
        },
        "laya": {
            "model": CONFIG.laya.model,
            # False (default for now) = explain-only: no classification,
            # every request routed as 'explain' with
            # classification_source "manual".
            "classify": CONFIG.laya.classify,
            # Laya's confidence is uncalibrated for this domain; the
            # threshold is documented in config.LayaConfig and tested in
            # tests/test_laya_decision.py.
            "confidence_threshold": CONFIG.laya.confidence_threshold,
        },
        # Output-contract enforcement (answer_contract.py / output_gate.py).
        # Visible so the desktop app can turn the safety net off when
        # comparing raw model behaviour.
        "quality": {
            "enabled": CONFIG.quality.enabled,
            "repair_attempts": CONFIG.quality.repair_attempts,
            "fallback_enabled": CONFIG.quality.fallback_enabled,
        },
        # The system instructions and optional evidence selected in the
        # desktop app. ``system_prompt`` is the stored override (empty means
        # the built-in wording); ``effective_system_prompt`` is what the
        # agent would send right now.
        "prompt": {
            "system_prompt": CONFIG.prompt.system_prompt,
            "effective_system_prompt": CONFIG.prompt.effective_system_prompt,
            "summarization_prompt": CONFIG.prompt.summarization_prompt,
            "effective_summarization_prompt": (
                CONFIG.prompt.effective_summarization_prompt
            ),
            "include_dataset_structure": CONFIG.prompt.include_dataset_structure,
            "include_file_content": CONFIG.prompt.include_file_content,
        },
        # What the answers will be generated with. Detection touches no
        # model and no disk, so this stays cheap enough to sit on the
        # same call Settings already makes when the tab opens.
        "hardware": _hardware(),
    })


@app.route("/config", methods=["PUT"])
def update_config():
    """Update configuration values. Only provided fields are changed."""
    global _agent

    data = request.get_json(force=True)
    # Accept the nested shape that GET /config returns as well as the flat
    # shape documented for PUT. Top-level keys win when both are present.
    # The sections are flattened so one set of field handlers serves both
    # shapes, including the prompt and quality blocks.
    if isinstance(data, dict):
        for section in ("llm", "retrieval", "laya", "intent", "prompt"):
            nested = data.get(section)
            if isinstance(nested, dict):
                data = {**nested, **data}
    llm = CONFIG.llm
    retrieval = CONFIG.retrieval
    # A change to any of these means the cached model is the wrong variant:
    # the next request must load the selected precision/placement instead of
    # silently reusing the one already in VRAM.
    before_load = (
        llm.model_name,
        llm.quantization,
        llm.load_in_4bit,
        llm.device_map,
        llm.torch_dtype,
        llm.provider,
        llm.api_base_url,
        llm.api_key,
        llm.api_model,
        llm.api_timeout,
    )

    # Update LLM settings
    if "provider" in data:
        value = str(data["provider"] or "local").strip().lower()
        llm.provider = (
            "openai" if value in ("openai", "openai-compatible") else "local"
        )
    if "api_base_url" in data and str(data["api_base_url"] or "").strip():
        llm.api_base_url = str(data["api_base_url"]).strip()
    if "api_key" in data:
        # An empty key is meaningful: it clears a stored secret and is
        # what a local OpenAI-compatible server without auth expects.
        llm.api_key = str(data["api_key"] or "").strip()
    if "api_model" in data:
        llm.api_model = str(data["api_model"] or "").strip()
    if "api_timeout" in data and data["api_timeout"] is not None:
        llm.api_timeout = max(1.0, float(data["api_timeout"]))
    if "model_name" in data:
        llm.model_name = data["model_name"]
    if "max_new_tokens" in data:
        llm.max_new_tokens = int(data["max_new_tokens"])
    if "temperature" in data:
        llm.temperature = float(data["temperature"])
    if "top_p" in data:
        llm.top_p = float(data["top_p"])
    if "top_k" in data:
        llm.top_k = int(data["top_k"])
    if "repetition_penalty" in data:
        llm.repetition_penalty = float(data["repetition_penalty"])
    if "enable_thinking" in data:
        llm.enable_thinking = bool(data["enable_thinking"])
    if "load_in_4bit" in data:
        # Legacy spelling; kept in step with ``quantization`` below so an
        # older client and the newer selector agree about what will load.
        llm.load_in_4bit = bool(data["load_in_4bit"])
        llm.quantization = "4bit" if llm.load_in_4bit else "none"
    if "quantization" in data:
        value = str(data["quantization"]).strip().lower()
        llm.quantization = value if value in ("none", "4bit", "8bit") else "none"
        llm.load_in_4bit = llm.quantization == "4bit"
    if "device_map" in data:
        llm.device_map = data["device_map"]
    if "torch_dtype" in data:
        llm.torch_dtype = data["torch_dtype"]

    # Update retrieval settings
    if "use_knowledge_base" in data:
        value = data["use_knowledge_base"]
        retrieval.use_knowledge_base = (
            value if isinstance(value, bool)
            else str(value).strip().lower() in ("1", "true", "yes", "on")
        )
    if "knowledge_base_dir" in data:
        retrieval.knowledge_base_dir = data["knowledge_base_dir"]
    if "min_best_score" in data:
        retrieval.min_best_score = float(data["min_best_score"])
    if "default_top_k" in data:
        retrieval.default_top_k = int(data["default_top_k"])
    if "index_raw_content" in data:
        retrieval.index_raw_content = bool(data["index_raw_content"])
    if "lazy_raw_content" in data:
        retrieval.lazy_raw_content = bool(data["lazy_raw_content"])

    if "retriever_type" in data:
        value = str(data["retriever_type"]).strip().lower()
        retrieval.retriever_type = value if value in ("lexical", "embedding") else "embedding"
    if "embedding_model" in data and data["embedding_model"]:
        retrieval.embedding_model = str(data["embedding_model"]).strip()
    if "embedding_device" in data:
        value = str(data["embedding_device"]).strip().lower()
        retrieval.embedding_device = value if value in ("auto", "cpu", "cuda") else "auto"
    if "embedding_pooling" in data:
        value = str(data["embedding_pooling"]).strip().lower()
        retrieval.embedding_pooling = value if value in ("cls", "mean") else "cls"
    if "embedding_max_length" in data:
        retrieval.embedding_max_length = max(16, int(data["embedding_max_length"]))
    if "embedding_batch_size" in data:
        retrieval.embedding_batch_size = max(1, int(data["embedding_batch_size"]))
    if "embedding_query_prefix" in data:
        retrieval.embedding_query_prefix = str(data["embedding_query_prefix"] or "")
    if "embedding_min_score" in data:
        retrieval.embedding_min_score = max(
            0.0, min(1.0, float(data["embedding_min_score"]))
        )
    if "embedding_candidate_k" in data:
        retrieval.embedding_candidate_k = max(1, int(data["embedding_candidate_k"]))
    if "vector_store_dir" in data and data["vector_store_dir"]:
        retrieval.vector_store_dir = str(data["vector_store_dir"]).strip()

    # Update intent routing settings
    if "intent" in data and isinstance(data["intent"], dict):
        intent = CONFIG.intent
        if "mode" in data["intent"]:
            value = str(data["intent"]["mode"]).strip().lower()
            intent.mode = value if value in ("auto", "explain", "fix") else "auto"
        if "classifier" in data["intent"]:
            value = str(data["intent"]["classifier"]).strip().lower()
            intent.classifier = value if value in ("llm", "nli", "laya") else "llm"

    # Update Laya settings
    if "laya" in data and isinstance(data["laya"], dict):
        laya = CONFIG.laya
        if "model" in data["laya"] and data["laya"]["model"]:
            laya.model = str(data["laya"]["model"])
        if "confidence_threshold" in data["laya"] and data["laya"]["confidence_threshold"] is not None:
            laya.confidence_threshold = float(data["laya"]["confidence_threshold"])
        if "classify" in data["laya"] and data["laya"]["classify"] is not None:
            value = data["laya"]["classify"]
            laya.classify = (
                value if isinstance(value, bool)
                else str(value).strip().lower() in ("1", "true", "yes", "on")
            )

    # Update output-contract settings
    if "quality" in data and isinstance(data["quality"], dict):
        quality = CONFIG.quality
        if "enabled" in data["quality"] and data["quality"]["enabled"] is not None:
            value = data["quality"]["enabled"]
            quality.enabled = (
                value if isinstance(value, bool)
                else str(value).strip().lower() in ("1", "true", "yes", "on")
            )
        if ("fallback_enabled" in data["quality"]
                and data["quality"]["fallback_enabled"] is not None):
            value = data["quality"]["fallback_enabled"]
            quality.fallback_enabled = (
                value if isinstance(value, bool)
                else str(value).strip().lower() in ("1", "true", "yes", "on")
            )
        if ("repair_attempts" in data["quality"]
                and data["quality"]["repair_attempts"] is not None):
            quality.repair_attempts = max(
                0, min(3, int(data["quality"]["repair_attempts"]))
            )

    # Update the system instructions and optional evidence. The prompt is
    # read when the agent is built, so resetting ``_agent`` below is what
    # makes a change apply without restarting the server.
    if "system_prompt" in data:
        prompt = CONFIG.prompt
        prompt.system_prompt = str(data["system_prompt"] or "").strip()
    if "summarization_prompt" in data:
        prompt = CONFIG.prompt
        prompt.summarization_prompt = str(
            data["summarization_prompt"] or ""
        ).strip()
    if "include_dataset_structure" in data:
        value = data["include_dataset_structure"]
        CONFIG.prompt.include_dataset_structure = (
            value if isinstance(value, bool)
            else str(value).strip().lower() in ("1", "true", "yes", "on")
        )
    if "include_file_content" in data:
        value = data["include_file_content"]
        CONFIG.prompt.include_file_content = (
            value if isinstance(value, bool)
            else str(value).strip().lower() in ("1", "true", "yes", "on")
        )

    # Reset the agent so next /predict uses the new config. Persist first:
    # the runtime object is the source of truth for this process, and the
    # file is what the next process will load.
    try:
        save_config(CONFIG)
    except OSError as exc:
        logger.warning("Could not persist settings to config.json: %s", exc)
    _agent = None

    after_load = (
        llm.model_name,
        llm.quantization,
        llm.load_in_4bit,
        llm.device_map,
        llm.torch_dtype,
        llm.provider,
        llm.api_base_url,
        llm.api_key,
        llm.api_model,
        llm.api_timeout,
    )
    if after_load != before_load:
        # Drop the cached model now; the next request reloads it with the
        # selected quantization/dtype/device map. Without this, the model
        # manager would keep returning the old model for the same name.
        from model_manager import manager as model_manager
        model_manager.offload_current()

    return get_config()


@app.route("/models", methods=["GET"])
def list_models():
    """Return the list of available LLM model names that can be used."""
    models = [
        # ============ Pre-quantized 4-bit (recommended) ============ #
        # These repositories already contain 4-bit bitsandbytes weights.
        # The agent reads their own quantization_config and deliberately
        # does not apply a second one, so choosing one here is what makes
        # the memory saving real rather than nominal.
        {
            "name": "unsloth/Qwen3-1.7B-unsloth-bnb-4bit",
            "label": "Qwen3-1.7B — 4-bit (recommended)",
            "description": (
                "Qwen3 1.7B — pre-quantized to 4-bit with bitsandbytes. "
                "The recommended default for a 4 GB GPU: it loads at about "
                "1.3 GB instead of 3.4 GB."
            ),
            "size": "1.7B",
            "vram_gb": "~1.3 GB (4-bit weights)",
        },
        {
            "name": "unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
            "label": "Qwen3-0.6B — 4-bit",
            "description": (
                "Qwen3 0.6B — pre-quantized to 4-bit. Smallest Qwen3 option "
                "for very little free VRAM."
            ),
            "size": "0.6B",
            "vram_gb": "~0.7 GB (4-bit weights)",
        },
        {
            "name": "unsloth/gemma-3-270m-it-unsloth-bnb-4bit",
            "label": "Gemma 3 270M — 4-bit",
            "description": (
                "Gemma 3 270M instruction-tuned — pre-quantized to 4-bit. "
                "The fastest option."
            ),
            "size": "270M",
            "vram_gb": "~0.3 GB (4-bit weights)",
        },
        {
            "name": "unsloth/gemma-3-1b-it-unsloth-bnb-4bit",
            "label": "Gemma 3 1B — 4-bit",
            "description": (
                "Gemma 3 1B instruction-tuned — pre-quantized to 4-bit."
            ),
            "size": "1B",
            "vram_gb": "~0.8 GB (4-bit weights)",
        },
        {
            "name": "unsloth/Qwen2.5-1.5B-Instruct-unsloth-bnb-4bit",
            "label": "Qwen2.5-1.5B Instruct — 4-bit",
            "description": (
                "Qwen2.5 1.5B instruction-tuned — pre-quantized to 4-bit."
            ),
            "size": "1.5B",
            "vram_gb": "~1.1 GB (4-bit weights)",
        },
        {
            "name": "unsloth/Qwen2-1.5B-Instruct-bnb-4bit",
            "label": "Qwen2-1.5B Instruct — 4-bit",
            "description": (
                "Qwen2 1.5B instruction-tuned — pre-quantized to 4-bit."
            ),
            "size": "1.5B",
            "vram_gb": "~1.1 GB (4-bit weights)",
        },
        {
            "name": "unsloth/Qwen3-4B-unsloth-bnb-4bit",
            "label": "Qwen3-4B — 4-bit",
            "description": (
                "Qwen3 4B — pre-quantized to 4-bit. More capable than the "
                "1.7B, with a larger memory footprint."
            ),
            "size": "4B",
            "vram_gb": "~2.5 GB (4-bit weights)",
        },
        {
            "name": "unsloth/gemma-3-4b-it-unsloth-bnb-4bit",
            "label": "Gemma 3 4B — 4-bit",
            "description": (
                "Gemma 3 4B instruction-tuned — pre-quantized to 4-bit."
            ),
            "size": "4B",
            "vram_gb": "~2.7 GB (4-bit weights)",
        },
        {
            "name": "unsloth/Qwen3-8B-unsloth-bnb-4bit",
            "label": "Qwen3-8B — 4-bit",
            "description": (
                "Qwen3 8B — pre-quantized to 4-bit. Needs a larger GPU "
                "than the 1.7B."
            ),
            "size": "8B",
            "vram_gb": "~5 GB (4-bit weights)",
        },
        {
            "name": "unsloth/Qwen3-14B-unsloth-bnb-4bit",
            "label": "Qwen3-14B — 4-bit",
            "description": (
                "Qwen3 14B — pre-quantized to 4-bit. The largest Qwen3 "
                "option offered pre-quantized."
            ),
            "size": "14B",
            "vram_gb": "~9 GB (4-bit weights)",
        },

        # ==================== My Models ==================== #
        {
            "name": "MehranBazrafkan/gemma-3-270m-it-bids-finetuned",
            "description": "Gemma 3 270M — BIDS-finetuned version",
            "size": "270M",
            "vram_gb": "~0.5 GB (fp16)",
        },
        {
            "name": "MehranBazrafkan/qwen3-1.7B-bids-finetuned",
            "description": "Qwen3 1.7B — BIDS-finetuned version",
            "size": "1.7B",
            "vram_gb": "~3.4 GB (fp16)",
        },

        # ==================== Other Models (full precision) ============ #
        # Full-precision alternatives. Several have a 4-bit equivalent in the
        # first group; the rest have no bitsandbytes checkpoint that this
        # backend can use. The compressed-tensors w4a16 checkpoints are
        # deliberately not listed: transformers decompresses them to BF16 on
        # first use with this backend.
        {
            "name": "google/gemma-3-270m-it",
            "description": "Gemma 3 270M — very small, fastest option",
            "size": "270M",
            "vram_gb": "~0.5 GB (fp16)",
        },
        {
            "name": "google/gemma-3-1b-it",
            "description": "Gemma 3 1B — Google's small instruction-tuned model",
            "size": "1B",
            "vram_gb": "~2 GB (fp16)",
        },
        {
            "name": "Qwen/Qwen2.5-1.5B-Instruct",
            "description": "Qwen2.5-1.5B-Instruct — balanced option for general use",
            "size": "1.5B",
            "vram_gb": "~3 GB (fp16)",
        },
        {
            "name": "Qwen/Qwen2.5-Coder-1.5B",
            "description": "Qwen2.5-Coder-1.5B — balanced option for general use",
            "size": "1.5B",
            "vram_gb": "~3 GB (fp16)",
        },
        {
            "name": "nvidia/OpenReasoning-Nemotron-1.5B",
            "description": "OpenReasoning Nemotron 1.5B — reasoning-focused model",
            "size": "1.5B",
            "vram_gb": "~3 GB (fp16)",
        },
        {
            "name": "Qwen/Qwen2-1.5B-Instruct",
            "description": "Qwen2-1.5B-Instruct — general-purpose instruction model",
            "size": "1.5B",
            "vram_gb": "~3 GB (fp16)",
        },
        {
            "name": "stabilityai/stablelm-2-1_6b-chat",
            "description": "StableLM-2 1.6B — chat model for general use",
            "size": "1.6B",
            "vram_gb": "~3 GB (fp16)",
        },
        {
            "name": "Qwen/Qwen3-1.7B",
            "description": "Qwen3 1.7B — full-precision checkpoint",
            "size": "1.7B",
            "vram_gb": "~3.4 GB (fp16)",
        },
        {
            "name": "Qwen/Qwen3-4B",
            "description": "Qwen3 4B — full-precision checkpoint",
            "size": "4B",
            "vram_gb": "~8 GB (fp16)",
        },
        {
            "name": "google/gemma-3-4b-it",
            "description": "Gemma 3 4B — larger Google model",
            "size": "4B",
            "vram_gb": "~8 GB (fp16)",
        },
        {
            "name": "Qwen/Qwen3-8B",
            "description": "Qwen3 8B — full-precision checkpoint",
            "size": "8B",
            "vram_gb": "~16 GB (fp16)",
        },
        {
            "name": "Qwen/Qwen3-14B",
            "description": "Qwen3 14B — full-precision checkpoint",
            "size": "14B",
            "vram_gb": "~28 GB (fp16)",
        },
        {
            "name": "Qwen/Qwen3.8-27B",
            "description": "Qwen3.8 27B — multimodal vision-language model",
            "size": "27B",
            "vram_gb": "~56 GB (BF16)",
        },
        {
            "name": "unsloth/Qwen3.8-27B-GGUF",
            "description": "Qwen3.8 27B — GGUF quantized version for local inference",
            "size": "27B",
            "vram_gb": "~16-18 GB (Q4, approximate)",
        },
    ]
    # Which models are already usable from the local cache. Detection
    # touches no model and no network — one directory listing — so it is
    # cheap enough to sit on every /models call, which is how the desktop
    # app flags what is ready to use offline.
    for entry in models:
        entry["downloaded"] = model_downloads.is_downloaded(entry["name"])
    return jsonify({
        "models": models,
        "models_dir": str(model_downloads.cache_dir()),
    })


@app.route("/models/download", methods=["POST"])
def download_model():
    """Start downloading a model in the background; answer immediately.

    The body is ``{"name": "<repo id>"}``. The download runs in its own
    thread and never blocks this answer — the client polls
    ``GET /models/download/status`` for progress, which is what makes a
    multi-gigabyte fetch visible instead of a frozen request.
    """
    data = request.get_json(force=True)
    name = str(data.get("name") or "").strip() if isinstance(data, dict) else ""
    if not name:
        return jsonify({"error": "Missing required field: name"}), 400
    try:
        state = model_downloads.start(name)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(state)


@app.route("/models/download/cancel", methods=["POST"])
def cancel_download():
    """Ask the current download to stop; answer with its new status.

    The worker aborts at the next chunk, so this returns ``cancelling``
    first and the client's normal poll sees ``cancelled`` when it has
    unwound.  Bytes already fetched stay in the cache for a later resume.
    """
    return jsonify(model_downloads.cancel())


@app.route("/models/download/status", methods=["GET"])
def download_status():
    """How far the current (or last) download has got, in bytes.

    ``total_bytes`` is ``None`` when the repo's size could not be
    established; the client then shows an indeterminate bar with the
    bytes counted so far.
    """
    return jsonify(model_downloads.status())


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Host/port come from the environment so a caller that starts this
    # server itself can move it off a busy port and keep it on loopback.
    # The defaults are the ones this script has always used, so running
    # ``python main.py`` by hand is unchanged.
    app.run(
        host=os.environ.get("BIDS_AGENT_HOST", "0.0.0.0"),
        port=int(os.environ.get("BIDS_AGENT_PORT", "8000")),
        debug=False,
    )
