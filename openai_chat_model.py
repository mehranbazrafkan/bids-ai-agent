"""LangChain chat model for an OpenAI-compatible HTTP endpoint.

The agent normally runs a local transformers checkpoint through
:class:`local_chat_model.LocalChatModel`.  This adapter is the other side of
the same seam: it accepts the exact same LangChain message list and turns it
into one ``POST {base_url}/chat/completions`` request, so the planner's two
stages do not need to know where the answer is generated.

Only the standard chat-completions shape is used.  That is deliberate - the
first supported provider is "OpenAI-compatible", which includes OpenAI
itself, Ollama, LM Studio, vLLM, llama.cpp's server and the many hosted
gateways that expose the same route.  There is no provider SDK dependency:
the agent already ships ``urllib`` and adding a second HTTP stack would buy
nothing for one JSON request.

Prompt logging matters here too.  A remote call must record the same two
stages (summarization and final) that a local call does, with the token
counts the server reports, or the AI explainer's prompt log would silently
lose half the picture when the provider changes.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Any

import prompt_log
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult


def _as_text(content: Any) -> str:
    """Message content as plain text (the project sends strings)."""
    return content if isinstance(content, str) else str(content or "")


def _response_text(content: Any) -> str:
    """Read ``choices[0].message.content`` across compatible servers.

    OpenAI returns a string.  Some compatible gateways return a list of
    content parts, so the text parts are joined instead of stringifying the
    Python list into the answer.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return "" if content is None else str(content)


def _endpoint(base_url: str) -> str:
    """The chat-completions URL for a base URL.

    A base URL is the root the server documents (``.../v1`` for OpenAI,
    Ollama and most gateways).  Accepting the full route as well costs one
    check and makes a pasted ``.../v1/chat/completions`` work instead of
    producing a doubled suffix.
    """
    base = str(base_url or "").strip().rstrip("/")
    if not base:
        base = "https://api.openai.com/v1"
    if base.endswith("/chat/completions"):
        return base
    return base + "/chat/completions"


class OpenAICompatibleChatModel(BaseChatModel):
    """LangChain chat model backed by an OpenAI-compatible API.

    Fields mirror the local adapter's per-call knobs where they mean the
    same thing.  ``prompt_stage`` is ``"summarization"`` for Stage A and
    ``"final"`` for Stage B, so the prompt log keeps its two slots.
    """

    #: The model id the server expects (``gpt-4o-mini``, ``qwen2.5:7b``...).
    model_name: str = ""
    #: Root URL, normally ending in ``/v1``.
    base_url: str = "https://api.openai.com/v1"
    #: Bearer token.  Empty is valid for a local server that needs none.
    api_key: str = ""
    timeout: float = 120.0
    max_new_tokens: int = 512
    temperature: float = 0.2
    #: Stage name used by ``prompt_log``; see ``LocalChatModel``.
    prompt_stage: str = "final"

    @property
    def _llm_type(self) -> str:
        return "bids-openai-compatible"

    # ------------------------------------------------------------------
    # LangChain entry point
    # ------------------------------------------------------------------

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        system_text, history, user_prompt = self._decompose(messages)
        if not user_prompt.strip():
            raise ValueError(
                "OpenAICompatibleChatModel requires the final message to "
                "be a user message with content"
            )

        prompt_log.begin(system_text, user_prompt, stage=self.prompt_stage)
        started = time.perf_counter()
        data = self._post(
            self._messages(system_text, history, user_prompt),
            max_tokens=self.max_new_tokens,
            temperature=self.temperature,
            stop=stop,
        )
        answer, prompt_tokens, generated_tokens = self._read_answer(data)
        usage = data.get("usage") if isinstance(data, dict) else None
        if isinstance(usage, dict):
            prompt_tokens = self._integer(
                usage.get("prompt_tokens"), prompt_tokens,
            )
            generated_tokens = self._integer(
                usage.get("completion_tokens"), generated_tokens,
            )
        prompt_log.record_generation(
            answer,
            model=self.model_name,
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
            seconds=time.perf_counter() - started,
            stage=self.prompt_stage,
        )
        generation = ChatGeneration(
            message=AIMessage(content=answer),
            generation_info={"model": self.model_name},
        )
        return ChatResult(generations=[generation])

    # ------------------------------------------------------------------
    # Message -> request
    # ------------------------------------------------------------------

    @staticmethod
    def _decompose(
        messages: Sequence[BaseMessage],
    ) -> tuple[str, list[dict[str, str]], str]:
        """Return ``(system_prompt, history, user_prompt)``.

        Identical to the local adapter's split: system messages become the
        system string, the last user message is the live question and every
        earlier user/assistant turn is history.
        """
        system_parts: list[str] = []
        turns: list[dict[str, str]] = []
        pending_user = ""
        for msg in messages:
            if isinstance(msg, SystemMessage):
                system_parts.append(_as_text(msg.content))
            elif isinstance(msg, HumanMessage):
                if pending_user:
                    turns.append({"role": "user", "content": pending_user})
                pending_user = _as_text(msg.content)
            elif isinstance(msg, AIMessage):
                if pending_user:
                    turns.append({"role": "user", "content": pending_user})
                    pending_user = ""
                turns.append(
                    {"role": "assistant", "content": _as_text(msg.content)}
                )
        return "\n\n".join(system_parts), turns, pending_user

    @staticmethod
    def _messages(
        system_prompt: str,
        history: Sequence[dict[str, str]],
        user_prompt: str,
    ) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        if system_prompt.strip():
            out.append({"role": "system", "content": system_prompt})
        for turn in history:
            role = str(turn.get("role") or "").strip().lower()
            if role in ("user", "assistant"):
                out.append({"role": role, "content": str(turn.get("content") or "")})
        out.append({"role": "user", "content": user_prompt})
        return out

    # ------------------------------------------------------------------
    # Transport
    # ------------------------------------------------------------------

    def _post(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        stop: list[str] | None = None,
    ) -> dict:
        if not str(self.model_name or "").strip():
            raise ValueError(
                "No model is configured for the OpenAI-compatible provider. "
                "Choose one in Settings -> AI Agent."
            )
        payload: dict[str, Any] = {
            "model": str(self.model_name).strip(),
            "messages": list(messages),
            "stream": False,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max(1, int(max_tokens))
        if temperature is not None:
            payload["temperature"] = float(temperature)
        if stop:
            payload["stop"] = list(stop)

        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if str(self.api_key or "").strip():
            headers["Authorization"] = f"Bearer {str(self.api_key).strip()}"
        request = urllib.request.Request(
            _endpoint(self.base_url),
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=float(self.timeout)) as resp:
                raw = resp.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            detail = self._http_error_detail(exc)
            raise RuntimeError(
                f"The AI provider at {self.base_url} returned HTTP "
                f"{exc.code}: {detail}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Could not reach the AI provider at {self.base_url}: "
                f"{exc.reason}"
            ) from exc
        except TimeoutError as exc:
            raise RuntimeError(
                f"The AI provider at {self.base_url} did not answer within "
                f"{self.timeout:g} seconds."
            ) from exc

        try:
            data = json.loads(raw)
        except ValueError as exc:
            raise RuntimeError(
                f"The AI provider at {self.base_url} returned a non-JSON "
                "answer. Check that the base URL points at an OpenAI-"
                "compatible API."
            ) from exc
        if not isinstance(data, dict):
            # A non-object JSON body is a broken endpoint, not a caller
            # mistake; ``TypeError`` would suggest the argument was wrong.
            raise RuntimeError(                               # noqa: TRY004
                f"The AI provider at {self.base_url} returned an unexpected "
                "answer."
            )
        error = data.get("error")
        if error:
            message = error.get("message") if isinstance(error, dict) else error
            raise RuntimeError(f"The AI provider refused the request: {message}")
        return data

    @staticmethod
    def _http_error_detail(exc: urllib.error.HTTPError) -> str:
        try:
            raw = (exc.read() or b"").decode("utf-8", "replace").strip()
        except Exception:                        # pragma: no cover  # noqa: BLE001
            return str(exc.reason or exc)
        try:
            parsed = json.loads(raw)
        except ValueError:
            return raw[:400] or str(exc.reason or exc)
        if isinstance(parsed, dict):
            error = parsed.get("error")
            if isinstance(error, dict) and error.get("message"):
                return str(error["message"])
            if isinstance(error, str):
                return error
            if parsed.get("message"):
                return str(parsed["message"])
        return raw[:400] or str(exc.reason or exc)

    @staticmethod
    def _read_answer(data: dict) -> tuple[str, int | None, int | None]:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError(
                "The AI provider returned no answer choices. Check the "
                "model name and the base URL."
            )
        first = choices[0] if isinstance(choices[0], dict) else {}
        message = first.get("message") if isinstance(first, dict) else {}
        content = message.get("content") if isinstance(message, dict) else None
        answer = _response_text(content).strip()
        if not answer:
            raise RuntimeError(
                "The AI provider returned an empty answer. Check the model "
                "name and whether the endpoint supports chat completions."
            )
        usage = data.get("usage") if isinstance(data, dict) else None
        prompt_tokens = None
        generated_tokens = None
        if isinstance(usage, dict):
            prompt_tokens = OpenAICompatibleChatModel._integer(
                usage.get("prompt_tokens"), None,
            )
            generated_tokens = OpenAICompatibleChatModel._integer(
                usage.get("completion_tokens"), None,
            )
        return answer, prompt_tokens, generated_tokens

    @staticmethod
    def _integer(value: Any, fallback: int | None) -> int | None:
        if isinstance(value, bool) or value is None:
            return fallback
        try:
            return int(value)
        except (TypeError, ValueError):
            return fallback

    # ------------------------------------------------------------------
    # Intent classification and legacy flat interface
    # ------------------------------------------------------------------

    def classify(
        self,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 8,
    ) -> str:
        """Short, unlogged generation for intent routing.

        Mirrors :meth:`llm_client.LLM.classify`: greedy, capped and kept
        out of the prompt log, because the router's prompt is not the
        answer the user asked for.
        """
        data = self._post(
            self._messages(system_prompt, (), user_prompt),
            max_tokens=max_new_tokens,
            temperature=0.0,
        )
        answer, _prompt_tokens, _generated_tokens = self._read_answer(data)
        return answer

    def generate_response(
        self,
        system_prompt: str,
        user_prompt: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        """One prompt, in the legacy flat spelling, through ``invoke``."""
        messages: list[BaseMessage] = [SystemMessage(content=system_prompt)]
        for turn in history or []:
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("role") or "").strip().lower()
            content = str(turn.get("content") or "")
            if not content.strip():
                continue
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))
        messages.append(HumanMessage(content=user_prompt))
        return self.invoke(messages).content


__all__ = ["OpenAICompatibleChatModel"]
