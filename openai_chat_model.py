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

Reasoning models need one extra rule.  DeepSeek V4 (one of Academic
Cloud's models) puts its answer in ``message.reasoning_content`` and can
leave ``message.content`` empty or whitespace when the whole response was
reasoning.  Some compatible gateways use a plain ``reasoning`` field.
This adapter promotes that field only when the normal content is blank,
and otherwise keeps it out of the answer.  If a response was cut off by
the token budget - with no text or with only part of the answer - the
request is retried with a larger budget.  Without that, the same symptom
looks like a random empty answer or an answer that stops mid-sentence.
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

#: How many additional times an empty response is retried.  Two retries
#: mean at most three requests, so a broken endpoint still fails quickly.
_EMPTY_ANSWER_RETRIES = 2
#: Ceiling for the retry's token budget.  It only rises after a response
#: was empty or hit the configured limit; ordinary requests keep the
#: configured budget.
_MAX_RETRY_TOKENS = 8192

#: Finish reasons that mean the provider stopped because the token budget
#: ran out.  ``length`` is the OpenAI spelling; some gateways use
#: ``max_tokens``.
_TRUNCATED_FINISH_REASONS = frozenset({"length", "max_tokens"})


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
        answer, prompt_tokens, generated_tokens, finish_reason = (
            self._request_with_recovery(
                self._messages(system_text, history, user_prompt),
                max_tokens=self.max_new_tokens,
                temperature=self.temperature,
                stop=stop,
            )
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
            generation_info={
                "model": self.model_name,
                "finish_reason": finish_reason,
            },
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

    def _request_with_recovery(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float | None,
        stop: list[str] | None,
    ) -> tuple[str, int | None, int | None, str]:
        """One generation, retrying empty and truncated answers.

        A reasoning model can spend the whole budget before writing
        ``content``, and any model can stop with a partial answer when the
        configured answer length is too small.  Both cases are retried with
        double the budget, bounded by :data:`_MAX_RETRY_TOKENS`.  When the
        provider supplies only ``reasoning_content``/``reasoning``, the
        text is promoted: for DeepSeek V4 that is where the response
        lives, and returning nothing would be less truthful than returning
        what the model wrote.

        A partial answer is the last resort.  Returning it after a failed
        larger request is less surprising than replacing a usable opening
        with an error, but the ordinary path now gets the complete answer.
        """
        budget = max(1, int(max_tokens))
        last_answer = ""
        last_finish = ""
        last_prompt_tokens: int | None = None
        last_generated_tokens: int | None = None
        last_reasoning = ""

        for attempt in range(_EMPTY_ANSWER_RETRIES + 1):
            data = self._post(
                messages,
                max_tokens=budget,
                temperature=temperature,
                stop=stop,
            )
            answer, reasoning, finish_reason = self._answer_parts(data)
            prompt_tokens, generated_tokens = self._usage_tokens(data)
            last_finish = finish_reason
            last_prompt_tokens = prompt_tokens
            last_generated_tokens = generated_tokens
            truncated = finish_reason in _TRUNCATED_FINISH_REASONS
            if reasoning:
                last_reasoning = reasoning

            if answer:
                if not truncated:
                    return (
                        answer, prompt_tokens, generated_tokens, finish_reason,
                    )
                # Keep the partial text but ask once more with room to
                # finish.  The answer is only returned below if the retry
                # cannot improve it.
                last_answer = answer
            elif reasoning and not truncated:
                # ``content`` empty with a non-truncated reasoning field is
                # how DeepSeek V4 reports a reasoning-only terminal turn.
                return (
                    reasoning, prompt_tokens, generated_tokens, finish_reason,
                )

            if attempt < _EMPTY_ANSWER_RETRIES and budget < _MAX_RETRY_TOKENS:
                budget = min(_MAX_RETRY_TOKENS, max(budget + 1, budget * 2))
                continue
            break

        if last_answer:
            return (
                last_answer,
                last_prompt_tokens,
                last_generated_tokens,
                last_finish,
            )
        if last_reasoning:
            return (
                last_reasoning,
                last_prompt_tokens,
                last_generated_tokens,
                last_finish,
            )

        reason = last_finish or "unknown"
        raise RuntimeError(
            "The AI provider returned choices with no text after "
            f"{_EMPTY_ANSWER_RETRIES + 1} attempts "
            f"(model {self.model_name!r}, finish_reason={reason!r}, "
            f"completion_tokens={last_generated_tokens!r}). "
            "If this is a reasoning model, choose a non-thinking model or "
            "increase the answer length; otherwise check that the base URL "
            "points at a chat-completions endpoint."
        )

    @staticmethod
    def _answer_parts(data: dict) -> tuple[str, str, str]:
        """Return ``(content, reasoning_fallback, finish_reason)``."""
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError(
                "The AI provider returned no answer choices. Check the "
                "model name and the base URL."
            )
        first = choices[0] if isinstance(choices[0], dict) else {}
        message = first.get("message") if isinstance(first, dict) else {}
        if not isinstance(message, dict):
            message = {}
        answer = _response_text(message.get("content")).strip()
        reasoning = ""
        for key in ("reasoning_content", "reasoning"):
            value = message.get(key)
            if isinstance(value, str) and value.strip():
                reasoning = value.strip()
                break
        finish_reason = str(first.get("finish_reason") or "").strip().lower()
        return answer, reasoning, finish_reason

    @staticmethod
    def _usage_tokens(data: dict) -> tuple[int | None, int | None]:
        usage = data.get("usage") if isinstance(data, dict) else None
        if not isinstance(usage, dict):
            return None, None
        return (
            OpenAICompatibleChatModel._integer(usage.get("prompt_tokens"), None),
            OpenAICompatibleChatModel._integer(
                usage.get("completion_tokens"), None,
            ),
        )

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
        # A reasoning model needs headroom before its label even with
        # greedy decoding; the local adapter's 8 tokens are enough there,
        # but a remote thinking model would otherwise spend them all on
        # reasoning and return no label.
        answer, _prompt_tokens, _generated_tokens, _finish_reason = (
            self._request_with_recovery(
                self._messages(system_prompt, (), user_prompt),
                max_tokens=max(32, int(max_new_tokens)),
                temperature=0.0,
                stop=None,
            )
        )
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
