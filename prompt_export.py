"""Render one request-side prompt as a plain-text log.

The desktop app exports the prompt of every validation finding for review
and fine-tuning. The record from :meth:`agent.Agent.build_prompt` is enough
to reconstruct what a real question would send, but JSON is awkward to read
and to feed to tooling that expects one prompt per file. This module keeps
the on-disk shape in one place: the complete system message, the user
question, and deliberately no generated answer.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _section(title: str, content: Any) -> str:
    rule = "-" * len(title)
    return f"{title}\n{rule}\n{str(content or '').strip()}\n"


def render_prompt_log(record: Mapping[str, Any]) -> str:
    """Format a prompt record as the app's per-finding ``.log`` file.

    A two-stage record renders both stages in execution order: the
    summarization prompt that reads the raw evidence, then the final prompt
    that reads the summary plus the answer rules.  A legacy record with no
    summarization stage keeps the old single-prompt shape.  There is no
    output section: this is the request side of a fine-tuning pair, not a
    conversation.
    """
    summarization = record.get("summarization") or (
        (record.get("stages") or {}).get("summarization")
    )
    system = str(record.get("system_prompt") or "").strip()
    user = str(record.get("user_prompt") or "").strip()

    parts: list[str] = []
    if isinstance(summarization, Mapping):
        parts.append(_section(
            "[Summarization system prompt]",
            summarization.get("system_prompt"),
        ))
        parts.append(_section(
            "[Summarization user prompt]",
            summarization.get("user_prompt"),
        ))
        parts.append(_section("[System prompt]", system))
        parts.append(_section("[User prompt]", user))
    else:
        parts.append(_section("[System prompt]", system))
        parts.append(_section("[User prompt]", user))
    return "\n".join(parts)


__all__ = ["render_prompt_log"]
