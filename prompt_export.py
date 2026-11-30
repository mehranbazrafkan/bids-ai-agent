"""Render one request-side prompt as a plain-text log.

The desktop app exports the prompt of every validation finding for review
and fine-tuning. The record from :meth:`agent.Agent.build_prompt` is enough
to reconstruct what a real question would send, but JSON is awkward to read
and to feed to tooling that expects one prompt per file. This module keeps
the on-disk shape in one place: the flat sequence of prompt sections, and
deliberately no generated answer.

A two-stage record is rendered section by section rather than as two opaque
system messages: the reader sees the summarization instructions, the evidence
they receive, the main system instructions, the question, and the final
writer's summary and rules. A legacy single-stage record keeps the old
``[System prompt]`` / ``[User prompt]`` pair.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from prompt_sections import sections_for_record


def _section(title: str, content: Any) -> str:
    rule = "-" * len(title)
    return f"{title}\n{rule}\n{str(content or '').strip()}\n"


def render_prompt_log(record: Mapping[str, Any]) -> str:
    """Format a prompt record as the app's per-finding ``.log`` file.

    Sections are the fixed order used by the explainer's full-data view and
    the dataset export.  Empty evidence sections are omitted, exactly as the
    prompt builder omits them.  There is no output section: this is the
    request side of a fine-tuning pair, not a conversation.
    """
    sections = record.get("sections")
    if not isinstance(sections, list):
        sections = sections_for_record(record)

    if sections:
        return "\n".join(
            _section(str(item.get("title") or ""), item.get("content"))
            for item in sections
            if isinstance(item, Mapping) and item.get("title")
        )

    # Legacy single-stage record.
    system = str(record.get("system_prompt") or "").strip()
    user = str(record.get("user_prompt") or "").strip()
    return "\n".join([
        _section("[System prompt]", system),
        _section("[User prompt]", user),
    ])


__all__ = ["render_prompt_log"]
