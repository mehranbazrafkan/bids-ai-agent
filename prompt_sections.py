"""Split a two-stage prompt record into the sections the logs display.

The executor builds two prompts: Stage A carries the raw evidence and Stage B
carries the summary plus the answer rules.  The desktop app and the per-finding
export show the *request* as a flat, reviewable document, so the wrappers -
``[Summarization system prompt]``, ``[System prompt]`` and ``[User prompt]`` -
are placed around the sections that already exist inside the two prompts.

Parsing the rendered strings keeps this module independent of the planner and
of the retrieval types.  The headings are the contract; everything between two
headings is content, and unknown bracket lines are left alone.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

Section = Dict[str, str]

#: Canonical headings, normalised to lower case and an ASCII hyphen.  The
#: prompts use an em dash in some places and a hyphen in others; the logs use
#: one spelling so a file looks the same whichever renderer produced it.
_HEADINGS = {
    "issue / application context": "issue",
    "dataset structure - condensed tree": "dataset",
    "file content - compiled digest": "file",
    "retrieved bids knowledge": "retrieved",
    "retrieval note": "note",
    "retrieved records - not applicable": "quarantine",
    "summarized evidence": "summary",
    "grounding and provenance rules": "grounding",
    "conversation history - earlier turns of this same conversation": "history",
    "answer checklist - verify, do not copy": "checklist",
    "example policy - verify, do not copy": "examples",
}

_DASHES = str.maketrans({"\u2014": "-", "\u2013": "-", "\u2212": "-"})
_WHITESPACE = re.compile(r"\s+")


def _normalise_heading(line: str) -> Optional[str]:
    """Return the internal key for a whole-line heading, else ``None``."""
    text = line.strip()
    if not (text.startswith("[") and text.endswith("]")):
        return None
    inner = text[1:-1].translate(_DASHES).lower()
    inner = _WHITESPACE.sub(" ", inner).strip()
    return _HEADINGS.get(inner)


def _split(text: str) -> Tuple[str, Dict[str, str]]:
    """Return the text before the first heading and the headed sections."""
    lines = str(text or "").splitlines()
    positions: List[tuple[int, str]] = []
    for index, line in enumerate(lines):
        key = _normalise_heading(line)
        if key is not None:
            positions.append((index, key))
    if not positions:
        return "\n".join(lines).strip(), {}

    prefix = "\n".join(lines[:positions[0][0]]).strip()
    found: Dict[str, str] = {}
    for index, (start, key) in enumerate(positions):
        end = positions[index + 1][0] if index + 1 < len(positions) else len(lines)
        content = "\n".join(lines[start + 1:end]).strip()
        found[key] = (
            f"{found[key]}\n\n{content}" if found.get(key) and content
            else content
        )
    return prefix, found


def _add(sections: List[Section], title: str, content: Optional[str]) -> None:
    value = str(content or "").strip()
    if value:
        sections.append({"title": title, "content": value})


def sections_for_record(record: Any) -> Optional[List[Section]]:
    """The flat log sections for a two-stage record, or ``None`` if legacy.

    ``record`` is either the JSON returned by ``POST /prompt`` (a
    ``summarization`` mapping beside the final ``system_prompt``) or the
    prompt-log record returned by ``POST /predict`` (the same pair under
    ``stages``).  A record with no summarization stage is a legacy
    single-stage prompt and is left to the old renderer.
    """
    if not isinstance(record, Mapping):
        return None
    stages = record.get("stages")
    stage_summary = stages.get("summarization") if isinstance(stages, Mapping) else None
    summary = record.get("summarization")
    if not isinstance(summary, Mapping):
        summary = stage_summary
    if not isinstance(summary, Mapping):
        summary = {}

    summary_system = str(summary.get("system_prompt") or "")
    if not summary_system.strip():
        return None

    final_system = str(record.get("system_prompt") or "")
    user_prompt = str(
        record.get("user_prompt") or summary.get("user_prompt") or ""
    )

    summary_prefix, summary_sections = _split(summary_system)
    final_prefix, final_sections = _split(final_system)

    sections: List[Section] = []
    _add(sections, "[Summarization system prompt]", summary_prefix)
    _add(sections, "[Issue / Application Context]", summary_sections.get("issue"))

    file_content = summary_sections.get("file")
    dataset = summary_sections.get("dataset")
    if dataset:
        file_content = (
            f"{file_content}\n\n{dataset}" if file_content else dataset
        )
    _add(sections, "[File Content - compiled digest]", file_content)

    knowledge = summary_sections.get("retrieved")
    quarantine = summary_sections.get("quarantine")
    if quarantine:
        knowledge = f"{knowledge}\n\n{quarantine}" if knowledge else quarantine
    _add(sections, "[Retrieved BIDS Knowledge]", knowledge)
    _add(sections, "[Retrieval Note]", summary_sections.get("note"))

    _add(sections, "[System prompt]", final_prefix)
    _add(sections, "[User prompt]", user_prompt)
    _add(
        sections,
        "[Issue / Application Context]",
        final_sections.get("issue") or summary_sections.get("issue"),
    )
    _add(sections, "[Summarized Evidence]", final_sections.get("summary"))
    _add(
        sections,
        "[Grounding and Provenance Rules]",
        final_sections.get("grounding"),
    )
    _add(
        sections,
        "[Conversation History - earlier turns of this same conversation]",
        final_sections.get("history"),
    )
    _add(
        sections,
        "[ANSWER CHECKLIST - verify, do not copy]",
        final_sections.get("checklist"),
    )
    _add(
        sections,
        "[Example Policy - verify, do not copy]",
        final_sections.get("examples"),
    )
    return sections


__all__ = ["sections_for_record"]
