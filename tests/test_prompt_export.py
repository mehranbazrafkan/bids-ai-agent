"""The plain-text prompt log used by the dataset export.

The route and the desktop exporter are tested separately; this pins the
file shape itself, especially the deliberate absence of an answer.
"""

from __future__ import annotations

from prompt_export import render_prompt_log


def test_renders_the_system_prompt_then_the_user_prompt():
    text = render_prompt_log({
        "system_prompt": "System: INSTRUCTIONS\n\n[Issue]\nerr",
        "user_prompt": "Explain this error to me.",
    })

    assert text == (
        "[System prompt]\n"
        "---------------\n"
        "System: INSTRUCTIONS\n\n[Issue]\nerr\n\n"
        "[User prompt]\n"
        "-------------\n"
        "Explain this error to me.\n"
    )


def test_renders_flat_sections_in_the_display_order():
    text = render_prompt_log({
        "system_prompt": (
            "System: FINAL\n\n"
            "[Issue / Application Context]\nFINAL ISSUE\n\n"
            "[Summarized Evidence]\nSUMMARY\n\n"
            "[Grounding and Provenance Rules]\nGROUND\n\n"
            "[ANSWER CHECKLIST - verify, do not copy]\nCHECK\n\n"
            "[Example Policy - verify, do not copy]\nEXAMPLES"
        ),
        "user_prompt": "Explain this error to me.",
        "summarization": {
            "system_prompt": (
                "SUMMARY SYSTEM\n\n"
                "[Issue / Application Context]\nRAW ISSUE\n\n"
                "[File Content — compiled digest]\nFILE\n\n"
                "[Retrieved BIDS Knowledge]\nKNOW\n\n"
                "[Retrieval Note]\nNOTE"
            ),
            "user_prompt": "Explain this error to me.",
        },
    })

    titles = [
        "[Summarization system prompt]",
        "[Issue / Application Context]",
        "[File Content - compiled digest]",
        "[Retrieved BIDS Knowledge]",
        "[Retrieval Note]",
        "[System prompt]",
        "[User prompt]",
        "[Issue / Application Context]",
        "[Summarized Evidence]",
        "[Grounding and Provenance Rules]",
        "[ANSWER CHECKLIST - verify, do not copy]",
        "[Example Policy - verify, do not copy]",
    ]
    # Search forward so the repeated issue heading is checked in its
    # second position too, not matched again at the first one.
    positions = []
    cursor = 0
    for title in titles:
        found = text.index(title, cursor)
        positions.append(found)
        cursor = found + len(title)
    assert positions == sorted(positions)
    assert text.count("[Issue / Application Context]") == 2
    assert "[Summarization user prompt]" not in text
    assert "[Agent output]" not in text
    assert "SUMMARY SYSTEM" in text
    assert "System: FINAL" in text
    assert "RAW ISSUE" in text and "FINAL ISSUE" in text


def test_has_no_output_section():
    text = render_prompt_log({
        "system_prompt": "S",
        "user_prompt": "Q",
        "output": "a generated answer",
    })

    assert "[Agent output]" not in text
    assert "a generated answer" not in text
