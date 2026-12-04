"""Tests for the prompt architecture (prompts.py).

Two concerns are pinned here:

* the *content* — the system instructions are re-exported unchanged from
  where the production agent reads them (``agent.system_prompt``), so
  the prompt wording has exactly one home;
* the *structure* — the ``BIDS_PROMPT`` message shape (system, chat
  history, question), the history conversion, and the deterministic
  section layout of :func:`render_system_content`.
"""

import agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from answer_contract import AnswerContract
from prompts import (
    ACTION_UNAVAILABLE_SECTION,
    BIDS_PROMPT,
    BIDS_SYSTEM_PROMPT,
    INTENT_UNCERTAIN_SECTION,
    REJECTION_INSTRUCTION,
    SUMMARY_PLACEHOLDER,
    SUMMARIZATION_PROMPT,
    SUMMARIZATION_SYSTEM_PROMPT,
    render_final_content,
    render_summarization_content,
    render_system_content,
    retrieval_note,
    to_chat_history,
)


class FakeAssessment:
    def __init__(self, relevance):
        self.relevance = relevance


class FakeRetrieval:
    def __init__(self, found=True, quality="rule_exact", text="EVIDENCE",
                 relevance=None, rejection_text=None):
        self.found = found
        self.quality = quality
        self.text = text
        self.rejection_text = rejection_text
        self.assessments = [FakeAssessment(relevance or "direct")]
        self.rejected = []


# ---------------------------------------------------------------------------
# Content: one home for the wording
# ---------------------------------------------------------------------------


def test_system_prompt_is_the_single_source_of_truth():
    """agent.system_prompt must BE the prompts constant, not a copy.

    A second copy could drift; an identity check rules that out and
    keeps ``from agent import system_prompt`` a pure re-export.
    """
    assert agent.system_prompt is BIDS_SYSTEM_PROMPT


def test_system_prompt_keeps_the_capability_boundary():
    # Pin the structural claims a rewrite must keep, so changing the
    # wording stays deliberate.
    assert BIDS_SYSTEM_PROMPT.lstrip().startswith(
        "# BIDS Assistant — System Prompt"
    )
    assert "## 1. CAPABILITY BOUNDARY" in BIDS_SYSTEM_PROMPT
    assert "You explain and advise." in BIDS_SYSTEM_PROMPT
    assert "## 2. EVIDENCE PRIORITY" in BIDS_SYSTEM_PROMPT
    assert "## 3. GROUNDING AND REASONING RULES" in BIDS_SYSTEM_PROMPT
    assert "## 4. EXAMPLE AND OUTPUT RESTRICTIONS" in BIDS_SYSTEM_PROMPT
    assert "Do not generate JSON examples or JSON-like examples." in (
        BIDS_SYSTEM_PROMPT
    )
    assert "**Problem**" in BIDS_SYSTEM_PROMPT
    assert "**Why**" in BIDS_SYSTEM_PROMPT
    assert "**How to Fix**" in BIDS_SYSTEM_PROMPT
    assert "**Example**" in BIDS_SYSTEM_PROMPT


def test_section_constants_are_stable():
    assert ACTION_UNAVAILABLE_SECTION.startswith(
        "[Action Requested — Execution Not Available]"
    )
    assert INTENT_UNCERTAIN_SECTION.startswith("[Intent Uncertain]")
    assert "Do not use them to explain this issue" in REJECTION_INSTRUCTION


# ---------------------------------------------------------------------------
# Structure: the BIDS_PROMPT message shape
# ---------------------------------------------------------------------------


def test_prompt_shape_is_system_history_question():
    history = [HumanMessage(content="h"), AIMessage(content="a")]
    value = BIDS_PROMPT.invoke(
        {"system_content": "SYS", "user_input": "Q", "history": history}
    )
    assert value.to_messages() == [
        SystemMessage(content="SYS"),
        HumanMessage(content="h"),
        AIMessage(content="a"),
        HumanMessage(content="Q"),
    ]


def test_prompt_without_history_is_system_question():
    value = BIDS_PROMPT.invoke(
        {"system_content": "SYS", "user_input": "Q", "history": []}
    )
    assert value.to_messages() == [
        SystemMessage(content="SYS"),
        HumanMessage(content="Q"),
    ]


def test_prompt_ignores_extra_state_keys():
    # The pipeline hands the prepared state dict to the template; the
    # evidence fields must not be required variables.
    value = BIDS_PROMPT.invoke(
        {
            "system_content": "SYS",
            "user_input": "Q",
            "history": [],
            "retrieval": object(),
            "decision": object(),
            "action_unavailable": False,
            "unclear": False,
            "dataset_structure": None,
            "file_content": None,
        }
    )
    assert value.to_messages() == [
        SystemMessage(content="SYS"),
        HumanMessage(content="Q"),
    ]


# ---------------------------------------------------------------------------
# to_chat_history
# ---------------------------------------------------------------------------


def test_to_chat_history_keeps_only_user_assistant_turns():
    history = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "system", "content": "nope"},          # not a chat role
        {"role": "user", "content": "   "},             # nothing to say
        "not a dict",                                    # malformed
        {"role": "User", "content": "q2"},              # role is case/whitespace-normalized
    ]
    assert to_chat_history(history) == [
        HumanMessage(content="q1"),
        AIMessage(content="a1"),
        HumanMessage(content="q2"),
    ]


def test_to_chat_history_none_is_empty():
    assert to_chat_history(None) == []
    assert to_chat_history([]) == []


# ---------------------------------------------------------------------------
# render_system_content — deterministic section layout
# ---------------------------------------------------------------------------


def test_section_order_with_everything_present():
    text = render_system_content(
        system_prompt="SYS",
        context="CTX",
        retrieval=FakeRetrieval(),
        action_unavailable=True,
        unclear=True,
        history=[{"role": "user", "content": "q"}],
        dataset_structure="tree",
        file_content="digest",
        contract=AnswerContract(rule_id="RULE_1", field="License"),
    )
    # The layout the regression suite pins: instructions first, banners,
    # the issue, the dataset evidence, the knowledge, the turns, and the
    # per-request checklist last.
    assert text.index("System: SYS") == 0
    assert text.index("[Action Requested — Execution Not Available]") < \
        text.index("[Intent Uncertain]") < \
        text.index("[Issue / Application Context]") < \
        text.index("[Dataset Structure") < \
        text.index("[File Content") < \
        text.index("[Retrieved BIDS Knowledge]") < \
        text.index("[Conversation History") < \
        text.index("[ANSWER CHECKLIST")
    # Nothing follows the checklist: it is the model's last instruction.
    assert text.rsplit("\n\n", 1)[-1].startswith("[ANSWER CHECKLIST")
    assert "CTX" in text
    assert "tree" in text
    assert "digest" in text
    assert "User: q" in text


def test_absent_evidence_sections_cost_no_lines():
    text = render_system_content(system_prompt="SYS", context="CTX",
                                 retrieval=FakeRetrieval())
    assert "[Action Requested" not in text
    assert "[Intent Uncertain]" not in text
    assert "[Dataset Structure" not in text
    assert "[File Content" not in text
    assert "[Conversation History" not in text


def test_retrieval_outcomes_are_rendered_distinctly():
    # found
    found = render_system_content("SYS", "CTX", FakeRetrieval())
    assert "EVIDENCE" in found
    assert "[Retrieval Note]" in found
    # miss
    missed = render_system_content(
        "SYS", "CTX", FakeRetrieval(found=False, text="")
    )
    assert ("No relevant knowledge-base record was found for this issue"
            in missed)
    assert "EVIDENCE" not in missed
    # not performed
    skipped = render_system_content("SYS", "CTX", None)
    assert ("No knowledge-base retrieval was performed for this request."
            in skipped)


def test_quarantine_block_appears_only_with_rejections():
    with_rej = render_system_content(
        "SYS", "CTX",
        FakeRetrieval(rejection_text="REJ-RECORD"),
    )
    assert "[Retrieved Records — Not Applicable]" in with_rej
    assert "REJ-RECORD" in with_rej
    assert REJECTION_INSTRUCTION in with_rej

    clean = render_system_content("SYS", "CTX", FakeRetrieval())
    assert "[Retrieved Records — Not Applicable]" not in clean


def test_retrieval_note_tracks_relevance_and_quality():
    assert 'None of the records above is marked "Directly relevant"' in \
        retrieval_note(FakeRetrieval(relevance="background"))
    assert 'None of the records above is marked "Directly relevant"' not in \
        retrieval_note(FakeRetrieval(relevance="direct"))
    # lexical quality adds the weak-background line
    assert "treat every record above as weak background" in \
        retrieval_note(FakeRetrieval(quality="lexical"))


# ---------------------------------------------------------------------------
# Stage separation
# ---------------------------------------------------------------------------


def test_summarization_prompt_keeps_the_issue_focus():
    assert "You are the evidence summarizer" in SUMMARIZATION_SYSTEM_PROMPT
    assert "Preserve the exact issue message" in SUMMARIZATION_SYSTEM_PROMPT
    assert "`Authors: [TODO]` means an array containing a placeholder" in (
        SUMMARIZATION_SYSTEM_PROMPT
    )
    assert "Do not write the final answer or a fix plan." in (
        SUMMARIZATION_SYSTEM_PROMPT
    )


def test_summarization_content_accepts_a_settings_override():
    text = render_summarization_content(
        context="CTX",
        retrieval=FakeRetrieval(),
        system_prompt="CUSTOM STAGE A",
    )
    assert text.startswith("CUSTOM STAGE A")
    assert SUMMARIZATION_SYSTEM_PROMPT not in text


def test_summarization_prompt_has_only_its_own_short_system_and_evidence():
    text = render_summarization_content(
        context="CTX",
        retrieval=FakeRetrieval(),
        dataset_structure="tree",
        file_content="digest",
    )
    assert text.startswith(SUMMARIZATION_SYSTEM_PROMPT)
    assert "[Issue / Application Context]" in text
    assert "[File Content - compiled digest]" in text
    assert "tree" in text
    assert "[Dataset Structure" not in text
    assert "[Retrieved BIDS Knowledge]" in text
    assert "[Retrieval Note]" in text
    # The answer writer's rules are not Stage A's business.
    assert "System: MAIN" not in text
    assert "[Grounding and Provenance Rules]" not in text
    assert "[ANSWER CHECKLIST" not in text
    assert "[Example Policy" not in text


def test_final_prompt_keeps_the_issue_but_not_the_rest_of_the_evidence():
    contract = AnswerContract(rule_id="RULE_1", field="License")
    text = render_final_content(
        system_prompt="MAIN",
        context="CTX",
        summary="SUMMARY TEXT",
        history=[{"role": "user", "content": "earlier"}],
        contract=contract,
    )
    assert text.startswith("System: MAIN")
    # The issue is needed in both stages: Stage A classifies it, and Stage
    # B must explain the exact wording the user is looking at.
    assert "[Issue / Application Context]\nCTX" in text
    assert "[Summarized Evidence]\nSUMMARY TEXT" in text
    assert "[Grounding and Provenance Rules]" in text
    assert "[Conversation History" in text
    assert "[ANSWER CHECKLIST" in text
    # The rest of Stage A's raw evidence is not re-sent to the writer.
    assert "[Dataset Structure" not in text
    assert "[File Content" not in text
    assert "[Retrieved BIDS Knowledge]" not in text
    assert "[Retrieval Note]" not in text


def test_summarization_template_has_no_history_placeholder():
    assert set(SUMMARIZATION_PROMPT.input_variables) == {
        "system_content", "user_input",
    }
    assert "history" not in SUMMARIZATION_PROMPT.input_variables


def test_export_placeholder_is_explicit():
    assert "[Summarization output]" in SUMMARY_PLACEHOLDER
    assert "generated at request time" in SUMMARY_PLACEHOLDER
