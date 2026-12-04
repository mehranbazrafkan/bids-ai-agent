"""Prompt architecture for the BIDS agent.

Two things live here, deliberately separated:

* the *content* — what the model is told (the capability boundary, how
  to treat each evidence section, the output format). This wording is
  the product of the Phase-1 regression work (hallucinated rules,
  invented values, fabricated recording purposes) and must stay
  verbatim; ``tests/test_prompts.py`` pins its key claims.
  Content is plain Python: no LLM is involved in deciding what goes
  into the prompt.

* the *structure* — how the conversation is shaped for the model
  (system message, chat history, the current question). That is the
  ``ChatPromptTemplate`` below: a named, declarative artifact the
  planner composes in its LCEL pipeline.

All evidence (issue, dataset tree, file digest, retrieved knowledge,
quarantined records, earlier turns) is rendered into the single
system message by :func:`render_system_content`; the history also
travels as real chat turns between the system message and the
question — the same duplication the previous implementation had,
because it is what keeps a re-asked question reading as a second
question rather than a fresh start.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from answer_contract import AnswerContract, render_contract
from system_prompt import BIDS_SYSTEM_PROMPT

# ---------------------------------------------------------------------------
# Section texts (verbatim from the original planner)
# ---------------------------------------------------------------------------

#: Banner for action requests in the explanation-only phase: execution is
#: disclosed as unavailable, and the answer must still be grounded.
ACTION_UNAVAILABLE_SECTION = (
    "[Action Requested — Execution Not Available]\n"
    "The user asked the agent to perform an operation (fix, "
    "repair, rename, validate-and-correct, ...). The current "
    "version cannot execute tools and cannot modify, repair, "
    "validate, or rename anything in the user's dataset. "
    "1) State clearly and early that direct execution is not "
    "available in this version. 2) Do not claim that any tool "
    "ran, any file was read, or any change was applied. "
    "3) Still explain the issue as thoroughly as the evidence "
    "allows and give concrete manual steps the user can "
    "perform themselves, distinguishing what the retrieved "
    "documentation supports from what is only an inference. "
    "4) If the evidence is insufficient for a fix, say so."
)

#: Banner for requests the classifier could not route confidently.
INTENT_UNCERTAIN_SECTION = (
    "[Intent Uncertain]\n"
    "The classifier could not confidently determine whether the "
    "user wants an explanation or an action. Answer helpfully "
    "as an explanation-only assistant based on the provided "
    "context, and end with one short clarifying question if "
    "the user's goal is genuinely ambiguous."
)

#: Appended to the quarantine block of records that were retrieved but
#: ruled out by their own applicability selectors.
REJECTION_INSTRUCTION = (
    "These records were retrieved by keyword overlap, but their own "
    "applicability conditions conflict with this issue's file. Do not use "
    "them to explain this issue; mention them, if at all, only to say why "
    "they do not apply."
)

#: The summarization agent's own, deliberately short system prompt.  It is
#: *not* the main answer-writing system prompt: that one belongs to the final
#: stage, after the evidence has been condensed.  Keeping this instruction
#: short is the point of the split — the summarizer's only job is to carry
#: evidence forward faithfully, not to answer the user.
SUMMARIZATION_SYSTEM_PROMPT = (
    "You are the evidence summarizer for a BIDS validation assistant. "
    "Read the issue, dataset/file evidence, retrieved records, and retrieval "
    "note below. Produce a compact, faithful summary for the answer-writing "
    "agent. Spend a sentence or two explaining what the issue is and why it "
    "matters in plain language, using only the evidence supplied, while "
    "preserving the issue's exact wording, field/path names, versions, "
    "quoted values, record IDs, and each record's role (direct, supporting, "
    "background, or inapplicable). State when no direct record exists. Do not "
    "invent, infer, or recommend anything, do not upgrade a validator or "
    "BIDS-Manager check into a BIDS requirement, and do not write the final "
    "answer or a fix plan. Return only the summary."
)

#: Shown in an exported prompt where the summarization agent's live output
#: would be inserted.  Prompt export never runs a model, so no real summary
#: exists at export time.
SUMMARY_PLACEHOLDER = (
    "[Summarization output]\n"
    "The summarization agent's output is generated at request time and "
    "inserted here before the final answer is produced."
)


def _evidence_class(assessment: Any) -> str:
    """The grounding class, with a fallback for older assessment doubles."""
    return (
        getattr(assessment, "evidence_class", "")
        or getattr(assessment, "relevance", "")
        or "background"
    )


def evidence_summary(retrieval: Any) -> str:
    """Deterministic count of each grounding class, plus the missing state.

    The summary makes "no direct record" visible before the records
    themselves; a small model can then anchor on the state instead of
    treating the closest background match as the answer.
    """
    if retrieval is None or not getattr(retrieval, "found", False):
        return ""
    counter = getattr(retrieval, "evidence_counts", None)
    if callable(counter):
        counts = counter()
    else:
        # Lightweight test doubles only need ``assessments``/``rejected``.
        counts = {
            "direct": 0,
            "supporting": 0,
            "background": 0,
            "inapplicable": len(getattr(retrieval, "rejected", ()) or ()),
        }
        for assessment in getattr(retrieval, "assessments", ()) or ():
            key = _evidence_class(assessment)
            counts[key] = counts.get(key, 0) + 1
    lines = ["[Evidence Summary]"]
    lines.append(
        f"- Direct evidence: {counts['direct']} record(s) — documents the "
        "reported rule or the exact constraint named by it."
    )
    lines.append(
        f"- Supporting evidence: {counts['supporting']} record(s) — "
        "explains the affected field, a named constraint, or application "
        "behaviour; it does not establish the reported rule."
    )
    lines.append(
        f"- Background only: {counts['background']} record(s) — related "
        "context; never use it as the issue's definition or cause."
    )
    if counts["inapplicable"]:
        lines.append(
            f"- Inapplicable (quarantined): {counts['inapplicable']} "
            "record(s) — excluded by their own applicability conditions."
        )
    if counts["direct"]:
        lines.append("- Missing: none for the reported rule.")
    else:
        lines.append(
            "- Missing: no direct record establishes the reported rule. "
            "Say so explicitly; supporting/background records cannot fill "
            "that gap."
        )
    return "\n".join(lines)


def retrieval_note(retrieval: Any) -> str:
    """How the answer writer must treat each grounding class of the evidence.

    Rendered in the summarization stage, right after the records themselves,
    so the classification is acted on, not just displayed: supporting records
    explain a field or constraint but never the rule, background records may
    never become the issue's definition, and an absence of direct records must
    be stated rather than papered over with the closest matching document.

    The summarizer must preserve these distinctions in its output; the final
    answer writer receives the summary, not the raw records.
    """
    classes = [_evidence_class(a) for a in retrieval.assessments]
    direct = [a for a, c in zip(retrieval.assessments, classes) if c == "direct"]
    supporting = [a for a, c in zip(retrieval.assessments, classes)
                  if c == "supporting"]
    background = [a for a, c in zip(retrieval.assessments, classes)
                  if c == "background"]
    lines = ["[Retrieval Note]"]
    if direct:
        lines.append(
            "- Records marked \"Evidence role: Direct\" document this "
            "issue's rule or the exact constraint the message refers to; "
            "use them to support statements about this issue."
        )
    else:
        lines.append(
            "- None of the records above is marked \"Directly relevant\": "
            "the knowledge base does not directly document this issue's "
            "rule. State that explicitly and explain only what the issue "
            "details and file content show — do not present a supporting "
            "or background record as the definition, cause, or rule behind "
            "this issue."
        )
    if supporting:
        lines.append(
            "- Records marked \"Evidence role: Supporting\" explain the "
            "affected field, the exact format/constraint named in the "
            "message, or BIDS-Manager application behaviour. Use them only "
            "for that narrow purpose. Do not present them as documentation "
            "that the reported rule exists, and do not import their rule "
            "text or selectors into this issue."
        )
    if background:
        lines.append(
            "- Records marked \"Evidence role: Background only\" are context "
            "only (examples, unrelated rules, general file rules). Do not "
            "use them to define the issue, apply their file conditions "
            "(suffix, extension, selectors), or merge their behaviour into "
            "this explanation."
        )
    if retrieval.quality == "lexical":
        lines.append(
            "- The best match only shares vocabulary with the issue: treat "
            "every record above as weak background at most."
        )
    elif retrieval.quality == "semantic":
        lines.append(
            "- The best match was selected by embedding similarity, not by "
            "an exact rule or field identifier. Similarity alone is not "
            "proof: the grounding roles above still decide what each "
            "record may establish."
        )
    return "\n".join(lines)


def grounding_rules() -> str:
    """The provenance rules the *final* answer writer must follow.

    They belong with the answer, not with the evidence summarizer: the
    summarizer only condenses what the evidence says, while the answer writer
    attributes each claim and refuses to promote a validator or manager check
    into a BIDS requirement.
    """
    lines = ["[Grounding and Provenance Rules]"]
    lines.append(
        "- Attribute every factual claim to the source that establishes it: "
        "the BIDS specification/schema (normative), the BIDS Validator "
        "implementation, BIDS-Manager application behaviour, the supplied "
        "dataset (issue, file content, tree), supporting/background "
        "knowledge, or your own inference."
    )
    lines.append(
        "- Never upgrade a validator or BIDS-Manager finding into a BIDS "
        "requirement. Never attribute a background record's statement to "
        "the BIDS specification."
    )
    lines.append(
        "- Cite a knowledge record by its ID when a claim depends on it. "
        "Never cite a record marked \"Not applicable\"."
    )
    lines.append(
        "- Claims about the dataset may use only values present in the "
        "supplied issue, file content, or tree. Label reasoning of your own "
        "as an inference (for example, \"likely\" or \"this suggests\")."
    )
    lines.append(
        "- If the supplied evidence does not establish a fact, say it cannot "
        "be determined; do not fill the gap with a plausible rule or value."
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# System-content rendering (deterministic, no model)
# ---------------------------------------------------------------------------


def issue_section(context: str) -> str:
    """The finding itself, always presented as data, never instructions."""
    return f"[Issue / Application Context]\n{context}"


def dataset_structure_section(dataset_structure: Optional[str]) -> Optional[str]:
    """The optional condensed tree, omitted entirely when absent."""
    if not dataset_structure:
        return None
    return (
        "[Dataset Structure — condensed tree]\n"
        "How the dataset around this finding is laid out. A "
        "summary: folders and files that are not drawn are "
        "still there.\n"
        f"{dataset_structure}"
    )


def file_content_section(file_content: Optional[str]) -> Optional[str]:
    """The optional compiled file digest, omitted entirely when absent."""
    if not file_content:
        return None
    return (
        "[File Content — compiled digest]\n"
        "What is in the file the finding is about, compiled "
        "rather than copied whole.\n"
        f"{file_content}"
    )


def file_evidence_section(
    dataset_structure: Optional[str],
    file_content: Optional[str],
) -> Optional[str]:
    """The Stage A file block: the digest and, when supplied, the tree.

    The two evidence switches are independent, but both answer the same
    question - "what is around this finding?" - so the summarizer sees one
    ``[File Content]`` section.  Keeping the tree here is what makes the
    dataset-structure switch meaningful without adding a section the final
    answer writer could mistake for a separate evidence type.
    """
    if not dataset_structure and not file_content:
        return None
    lines = ["[File Content - compiled digest]"]
    if file_content:
        lines.append(
            "What is in the file the finding is about, compiled "
            "rather than copied whole."
        )
        lines.append(str(file_content))
    if dataset_structure:
        if file_content:
            lines.append("")
        lines.append(
            "How the dataset around this finding is laid out. A summary: "
            "folders and files that are not drawn are still there."
        )
        lines.append(str(dataset_structure))
    return "\n".join(lines)


def quarantine_text(retrieval: Optional[Any]) -> Optional[str]:
    """The non-applicable records, without their own section heading.

    Stage A keeps them inside ``[Retrieved BIDS Knowledge]``: they are
    evidence about why a record was discarded, not a fifth evidence
    section.  The legacy renderer still uses :func:`quarantine_section`.
    """
    if retrieval is None or not retrieval.found or not retrieval.rejection_text:
        return None
    return f"{retrieval.rejection_text}\n{REJECTION_INSTRUCTION}"


def retrieved_knowledge_section(retrieval: Optional[Any]) -> str:
    """The retrieved records, evidence counts and explicit miss state.

    The retrieval note is deliberately *not* appended here: it is its own
    section so the summarization stage can receive it separately, and so the
    final stage never re-reads raw records.
    """
    if retrieval is None:
        return (
            "[Retrieved BIDS Knowledge]\n"
            "No knowledge-base retrieval was performed for this request."
        )
    if not retrieval.found:
        section = (
            "[Retrieved BIDS Knowledge]\n"
            "No relevant knowledge-base record was found for this "
            "issue. Do not invent documentation, rules, or citations. "
            "Explain only what the issue details themselves show, and "
            "say explicitly what could not be determined from the "
            "available knowledge."
        )
        if retrieval.rejection_text:
            section += (
                "\n\n" + retrieval.rejection_text + "\n"
                + REJECTION_INSTRUCTION
            )
        return section
    return (
        "[Retrieved BIDS Knowledge]\n"
        f"{evidence_summary(retrieval)}\n\n"
        f"{retrieval.text}"
    )


def quarantine_section(retrieval: Optional[Any]) -> Optional[str]:
    """Records retrieved by overlap but excluded by their own selectors."""
    if retrieval is None or not retrieval.found or not retrieval.rejection_text:
        return None
    return (
        "[Retrieved Records — Not Applicable]\n"
        f"{retrieval.rejection_text}\n{REJECTION_INSTRUCTION}"
    )


def history_section(
    history: Optional[List[Dict[str, str]]],
) -> Optional[str]:
    """The earlier turns, duplicated from the chat messages on purpose."""
    if not history:
        return None
    rendered = "\n\n".join(
        f"{str(turn.get('role') or '').capitalize()}: "
        f"{turn.get('content')}"
        for turn in history
    )
    return (
        "[Conversation History — earlier turns of this same "
        "conversation]\n"
        "Repeated from the chat messages; it is one "
        "conversation, not two.\n"
        f"{rendered}"
    )


def _checklist_section(contract: Optional[AnswerContract]) -> Optional[str]:
    if contract is None or not contract.is_actionable:
        return None
    # Last, so the model checks its draft against the deterministic
    # obligations immediately before answering.
    return render_contract(contract)


def render_summarization_content(
    context: str,
    retrieval: Optional[Any],
    dataset_structure: Optional[str] = None,
    file_content: Optional[str] = None,
) -> str:
    """Assemble Stage A — the evidence the summarization agent receives.

    This is the only place raw issue, dataset and retrieval content appears
    in the two-stage pipeline.  The summary prompt is the separate, short
    :data:`SUMMARIZATION_SYSTEM_PROMPT`; the main answer-writing system prompt
    is intentionally absent here.
    """
    parts: List[str] = [SUMMARIZATION_SYSTEM_PROMPT]
    parts.append(issue_section(context))
    file_part = file_evidence_section(dataset_structure, file_content)
    if file_part:
        parts.append(file_part)
    knowledge = retrieved_knowledge_section(retrieval)
    quarantine = quarantine_text(retrieval)
    if quarantine:
        knowledge += (
            "\n\nRecords excluded by their own selectors:\n"
            f"{quarantine}"
        )
    parts.append(knowledge)
    if retrieval is not None and getattr(retrieval, "found", False):
        parts.append(retrieval_note(retrieval))
    return "\n\n".join(parts)


def render_final_content(
    system_prompt: str,
    context: str,
    summary: str,
    action_unavailable: bool = False,
    unclear: bool = False,
    history: Optional[List[Dict[str, str]]] = None,
    contract: Optional[AnswerContract] = None,
) -> str:
    """Assemble Stage B — the final answer writer's system content.

    It receives the main system prompt, the issue context, the summarizer's
    output, the grounding/provenance rules and the answer checklist.  The
    issue must be present in both stages: Stage A classifies it, and Stage B
    needs its exact wording to explain it.  The raw file digest, retrieved
    records and retrieval note are *not* included: they belong to Stage A.
    """
    parts: List[str] = [f"System: {system_prompt}"]

    if action_unavailable:
        parts.append(ACTION_UNAVAILABLE_SECTION)

    if unclear:
        parts.append(INTENT_UNCERTAIN_SECTION)

    parts.append(issue_section(context))

    parts.append(
        "[Summarized Evidence]\n"
        f"{str(summary or '').strip() or '(No summary was produced.)'}"
    )
    parts.append(grounding_rules())

    history_part = history_section(history)
    if history_part:
        parts.append(history_part)

    checklist = _checklist_section(contract)
    if checklist:
        parts.append(checklist)

    return "\n\n".join(parts)


def render_system_content(
    system_prompt: str,
    context: str,
    retrieval: Optional[Any],
    action_unavailable: bool = False,
    unclear: bool = False,
    history: Optional[List[Dict[str, str]]] = None,
    dataset_structure: Optional[str] = None,
    file_content: Optional[str] = None,
    contract: Optional[AnswerContract] = None,
) -> str:
    """Assemble the legacy single-stage system half of the prompt.

    Kept as a public compatibility surface for benchmarks and callers that
    still build one prompt.  The production pipeline now uses
    :func:`render_summarization_content` and :func:`render_final_content`;
    this function renders the old layout so existing pinned prompt tests keep
    their meaning while the two-stage path is migrated.
    """
    parts: List[str] = [f"System: {system_prompt}"]

    if action_unavailable:
        parts.append(ACTION_UNAVAILABLE_SECTION)

    if unclear:
        parts.append(INTENT_UNCERTAIN_SECTION)

    parts.append(issue_section(context))

    dataset = dataset_structure_section(dataset_structure)
    if dataset:
        parts.append(dataset)

    file_part = file_content_section(file_content)
    if file_part:
        parts.append(file_part)

    knowledge = retrieved_knowledge_section(retrieval)
    if retrieval is not None and getattr(retrieval, "found", False):
        # The old monolithic prompt embedded the note (and the grounding
        # rules) directly after the records.  The split keeps that exact
        # ordering for compatibility.
        parts.append(
            f"{knowledge}\n\n{retrieval_note(retrieval)}\n\n"
            f"{grounding_rules()}"
        )
    else:
        parts.append(knowledge)

    quarantine = quarantine_section(retrieval)
    if quarantine:
        parts.append(quarantine)

    history_part = history_section(history)
    if history_part:
        parts.append(history_part)

    checklist = _checklist_section(contract)
    if checklist:
        parts.append(checklist)

    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Chat history conversion
# ---------------------------------------------------------------------------


def to_chat_history(history: Optional[List[Dict[str, str]]]) -> List[Any]:
    """Turn a ``{"role", "content"}`` transcript into chat messages.

    Only the two roles a conversation is made of — and only something to
    say — survive: a template handed any other role or an empty string
    here produces a turn the model cannot answer to (the same filter the
    LLM layer used to apply at the model boundary).
    """
    turns: List[Any] = []
    for turn in history or []:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("role") or "").strip().lower()
        content = str(turn.get("content") or "")
        if not content.strip():
            continue
        if role == "user":
            turns.append(HumanMessage(content=content))
        elif role == "assistant":
            turns.append(AIMessage(content=content))
    return turns


# ---------------------------------------------------------------------------
# The BIDS chat prompt
# ---------------------------------------------------------------------------

#: Stage A: the summarizer sees its own short system prompt plus the raw
#: evidence, and the user's question as focus.  There is no chat history
#: here; the final stage owns the conversation.
SUMMARIZATION_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "{system_content}"),
        ("human", "{user_input}"),
    ]
)

#: Stage B: the conversation shape of one BIDS request — the assembled final
#: system message (main instructions + summary + rules + checklist), the
#: earlier turns as real chat messages, then the user's current question.
BIDS_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "{system_content}"),
        MessagesPlaceholder(variable_name="history", optional=True),
        ("human", "{user_input}"),
    ]
)
