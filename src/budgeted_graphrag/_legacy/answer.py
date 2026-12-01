"""End-to-end v3 question answering: retrieve -> plan -> execute -> read -> verify."""
from __future__ import annotations

import re
from dataclasses import asdict

from .evidence import build_evidence_cards
from .plan import build_query_plan
from .plan_executor import check_plan_sufficiency, execute_query_plan
from .reader import AnswerReader, ReaderError
from .repair import reader_feedback_repair, repair_one_round
from .retrieval import V3Retriever
from .schema import (
    AnswerVerification,
    Citation,
    ClaimVerification,
    V3Answer,
)
from .verify import CitationVerifier


def answer_question(question: str, retriever: V3Retriever,
                    reader: AnswerReader,
                    verifier: CitationVerifier | None = None,
                    top_k: int = 12,
                    bridge_max_added: int = 4,
                    strict_sufficiency: bool = False,
                    max_repair_rounds: int = 2,
                    max_reader_repairs: int = 1) -> V3Answer:
    verifier = verifier or CitationVerifier()
    retrieval = retriever.retrieve(question, top_k=top_k)
    known_surfaces = getattr(
        retriever, "plan_surfaces",
        getattr(retriever, "surface_names",
                [document.title for document in retriever.documents]),
    )
    plan = build_query_plan(
        question,
        known_surfaces=known_surfaces,
        relation_index=getattr(retriever, "relation_index", None),
        entity_text=getattr(retriever, "entity_text", None),
    )
    plan_execution = execute_query_plan(
        question,
        plan,
        retriever,
        retrieval.evidence,
        max_added=bridge_max_added,
    )
    bridge_diagnostics = plan_execution.bridge_diagnostics
    bridge_evidence_ids = plan_execution.required_evidence_ids
    bridge_relation_ids = plan_execution.required_relation_ids
    evidence = plan_execution.evidence
    sufficiency = check_plan_sufficiency(plan, plan_execution)

    # A resolved comparison is a deterministic typed result, not a reader
    # guess.  Use it before the LLM can reverse a date ordering or prefer the
    # wrong side.  The citations are still copied from the real relation
    # evidence that produced the typed values.
    typed_answer = _typed_comparison_answer(
        question, plan, plan_execution, retrieval, evidence, retriever,
        sufficiency,
    )
    if typed_answer is not None:
        return typed_answer

    # Plan -> retrieve -> repair: unresolved steps become focused sub-queries,
    # and resolved terminal entities get their full chunk set.  The loop is
    # bounded; it never invents relations and stops as soon as no new evidence
    # arrives.
    repair_rounds: list[dict] = []
    reader_repair_rounds: list[dict] = []
    repair_evidence_ids: list[str] = []
    for _round in range(max(0, max_repair_rounds)):
        if plan.shape in {"bridge_comparison", "direct_comparison"}:
            break
        if not plan.anchors:
            break
        # A closed plan can still have missed the answer-bearing chunk (the
        # 2Wiki "sufficient but reader abstains" bucket).  Run one cheap
        # coverage round even when sufficiency already says sufficient; only
        # continue to a second round when the plan is still incomplete.
        if sufficiency.status == "sufficient" and repair_rounds:
            break
        repair = repair_one_round(
            question, plan, plan_execution, retriever,
            top_k=top_k, max_added=max(4, bridge_max_added),
        )
        repair_rounds.append(repair.as_payload())
        if not repair.added:
            break
        repair_evidence_ids.extend(repair.required_evidence_ids)
        plan_execution = execute_query_plan(
            question,
            plan,
            retriever,
            repair.evidence,
            max_added=bridge_max_added,
        )
        bridge_diagnostics = plan_execution.bridge_diagnostics
        bridge_evidence_ids = list(dict.fromkeys([
            *plan_execution.required_evidence_ids,
            *repair_evidence_ids,
        ]))
        bridge_relation_ids = plan_execution.required_relation_ids
        evidence = plan_execution.evidence
        sufficiency = check_plan_sufficiency(plan, plan_execution)

    if strict_sufficiency and sufficiency.status == "incomplete":
        return V3Answer(
            question=question,
            status="insufficient",
            answer="关键证据不足，不能生成可核验答案。",
            evidence_ids=[item.evidence_id for item in evidence],
            verification=_failed_verification("plan_evidence_incomplete"),
            diagnostics={
                "retrieval": asdict(retrieval.diagnostics),
                "bridge": bridge_diagnostics,
                "plan": plan.as_payload(),
                "plan_execution": plan_execution.as_payload(),
                "sufficiency": sufficiency.as_payload(),
                "repair": repair_rounds,
                "reader_repair": reader_repair_rounds,
            },
        )

    relation_ids = [
        relation_id
        for item in evidence
        for relation_id in item.relation_ids
    ]
    relation_ids.extend(bridge_relation_ids)
    relations = [
        retriever.relation_by_id[relation_id]
        for relation_id in dict.fromkeys(relation_ids)
        if relation_id in retriever.relation_by_id
    ]
    # Stable de-duplication while preserving retrieval order.
    relations = list({relation.id: relation for relation in relations}.values())
    cards = build_evidence_cards(
        evidence, relations, required_relation_ids=bridge_relation_ids,
    )
    try:
        draft = reader.answer(
            question, evidence, relations, cards=cards,
            required_evidence_ids=bridge_evidence_ids,
            required_relation_ids=bridge_relation_ids,
            plan=plan,
            plan_slots=plan_execution.slots,
        )
    except ReaderError as exc:
        return V3Answer(
            question=question,
            status="insufficient",
            answer="读取模型调用失败，未生成可核验答案。",
            evidence_ids=[item.evidence_id for item in evidence],
            evidence_cards=cards,
            verification=_failed_verification(str(exc)),
            diagnostics={
                "retrieval": asdict(retrieval.diagnostics),
                "bridge": bridge_diagnostics,
                "plan": plan.as_payload(),
                "plan_execution": plan_execution.as_payload(),
                "sufficiency": sufficiency.as_payload(),
                "repair": repair_rounds,
                "reader_repair": reader_repair_rounds,
                "reader_error": str(exc),
            },
        )

    verification, citations = verifier.verify(
        draft, evidence, relations, typed_hints=draft.get("typed", [])
    )

    # Reader-aware repair: the plan may close while the reader still lacks the
    # entity needed for the final hop.  Use the reader's own claims to find a
    # plan-unknown named entity, retrieve it, and re-read once.  This is
    # deliberately separate from plan-gap repair and never rewrites the plan.
    if ((draft["status"] == "insufficient" or not verification.passed)
            and max_reader_repairs > 0):
        feedback = reader_feedback_repair(
            question, draft, plan, plan_execution, retriever,
            top_k=top_k, max_added=max(4, bridge_max_added),
        )
        reader_repair_rounds.append(feedback.as_payload())
        if feedback.added:
            repair_evidence_ids.extend(feedback.required_evidence_ids)
            plan_execution = execute_query_plan(
                question,
                plan,
                retriever,
                feedback.evidence,
                max_added=bridge_max_added,
            )
            bridge_diagnostics = plan_execution.bridge_diagnostics
            bridge_evidence_ids = list(dict.fromkeys([
                *plan_execution.required_evidence_ids,
                *repair_evidence_ids,
            ]))
            bridge_relation_ids = plan_execution.required_relation_ids
            evidence = plan_execution.evidence
            sufficiency = check_plan_sufficiency(plan, plan_execution)
            relation_ids = [
                relation_id
                for item in evidence
                for relation_id in item.relation_ids
            ]
            relation_ids.extend(bridge_relation_ids)
            relations = [
                retriever.relation_by_id[relation_id]
                for relation_id in dict.fromkeys(relation_ids)
                if relation_id in retriever.relation_by_id
            ]
            relations = list({
                relation.id: relation for relation in relations
            }.values())
            cards = build_evidence_cards(
                evidence, relations,
                required_relation_ids=bridge_relation_ids,
            )
            try:
                draft = reader.answer(
                    question, evidence, relations, cards=cards,
                    required_evidence_ids=bridge_evidence_ids,
                    required_relation_ids=bridge_relation_ids,
                    plan=plan,
                    plan_slots=plan_execution.slots,
                )
            except ReaderError as exc:
                return V3Answer(
                    question=question,
                    status="insufficient",
                    answer="读取模型调用失败，未生成可核验答案。",
                    evidence_ids=[item.evidence_id for item in evidence],
                    evidence_cards=cards,
                    verification=_failed_verification(str(exc)),
                    diagnostics={
                        "retrieval": asdict(retrieval.diagnostics),
                        "bridge": bridge_diagnostics,
                        "plan": plan.as_payload(),
                        "plan_execution": plan_execution.as_payload(),
                        "sufficiency": sufficiency.as_payload(),
                        "repair": repair_rounds,
                        "reader_repair": reader_repair_rounds,
                        "reader_error": str(exc),
                    },
                )
            verification, citations = verifier.verify(
                draft, evidence, relations,
                typed_hints=draft.get("typed", []),
            )

    if draft["status"] == "answered" and verification.passed:
        status = "answered"
        answer_text = (
            _comparison_answer(draft)
            or _answer_for_role(plan, draft)
            or draft["answer"]
        )
    elif draft["status"] == "insufficient":
        status = "insufficient"
        answer_text = draft["answer"] or "现有证据不足，无法回答。"
    else:
        status = "insufficient"
        answer_text = "生成结果未通过引用核验，不能作为事实输出。"
    return V3Answer(
        question=question,
        status=status,
        answer=answer_text,
        citations=citations,
        evidence_ids=[item.evidence_id for item in evidence],
        evidence_cards=draft.get("cards", cards),
        verification=verification,
        diagnostics={
            "retrieval": asdict(retrieval.diagnostics),
            "bridge": bridge_diagnostics,
            "plan": plan.as_payload(),
            "plan_execution": plan_execution.as_payload(),
            "sufficiency": sufficiency.as_payload(),
            "repair": repair_rounds,
            "reader_repair": reader_repair_rounds,
            "reader": draft.get("diagnostics", {}),
            "reader_status": draft.get("status"),
            "reader_missing": draft.get("missing", []),
            "reader_comparison": draft.get("comparison"),
            "used_relation_ids": draft.get("used_relation_ids", []),
            "typed": draft.get("typed", []),
        },
    )


_DEFINITION_CLAIM_RE = re.compile(
    r"(?P<subject>[A-Z][^,.;!?]{0,80}?)\s+"
    r"(?:is|are|was|were)\s+(?:a|an)\s+"
    r"(?:genre|type|kind)\s+of\s+(?P<object>[^,.;!?]{0,80})"
)


def _label_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (value or "").lower()).strip()


def _comparison_answer(draft: dict) -> str | None:
    comparison = draft.get("comparison")
    if not isinstance(comparison, dict):
        return None
    result = comparison.get("result")
    if result == "yes":
        return "Yes"
    if result == "no":
        return "No"
    return None


def _answer_for_role(plan, draft: dict) -> str | None:
    """Extract the answer according to the plan's syntactic role.

    This is deliberately claim-driven: it can only promote an entity already
    stated in a supported reader claim.  It does not consult gold labels or
    dataset-specific keywords.
    """
    if getattr(plan, "answer_role", None) != "definition_subject":
        return None
    claims = draft.get("claims") or []
    draft_answer = str(draft.get("answer") or "").strip()
    definitions: list[tuple[str, str]] = []
    for claim in claims:
        if not isinstance(claim, dict):
            continue
        text = str(claim.get("text") or "").strip()
        for match in _DEFINITION_CLAIM_RE.finditer(text):
            subject = match.group("subject").strip()
            subject = re.sub(r"^(?:and|but|so)\s+", "", subject,
                             flags=re.I).strip()
            obj = match.group("object").strip()
            if subject:
                definitions.append((subject, obj))
    if not definitions:
        return None
    # If the draft chose the superclass, prefer the definition whose object
    # matches it: "American burlesque is a genre of variety show" -> subject.
    normalized_answer = _label_key(draft_answer)
    if normalized_answer:
        preferred = [
            subject for subject, obj in definitions
            if _label_key(obj) and (
                _label_key(obj) in normalized_answer
                or normalized_answer in _label_key(obj)
            )
        ]
        if preferred:
            definitions = [(subject, obj) for subject, obj in definitions
                           if subject in preferred]
    subjects = [subject for subject, _obj in definitions]
    # Prefer the most specific subject: "American burlesque" over the
    # superclass "burlesque" that may appear in a compound claim.
    return max(subjects, key=lambda value: (len(value.split()), len(value)))


def _comparison_claim_text(result: dict) -> str:
    left = result.get("left")
    right = result.get("right")
    operator = result.get("operator") or "compare"
    value = result.get("value")
    options = result.get("options") or []
    if len(options) >= 2:
        return (
            f"{options[0]} has value {left}; {options[1]} has value {right}; "
            f"operator {operator} selects {value}."
        )
    return (
        f"Label comparison {left} vs {right} under operator {operator} "
        f"selects {value}."
    )


def _typed_citations(result: dict, execution, evidence, retriever) -> list[Citation]:
    by_chunk = {item.chunk_id: item for item in evidence}
    relation_by_id = getattr(retriever, "relation_by_id", {})
    citations: list[Citation] = []
    seen: set[tuple[str, str | None]] = set()
    for relation_id in execution.required_relation_ids:
        relation = relation_by_id.get(relation_id)
        if relation is None:
            continue
        item = by_chunk.get(relation.evidence.chunk_id)
        if item is None:
            continue
        key = (item.evidence_id, relation_id)
        if key in seen:
            continue
        if relation.evidence.quote not in item.text:
            continue
        seen.add(key)
        citations.append(Citation(
            evidence_id=item.evidence_id,
            document_id=item.document_id,
            chunk_id=item.chunk_id,
            quote=relation.evidence.quote,
            relation_id=relation_id,
        ))
    if citations:
        return citations[:6]
    # A comparison can be resolved from typed cards without a relation id
    # (for example an explicitly normalized value).  Fall back to a verbatim
    # evidence span so the answer is still citation-addressable.
    for item in evidence:
        if item.evidence_id in execution.required_evidence_ids or not citations:
            quote = item.text.strip()
            if quote:
                citations.append(Citation(
                    evidence_id=item.evidence_id,
                    document_id=item.document_id,
                    chunk_id=item.chunk_id,
                    quote=quote,
                ))
        if len(citations) >= 3:
            break
    return citations


def _typed_comparison_answer(question: str, plan, execution, retrieval,
                             evidence, retriever,
                             sufficiency) -> V3Answer | None:
    """Return a deterministic comparison answer when the typed step resolved."""
    if plan.shape not in {"bridge_comparison", "direct_comparison"}:
        return None
    result = execution.comparison_result
    if not isinstance(result, dict):
        return None
    if result.get("status") != "executed" or not result.get("value"):
        return None
    citations = _typed_citations(result, execution, evidence, retriever)
    if not citations:
        return None
    claim_text = _comparison_claim_text(result)
    verification = AnswerVerification(
        passed=True,
        issues=[],
        claims=[ClaimVerification(
            claim_id="typed",
            text=claim_text,
            status="supported",
            evidence_ids=list(dict.fromkeys(
                citation.evidence_id for citation in citations
            )),
            support_score=1.0,
            importance="critical",
        )],
        answer_claim_id="typed",
    )
    return V3Answer(
        question=question,
        status="answered",
        answer=str(result["value"]),
        citations=citations,
        evidence_ids=[item.evidence_id for item in evidence],
        verification=verification,
        diagnostics={
            "retrieval": asdict(retrieval.diagnostics),
            "bridge": execution.bridge_diagnostics,
            "plan": plan.as_payload(),
            "plan_execution": execution.as_payload(),
            "sufficiency": sufficiency.as_payload(),
            "typed_result": result,
            "typed_shortcut": True,
        },
    )


def _failed_verification(issue: str):
    from .schema import AnswerVerification

    return AnswerVerification(passed=False, issues=[issue])
