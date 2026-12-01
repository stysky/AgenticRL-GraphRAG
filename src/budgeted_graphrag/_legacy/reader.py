"""LLM reader for v3 evidence-grounded answers."""
from __future__ import annotations

import logging
from typing import Any

from .evidence import build_evidence_cards, select_evidence_cards
from .executor import execute_typed
from .prompts import build_reader_messages
from .schema import EvidenceCard, RelationAssertion, RetrievedEvidence

log = logging.getLogger(__name__)


class ReaderError(RuntimeError):
    pass


class AnswerReader:
    def __init__(self, llm, max_tokens: int = 1600, max_cards: int = 24):
        self.llm = llm
        self.max_tokens = max_tokens
        self.max_cards = max_cards

    def answer(self, question: str,
               evidence: list[RetrievedEvidence],
               relations: list[RelationAssertion],
               cards: list[EvidenceCard] | None = None,
               required_evidence_ids: list[str] | None = None,
               required_relation_ids: list[str] | None = None,
               plan: Any = None,
               plan_slots: dict[str, Any] | None = None,
               ) -> dict[str, Any]:
        if not evidence:
            return {
                "status": "insufficient",
                "answer": "检索结果为空，无法回答。",
                "answer_claim_id": None,
                "missing": [],
                "claims": [],
                "citations": [],
                "used_relation_ids": [],
                "cards": [],
            }
        cards = cards or build_evidence_cards(
            evidence, relations,
            required_relation_ids=required_relation_ids,
        )
        typed_hints = execute_typed(question, cards)
        selected_cards = select_evidence_cards(
            question,
            cards,
            max_cards=self.max_cards,
            required_evidence_ids=[
                *(required_evidence_ids or []),
                *[
                    evidence_id
                    for hint in typed_hints
                    for evidence_id in hint.evidence_ids
                ],
            ],
            required_relation_ids=required_relation_ids,
        )
        card_payload = [card.model_dump(mode="json")
                        for card in selected_cards]
        relation_payload = [_relation_payload(item) for item in relations]
        system, user = build_reader_messages(
            question, card_payload, relation_payload,
            [hint.as_payload() for hint in typed_hints],
            plan_path=_plan_path_payload(plan, plan_slots),
        )
        try:
            raw = self.llm.chat_json(
                system, user, max_tokens=self.max_tokens, purpose="v3-reader"
            )
        except Exception as exc:  # noqa: BLE001
            raise ReaderError(f"reader_llm_failed:{type(exc).__name__}") from exc
        if not isinstance(raw, dict):
            raise ReaderError("reader_output_not_object")
        status = raw.get("status")
        if status not in {"answered", "insufficient"}:
            status = "insufficient"
        answer = raw.get("answer")
        answer = answer.strip() if isinstance(answer, str) else ""
        citations = raw.get("citations")
        if not isinstance(citations, list):
            citations = []
        cleaned_citations = []
        for item in citations:
            if not isinstance(item, dict):
                continue
            evidence_id = item.get("evidence_id")
            quote = item.get("quote")
            if isinstance(evidence_id, str) and isinstance(quote, str) and quote.strip():
                cleaned_citations.append({
                    "evidence_id": evidence_id,
                    "quote": quote,
                })
        claims = _clean_claims(raw.get("claims"))
        raw_answer_claim_id = raw.get("answer_claim_id")
        claim_ids = {claim["claim_id"] for claim in claims}
        answer_claim_id = raw_answer_claim_id \
            if isinstance(raw_answer_claim_id, str) \
            and raw_answer_claim_id in claim_ids else None
        used = raw.get("used_relation_ids")
        if not isinstance(used, list):
            used = []
        missing = raw.get("missing")
        if not isinstance(missing, list):
            missing = []
        missing = [
            item.strip() for item in missing
            if isinstance(item, str) and item.strip()
        ][:6]
        comparison = _clean_comparison(raw.get("comparison"))
        return {
            "status": status,
            "answer": answer,
            "answer_claim_id": answer_claim_id,
            "missing": missing,
            "comparison": comparison,
            "claims": claims,
            "citations": cleaned_citations,
            "used_relation_ids": [item for item in used if isinstance(item, str)],
            "cards": selected_cards,
            "typed": [hint.as_payload() for hint in typed_hints],
            "diagnostics": {
                "raw_status": raw.get("status"),
                "cards_total": len(cards),
                "cards_selected": len(selected_cards),
                "card_ids": [card.card_id for card in selected_cards],
                "relation_cards": sum(card.kind == "relation"
                                      for card in selected_cards),
                "required_relation_ids": [
                    value for value in (required_relation_ids or [])
                    if isinstance(value, str)
                ],
                "plan_path": _plan_path_payload(plan, plan_slots),
                "answer_claim_id": answer_claim_id,
                "comparison": comparison,
                "critical_claims": sum(
                    claim["importance"] == "critical" for claim in claims
                ),
                "supporting_claims": sum(
                    claim["importance"] == "supporting" for claim in claims
                ),
                "typed": [hint.as_payload() for hint in typed_hints],
            },
        }


def _clean_claims(raw_claims: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_claims, list):
        return []
    claims = []
    for index, item in enumerate(raw_claims, start=1):
        if isinstance(item, str):
            text = item.strip()
            evidence_ids: list[str] = []
        elif isinstance(item, dict):
            text = item.get("text")
            text = text.strip() if isinstance(text, str) else ""
            raw_ids = item.get("evidence_ids")
            evidence_ids = [value for value in raw_ids
                            if isinstance(value, str)] \
                if isinstance(raw_ids, list) else []
        else:
            continue
        if not text:
            continue
        claim_id = item.get("claim_id") if isinstance(item, dict) else None
        importance = item.get("importance") if isinstance(item, dict) else None
        if importance not in {"critical", "supporting"}:
            importance = "critical"
        claims.append({
            "claim_id": claim_id if isinstance(claim_id, str) else f"c{index}",
            "text": text,
            "evidence_ids": evidence_ids,
            "importance": importance,
        })
    return claims


def _clean_comparison(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    fields = {}
    for key in ("attribute", "left_claim_id", "right_claim_id",
                "left_value", "right_value", "operator", "result"):
        value = raw.get(key)
        if isinstance(value, str) and value.strip():
            fields[key] = value.strip()
    if not {"left_claim_id", "right_claim_id", "left_value",
            "right_value", "result"} <= fields.keys():
        return None
    if fields.get("result", "").lower() not in {"yes", "no"}:
        return None
    fields["operator"] = fields.get("operator", "same").lower()
    fields["result"] = fields["result"].lower()
    return fields


def _plan_path_payload(plan: Any,
                       slots: dict[str, Any] | None) -> list[dict[str, Any]]:
    if plan is None:
        return []
    result = []
    for step in getattr(plan, "steps", []):
        outputs = (slots or {}).get(step.output_slot, [])
        if isinstance(outputs, str):
            outputs = [outputs]
        elif isinstance(outputs, dict):
            outputs = [outputs]
        result.append({
            "step_id": step.step_id,
            "op": step.op,
            "anchor": step.anchor,
            "relation_intent": step.relation_intent,
            "relation_id": step.relation_id,
            "outputs": outputs or [],
        })
    return result


def _relation_payload(relation: RelationAssertion) -> dict[str, Any]:
    subject = relation.subject_ref.name or relation.subject_ref.id
    if relation.object_ref.kind == "value":
        object_text = relation.object_ref.value
    else:
        object_text = relation.object_ref.name or relation.object_ref.id
    return {
        "relation_id": relation.id,
        "subject": subject,
        "predicate_raw": relation.predicate_raw,
        "predicate_norm": relation.predicate_norm,
        "object": object_text,
        "status": relation.status,
        "quote": relation.evidence.quote,
        "confidence": relation.confidence,
    }
