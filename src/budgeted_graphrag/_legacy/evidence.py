"""Build compact, citation-addressable evidence cards for the v3 reader."""
from __future__ import annotations

import re
from collections import defaultdict

from .stopwords import STOPWORDS

from .schema import (
    EvidenceCard,
    RelationAssertion,
    RetrievedEvidence,
)
from .typed import normalize_value


def _terms(text: str) -> set[str]:
    latin = re.findall(r"[A-Za-z0-9]+", text.lower())
    cjk = re.findall(r"[\u4e00-\u9fff]", text)
    return {item for item in latin + cjk if item not in STOPWORDS}


def _object_text(relation: RelationAssertion) -> tuple[str | None, str | None]:
    if relation.object_ref.kind == "value":
        return relation.object_ref.value, relation.object_ref.value_type
    return relation.object_ref.name or relation.object_ref.id, None


def build_evidence_cards(
    evidence: list[RetrievedEvidence],
    relations: list[RelationAssertion],
    max_relation_cards_per_evidence: int = 8,
    required_relation_ids: list[str] | None = None,
) -> list[EvidenceCard]:
    """Create one passage card and bounded relation cards per evidence chunk."""
    relation_ids_by_chunk: dict[str, list[str]] = defaultdict(list)
    relation_by_id = {relation.id: relation for relation in relations}
    required_relation_set = set(required_relation_ids or [])
    for relation in relations:
        relation_ids_by_chunk[relation.evidence.chunk_id].append(relation.id)

    cards: list[EvidenceCard] = []
    for item in evidence:
        cards.append(EvidenceCard(
            card_id=f"card:passage:{item.evidence_id}",
            evidence_id=item.evidence_id,
            document_id=item.document_id,
            chunk_id=item.chunk_id,
            title=item.title,
            kind="passage",
            quote=item.text,
            channels=list(item.channels),
        ))
        relation_cards: list[EvidenceCard] = []
        for relation_id in item.relation_ids or relation_ids_by_chunk.get(
                item.chunk_id, []):
            relation = relation_by_id.get(relation_id)
            if relation is None:
                continue
            if relation.evidence.quote not in item.text:
                continue
            object_text, value_type = _object_text(relation)
            relation_cards.append(EvidenceCard(
                card_id=f"card:relation:{relation.id}",
                evidence_id=item.evidence_id,
                document_id=item.document_id,
                chunk_id=item.chunk_id,
                title=item.title,
                kind="relation",
                quote=relation.evidence.quote,
                relation_id=relation.id,
                subject=relation.subject_ref.name or relation.subject_ref.id,
                predicate_raw=relation.predicate_raw,
                predicate_norm=relation.predicate_norm,
                object=object_text,
                value_type=value_type,
                normalized_value=normalize_value(value_type, object_text),
                confidence=relation.confidence,
                channels=list(item.channels),
            ))
        relation_cards.sort(key=lambda card: (-card.confidence, card.card_id))
        forced = [card for card in relation_cards
                  if card.relation_id in required_relation_set]
        rest = [card for card in relation_cards
                if card.relation_id not in required_relation_set]
        cards.extend((forced + rest)[:max_relation_cards_per_evidence])
    return cards


def _card_score(question: str, card: EvidenceCard) -> float:
    query_terms = _terms(question)
    card_terms = _terms(" ".join([
        card.title or "", card.quote, card.subject or "",
        card.object or "", card.predicate_raw or "",
    ]))
    overlap = len(query_terms & card_terms)
    score = float(overlap)
    if card.kind == "relation":
        score += 0.3
        if card.subject and card.subject.lower() in question.lower():
            score += 1.0
        if card.object and card.object.lower() in question.lower():
            score += 1.0
    return score + card.confidence * 0.1


def _has_family_intent(question: str) -> bool:
    return bool(re.search(
        r"in[- ]law|father|mother|child|spouse|husband|wife|married|"
        r"parent|son|daughter|brother|sister",
        question,
        re.I,
    ))


def _is_family_predicate(card: EvidenceCard) -> bool:
    text = f"{card.predicate_raw or ''} {card.predicate_norm or ''}".lower()
    return any(token in text for token in (
        "spouse", "husband", "wife", "married", "child", "son", "daughter",
        "parent", "father", "mother", "in-law", "in_law", "in law",
    ))


def select_evidence_cards(question: str, cards: list[EvidenceCard],
                          max_cards: int = 24,
                          required_evidence_ids: list[str] | None = None,
                          required_relation_ids: list[str] | None = None
                          ) -> list[EvidenceCard]:
    """Keep all retrieved passages and one high-value relation per passage.

    The previous selector spent the whole budget on passages, which could drop
    the one relation that bridges two entities (for example a spouse relation in
    a chunk whose title is the child, not the queried person).  A per-passage
    relation quota fixes that without hand-written dataset rules.
    """
    if max_cards <= 0 or len(cards) <= max_cards:
        return cards
    by_evidence: dict[str, list[EvidenceCard]] = defaultdict(list)
    for card in cards:
        by_evidence[card.evidence_id].append(card)

    passages = [items[0] for items in by_evidence.values() if items]
    relation_target = max(1, max_cards // 2)
    passage_budget = min(
        len(passages),
        max(1, max_cards - min(len(passages), relation_target)),
    )
    selected = passages[:passage_budget]
    relation_budget = max_cards - len(selected)
    selected_relations: list[EvidenceCard] = []
    if relation_budget > 0:
        family_intent = _has_family_intent(question)
        relation_pools: list[list[EvidenceCard]] = []
        for items in by_evidence.values():
            relations = [card for card in items if card.kind == "relation"]
            relations.sort(
                key=lambda card: (
                    -_card_score(question, card)
                    - (1.0 if family_intent and _is_family_predicate(card)
                       else 0.0),
                    card.card_id,
                )
            )
            relation_pools.append(relations)

        # First pass: one relation per evidence chunk.  Additional relation
        # slots are filled round-robin, so one verbose chunk cannot monopolize
        # context.
        depth = 0
        while len(selected_relations) < relation_budget:
            added = False
            for relations in relation_pools:
                if depth < len(relations):
                    selected_relations.append(relations[depth])
                    added = True
                    if len(selected_relations) >= relation_budget:
                        break
            if not added:
                break
            depth += 1
    # Typed hints are computed over all cards, but the reader can only cite
    # cards that were selected into its context.  Reserve space for the
    # evidence behind each high-confidence hint before trimming the tail.
    result = selected + selected_relations
    # A plan may mark relation edges as required while their source chunks
    # were already retrieved (so required_evidence_ids stays empty).  Force
    # those relation cards into the context before any tail trimming.
    if required_relation_ids:
        required_relation_set = set(required_relation_ids)
        forced = [
            card for card in cards
            if card.kind == "relation"
            and card.relation_id in required_relation_set
        ]
        forced_ids = {card.card_id for card in forced}
        result = forced + [
            card for card in result if card.card_id not in forced_ids
        ]
    if required_evidence_ids:
        required_relation_set = set(required_relation_ids or [])
        required_cards: list[EvidenceCard] = []
        seen_card_ids: set[str] = set()
        for evidence_id in dict.fromkeys(required_evidence_ids):
            relation_cards = [
                card for card in cards
                if card.evidence_id == evidence_id and card.kind == "relation"
            ]
            relation_cards.sort(key=lambda card: (-card.confidence,
                                                   card.card_id))
            forced = [card for card in relation_cards
                      if card.relation_id in required_relation_set]
            rest = [card for card in relation_cards
                    if card.relation_id not in required_relation_set]
            candidates = forced + rest[:max(0, 2 - len(forced))]
            if not candidates:
                candidates = [
                    card for card in cards
                    if card.evidence_id == evidence_id and card.kind == "passage"
                ][:1]
            for card in candidates:
                if card.card_id not in seen_card_ids:
                    required_cards.append(card)
                    seen_card_ids.add(card.card_id)
        result = required_cards + [
            card for card in result if card.card_id not in seen_card_ids
        ]
    return result[:max_cards]
