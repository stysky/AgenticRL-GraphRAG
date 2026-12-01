"""Deterministic execution over EvidenceCards.

This module does not answer dataset questions by keyword lookup.  It executes
two *types* of query that a graph/evidence system can decide deterministically:

* date/number comparisons between two candidates (``younger``, ``born later``,
  ``died earlier``);
* a small, safe family relation algebra (spouse + parent -> parent-in-law,
  parent + spouse -> child-in-law).

The result is a hint, not a replacement for the reader: it carries the exact
evidence cards used, and the verifier may reject a reader answer that conflicts
with a high-confidence execution.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from .ids import normalize_surface
from .schema import EvidenceCard, NormalizedValue
from .typed import (
    compare_values,
    normalize_predicate,
    predicate_kind,
)

_COMPARATOR_RE = re.compile(
    r"(younger|older|born\s+(?:later|earlier)|died\s+(?:later|earlier)|"
    r"die\s+(?:later|earlier)|death\s+(?:later|earlier)|"
    r"(?:later|earlier))",
    re.I,
)
_IN_LAW_RE = re.compile(
    r"(father|mother|parent|child|son|daughter)[- ]in[- ]law|"
    r"in[- ]law",
    re.I,
)
_ENTITY_OF_RE = re.compile(r"(?:of|for)\s+([^?]+?)(?:\?|$)", re.I)
_POSSESSIVE_RE = re.compile(r"([^?]+?)(?:'s|’s)\s+(?:father|mother|parent|child|son|daughter)[- ]in[- ]law", re.I)


@dataclass
class TypedExecution:
    kind: str
    answer: str
    evidence_ids: list[str] = field(default_factory=list)
    relation_ids: list[str] = field(default_factory=list)
    confidence: float = 0.0
    detail: dict[str, Any] = field(default_factory=dict)

    def as_payload(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "answer": self.answer,
            "evidence_ids": self.evidence_ids,
            "relation_ids": self.relation_ids,
            "confidence": self.confidence,
            "detail": self.detail,
        }


def _terms(text: str) -> set[str]:
    return {term for term in re.findall(r"[a-z0-9]+", text.lower())
            if len(term) > 1 and term not in {"the", "and", "or", "of", "to",
                                               "in", "a", "an", "is", "was",
                                               "who", "what", "which"}}


def _name_match(left: str | None, right: str | None) -> bool:
    if not left or not right:
        return False
    left_norm = normalize_surface(left)
    right_norm = normalize_surface(right)
    if left_norm == right_norm:
        return True
    if left_norm in right_norm or right_norm in left_norm:
        return True
    left_terms = _terms(left_norm)
    right_terms = _terms(right_norm)
    if not left_terms or not right_terms:
        return False
    return len(left_terms & right_terms) >= max(2, min(len(left_terms),
                                                      len(right_terms)))


def _comparison_spec(question: str) -> tuple[str, str] | None:
    lowered = question.lower()
    if "younger" in lowered:
        return "birth", "later"
    if "older" in lowered:
        return "birth", "earlier"
    if re.search(r"born\s+later", lowered):
        return "birth", "later"
    if re.search(r"born\s+earlier", lowered):
        return "birth", "earlier"
    if re.search(r"(?:died|die|death)\s+later", lowered):
        return "death", "later"
    if re.search(r"(?:died|die|death)\s+earlier", lowered):
        return "death", "earlier"
    if "later" in lowered:
        return "any", "later"
    if "earlier" in lowered:
        return "any", "earlier"
    return None


def _fallback_candidates(question: str) -> list[str]:
    """Legacy delimiter heuristic, used only when no surface index is available.

    It cannot understand titles containing commas; callers that have a title
    index should use the title-aware parser below instead.
    """
    if not _COMPARATOR_RE.search(question):
        return []
    if "," not in question:
        return []
    tail = question.rsplit(",", 1)[1].strip().rstrip("?")
    parts = re.split(r"\s+or\s+", tail, maxsplit=1, flags=re.I)
    if len(parts) != 2:
        return []
    return [part.strip().strip("\"' ") for part in parts if part.strip()]


def _surface_key(value: str) -> str:
    """Normalize a candidate surface, including trailing question punctuation."""
    return normalize_surface(re.sub(r"[\s?!.,;:]+$", "", value))


def _left_candidate(text: str, surfaces: list[str]) -> str | None:
    """Find the longest known surface ending the left half of a comparison.

    The surface must start at a comma-delimited boundary.  That is stricter
    than a plain substring match and avoids resolving an internal title token
    such as ``Ace`` when the real candidate is ``Mr. Ace``.
    """
    normalized = _surface_key(text)
    best: tuple[int, str] | None = None
    for surface in surfaces:
        key = _surface_key(surface)
        if not key or len(key) > len(normalized):
            continue
        if not normalized.endswith(key):
            continue
        start = len(normalized) - len(key)
        if start > 0:
            prefix = normalized[:start].rstrip()
            if not prefix.endswith(","):
                continue
        if best is None or len(key) > best[0]:
            best = (len(key), surface)
    return best[1] if best else None


def _right_candidate(text: str, surfaces: list[str]) -> str | None:
    """Right-side candidates are terminal, so require a whole-surface match."""
    key = _surface_key(text)
    matches = [surface for surface in surfaces
               if _surface_key(surface) == key]
    if not matches:
        return None
    return max(matches, key=lambda surface: len(_surface_key(surface)))


def _title_aware_candidates(question: str,
                            known_surfaces: list[str] | None) -> list[str]:
    if not known_surfaces:
        return _fallback_candidates(question)
    surfaces = sorted(
        {surface for surface in known_surfaces if surface},
        key=lambda surface: (-len(normalize_surface(surface)), surface),
    )
    best: tuple[tuple[int, int], str, str] | None = None
    for match in re.finditer(r"\s+or\s+", question, flags=re.I):
        left = _left_candidate(question[:match.start()], surfaces)
        right = _right_candidate(question[match.end():], surfaces)
        if not left or not right:
            continue
        score = (len(normalize_surface(left)) + len(normalize_surface(right)),
                 match.start())
        if best is None or score > best[0]:
            best = (score, left, right)
    if best is None:
        return _fallback_candidates(question)
    return [best[1], best[2]]


def comparison_plan(question: str,
                    known_surfaces: list[str] | None = None
                    ) -> tuple[list[str], str, str] | None:
    """Return candidates, date kind and operator for a two-way comparison.

    ``known_surfaces`` should contain document titles and entity names when
    available.  With that index, candidate boundaries are resolved by the
    actual surface rather than by the last comma, so titles such as
    ``Jára Cimrman Lying, Sleeping`` are kept intact.
    """
    spec = _comparison_spec(question)
    candidates = _title_aware_candidates(question, known_surfaces)
    if not spec or len(candidates) != 2:
        return None
    date_kind, operator = spec
    return candidates, date_kind, operator


def _date_for_candidate(
    candidate: str,
    date_kind: str,
    cards: list[EvidenceCard],
) -> tuple[NormalizedValue, list[str], list[str], str] | None:
    direct = []
    director_edges = []
    for card in cards:
        if (card.subject and _name_match(card.subject, candidate)
                and predicate_kind(card.predicate_norm or card.predicate_raw)
                == "director"
                and card.object):
            director_edges.append(card)
        if not card.normalized_value or card.value_type != "date":
            continue
        if card.subject and _name_match(card.subject, candidate):
            if date_kind == "any" or predicate_kind(
                    card.predicate_norm or card.predicate_raw) == date_kind:
                direct.append(card)
    if direct:
        card = sorted(direct, key=lambda item: (-item.confidence,
                                                item.card_id))[0]
        return (card.normalized_value, [card.evidence_id],
                [card.relation_id or ""], "direct")
    if date_kind in {"birth", "death"}:
        for edge in director_edges:
            director = edge.object
            for card in cards:
                if (card.normalized_value and card.value_type == "date"
                        and card.subject and _name_match(card.subject, director)
                        and predicate_kind(card.predicate_norm
                                           or card.predicate_raw) == date_kind):
                    return (card.normalized_value,
                            [edge.evidence_id, card.evidence_id],
                            [edge.relation_id or "", card.relation_id or ""],
                            "director_path")
    return None


def _known_surfaces(cards: list[EvidenceCard]) -> list[str]:
    surfaces: set[str] = set()
    for card in cards:
        if card.title:
            surfaces.add(card.title)
        if card.subject:
            surfaces.add(card.subject)
    return sorted(surfaces, key=lambda value: (-len(value), value))


def _execute_comparison(question: str,
                        cards: list[EvidenceCard]) -> TypedExecution | None:
    plan = comparison_plan(question, known_surfaces=_known_surfaces(cards))
    if plan is None:
        return None
    candidates, date_kind, operator = plan
    left = _date_for_candidate(candidates[0], date_kind, cards)
    right = _date_for_candidate(candidates[1], date_kind, cards)
    if not left or not right:
        return None
    result = compare_values(left[0], right[0], operator)
    if result not in {"yes", "no"}:
        return None
    winner = candidates[0] if result == "yes" else candidates[1]
    used = left if result == "yes" else right
    return TypedExecution(
        kind="comparison",
        answer=winner,
        evidence_ids=list(dict.fromkeys(left[1] + right[1])),
        relation_ids=[value for value in left[2] + right[2] if value],
        confidence=1.0 if left[3] == right[3] == "direct" else 0.82,
        detail={
            "operator": operator,
            "date_kind": date_kind,
            "candidates": candidates,
            "winner_evidence": used[1],
        },
    )


def _target_in_law(question: str) -> str | None:
    match = _IN_LAW_RE.search(question)
    if not match:
        return None
    kind = (match.group(1) or "").lower()
    if kind in {"child", "son", "daughter"}:
        return "child_in_law"
    return "parent_in_law"


def _target_entity(question: str) -> str | None:
    match = _POSSESSIVE_RE.search(question)
    if match:
        return match.group(1).strip().strip("\"' ")
    match = _ENTITY_OF_RE.search(question)
    if match:
        value = match.group(1).strip().strip("\"' ")
        return re.sub(r"^(?:the|a|an)\s+", "", value, flags=re.I)
    return None


def _add_edge(edges: dict[tuple[str, str], list[dict[str, Any]]],
              subject: str, predicate: str, object_text: str,
              card: EvidenceCard) -> None:
    if not subject or not object_text:
        return
    edge = {
        "subject": subject,
        "predicate": predicate,
        "object": object_text,
        "card": card,
    }
    edges[(normalize_surface(subject), predicate)].append(edge)


def _build_edges(cards: list[EvidenceCard]) -> dict[tuple[str, str],
                                                     list[dict[str, Any]]]:
    edges: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for card in cards:
        if card.kind != "relation" or not card.subject or not card.object:
            continue
        predicate = normalize_predicate(card.predicate_norm
                                        or card.predicate_raw)
        if not predicate:
            continue
        _add_edge(edges, card.subject, predicate, card.object, card)
        inverse = {"parent": "child", "child": "parent", "spouse": "spouse"}
        inverse_predicate = inverse.get(predicate)
        if inverse_predicate:
            _add_edge(edges, card.object, inverse_predicate, card.subject, card)
    return edges


def _edges_for(edges: dict[tuple[str, str], list[dict[str, Any]]],
               name: str, predicate: str) -> list[dict[str, Any]]:
    result = []
    for edge in edges.get((normalize_surface(name), predicate), []):
        result.append(edge)
    # Tolerate spelling variants only when the graph has no exact key.
    if not result:
        for (subject_key, predicate_key), items in edges.items():
            if predicate_key == predicate and _name_match(subject_key, name):
                result.extend(items)
    return result


def _execute_in_law(question: str,
                    cards: list[EvidenceCard]) -> TypedExecution | None:
    target_kind = _target_in_law(question)
    target = _target_entity(question)
    if not target_kind or not target:
        return None
    edges = _build_edges(cards)
    if target_kind == "parent_in_law":
        spouses = _edges_for(edges, target, "spouse")
        for spouse_edge in spouses:
            spouse = spouse_edge["object"]
            # A spouse B and B child C: C is A's parent-in-law.  Do not use
            # B's own "parent of C" edges; those point the wrong way.
            for parent_edge in _edges_for(edges, spouse, "child"):
                parent = parent_edge["object"]
                used_cards = [spouse_edge["card"], parent_edge["card"]]
                return TypedExecution(
                    kind="relation",
                    answer=parent,
                    evidence_ids=list(dict.fromkeys(
                        card.evidence_id for card in used_cards)),
                    relation_ids=list(dict.fromkeys(
                        card.relation_id for card in used_cards
                        if card.relation_id)),
                    confidence=0.9,
                    detail={"target": target, "path": [target, spouse, parent],
                            "target_relation": target_kind},
                )
        return None
    children = _edges_for(edges, target, "parent")
    for child_edge in children:
        child = child_edge["object"]
        for spouse_edge in _edges_for(edges, child, "spouse"):
            spouse = spouse_edge["object"]
            used_cards = [child_edge["card"], spouse_edge["card"]]
            return TypedExecution(
                kind="relation",
                answer=spouse,
                evidence_ids=list(dict.fromkeys(
                    card.evidence_id for card in used_cards)),
                relation_ids=list(dict.fromkeys(
                    card.relation_id for card in used_cards
                    if card.relation_id)),
                confidence=0.9,
                detail={"target": target, "path": [target, child, spouse],
                        "target_relation": target_kind},
            )
    return None


def execute_typed(question: str,
                  cards: list[EvidenceCard]) -> list[TypedExecution]:
    results = []
    comparison = _execute_comparison(question, cards)
    if comparison:
        results.append(comparison)
    in_law = _execute_in_law(question, cards)
    if in_law:
        results.append(in_law)
    return results
