"""Query-aware one-hop bridge expansion for v3 retrieval.

The expander is deliberately post-retrieval and symbolic:

* it is only activated for a two-way comparison whose question names a bridge
  relation (director/composer);
* it follows one explicit relation edge from each candidate to a bridge entity;
* it then looks up one explicit target attribute (birth/death) for that entity;
* it adds the bridge-relation chunk and the target-relation chunk when either
  is missing, never synthetic facts and never recursive closure.

This is not PPR and not query rewriting.  The original retrieval remains the
primary evidence set; expansion is a bounded, inspectable patch for the second
hop that text ranking missed.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .executor import comparison_plan
from .ids import normalize_surface
from .schema import (
    Chunk,
    Document,
    RelationAssertion,
    RetrievedEvidence,
)
from .typed import normalize_value, predicate_kind

if TYPE_CHECKING:
    from .retrieval import V3Retriever


@dataclass(frozen=True)
class BridgeEdge:
    """A directed bridge edge normalized to candidate -> bridge entity."""

    relation: RelationAssertion
    bridge_name: str
    forward: bool


_ACTIVE_DIRECTOR_PREDICATES = {"directed", "directs", "direct"}
_ACTIVE_COMPOSER_PREDICATES = {"composed", "composes", "scored", "score"}


@dataclass
class ExpansionResult:
    evidence: list[RetrievedEvidence] = field(default_factory=list)
    paths: list[dict[str, Any]] = field(default_factory=list)
    required_evidence_ids: list[str] = field(default_factory=list)
    required_relation_ids: list[str] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)


_DIRECTOR_RE = re.compile(r"\bdirector(?:s)?\b|\bdirect(?:ed|ing)\b", re.I)
_COMPOSER_RE = re.compile(r"\bcomposer(?:s)?\b|\bcompos(?:ed|ing)\b", re.I)
_TITLE_SUFFIX_RE = re.compile(r"\s*\([^)]*\)\s*$")
_TITLE_PUNCT_RE = re.compile(r"[\s?!.,;:]+$")


def _surface_keys(value: str | None) -> set[str]:
    if not value:
        return set()
    keys: set[str] = set()
    for variant in (value, _TITLE_SUFFIX_RE.sub("", value)):
        normalized = normalize_surface(variant)
        if normalized:
            keys.add(normalized)
        trimmed = normalize_surface(_TITLE_PUNCT_RE.sub("", variant))
        if trimmed:
            keys.add(trimmed)
    return keys


def bridge_kind(question: str) -> str | None:
    """Return the requested bridge relation, if the question names one."""
    if re.search(r"director\s+of\s+(?:photography|cinematography)", question,
                 re.I):
        return None
    if _DIRECTOR_RE.search(question):
        return "director"
    if _COMPOSER_RE.search(question):
        return "composer"
    return None


def _matches_bridge(relation: RelationAssertion, kind: str) -> bool:
    raw = relation.predicate_raw.lower()
    norm = (relation.predicate_norm or "").lower()
    text = f"{raw} {norm}"
    if kind == "director":
        return predicate_kind(relation.predicate_norm
                              or relation.predicate_raw) == "director"
    if kind == "composer":
        return bool(re.search(
            r"\bcompos(?:e|ed|er|ers|ition)\b|\bmusic\s+by\b|"
            r"\bscore(?:d)?\s+by\b|\bscored\s+by\b",
            text,
        ))
    return False


def _relation_object_name(relation: RelationAssertion) -> str | None:
    if relation.object_ref.kind == "value":
        return None
    return relation.object_ref.name or relation.object_ref.id


class BridgeExpander:
    """One-hop expansion over the retriever's existing index."""

    def __init__(self, retriever: "V3Retriever"):
        self.retriever = retriever
        self.document_by_id = {
            document.id: document for document in retriever.documents
        }
        self.chunk_by_id = {
            chunk.id: chunk for chunk in retriever.chunks
        }
        self.relation_ids_by_chunk = getattr(
            retriever, "relation_ids_by_chunk", {}
        )
        self._title_index: dict[str, list[Document]] = defaultdict(list)
        for document in retriever.documents:
            for key in _surface_keys(document.title):
                self._title_index[key].append(document)
        self._mention_docs: dict[str, list[Document]] = defaultdict(list)
        for mention in getattr(retriever, "mentions", []):
            chunk = self.chunk_by_id.get(mention.chunk_id)
            if chunk is None:
                continue
            document = self.document_by_id.get(chunk.document_id)
            if document is None:
                continue
            for key in _surface_keys(mention.surface):
                if document not in self._mention_docs[key]:
                    self._mention_docs[key].append(document)
        self._known_surfaces = sorted(
            {
                *[document.title for document in retriever.documents],
                *[
                    _TITLE_SUFFIX_RE.sub("", document.title)
                    for document in retriever.documents
                ],
            },
            key=lambda value: (-len(normalize_surface(value)), value),
        )
        self._relations_by_subject: dict[str, list[RelationAssertion]] = \
            defaultdict(list)
        self._relations_by_object: dict[str, list[RelationAssertion]] = \
            defaultdict(list)
        for relation in retriever.relations:
            subject = relation.subject_ref.name or relation.subject_ref.id
            for key in _surface_keys(subject):
                self._relations_by_subject[key].append(relation)
            if relation.object_ref.kind != "value":
                object_name = relation.object_ref.name or relation.object_ref.id
                for key in _surface_keys(object_name):
                    self._relations_by_object[key].append(relation)

    def _document_for_name(self, name: str | None) -> Document | None:
        """Resolve an exact title/alias, refusing ambiguity.

        Title matches are preferred.  If no title matches, a unique surface
        occurring in mentions is accepted as a constrained alias; multiple
        mention hits are still treated as ambiguous and skipped.
        """
        if not name:
            return None
        hits: list[Document] = []
        seen: set[str] = set()
        for key in _surface_keys(name):
            for document in self._title_index.get(key, []):
                if document.id not in seen:
                    seen.add(document.id)
                    hits.append(document)
        if hits:
            return hits[0] if len(hits) == 1 else None

        alias_hits: list[Document] = []
        for key in _surface_keys(name):
            for document in self._mention_docs.get(key, []):
                if document.id not in seen:
                    seen.add(document.id)
                    alias_hits.append(document)
        return alias_hits[0] if len(alias_hits) == 1 else None

    def _relations_for_subject(self, name: str) -> list[RelationAssertion]:
        rows: list[RelationAssertion] = []
        seen: set[str] = set()
        for key in _surface_keys(name):
            for relation in self._relations_by_subject.get(key, []):
                if relation.id not in seen:
                    seen.add(relation.id)
                    rows.append(relation)
        rows.sort(key=lambda relation: (-relation.confidence, relation.id))
        return rows

    def _relations_for_object(self, name: str) -> list[RelationAssertion]:
        rows: list[RelationAssertion] = []
        seen: set[str] = set()
        for key in _surface_keys(name):
            for relation in self._relations_by_object.get(key, []):
                if relation.id not in seen:
                    seen.add(relation.id)
                    rows.append(relation)
        rows.sort(key=lambda relation: (-relation.confidence, relation.id))
        return rows

    def _bridge_relation(self, candidate: str,
                         kind: str) -> BridgeEdge | None:
        for relation in self._relations_for_subject(candidate):
            if not _matches_bridge(relation, kind):
                continue
            object_name = _relation_object_name(relation)
            if object_name:
                return BridgeEdge(relation, object_name, forward=True)

        # Open IE may store an active orientation, e.g.
        # "Roland West directed De Luxe Annie".  Only accept explicit active
        # predicate keys; passive forms stay on the forward path.
        active = (_ACTIVE_DIRECTOR_PREDICATES if kind == "director"
                  else _ACTIVE_COMPOSER_PREDICATES)
        for relation in self._relations_for_object(candidate):
            key = normalize_surface(
                relation.predicate_norm or relation.predicate_raw
            )
            if key not in active:
                continue
            subject = relation.subject_ref.name or relation.subject_ref.id
            if subject:
                return BridgeEdge(relation, subject, forward=False)
        return None

    def _target_relation(self, bridge_name: str,
                         date_kind: str) -> RelationAssertion | None:
        for relation in self._relations_for_subject(bridge_name):
            kind = predicate_kind(relation.predicate_norm
                                  or relation.predicate_raw)
            if date_kind != "any" and kind != date_kind:
                continue
            if date_kind == "any" and kind not in {"birth", "death"}:
                continue
            if relation.object_ref.kind != "value" \
                    or relation.object_ref.value_type != "date":
                continue
            if normalize_value("date", relation.object_ref.value) is None:
                continue
            if relation.evidence.chunk_id in self.chunk_by_id:
                return relation
        return None

    def _evidence_for_chunk(self, chunk: Chunk,
                            relation_ids: list[str] | None = None
                            ) -> RetrievedEvidence:
        document = self.document_by_id.get(chunk.document_id)
        ids = set(self.relation_ids_by_chunk.get(chunk.id, []))
        ids.update(relation_ids or [])
        return RetrievedEvidence(
            evidence_id=f"evidence:{chunk.id}",
            document_id=chunk.document_id,
            chunk_id=chunk.id,
            title=document.title if document else None,
            text=chunk.text,
            score=0.0,
            channels=["bridge_expansion"],
            relation_ids=sorted(ids),
        )

    def expand(self, question: str, evidence: list[RetrievedEvidence],
               max_added: int = 4,
               candidates: list[str] | None = None,
               date_kind: str | None = None,
               operator: str | None = None,
               kind: str | None = None) -> ExpansionResult:
        if candidates is None or date_kind is None:
            plan = comparison_plan(question,
                                   known_surfaces=self._known_surfaces)
            if plan is None:
                return ExpansionResult(diagnostics={
                    "status": "skipped",
                    "reason": "no_comparison_plan",
                })
            candidates, date_kind, operator = plan
        if kind is None:
            kind = bridge_kind(question)
        if kind is None:
            return ExpansionResult(diagnostics={
                "status": "skipped",
                "reason": "no_bridge_relation",
                "date_kind": date_kind,
                "operator": operator,
                "candidates": candidates,
            })

        existing_chunks = {item.chunk_id for item in evidence}
        added: list[RetrievedEvidence] = []
        paths: list[dict[str, Any]] = []
        required_evidence_ids: list[str] = []
        required_relation_ids: list[str] = []
        for candidate in candidates:
            if len(added) >= max_added:
                paths.append({
                    "candidate": candidate,
                    "status": "budget_exhausted",
                })
                continue
            candidate_doc = self._document_for_name(candidate)
            if candidate_doc is None:
                paths.append({
                    "candidate": candidate,
                    "status": "missing_candidate_document",
                })
                continue
            bridge = self._bridge_relation(candidate, kind)
            if bridge is None:
                paths.append({
                    "candidate": candidate,
                    "status": "missing_bridge_relation",
                    "bridge_kind": kind,
                })
                continue
            bridge_name = bridge.bridge_name
            if not bridge_name:
                paths.append({
                    "candidate": candidate,
                    "status": "bridge_is_value",
                    "bridge_kind": kind,
                })
                continue
            target = self._target_relation(bridge_name, date_kind)
            if target is None:
                paths.append({
                    "candidate": candidate,
                    "status": "missing_target_relation",
                    "bridge_kind": kind,
                    "bridge_entity": bridge_name,
                    "target_kind": date_kind,
                })
                continue

            bridge_chunk = self.chunk_by_id.get(
                bridge.relation.evidence.chunk_id)
            if bridge_chunk is None:
                paths.append({
                    "candidate": candidate,
                    "status": "missing_bridge_chunk",
                    "bridge_kind": kind,
                    "bridge_entity": bridge_name,
                    "target_kind": date_kind,
                })
                continue
            target_chunk = self.chunk_by_id.get(target.evidence.chunk_id)
            if target_chunk is None:
                paths.append({
                    "candidate": candidate,
                    "status": "missing_target_chunk",
                    "bridge_kind": kind,
                    "bridge_entity": bridge_name,
                    "target_kind": date_kind,
                })
                continue

            needed = {
                chunk_id
                for chunk_id in (bridge_chunk.id, target_chunk.id)
                if chunk_id not in existing_chunks
            }
            if len(added) + len(needed) > max_added:
                paths.append({
                    "candidate": candidate,
                    "status": "budget_exhausted",
                    "bridge_kind": kind,
                    "bridge_entity": bridge_name,
                    "target_kind": date_kind,
                    "needed_evidence": len(needed),
                })
                continue

            added_bridge = bridge_chunk.id not in existing_chunks
            added_target = target_chunk.id not in existing_chunks
            if added_bridge:
                same_chunk = bridge_chunk.id == target_chunk.id
                ids = [bridge.relation.id, target.id] if same_chunk \
                    else [bridge.relation.id]
                item = self._evidence_for_chunk(bridge_chunk, ids)
                existing_chunks.add(bridge_chunk.id)
                added.append(item)
            if added_target and target_chunk.id != bridge_chunk.id:
                item = self._evidence_for_chunk(target_chunk, [target.id])
                existing_chunks.add(target_chunk.id)
                added.append(item)

            required_relation_ids.extend([bridge.relation.id, target.id])
            required_evidence_ids.extend([
                f"evidence:{bridge_chunk.id}",
                f"evidence:{target_chunk.id}",
            ])
            paths.append({
                "candidate": candidate,
                "status": "added" if added_bridge or added_target else "present",
                "bridge_kind": kind,
                "bridge_predicate": bridge.relation.predicate_raw,
                "bridge_direction": "forward" if bridge.forward else "reverse",
                "bridge_entity": bridge_name,
                "target_kind": date_kind,
                "target_predicate": target.predicate_raw,
                "bridge_chunk_id": bridge_chunk.id,
                "target_chunk_id": target_chunk.id,
                "chunk_id": target_chunk.id,
                "evidence_id": f"evidence:{target_chunk.id}",
                "added_bridge": added_bridge,
                "added_target": added_target,
                "relation_ids": [bridge.relation.id, target.id],
            })

        return ExpansionResult(
            evidence=added,
            paths=paths,
            required_evidence_ids=list(dict.fromkeys(
                required_evidence_ids)),
            required_relation_ids=list(dict.fromkeys(required_relation_ids)),
            diagnostics={
                "status": "expanded" if added else "no_additions",
                "bridge_kind": kind,
                "date_kind": date_kind,
                "operator": operator,
                "candidates": candidates,
                "added": len(added),
                "required_evidence_ids": list(dict.fromkeys(
                    required_evidence_ids)),
                "required_relation_ids": list(dict.fromkeys(
                    required_relation_ids)),
                "paths": paths,
            },
        )


def expand_one_hop(question: str, evidence: list[RetrievedEvidence],
                   retriever: "V3Retriever",
                   max_added: int = 4,
                   candidates: list[str] | None = None,
                   date_kind: str | None = None,
                   operator: str | None = None,
                   kind: str | None = None) -> ExpansionResult:
    """Convenience entry point used by the answer pipeline."""
    return BridgeExpander(retriever).expand(
        question,
        evidence,
        max_added=max_added,
        candidates=candidates,
        date_kind=date_kind,
        operator=operator,
        kind=kind,
    )
