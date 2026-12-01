"""Plan decomposition and bounded iterative evidence repair for v3.

The planner already emits an inspectable DAG of relation intents.  This module
turns the unresolved steps of that DAG into focused retrieval sub-queries and
pulls the full chunk set of resolved terminal entities.  It never invents a
relation or an answer; it only adds real corpus evidence and lets the existing
sufficiency checker/reader re-evaluate it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .ids import normalize_surface
from .plan import QueryPlan
from .plan_executor import PlanExecution
from .relation_match import surface_keys
from .schema import Chunk, RetrievedEvidence


@dataclass
class RepairResult:
    evidence: list[RetrievedEvidence]
    added: list[RetrievedEvidence] = field(default_factory=list)
    required_evidence_ids: list[str] = field(default_factory=list)
    queries: list[dict[str, Any]] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def as_payload(self) -> dict[str, Any]:
        return {
            "queries": self.queries,
            "added_evidence_ids": [item.evidence_id for item in self.added],
            "required_evidence_ids": list(self.required_evidence_ids),
            "diagnostics": self.diagnostics,
        }


def _slot_values(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value if item]
    if isinstance(value, dict):
        # Aggregate slots are not entity names.
        return []
    if value:
        return [str(value)]
    return []


_CANDIDATE_RE = re.compile(
    r"\b[A-Z][A-Za-z0-9'’.\-]*"
    r"(?:\s+(?:[A-Z][A-Za-z0-9'’.\-]*|of|the|de|van|von|and)){0,5}"
)
_GENERIC_TAIL_WORDS = {
    "academic", "academy", "album", "city", "college", "county", "film",
    "high", "institute", "river", "school", "series", "song", "street",
    "team", "university",
}
_FOCUS_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "both", "by", "did", "do",
    "does", "for", "from", "he", "her", "his", "how", "in", "is", "it",
    "its", "many", "much", "of", "on", "or", "same", "she", "that", "the",
    "their", "these", "they", "this", "those", "to", "was", "were", "what",
    "when", "where", "which", "who", "whom", "whose", "why", "with",
}


def _candidate_variants(text: str) -> list[str]:
    """Extract named spans and expose a shorter head when a type suffix is present."""
    values: list[str] = []
    for match in _CANDIDATE_RE.finditer(text or ""):
        value = match.group(0).strip(" \t\r\n,.;:!?")
        if not value:
            continue
        values.append(value)
        words = value.split()
        # "Dr. Ronald E. McNair Academic High School" should also yield
        # "Dr. Ronald E. McNair"; the suffix is a document type, not the entity.
        while len(words) > 2 and words[-1].lower().strip(".") in _GENERIC_TAIL_WORDS:
            words = words[:-1]
            value = " ".join(words)
            if value:
                values.append(value)
    return values


def _candidate_keys(value: str) -> set[str]:
    return {normalize_surface(key) for key in surface_keys(value) if key}


def _reader_focus_entities(draft: dict[str, Any], plan: QueryPlan,
                           execution: PlanExecution) -> list[str]:
    """Find named entities introduced by the reader but absent from the plan.

    This is intentionally conservative: it only turns a reader-mentioned named
    span into a retrieval query.  It cannot answer from the draft, and any
    evidence it finds still has to pass the normal reader/verifier path.
    """
    texts = [
        str(claim.get("text") or "")
        for claim in (draft.get("claims") or [])
        if isinstance(claim, dict)
    ]
    for item in (draft.get("missing") or []):
        if isinstance(item, str) and item.strip():
            texts.append(item)
    if draft.get("status") != "insufficient":
        answer = draft.get("answer")
        if isinstance(answer, str):
            texts.append(answer)

    known_names: list[str] = list(plan.anchors)
    for value in execution.slots.values():
        known_names.extend(_slot_values(value))
    for item in execution.evidence:
        if item.title:
            known_names.append(item.title)
    known_keys: set[str] = set()
    for name in known_names:
        known_keys.update(_candidate_keys(name))
    question_norm = normalize_surface(" ".join(plan.question.split()))

    candidates: list[tuple[int, int, str]] = []
    seen: set[str] = set()
    for text in texts:
        for value in _candidate_variants(text):
            key = normalize_surface(value)
            if not key or key in seen:
                continue
            seen.add(key)
            words = value.split()
            low_words = {word.lower().strip(".") for word in words}
            if not low_words or low_words <= {
                "the", "this", "that", "these", "those", "insufficient",
                "evidence", "no", "not", "unknown", "cannot", "answer",
            }:
                continue
            if len(value) < 4 or (len(words) == 1 and len(value) < 5):
                continue
            if key in question_norm:
                continue
            if any(candidate_key in known_keys
                   for candidate_key in _candidate_keys(value)):
                continue
            # Prefer shorter entity heads over long document titles when both
            # are mentioned in the same claim.
            candidates.append((len(words), len(value), value))
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    return [value for _words, _length, value in candidates[:3]]


def _focus_query(question: str, candidate: str) -> str:
    candidate_terms = {
        token.lower()
        for token in re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+", candidate)
    }
    focus: list[str] = []
    for token in re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+", question):
        low = token.lower()
        if low in _FOCUS_STOPWORDS or low in candidate_terms:
            continue
        if len(token) < 2:
            continue
        focus.append(token)
        if len(focus) >= 3:
            break
    return " ".join([candidate, *focus]).strip()


def _expansion_bridge(execution: PlanExecution, candidate: str) -> str | None:
    if not execution.expansion:
        return None
    for path in execution.expansion.paths:
        value = path.get("candidate")
        if (isinstance(value, str)
                and normalize_surface(value) == normalize_surface(candidate)
                and path.get("bridge_entity")):
            return str(path["bridge_entity"])
    return None


def _resolve_anchor(step, execution: PlanExecution,
                    plan: QueryPlan) -> list[str]:
    if not step.anchor.startswith("$"):
        return [step.anchor] if step.anchor else []
    values = _slot_values(execution.slots.get(step.anchor))
    if values:
        return values
    # Comparison plans run through expand_one_hop() and may not populate the
    # generic slots.  Their first-hop bridge entity is still explicit in the
    # expansion paths; use it for the target lookup sub-query.
    for previous in plan.steps:
        if previous.op != "traverse" or previous.output_slot != step.anchor:
            continue
        bridge = _expansion_bridge(execution, previous.anchor)
        if bridge:
            return [bridge]
    return []


def _expansion_bridge_entities(execution: PlanExecution) -> list[str]:
    if not execution.expansion:
        return []
    values: list[str] = []
    for path in execution.expansion.paths:
        bridge = path.get("bridge_entity")
        if bridge:
            values.append(str(bridge))
    return values


def missing_subqueries(plan: QueryPlan, execution: PlanExecution,
                       question: str) -> list[dict[str, Any]]:
    """Convert unresolved plan steps into focused retrieval questions."""
    queries: list[dict[str, Any]] = []
    for step in plan.steps:
        if step.op in {"scan", "compare"}:
            continue
        if step.op == "traverse" and _expansion_bridge(execution, step.anchor):
            continue
        value = execution.slots.get(step.output_slot)
        if step.op == "aggregate":
            if isinstance(value, dict) and value.get("grounded"):
                continue
        elif value:
            continue
        anchors = _resolve_anchor(step, execution, plan)
        relation = step.relation_intent or question
        if anchors:
            query = " ".join([anchors[0], relation]).strip()
        else:
            # An unresolved upstream slot still gives a useful relation query;
            # the original question supplies the missing context.
            query = relation
        queries.append({
            "step_id": step.step_id,
            "slot": step.output_slot,
            "anchor": step.anchor,
            "anchors": anchors,
            "relation_intent": step.relation_intent,
            "query": query,
        })
    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in queries:
        key = normalize_surface(item["query"])
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped[:3]


def _document_for_name(retriever, name: str) -> Any | None:
    documents = getattr(retriever, "documents", []) or []
    exact: list[Any] = []
    for document in documents:
        for key in surface_keys(document.title):
            if key == normalize_surface(name):
                exact.append(document)
                break
    if len(exact) == 1:
        return exact[0]
    aliases = getattr(retriever, "surface_aliases", {}) or {}
    title = aliases.get(normalize_surface(name))
    if title:
        for document in documents:
            if document.title == title:
                return document
    return None


def _chunks_for_document(retriever, document, limit: int = 3) -> list[Chunk]:
    chunks = [
        chunk for chunk in getattr(retriever, "chunks", []) or []
        if getattr(chunk, "document_id", None) == document.id
    ]
    chunks.sort(key=lambda chunk: (getattr(chunk, "order", 0), chunk.id))
    return chunks[:limit]


def _to_evidence(retriever, chunk: Chunk, channels: list[str]) -> RetrievedEvidence:
    document = getattr(retriever, "document_by_id", {}).get(chunk.document_id)
    relation_ids = list(getattr(retriever, "relation_ids_by_chunk", {})
                        .get(chunk.id, []))
    return RetrievedEvidence(
        evidence_id=f"evidence:{chunk.id}",
        document_id=chunk.document_id,
        chunk_id=chunk.id,
        title=document.title if document is not None else None,
        text=chunk.text,
        score=0.0,
        channels=list(channels),
        relation_ids=relation_ids,
    )


def _coverage_names(plan: QueryPlan, execution: PlanExecution) -> list[str]:
    names: list[str] = []
    for anchor in plan.anchors:
        if anchor:
            names.append(anchor)
    for value in execution.slots.values():
        names.extend(_slot_values(value))
    names.extend(_expansion_bridge_entities(execution))
    deduped: list[str] = []
    seen: set[str] = set()
    for name in names:
        key = normalize_surface(name)
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(name)
    return deduped[:6]


def repair_one_round(question: str, plan: QueryPlan,
                     execution: PlanExecution, retriever,
                     top_k: int = 8,
                     max_added: int = 6) -> RepairResult:
    """Run one bounded decomposition/retrieval/coverage repair round."""
    evidence = list(execution.evidence)
    existing_ids = {item.evidence_id for item in evidence}
    added: list[RetrievedEvidence] = []
    queries = missing_subqueries(plan, execution, question)
    diagnostics: dict[str, Any] = {
        "mode": "decompose_retrieve_cover",
        "missing_steps": len(queries),
        "retrieval_queries": [item["query"] for item in queries],
        "coverage_entities": _coverage_names(plan, execution),
        "errors": [],
    }

    def add(item: RetrievedEvidence, channel: str) -> None:
        if item.evidence_id in existing_ids or len(added) >= max_added:
            return
        item = item.model_copy(update={
            "channels": list(dict.fromkeys([*item.channels, channel])),
        })
        evidence.append(item)
        existing_ids.add(item.evidence_id)
        added.append(item)

    retrieve = getattr(retriever, "retrieve", None)
    if callable(retrieve):
        for item in queries:
            try:
                result = retrieve(item["query"], top_k=top_k)
            except Exception as exc:  # noqa: BLE001
                diagnostics["errors"].append(
                    f"{item['step_id']}:{type(exc).__name__}:{exc}"
                )
                continue
            for candidate in getattr(result, "evidence", []) or []:
                add(candidate, "plan_repair_query")

    # Full-chunk coverage for resolved roots/terminal entities.  This is the
    # cheap fix for "document found, wrong chunk selected".
    for name in _coverage_names(plan, execution):
        document = _document_for_name(retriever, name)
        if document is None:
            continue
        for chunk in _chunks_for_document(retriever, document):
            add(_to_evidence(retriever, chunk, ["plan_repair_coverage"]),
                "plan_repair_coverage")

    diagnostics["added_count"] = len(added)
    required_ids = [item.evidence_id for item in added[:4]]
    return RepairResult(
        evidence=evidence,
        added=added,
        required_evidence_ids=required_ids,
        queries=queries,
        diagnostics=diagnostics,
    )


def reader_feedback_repair(question: str, draft: dict[str, Any],
                           plan: QueryPlan, execution: PlanExecution,
                           retriever, top_k: int = 8,
                           max_added: int = 4) -> RepairResult:
    """Turn reader-mentioned, plan-unknown entities into focused retrieval.

    The first reader pass can identify an intermediate entity that the planner
    never emitted (for example, a school namesake mentioned in a claim).  This
    pass retrieves that entity's evidence and its document chunks, then the
    caller reruns the normal reader.  It is bounded and never rewrites plan
    relations.
    """
    evidence = list(execution.evidence)
    existing_ids = {item.evidence_id for item in evidence}
    added: list[RetrievedEvidence] = []
    candidates = _reader_focus_entities(draft, plan, execution)
    queries = [
        {"candidate": candidate, "query": _focus_query(question, candidate)}
        for candidate in candidates
    ]
    diagnostics: dict[str, Any] = {
        "mode": "reader_feedback",
        "candidates": candidates,
        "retrieval_queries": [item["query"] for item in queries],
        "errors": [],
    }

    def add(item: RetrievedEvidence, channel: str) -> None:
        if item.evidence_id in existing_ids or len(added) >= max_added:
            return
        item = item.model_copy(update={
            "channels": list(dict.fromkeys([*item.channels, channel])),
        })
        evidence.append(item)
        existing_ids.add(item.evidence_id)
        added.append(item)

    retrieve = getattr(retriever, "retrieve", None)
    if callable(retrieve):
        for item in queries:
            if len(added) >= max_added:
                break
            try:
                result = retrieve(item["query"], top_k=top_k)
            except Exception as exc:  # noqa: BLE001
                diagnostics["errors"].append(
                    f"{type(exc).__name__}:{exc}"
                )
                continue
            # Two hits per candidate are enough; full-document coverage below
            # supplies the answer-bearing chunk when the hit is only a lead.
            for hit in (getattr(result, "evidence", []) or [])[:2]:
                add(hit, "reader_feedback_query")

    # Full-chunk coverage for documents actually retrieved by the focused
    # query.  This catches the "document found, wrong chunk selected" case.
    covered_docs: set[str] = set()
    for item in list(added):
        if item.document_id in covered_docs:
            continue
        covered_docs.add(item.document_id)
        document = getattr(retriever, "document_by_id", {}).get(
            item.document_id
        )
        if document is None:
            continue
        for chunk in _chunks_for_document(retriever, document):
            add(_to_evidence(retriever, chunk, ["reader_feedback_coverage"]),
                "reader_feedback_coverage")

    diagnostics["added_count"] = len(added)
    required_ids = [item.evidence_id for item in added[:4]]
    return RepairResult(
        evidence=evidence,
        added=added,
        required_evidence_ids=required_ids,
        queries=queries,
        diagnostics=diagnostics,
    )
