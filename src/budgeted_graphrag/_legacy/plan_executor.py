"""Execute a typed QueryPlan and check whether its evidence slots are filled.

Comparison plans keep the deterministic bridge executor.  General plans use a
bounded relation-path runtime: each plan step points at a specific relation
edge (or falls back to a lexical hop lookup), materializes the relation chunk,
and optionally the target entity's document chunk.  This is evidence
acquisition, not free-form agent browsing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .expand import ExpansionResult, expand_one_hop
from .ids import normalize_surface
from .plan import PlanStep, QueryPlan
from .relation_match import (
    RelationIndex,
    content_terms,
    name_matches,
    ordinal_position,
    surface_keys,
)
from .retrieval import V3Retriever
from .schema import (
    Chunk,
    Document,
    RelationAssertion,
    RetrievedEvidence,
)
from .typed import compare_values, normalize_value


@dataclass
class PlanExecution:
    """Evidence produced while executing a plan."""

    plan: QueryPlan
    initial_evidence: list[RetrievedEvidence]
    expansion: ExpansionResult | None = None
    evidence: list[RetrievedEvidence] = field(default_factory=list)
    slots: dict[str, Any] = field(default_factory=dict)
    paths: list[dict[str, Any]] = field(default_factory=list)
    required_evidence: list[str] = field(default_factory=list)
    required_relations: list[str] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def required_evidence_ids(self) -> list[str]:
        ids = list(self.expansion.required_evidence_ids) \
            if self.expansion else []
        ids.extend(self.required_evidence)
        return list(dict.fromkeys(ids))

    @property
    def required_relation_ids(self) -> list[str]:
        ids = list(self.expansion.required_relation_ids) \
            if self.expansion else []
        ids.extend(self.required_relations)
        return list(dict.fromkeys(ids))

    @property
    def bridge_diagnostics(self) -> dict[str, Any]:
        if self.expansion is not None:
            return self.expansion.diagnostics
        if self.diagnostics.get("status") == "error":
            return {
                "status": "error",
                "error": self.diagnostics.get("error", "unknown"),
            }
        return {
            "status": "not_applicable",
            "reason": "generic_plan",
        }

    @property
    def comparison_result(self) -> dict[str, Any] | None:
        """Return the last deterministic compare-step result, if any."""
        for action in reversed(self.paths):
            if action.get("op") == "compare":
                return action
        return None

    def as_payload(self) -> dict[str, Any]:
        return {
            "slots": self.slots,
            "paths": self.paths,
            "comparison_result": self.comparison_result,
            "required_evidence_ids": self.required_evidence_ids,
            "required_relation_ids": self.required_relation_ids,
            "diagnostics": self.diagnostics,
        }


@dataclass
class SufficiencyReport:
    """Advisory check: are the plan's required evidence slots closed?"""

    status: str
    sufficient: bool
    missing: list[dict[str, Any]] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def as_payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "sufficient": self.sufficient,
            "missing": self.missing,
            "diagnostics": self.diagnostics,
        }


def _surface_key(value: str | None) -> str:
    return normalize_surface(value)


_DATE_TOKEN_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|"
    r"\d{1,2}\s+[A-Za-z]{3,9}\s+\d{3,4}|"
    r"[A-Za-z]{3,9}\s+\d{1,2},\s*\d{3,4}|"
    r"[A-Za-z]{3,9}\s+\d{3,4}|"
    r"\d{3,4})\b"
)
_RELATION_DATE_CUES = {
    "birth": re.compile(r"\b(?:born|birth)\b", re.I),
    "death": re.compile(r"\b(?:died|death)\b", re.I),
}


def _prose_date_window(text: str, intent: str) -> str | None:
    cue = _RELATION_DATE_CUES.get(intent)
    if cue is None:
        return None
    match = cue.search(text)
    if match is None:
        return None
    tail = text[match.end():match.end() + 100]
    # Keep the date in the same clause; this avoids picking a later death year
    # from "born in X. He died in 1986".
    tail = re.split(r"[.;]\s", tail, maxsplit=1)[0]
    return tail


class _PlanRuntime:
    """Small bounded runtime for lookup/traverse plan steps."""

    def __init__(self, retriever: V3Retriever, question: str,
                 evidence: list[RetrievedEvidence], max_added: int):
        self.retriever = retriever
        self.plan_question = question
        self.max_added = max_added
        self.evidence = list(evidence)
        self.evidence_by_chunk = {item.chunk_id: item for item in evidence}
        self.document_by_id = {
            document.id: document for document in retriever.documents
        }
        self.chunk_by_id = {chunk.id: chunk for chunk in retriever.chunks}
        self.relation_by_id = getattr(retriever, "relation_by_id", {})
        self.index = getattr(retriever, "relation_index", None)
        if self.index is None:
            aliases = getattr(retriever, "surface_aliases", None)
            self.index = RelationIndex(getattr(retriever, "relations", []),
                                       aliases=aliases)
        self.doc_by_title: dict[str, Document] = {}
        self.mention_docs: dict[str, set[str]] = {}
        for document in retriever.documents:
            for key in surface_keys(document.title):
                self.doc_by_title.setdefault(key, document)
        for mention in getattr(retriever, "mentions", []):
            chunk = self.chunk_by_id.get(mention.chunk_id)
            if chunk is None:
                continue
            document = self.document_by_id.get(chunk.document_id)
            if document is None:
                continue
            self.mention_docs.setdefault(_surface_key(mention.surface),
                                         set()).add(document.title)
        self.added: list[RetrievedEvidence] = []
        self.required_evidence: list[str] = []
        self.required_relations: list[str] = []
        self.actions: list[dict[str, Any]] = []
        self.budget_exhausted = False

    def _document_for_name(self, name: str | None,
                           _seen: set[str] | None = None) -> Document | None:
        if not name:
            return None
        seen = _seen if _seen is not None else set()
        normalized_name = normalize_surface(name)
        if normalized_name in seen:
            return None
        seen.add(normalized_name)
        hits: list[Document] = []
        seen_docs: set[str] = set()
        for key in surface_keys(name):
            document = self.doc_by_title.get(key)
            if document is not None and document.id not in seen_docs:
                seen_docs.add(document.id)
                hits.append(document)
        if len(hits) == 1:
            return hits[0]
        alias_hits: list[Document] = []
        for key in surface_keys(name):
            titles = self.mention_docs.get(key, set())
            for title in titles:
                document = self._document_for_name(title, seen)
                if document is not None and document.id not in seen_docs:
                    seen_docs.add(document.id)
                    alias_hits.append(document)
        return alias_hits[0] if len(alias_hits) == 1 else None

    def _chunk_for_document(self, document: Document) -> Chunk | None:
        for chunk in self.retriever.chunks:
            if chunk.document_id == document.id:
                return chunk
        return None

    def add_chunk(self, chunk: Chunk,
                  relation_id: str | None = None) -> str:
        existing = self.evidence_by_chunk.get(chunk.id)
        if existing is not None:
            if relation_id and relation_id not in self.required_relations:
                self.required_relations.append(relation_id)
            if existing.evidence_id not in self.required_evidence:
                self.required_evidence.append(existing.evidence_id)
            return existing.evidence_id
        if len(self.added) >= self.max_added:
            self.budget_exhausted = True
            return f"evidence:{chunk.id}"  # not added, but stable slot id
        document = self.document_by_id.get(chunk.document_id)
        relation_ids = set(
            getattr(self.retriever, "relation_ids_by_chunk", {}).get(chunk.id, [])
        )
        if relation_id:
            relation_ids.add(relation_id)
        item = RetrievedEvidence(
            evidence_id=f"evidence:{chunk.id}",
            document_id=chunk.document_id,
            chunk_id=chunk.id,
            title=document.title if document else None,
            text=chunk.text,
            score=0.0,
            channels=["plan_expansion"],
            relation_ids=sorted(relation_ids),
        )
        self.evidence.append(item)
        self.evidence_by_chunk[chunk.id] = item
        self.added.append(item)
        self.required_evidence.append(item.evidence_id)
        if relation_id:
            self.required_relations.append(relation_id)
        return item.evidence_id

    def add_relation(self, relation: RelationAssertion) -> str | None:
        chunk = self.chunk_by_id.get(relation.evidence.chunk_id)
        if chunk is None:
            return None
        return self.add_chunk(chunk, relation.id)

    def materialize_entity(self, name: str | None,
                           relation_id: str | None = None) -> str | None:
        document = self._document_for_name(name)
        if document is None:
            return None
        chunk = self._chunk_for_document(document)
        if chunk is None:
            return None
        return self.add_chunk(chunk, relation_id)

    def _anchor_values(self, step: PlanStep,
                       slots: dict[str, Any]) -> list[str]:
        if step.anchor.startswith("$"):
            value = slots.get(step.anchor)
            if isinstance(value, list):
                return [str(item) for item in value if item]
            if value:
                return [str(value)]
            return []
        return [step.anchor] if step.anchor else []

    def _prose_date_value(self, anchor: str, intent: str
                          ) -> tuple[str, str] | None:
        """Extract a date from the anchor's prose when the graph edge is absent.

        This is a typed fallback, not a free-form answer: it only accepts a
        date token in the same clause as an explicit birth/death cue, and only
        from a chunk whose title or opening text names the anchor.
        """
        anchor_norm = normalize_surface(anchor)
        for item in self.evidence:
            title_norm = normalize_surface(item.title or "")
            opening = normalize_surface(item.text[:300])
            if anchor_norm not in title_norm and anchor_norm not in opening:
                continue
            window = _prose_date_window(item.text, intent)
            if not window:
                # Many Wikipedia-style first sentences put the birth date in
                # parentheses without the word "born": "Edith Carlmar
                # (15 November 1911 – 17 May 2003)".  Only use this for birth
                # and only when the chunk title names the anchor, so the first
                # date is the person's own birth date rather than a later
                # publication/film date.
                if intent != "birth" or anchor_norm not in title_norm:
                    continue
                window = item.text[:220]
            match = _DATE_TOKEN_RE.search(window)
            if match is None:
                continue
            parsed = normalize_value("date", match.group(0))
            if parsed is None:
                continue
            if item.evidence_id not in self.required_evidence:
                self.required_evidence.append(item.evidence_id)
            return match.group(0), item.evidence_id
        return None

    @staticmethod
    def _single_slot_value(slots: dict[str, Any],
                           slot_name: str,
                           value_type: str = "text") -> str | None:
        value = slots.get(slot_name)
        if isinstance(value, list):
            if value_type == "date":
                candidates = [
                    str(item) for item in value
                    if item and normalize_value("date", str(item)) is not None
                ]
                if len(candidates) == 1:
                    return candidates[0]
                return None
            if value_type == "number":
                candidates = [
                    str(item) for item in value
                    if item and normalize_value("number", str(item)) is not None
                ]
                if len(candidates) == 1:
                    return candidates[0]
                return None
            if len(value) != 1:
                return None
            value = value[0]
        if isinstance(value, dict):
            # Aggregate slots carry a count; other dicts are not scalar.
            if "count" in value:
                return str(value["count"])
            return None
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    def _run_compare(self, step: PlanStep,
                     slots: dict[str, Any]) -> dict[str, Any]:
        target_type = (step.target_type or "").lower()
        if target_type in {"date", "birth", "death", "any"}:
            value_type = "date"
        elif target_type in {"number", "count"}:
            value_type = "number"
        elif target_type == "country":
            value_type = "country"
        else:
            value_type = "text"
        input_slots = list(step.inputs)
        if len(input_slots) != 2:
            input_slots = [
                value for value in (step.anchor, *step.inputs)
                if value
            ][-2:]
        left_raw = self._single_slot_value(
            slots, input_slots[0], value_type,
        ) if len(input_slots) >= 1 else None
        right_raw = self._single_slot_value(
            slots, input_slots[1], value_type,
        ) if len(input_slots) >= 2 else None
        left = normalize_value(value_type, left_raw)
        right = normalize_value(value_type, right_raw)
        result = compare_values(left, right, step.operator or "")
        winner = None
        value: str | None = None
        if result == "yes" and step.options:
            winner = step.options[0]
            value = winner
        elif result == "no" and len(step.options) >= 2:
            winner = step.options[1]
            value = winner
        elif result in {"yes", "no"} and (step.operator or "").lower() == "same":
            value = result
        resolved = bool(value)
        slots[step.output_slot] = value if resolved else None
        action = {
            "step_id": step.step_id,
            "op": step.op,
            "status": "executed" if resolved else "undetermined",
            "operator": step.operator,
            "target_type": step.target_type,
            "inputs": input_slots,
            "left": left_raw,
            "right": right_raw,
            "result": result,
            "winner": winner,
            "value": value,
            "options": list(step.options),
        }
        self.actions.append(action)
        return action

    def run_step(self, step: PlanStep, slots: dict[str, Any]) -> dict[str, Any]:
        if step.op == "compare":
            return self._run_compare(step, slots)
        if step.op == "scan":
            slots[step.output_slot] = list(self.evidence_by_chunk)
            action = {
                "step_id": step.step_id,
                "op": step.op,
                "status": "scan",
                "evidence_ids": list(self.evidence_by_chunk),
            }
            self.actions.append(action)
            return action

        anchors = self._anchor_values(step, slots)
        question_terms = content_terms(self.plan_question)
        if step.op == "aggregate":
            return self._run_aggregate(step, anchors, question_terms, slots)
        outputs: list[str] = []
        used_relations: list[str] = []
        used_evidence: list[str] = []
        added_before = len(self.added)
        if not anchors:
            action = {
                "step_id": step.step_id,
                "op": step.op,
                "status": "missing_anchor",
                "anchor": step.anchor,
            }
            self.actions.append(action)
            return action

        for anchor in anchors[:2]:
            relation = self.relation_by_id.get(step.relation_id) \
                if step.relation_id else None
            if relation is not None:
                hops = []
                subject = relation.subject_ref.name
                obj = relation.object_ref.name
                if name_matches(anchor, subject):
                    hops = [self._hop_from_relation(relation, anchor, "forward")]
                elif obj and name_matches(anchor, obj):
                    hops = [self._hop_from_relation(relation, anchor, "reverse")]
                if not hops:
                    # A specific relation id that does not connect this anchor
                    # is a real path gap, not a reason to pretend the anchor is
                    # the answer.
                    self.materialize_entity(anchor)
                    continue
            else:
                if step.operator in {
                    "kinship_spouse", "kinship_parent", "kinship_child",
                }:
                    hops = self.index.kinship_hops(
                        anchor, step.operator.removeprefix("kinship_")
                    )
                else:
                    hops = self.index.hops(anchor, step.relation_intent,
                                           question_terms=question_terms,
                                           limit=2)
                    if not hops and (step.target_type or "").lower() == "country":
                        # Copula edges ("was a" -> French, typed country) have
                        # no lexical predicate overlap; use the endpoint type.
                        hops = self.index.value_hops(anchor, "country", limit=2)
                    if not hops and (step.target_type or "").lower() == "place":
                        hops = self.index.value_hops(anchor, "place", limit=2)
                if step.target_type:
                    hops = [
                        hop for hop in hops
                        if _hop_type_compatible(step.target_type, hop)
                    ]
                    if not hops and (step.target_type or "").lower() == "place":
                        hops = self.index.value_hops(anchor, "place", limit=2)
                if not hops:
                    # A typed date lookup may be missing from the graph while
                    # the entity's prose still states it.  Accept only a
                    # same-clause birth/death date token, and keep the chunk as
                    # the citation source.
                    target = (step.target_type or "").lower()
                    intent = (step.relation_intent or "").lower()
                    if target in {"date", "birth", "death"} \
                            and intent in {"birth", "death"}:
                        fallback = self._prose_date_value(anchor, intent)
                        if fallback is not None:
                            value, evidence_id = fallback
                            outputs.append(value)
                            used_evidence.append(evidence_id)
                            continue
                    # A grounded entity with no matching relation still
                    # contributes its own document chunk; the reader can use
                    # the prose.  Kinship steps must not echo the input as the
                    # relative, though: the next hop needs a different person.
                    self.materialize_entity(anchor)
                    if (step.operator or "").startswith("kinship_"):
                        continue
                    outputs.append(anchor)
                    continue
            if step.op == "ordinal" and step.position is not None:
                matching = [
                    hop for hop in hops
                    if ordinal_position(hop.predicate) == step.position
                ]
                if matching:
                    hops = matching
            for hop in hops:
                self.add_relation(hop.relation)
                if hop.relation.id not in self.required_relations:
                    self.required_relations.append(hop.relation.id)
                used_relations.append(hop.relation.id)
                value = hop.to_name or hop.to_value
                if hop.to_name:
                    self.materialize_entity(hop.to_name, hop.relation.id)
                if value:
                    outputs.append(value)
        slots[step.output_slot] = list(dict.fromkeys(outputs))
        action = {
            "step_id": step.step_id,
            "op": step.op,
            "status": "executed" if outputs else "empty",
            "anchor": step.anchor,
            "anchors": anchors,
            "outputs": list(dict.fromkeys(outputs)),
            "relation_ids": list(dict.fromkeys(used_relations)),
            "evidence_ids": list(dict.fromkeys(used_evidence)),
            "added": len(self.added) - added_before,
        }
        self.actions.append(action)
        return action

    def _run_aggregate(self, step: PlanStep, anchors: list[str],
                       question_terms: set[str],
                       slots: dict[str, Any]) -> dict[str, Any]:
        """Count distinct relation endpoints, or use an explicit numeric count."""
        added_before = len(self.added)
        items: list[str] = []
        numeric_values: list[float] = []
        used_relations: list[str] = []
        grounded = False
        for anchor in anchors[:2]:
            hops = self.index.hops(anchor, step.relation_intent,
                                   question_terms=question_terms, limit=12)
            for hop in hops:
                grounded = True
                self.add_relation(hop.relation)
                if hop.relation.id not in self.required_relations:
                    self.required_relations.append(hop.relation.id)
                used_relations.append(hop.relation.id)
                if hop.to_value is not None:
                    if hop.to_value_type in {"number", "integer", "int", "count"}:
                        try:
                            numeric_values.append(float(
                                str(hop.to_value).replace(",", "").strip()
                            ))
                        except ValueError:
                            items.append(str(hop.to_value))
                    else:
                        items.append(str(hop.to_value))
                elif hop.to_name:
                    items.append(hop.to_name)
                    self.materialize_entity(hop.to_name, hop.relation.id)
        unique_items: list[str] = []
        seen_items: set[str] = set()
        for item in items:
            key = normalize_surface(item)
            if key in seen_items:
                continue
            seen_items.add(key)
            unique_items.append(item)
        if numeric_values:
            count: int | float = numeric_values[0]
            if float(count).is_integer():
                count = int(count)
        else:
            count = len(unique_items)
        payload = {
            "count": count,
            "items": unique_items,
            "numeric_values": numeric_values,
            "grounded": grounded,
            "source": "relation_catalog",
        }
        slots[step.output_slot] = payload
        action = {
            "step_id": step.step_id,
            "op": step.op,
            "status": "executed" if grounded else "empty",
            "anchor": step.anchor,
            "anchors": anchors,
            "outputs": [count],
            "items": unique_items,
            "relation_ids": list(dict.fromkeys(used_relations)),
            "added": len(self.added) - added_before,
        }
        self.actions.append(action)
        return action

    def _hop_from_relation(self, relation: RelationAssertion,
                           anchor: str, direction: str):
        from .relation_match import RelationHop
        subject = relation.subject_ref.name or relation.subject_ref.id or ""
        if direction == "forward":
            to_name = relation.object_ref.name
            to_value = (relation.object_ref.value
                        if relation.object_ref.kind == "value" else None)
            to_type = relation.object_ref.value_type
        else:
            to_name = subject
            to_value = None
            to_type = None
        return RelationHop(
            relation=relation,
            from_name=anchor,
            to_name=to_name,
            to_value=to_value,
            to_value_type=to_type,
            predicate=relation.predicate_raw,
            direction=direction,
            score=1.0,
        )


def _run_plan_steps(question: str, plan: QueryPlan,
                    retriever: V3Retriever,
                    evidence: list[RetrievedEvidence],
                    execution: PlanExecution,
                    max_added: int) -> None:
    """Execute the plan's typed steps and attach slots/paths to execution.

    Comparison plans also have an explicit ``compare`` step.  Running the
    steps after bridge expansion makes that comparison deterministic instead
    of leaving the final ordering to the reader.
    """
    runtime = _PlanRuntime(retriever, question, evidence, max_added)
    slots: dict[str, Any] = {}
    for step in plan.steps:
        runtime.run_step(step, slots)
    execution.evidence = runtime.evidence
    execution.slots = slots
    execution.paths = runtime.actions
    execution.required_evidence = runtime.required_evidence
    execution.required_relations = runtime.required_relations
    execution.diagnostics.update({
        "status": "executed",
        "added": len(runtime.added),
        "budget_exhausted": runtime.budget_exhausted,
        "steps": len(plan.steps),
    })


def _runtime_available(retriever: Any) -> bool:
    return hasattr(retriever, "documents") and hasattr(retriever, "chunks")


def execute_query_plan(question: str, plan: QueryPlan,
                       retriever: V3Retriever,
                       initial_evidence: list[RetrievedEvidence],
                       max_added: int = 4) -> PlanExecution:
    """Execute the supported plan steps."""
    execution = PlanExecution(
        plan=plan,
        initial_evidence=initial_evidence,
        evidence=list(initial_evidence),
        diagnostics={"plan_status": plan.status, "shape": plan.shape},
    )
    if plan.status != "planned":
        execution.diagnostics["status"] = "skipped"
        execution.diagnostics["reason"] = "no_plan"
        return execution

    if plan.shape in {"bridge_comparison", "direct_comparison"}:
        if plan.shape == "bridge_comparison" and not any(
                step.op == "traverse" for step in plan.steps):
            execution.diagnostics["status"] = "skipped"
            execution.diagnostics["reason"] = "no_traverse_step"
            return execution
        if plan.shape == "bridge_comparison":
            try:
                expansion = expand_one_hop(
                    question,
                    initial_evidence,
                    retriever,
                    max_added=max_added,
                    candidates=list(plan.anchors),
                    date_kind=plan.diagnostics.get("date_kind"),
                    operator=plan.diagnostics.get("operator"),
                    kind=plan.diagnostics.get("bridge_kind"),
                )
            except Exception as exc:  # noqa: BLE001
                execution.diagnostics["status"] = "error"
                execution.diagnostics["error"] = f"{type(exc).__name__}:{exc}"
                return execution
            execution.expansion = expansion
            execution.evidence = list(initial_evidence) + list(expansion.evidence)
            execution.diagnostics.update({
                "status": "executed",
                "bridge_status": expansion.diagnostics.get("status"),
                "added": len(expansion.evidence),
            })
        if _runtime_available(retriever):
            try:
                _run_plan_steps(
                    question, plan, retriever, execution.evidence, execution,
                    max_added,
                )
            except Exception as exc:  # noqa: BLE001
                execution.diagnostics["step_error"] = (
                    f"{type(exc).__name__}:{exc}"
                )
        return execution

    runtime = _PlanRuntime(retriever, question, initial_evidence, max_added)
    slots: dict[str, Any] = {}
    for step in plan.steps:
        runtime.run_step(step, slots)
    execution.evidence = runtime.evidence
    execution.slots = slots
    execution.paths = runtime.actions
    execution.required_evidence = runtime.required_evidence
    execution.required_relations = runtime.required_relations
    execution.diagnostics.update({
        "status": "executed",
        "added": len(runtime.added),
        "budget_exhausted": runtime.budget_exhausted,
        "steps": len(plan.steps),
    })
    return execution


def _hop_type_compatible(target_type: str | None,
                         hop) -> bool:
    target = (target_type or "").lower()
    value_type = (getattr(hop, "to_value_type", None) or "").lower()
    if not target or not value_type:
        return True
    if target == "place":
        return value_type not in {"date", "number"}
    if target == "date":
        if value_type == "date":
            return True
        # Open-IE sometimes labels a date value as text/entity.  Accept it
        # only when the value itself parses as a date; never accept an entity
        # endpoint as the date answer.
        return bool(getattr(hop, "to_value", None)
                    and normalize_value("date", hop.to_value) is not None)
    if target in {"country", "organization", "number", "count"}:
        return value_type not in {"date", "number"} if target != "number" \
            else value_type not in {"date", "place", "country"}
    return True


def _type_mismatch(answer_type: str | None, step: PlanStep) -> bool:
    """Reject a terminal slot whose type cannot satisfy the question type."""
    if not answer_type or not step.target_type:
        return False
    target = step.target_type.lower()
    if answer_type == "place":
        return target in {"date", "number", "count"}
    if answer_type == "date":
        return target in {"place", "number", "count"}
    if answer_type == "country":
        return target in {"date", "number", "count"}
    if answer_type == "organization":
        return target in {"date", "number", "count"}
    if answer_type == "number":
        return target in {"place", "date", "country"}
    return False


def check_plan_sufficiency(plan: QueryPlan,
                           execution: PlanExecution) -> SufficiencyReport:
    """Check candidate path closure and required evidence presence."""
    if plan.status != "planned":
        return SufficiencyReport(
            status="not_applicable",
            sufficient=False,
            diagnostics={"reason": "plan_skipped"},
        )
    if plan.shape in {"bridge_comparison", "direct_comparison"}:
        if not any(step.op == "traverse" for step in plan.steps):
            return SufficiencyReport(
                status="not_applicable",
                sufficient=False,
                diagnostics={"reason": "no_traverse_step"},
            )
        if execution.expansion is None:
            return SufficiencyReport(
                status="incomplete",
                sufficient=False,
                missing=[{"candidate": anchor,
                          "status": "expansion_not_executed"}
                         for anchor in plan.anchors],
                diagnostics={"reason": execution.diagnostics.get("reason",
                                                                  "no_expansion")},
            )
        path_by_candidate: dict[str, dict[str, Any]] = {}
        for path in execution.expansion.paths:
            candidate = path.get("candidate")
            if isinstance(candidate, str):
                path_by_candidate[_surface_key(candidate)] = path
        missing: list[dict[str, Any]] = []
        candidate_statuses: list[dict[str, Any]] = []
        for anchor in plan.anchors:
            path = path_by_candidate.get(_surface_key(anchor))
            status = path.get("status") if path else "missing_path"
            candidate_statuses.append({
                "candidate": anchor,
                "status": status,
                "bridge_entity": path.get("bridge_entity") if path else None,
            })
            if status not in {"present", "added"}:
                missing.append({
                    "candidate": anchor,
                    "slot": "traverse+lookup",
                    "status": status,
                })
        evidence_ids = {item.evidence_id for item in execution.evidence}
        missing_required = [
            evidence_id for evidence_id in execution.required_evidence_ids
            if evidence_id not in evidence_ids
        ]
        for evidence_id in missing_required:
            missing.append({
                "candidate": None,
                "slot": "required_evidence",
                "status": "missing",
                "evidence_id": evidence_id,
            })
        sufficient = not missing
        return SufficiencyReport(
            status="sufficient" if sufficient else "incomplete",
            sufficient=sufficient,
            missing=missing,
            diagnostics={
                "candidate_statuses": candidate_statuses,
                "required_evidence_ids": list(execution.required_evidence_ids),
                "required_relation_ids": list(execution.required_relation_ids),
                "missing_required_evidence_ids": missing_required,
                "bridge_status": execution.expansion.diagnostics.get("status"),
            },
        )

    if plan.shape == "scan":
        return SufficiencyReport(
            status="not_applicable",
            sufficient=False,
            diagnostics={"reason": "scan_plan", "evidence": len(execution.evidence)},
        )

    missing: list[dict[str, Any]] = []
    for step in plan.steps:
        if step.op == "scan":
            continue
        value = execution.slots.get(step.output_slot)
        if step.op == "aggregate":
            if not isinstance(value, dict) or not value.get("grounded"):
                missing.append({
                    "step_id": step.step_id,
                    "slot": step.output_slot,
                    "status": "ungrounded_aggregate",
                    "relation_intent": step.relation_intent,
                })
            continue
        if not value:
            missing.append({
                "step_id": step.step_id,
                "slot": step.output_slot,
                "status": "empty",
                "relation_intent": step.relation_intent,
            })
            continue
        values = value if isinstance(value, list) else [value]
        anchor_inputs = (
            execution.slots.get(step.anchor)
            if step.anchor.startswith("$") else step.anchor
        )
        anchor_values = (
            anchor_inputs if isinstance(anchor_inputs, list) else [anchor_inputs]
        )
        if (values and anchor_values
                and all(
                    isinstance(item, str) and item
                    and normalize_surface(str(item))
                    in {normalize_surface(str(value))
                        for value in anchor_values if value}
                    for item in values
                )):
            missing.append({
                "step_id": step.step_id,
                "slot": step.output_slot,
                "status": "anchor_echo",
                "relation_intent": step.relation_intent,
            })
            continue
        if step.step_id and _type_mismatch(plan.answer_type, step):
            missing.append({
                "step_id": step.step_id,
                "slot": step.output_slot,
                "status": "type_mismatch",
                "expected": plan.answer_type,
                "actual": step.target_type,
                "relation_intent": step.relation_intent,
            })
    evidence_ids = {item.evidence_id for item in execution.evidence}
    missing_required = [
        evidence_id for evidence_id in execution.required_evidence_ids
        if evidence_id not in evidence_ids
    ]
    for evidence_id in missing_required:
        missing.append({
            "step_id": None,
            "slot": "required_evidence",
            "status": "missing",
            "evidence_id": evidence_id,
        })
    if (plan.steps and plan.answer_type in {
            "place", "date", "country", "organization", "number", "count",
    } and plan.steps[-1].target_type == "entity"
            and plan.steps[-1].step_id not in {
                item.get("step_id") for item in missing
            }):
        # The path stopped at a bridge entity; its prose may still contain the
        # requested attribute, but the plan itself has not reached a typed slot.
        missing.append({
            "step_id": plan.steps[-1].step_id,
            "slot": plan.steps[-1].output_slot,
            "status": "entity_only",
            "expected": plan.answer_type,
        })
    return SufficiencyReport(
        status="sufficient" if not missing else "incomplete",
        sufficient=not missing,
        missing=missing,
        diagnostics={
            "slots": execution.slots,
            "path_actions": execution.paths,
            "required_evidence_ids": list(execution.required_evidence_ids),
            "missing_required_evidence_ids": missing_required,
        },
    )
