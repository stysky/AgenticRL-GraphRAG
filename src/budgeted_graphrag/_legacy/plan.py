"""Typed query plans for v3.

A plan is a small, inspectable DAG, not a free-form agent transcript.  The
planner has two layers:

* a conservative comparison compiler for two-way date/number questions;
* a general relation-catalog compiler that seeds from question entities and
  follows a bounded number of open relation edges.

The general layer does not depend on a dataset or a closed predicate schema.
If no relation path can be grounded, it still emits an explicit ``scan`` or
``lookup`` plan instead of silently skipping the question.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from .executor import comparison_plan
from .expand import bridge_kind
from .ids import normalize_surface
from .relation_match import (
    RelationIndex,
    content_terms,
    find_paths,
    name_matches,
    ordinal_position,
    surface_keys,
)

StepOp = Literal["scan", "lookup", "traverse", "compare", "aggregate", "ordinal"]
PlanStatus = Literal["planned", "skipped"]

_AGGREGATE_RE = re.compile(
    r"\b(how\s+many|number\s+of|count\s+of|count\s+the|count)\b",
    re.I,
)
_LIST_RE = re.compile(r"\b(list\s+all|list\s+the|enumerate)\b", re.I)
_DATE_CUE_RE = re.compile(
    r"\b(when|what\s+(?:day|date|year)|how\s+long|until|since|"
    r"born|birth|died|death|served)\b",
    re.I,
)
_NUMBER_CUE_RE = re.compile(r"\b(how\s+many|number\s+of|count)\b", re.I)
_BOOLEAN_CUE_RE = re.compile(
    r"\b(?:are|is|were|was|do|does|did|can|could|will|would|have|has)\b"
    r".*\b(?:both|same)\b|"
    r"\b(?:are|were|is|was)\s+both\b|"
    r"\b(?:the\s+)?same\s+(?:nationality|country|place|birthplace)\b",
    re.I,
)
_PLACE_CUE_RE = re.compile(
    r"\b(?:place\s+of\s+(?:birth|death)|birthplace|deathplace|"
    r"where\s+(?:was|is|are|were|did|does|do)\b.*"
    r"(?:born|die|died|death|live|lived|study|studied|work|worked|"
    r"raise|raised|grow|grew|locat(?:ed)?))\b",
    re.I,
)
_ORGANIZATION_CUE_RE = re.compile(
    r"\b(?:where\b.*\b(?:work|works|worked|study|studied|employ(?:ed)?)\b|"
    r"what\s+(?:company|organization|school|university|institution)\b)\b",
    re.I,
)
_COUNTRY_CUE_RE = re.compile(
    r"\b(?:nationality|which\s+country|what\s+country|"
    r"country\s+of\s+(?:origin|birth)|citizen(?:ship)?|"
    r"where\s+(?:is|was|are|were)\b.*\bfrom)\b",
    re.I,
)
# "What genre of variety show...": the answer is the subject of the
# definitional evidence "American burlesque is a genre of variety show", not
# the superclass after "of".  This is a syntactic answer-role cue, not a
# question/entity allowlist.
_DEFINITION_SUBJECT_RE = re.compile(
    r"\b(?:what|which)\s+(?:genre|type|kind)\s+of\b",
    re.I,
)
_TEMPORAL_RE = re.compile(
    r"\b(?:by|before|after|until|as\s+of|in\s+(?:19|20)\d{2})\b", re.I,
)
_SAME_COMPARISON_RE = re.compile(
    r"\b(?:are|were|is|was)\s+both\b|"
    r"\b(?:the\s+)?same\s+(?:nationality|country|place|birthplace|"
    r"place\s+of\s+birth)\b|"
    r"\bof\s+the\s+same\s+(?:nationality|country|place)\b",
    re.I,
)
_INLAW_QUESTION_RE = re.compile(
    r"\b(?:father|mother|parent|child|son|daughter)[- ]in[- ]law\b|"
    r"\b(?:stepmother|stepfather)\b",
    re.I,
)
_INLAW_OF_RE = re.compile(
    r"\b(father|mother|parent|child|son|daughter)[- ]in[- ]law\s+of\s+",
    re.I,
)
_STEP_PARENT_RE = re.compile(r"\b(stepmother|stepfather)\b", re.I)
_PARENT_QUESTION_RE = re.compile(
    r"\b(?:mother|father)\b|"
    r"\b(?:'s|’s)\s+parent\b|"
    r"\bparent\s+of\b(?!\s+(?:company|organi[sz]ation|group|firm|corporation))",
    re.I,
)
# Wikipedia-style meta/list pages are relation vocabulary, not answer entities.
# Anchoring on these titles turns "place of birth of X" into a lookup of the
# phrase itself and produces a false two-anchor plan.
_META_SURFACES = {
    "place of birth", "place of death", "date of birth", "date of death",
    "birth name", "birthplace", "deathplace", "place of burial",
    "nationality", "citizenship",
}
_META_SURFACE_KEYS = {normalize_surface(value) for value in _META_SURFACES}


def _is_meta_surface(value: str | None) -> bool:
    return bool(value) and normalize_surface(value) in _META_SURFACE_KEYS



@dataclass(frozen=True)
class PlanStep:
    """One executable step in a typed query plan."""

    step_id: str
    op: StepOp
    anchor: str
    output_slot: str
    relation_intent: str | None = None
    target_type: str | None = None
    operator: str | None = None
    inputs: tuple[str, ...] = ()
    depends_on: tuple[str, ...] = ()
    relation_id: str | None = None
    position: int | None = None
    # For a comparison step, options are the two alternatives in the same
    # order as inputs.  The executor can therefore return a winner label, not
    # just the winning date/number value.
    options: tuple[str, ...] = ()

    def as_payload(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "op": self.op,
            "anchor": self.anchor,
            "output_slot": self.output_slot,
            "relation_intent": self.relation_intent,
            "target_type": self.target_type,
            "operator": self.operator,
            "inputs": list(self.inputs),
            "depends_on": list(self.depends_on),
            "relation_id": self.relation_id,
            "position": self.position,
            "options": list(self.options),
        }


@dataclass
class QueryPlan:
    """A validated, bounded plan attached to a question."""

    question: str
    status: PlanStatus = "skipped"
    shape: str = "scan"
    answer_type: str = "unknown"
    answer_role: str | None = None
    anchors: list[str] = field(default_factory=list)
    steps: list[PlanStep] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def as_payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "shape": self.shape,
            "answer_type": self.answer_type,
            "answer_role": self.answer_role,
            "anchors": list(self.anchors),
            "steps": [step.as_payload() for step in self.steps],
            "diagnostics": dict(self.diagnostics),
        }


def _surface_matches(question: str,
                     known_surfaces: list[str] | None) -> list[tuple[int, int, str]]:
    """Return non-overlapping surface matches ordered by position.

    Longest surfaces win, then exact document titles over shorter aliases.
    This is a deterministic surface index, not entity linking by embedding.
    """
    if not known_surfaces:
        return []
    surfaces = sorted(
        {surface for surface in known_surfaces if surface},
        key=lambda value: (-len(normalize_surface(value)), value),
    )
    candidates: list[tuple[int, int, str]] = []
    for surface in surfaces:
        if _is_meta_surface(surface):
            continue
        key = normalize_surface(surface)
        if len(key) < 2:
            continue
        pattern = re.compile(r"(?<![A-Za-z0-9])" + re.escape(surface)
                             + r"(?![A-Za-z0-9])", re.I)
        for match in pattern.finditer(question):
            candidates.append((match.start(), match.end(), surface))
    candidates.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    selected: list[tuple[int, int, str]] = []
    occupied: set[int] = set()
    for start, end, surface in candidates:
        if any(index in occupied for index in range(start, end)):
            continue
        selected.append((start, end, surface))
        occupied.update(range(start, end))
    selected.sort(key=lambda item: item[0])
    return selected


def _first_surface_anchors(question: str,
                           known_surfaces: list[str] | None,
                           limit: int = 2) -> list[str]:
    """Pick the first distinct question surfaces in textual order."""
    selected: list[str] = []
    seen: set[str] = set()
    for _start, _end, surface in _surface_matches(question, known_surfaces):
        key = normalize_surface(surface)
        if key in seen:
            continue
        seen.add(key)
        selected.append(surface)
        if len(selected) >= limit:
            break
    return selected


def _same_comparison_plan(question: str,
                          known_surfaces: list[str] | None) -> QueryPlan | None:
    """Compile ``Are both A and B of the same nationality?`` style questions.

    The generic path planner can otherwise anchor both branches to the first
    surface and compare an entity with itself.  This compiler binds the two
    question surfaces explicitly and asks one typed lookup per side.
    """
    if not _SAME_COMPARISON_RE.search(question):
        return None
    anchors = _first_surface_anchors(question, known_surfaces, limit=2)
    if len(anchors) != 2:
        return None
    if normalize_surface(anchors[0]) == normalize_surface(anchors[1]):
        return None
    lowered = question.lower()
    if "nationality" in lowered or "country" in lowered:
        target_type, intent = "country", "nationality"
    elif "place" in lowered or "born" in lowered or "birth" in lowered:
        target_type, intent = "place", "born in"
    else:
        return None
    steps = [
        PlanStep(
            step_id=f"s{index}",
            op="lookup",
            anchor=anchor,
            output_slot=f"$same_{index}",
            relation_intent=intent,
            target_type=target_type,
        )
        for index, anchor in enumerate(anchors, start=1)
    ]
    steps.append(PlanStep(
        step_id="s3",
        op="compare",
        anchor="$same_1",
        output_slot="$same",
        operator="same",
        target_type=target_type,
        inputs=("$same_1", "$same_2"),
        depends_on=("s1", "s2"),
    ))
    return QueryPlan(
        question=question,
        status="planned",
        shape="relation_path",
        answer_type="boolean",
        answer_role="comparison",
        anchors=anchors,
        steps=steps,
        diagnostics={
            "planner": "same_comparison",
            "attribute": target_type,
            "step_count": len(steps),
        },
    )


def _kinship_plan(question: str,
                  known_surfaces: list[str] | None) -> QueryPlan | None:
    """Compile explicit in-law / step-parent questions into kinship hops.

    This only handles pure kinship questions; "husband's birthplace" still goes
    through the general path planner so the attribute hop is not dropped.
    """
    if not _INLAW_QUESTION_RE.search(question):
        return None
    if re.search(r"\b(?:place|birth|born|death|died|study|studied|work|"
                 r"school|university|country|nationality)\b", question, re.I):
        return None
    anchors = _first_surface_anchors(question, known_surfaces, limit=1)
    if not anchors:
        return None
    anchor = anchors[0]
    steps: list[PlanStep] = []
    step_parent = _STEP_PARENT_RE.search(question)
    if step_parent:
        kind = step_parent.group(1).lower()
        steps.append(PlanStep(
            step_id="s1", op="lookup", anchor=anchor,
            output_slot="$kin_parent", relation_intent="parent father mother born to son daughter child",
            target_type="entity", operator="kinship_parent",
        ))
        steps.append(PlanStep(
            step_id="s2", op="lookup", anchor="$kin_parent",
            output_slot="$kin", relation_intent="spouse husband wife married marriage",
            target_type="entity", operator="kinship_spouse", depends_on=("s1",),
        ))
        diagnostics_kind = kind
    else:
        inlaw = _INLAW_OF_RE.search(question)
        if not inlaw:
            return None
        kind = inlaw.group(1).lower()
        if kind in {"child", "son", "daughter"}:
            # son-in-law = daughter's husband; daughter-in-law = son's wife.
            steps.append(PlanStep(
                step_id="s1", op="lookup", anchor=anchor,
                output_slot="$kin_child", relation_intent="child son daughter born to",
                target_type="entity", operator="kinship_child",
            ))
            steps.append(PlanStep(
                step_id="s2", op="lookup", anchor="$kin_child",
                output_slot="$kin", relation_intent="spouse husband wife married marriage",
                target_type="entity", operator="kinship_spouse", depends_on=("s1",),
            ))
        else:
            # father-in-law = spouse's father; mother-in-law = spouse's mother.
            steps.append(PlanStep(
                step_id="s1", op="lookup", anchor=anchor,
                output_slot="$kin_spouse", relation_intent="spouse husband wife married marriage",
                target_type="entity", operator="kinship_spouse",
            ))
            steps.append(PlanStep(
                step_id="s2", op="lookup", anchor="$kin_spouse",
                output_slot="$kin",
                relation_intent="parent father mother born to son daughter child",
                target_type="entity", operator="kinship_parent", depends_on=("s1",),
            ))
        diagnostics_kind = f"{kind}-in-law"
    return QueryPlan(
        question=question,
        status="planned",
        shape="relation_path",
        answer_type="entity",
        anchors=[anchor],
        steps=steps,
        diagnostics={
            "planner": "kinship",
            "kinship": diagnostics_kind,
            "step_count": len(steps),
        },
    )


def _answer_type(question: str) -> str:
    if _AGGREGATE_RE.search(question):
        return "count"
    if _BOOLEAN_CUE_RE.search(question):
        return "boolean"
    if _COUNTRY_CUE_RE.search(question):
        return "country"
    if _ORGANIZATION_CUE_RE.search(question):
        return "organization"
    if _PLACE_CUE_RE.search(question):
        return "place"
    if _DATE_CUE_RE.search(question):
        return "date"
    if _NUMBER_CUE_RE.search(question):
        return "number"
    return "entity"


def _answer_role(question: str) -> str | None:
    """Return the syntactic role that should supply the final answer."""
    if _DEFINITION_SUBJECT_RE.search(question):
        return "definition_subject"
    return None


def _parent_plan(question: str,
                 known_surfaces: list[str] | None) -> QueryPlan | None:
    """Handle a direct mother/father/parent relation plus its attribute.

    This deliberately does not cover spouse relations: "husband's birthplace"
    still goes through the general path planner.  Parent lookups are
    direction-aware, so a child-to-parent edge is not mistaken for the
    subject's daughter.
    """
    if _INLAW_QUESTION_RE.search(question) or _STEP_PARENT_RE.search(question):
        return None
    if not _PARENT_QUESTION_RE.search(question):
        return None
    anchors = _first_surface_anchors(question, known_surfaces, limit=1)
    if not anchors:
        return None
    anchor = anchors[0]
    answer_type = _answer_type(question)
    steps = [PlanStep(
        step_id="s1", op="lookup", anchor=anchor,
        output_slot="$kin_parent",
        relation_intent="parent father mother born to son daughter child",
        target_type="entity", operator="kinship_parent",
    )]
    if answer_type in {"place", "date", "country", "organization", "number"}:
        intent = _attribute_intent(question, answer_type)
        if intent:
            steps.append(PlanStep(
                step_id="s2", op="lookup", anchor="$kin_parent",
                output_slot="$attr", relation_intent=intent,
                target_type=answer_type, depends_on=("s1",),
            ))
    return QueryPlan(
        question=question,
        status="planned",
        shape="relation_path",
        answer_type=answer_type,
        anchors=[anchor],
        steps=steps,
        diagnostics={
            "planner": "parent",
            "step_count": len(steps),
        },
    )


def _surface_candidate_score(anchor: str, surface: str) -> tuple[float, str]:
    """Score a known surface as a root candidate for an anchor mention.

    Exact title wins, but a derivative/location title is only a weaker
    candidate; the relation-path score downstream decides.  This is deliberately
    a feature extractor, not a hard "pick one" rule.
    """
    anchor_key = normalize_surface(anchor)
    surface_key = normalize_surface(surface)
    if surface_key == anchor_key:
        return 1.0, "exact"
    if anchor_key and (surface_key.startswith(anchor_key + " ")
                       or surface_key.endswith(" " + anchor_key)):
        return 0.55, "derivative_or_container"
    if surface_keys(anchor) & surface_keys(surface):
        return 0.35, "alias"
    if name_matches(anchor, surface):
        return 0.20, "fuzzy"
    return 0.0, ""


def _choose_roots(
    question: str,
    anchors: list[str],
    relation_index: RelationIndex | None,
    known_surfaces: list[str] | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Build top-k root candidates from surfaces plus relation neighborhoods.

    The old planner collapsed an anchor to the single endpoint of its best
    relation seed.  That is brittle for cases like ``Billy Elliot`` vs
    ``Billy Elliot Live`` or ``John Ernest`` vs ``Saxe-Eisenach``.  We now keep
    several candidates and let relation-path/evidence scoring choose downstream.
    """
    if not anchors:
        return [], []
    if relation_index is None:
        rows = [{"anchor": anchor, "canonical": anchor,
                 "seed_score": 0.0, "surface_score": 1.0,
                 "root_score": 1.0, "source": "anchor_exact"}
                for anchor in anchors[:3]]
        return [row["canonical"] for row in rows], rows

    rows: list[dict[str, Any]] = []
    seen: dict[str, dict[str, Any]] = {}

    def add_row(anchor: str, canonical: str, surface_score: float,
                source: str, relation_score: float = 0.0) -> None:
        if _is_meta_surface(canonical) or _is_meta_surface(anchor):
            return
        key = normalize_surface(canonical)
        if not key:
            return
        coverage = len(content_terms(question) & content_terms(canonical))
        root_score = (surface_score * 1.0
                      + relation_score * 0.6
                      + min(coverage, 3) * 0.08)
        row = {
            "anchor": anchor,
            "canonical": canonical,
            "seed_score": round(relation_score, 4),
            "surface_score": round(surface_score, 4),
            "coverage": min(coverage, 3),
            "root_score": round(root_score, 4),
            "source": source,
        }
        existing = seen.get(key)
        if existing is not None:
            # Keep one row per canonical entity, but preserve the strongest
            # surface evidence and the strongest relation evidence.  Recompute
            # the combined score so an exact anchor that is also a relation
            # endpoint does not lose its relation contribution.
            existing["surface_score"] = max(existing["surface_score"],
                                            row["surface_score"])
            existing["seed_score"] = max(existing["seed_score"],
                                         row["seed_score"])
            existing["coverage"] = max(existing["coverage"], row["coverage"])
            existing["root_score"] = round(
                existing["surface_score"]
                + existing["seed_score"] * 0.6
                + existing["coverage"] * 0.08,
                4,
            )
            if row["source"] != "surface":
                existing["source"] = row["source"]
            return
        seen[key] = row
        rows.append(row)

    for anchor in anchors:
        # The anchor itself is always a candidate.  A known exact title should
        # not lose to a longer derivative title merely because the latter has
        # a high-scoring generic relation.
        add_row(anchor, anchor, 1.0, "anchor_exact")
        for surface in known_surfaces or []:
            score, source = _surface_candidate_score(anchor, surface)
            if score > 0:
                add_row(anchor, surface, score, source)

        seeds = relation_index.search_relations(question, limit=8,
                                                anchors=[anchor])
        for score, relation in seeds:
            for endpoint in (relation.subject_ref.name,
                             relation.object_ref.name):
                if not endpoint or not name_matches(anchor, endpoint):
                    continue
                exact = normalize_surface(endpoint) == normalize_surface(anchor)
                relation_score = score + (0.2 if exact else 0.0)
                add_row(anchor, endpoint, 0.0, "relation", relation_score)

    rows.sort(key=lambda row: (-row["root_score"], -row["seed_score"],
                               row["canonical"]))
    roots: list[str] = []
    for row in rows:
        canonical = row["canonical"]
        if canonical not in roots:
            roots.append(canonical)
        if len(roots) >= 3:
            break
    return roots, rows


def _comparison_plan(question: str, known_surfaces: list[str] | None,
                     max_steps: int) -> QueryPlan:
    comparison = comparison_plan(question, known_surfaces=known_surfaces)
    if comparison is None:
        return QueryPlan(question=question, status="skipped",
                         diagnostics={"reason": "no_comparison_candidate"})
    anchors, date_kind, operator = comparison
    if len(anchors) != 2:
        return QueryPlan(
            question=question,
            status="skipped",
            diagnostics={
                "reason": "candidate_count_not_two",
                "candidates": anchors,
            },
        )

    kind = bridge_kind(question)
    steps: list[PlanStep] = []
    value_steps: list[str] = []
    if kind:
        for index, candidate in enumerate(anchors):
            bridge_slot = f"$bridge{index}"
            value_slot = f"$value{index}"
            traverse_step = PlanStep(
                step_id=f"s{len(steps) + 1}",
                op="traverse",
                anchor=candidate,
                output_slot=bridge_slot,
                relation_intent=kind,
            )
            steps.append(traverse_step)
            lookup_step = PlanStep(
                step_id=f"s{len(steps) + 1}",
                op="lookup",
                anchor=bridge_slot,
                output_slot=value_slot,
                relation_intent=date_kind,
                target_type="date",
                depends_on=(traverse_step.step_id,),
            )
            steps.append(lookup_step)
            value_steps.append(lookup_step.step_id)
    else:
        for index, candidate in enumerate(anchors):
            lookup_step = PlanStep(
                step_id=f"s{len(steps) + 1}",
                op="lookup",
                anchor=candidate,
                output_slot=f"$value{index}",
                relation_intent=date_kind,
                target_type="date",
            )
            steps.append(lookup_step)
            value_steps.append(lookup_step.step_id)

    left_slot = "$value0"
    right_slot = "$value1"
    steps.append(PlanStep(
        step_id=f"s{len(steps) + 1}",
        op="compare",
        anchor=left_slot,
        output_slot="$winner",
        operator=operator,
        target_type=date_kind,
        inputs=(left_slot, right_slot),
        depends_on=tuple(value_steps),
        options=tuple(anchors),
    ))

    if len(steps) > max_steps:
        return QueryPlan(
            question=question,
            status="skipped",
            diagnostics={
                "reason": "plan_budget_exceeded",
                "steps": len(steps),
                "max_steps": max_steps,
            },
        )
    return QueryPlan(
        question=question,
        status="planned",
        shape="bridge_comparison" if kind else "direct_comparison",
        answer_type="entity",
        answer_role="winner",
        anchors=list(anchors),
        steps=steps,
        diagnostics={
            "shape": "bridge_comparison" if kind else "direct_comparison",
            "bridge_kind": kind,
            "date_kind": date_kind,
            "operator": operator,
            "step_count": len(steps),
            "planner": "comparison",
        },
    )


def _attribute_intent(question: str, answer_type: str) -> str | None:
    lowered = question.lower()
    if answer_type == "place":
        if re.search(r"\b(?:birth|born|birthplace)\b", lowered):
            return "born in"
        if re.search(r"\b(?:death|died|die|deathplace)\b", lowered):
            return "died in"
        if re.search(r"\b(?:study|studied|school|university)\b", lowered):
            return "studied at"
        if re.search(r"\b(?:work|worked|employ)\b", lowered):
            return "worked at"
        return "located in"
    if answer_type == "date":
        if re.search(r"\b(?:birth|born)\b", lowered):
            return "born on"
        if re.search(r"\b(?:death|died|die)\b", lowered):
            return "died on"
        return "date"
    if answer_type == "organization":
        if re.search(r"\b(?:study|studied|school|university)\b", lowered):
            return "studied at"
        if re.search(r"\b(?:work|worked|employ)\b", lowered):
            return "worked at"
        return "member of"
    if answer_type == "country":
        return "nationality"
    return None


def _augment_terminal_attribute(question: str, steps: list[PlanStep],
                                answer_type: str) -> list[PlanStep]:
    """Add the final attribute hop when a bridge path stopped at an entity.

    A movie -> director path is only half of "where did the director work".
    The graph may or may not expose the attribute edge; adding the lookup makes
    the intended slot explicit and lets the reader use the terminal entity's
    prose instead of guessing why that document was retrieved.
    """
    if not steps or answer_type not in {
            "place", "date", "country", "organization", "number", "count",
    }:
        return steps
    if steps[-1].target_type != "entity":
        return steps
    intent = _attribute_intent(question, answer_type)
    if not intent:
        return steps
    last = steps[-1]
    return [
        *steps,
        PlanStep(
            step_id=f"s{len(steps) + 1}",
            op="lookup",
            anchor=last.output_slot,
            output_slot="$attr",
            relation_intent=intent,
            target_type=answer_type,
            depends_on=(last.step_id,),
        ),
    ]


def _steps_from_paths(paths, answer_type: str) -> list[PlanStep]:
    steps: list[PlanStep] = []
    seen: dict[tuple[str, str, str], PlanStep] = {}
    for path_index, path in enumerate(paths, start=1):
        previous_slot: str | None = None
        previous_step_id: str | None = None
        for hop_index, hop in enumerate(path.hops, start=1):
            is_last = hop_index == len(path.hops)
            key = (normalize_surface(hop.from_name), hop.relation.id,
                   normalize_surface(hop.to_name or hop.to_value or ""))
            existing = seen.get(key)
            if existing is not None:
                # Reuse a shared path prefix, but keep the downstream dependency
                # on that existing step instead of on an unrelated path's tail.
                previous_slot = existing.output_slot
                previous_step_id = existing.step_id
                continue
            slot = f"$p{path_index}_v{hop_index}"
            anchor = previous_slot or path.start
            position = ordinal_position(hop.predicate)
            # Intermediate hops produce an entity; only the terminal hop is
            # allowed to inherit the final answer type.  Propagating the final
            # type to every step was what let "husband's birthplace" select a
            # birth-date edge and then call the plan closed.
            if is_last and hop.to_value is not None:
                target_type = answer_type if answer_type in {
                    "place", "date", "country", "organization", "number", "count",
                } else (hop.to_value_type or answer_type)
            elif is_last:
                # A bridge path that ends at an entity is not itself a typed
                # answer; the reader still sees the terminal entity's prose.
                target_type = hop.to_value_type or (
                    "entity" if answer_type in {
                        "place", "date", "country", "organization", "number",
                        "count",
                    } else answer_type
                )
            else:
                target_type = "entity"
            step = PlanStep(
                step_id=f"s{len(steps) + 1}",
                op=("ordinal" if position is not None
                    else "lookup" if hop.to_value is not None else "traverse"),
                anchor=anchor,
                output_slot=slot,
                relation_intent=hop.predicate,
                relation_id=hop.relation.id,
                target_type=target_type,
                depends_on=(previous_step_id,) if previous_step_id else (),
                position=position,
            )
            steps.append(step)
            seen[key] = step
            previous_slot = slot
            previous_step_id = step.step_id
    return steps


def build_query_plan(question: str,
                     known_surfaces: list[str] | None = None,
                     relation_index: RelationIndex | None = None,
                     entity_text: dict[str, str] | None = None,
                     max_steps: int = 8) -> QueryPlan:
    """Compile any question into a bounded typed plan.

    Comparison questions keep their deterministic two-way compiler.  All other
    questions get a relation-path plan over the open relation catalog, or an
    explicit lookup/scan fallback when no relation path is grounded.
    """
    comparison = _comparison_plan(question, known_surfaces, max_steps)
    if comparison.status == "planned":
        return comparison
    same_comparison = _same_comparison_plan(question, known_surfaces)
    if same_comparison is not None:
        return same_comparison
    kinship = _kinship_plan(question, known_surfaces)
    if kinship is not None:
        return kinship
    parent = _parent_plan(question, known_surfaces)
    if parent is not None:
        return parent

    matches = _surface_matches(question, known_surfaces)
    anchors = [surface for _start, _end, surface in matches][:6]
    answer_type = _answer_type(question)
    answer_role = _answer_role(question)
    roots, root_rows = _choose_roots(
        question, anchors, relation_index, known_surfaces=known_surfaces,
    )

    paths = []
    if relation_index is not None and roots:
        roots = roots[:3]
        answer_terms = content_terms(question) - content_terms(" ".join(roots))
        # Date questions and multi-root questions need less breadth; open
        # entity/attribute questions benefit from several terminal candidates.
        if answer_type == "date":
            per_root_paths = 3
            final_path_limit = 4
        elif len(roots) > 1:
            per_root_paths = 3
            final_path_limit = 5
        else:
            per_root_paths = 5
            final_path_limit = 5
        # Reserve search capacity for every root: a high-scoring generic
        # anchor (e.g. a city) must not crowd out the specific entity's path.
        candidates = []
        for root in roots:
            candidates.extend(find_paths(
                relation_index,
                [root],
                question,
                max_depth=3,
                beam=6,
                max_paths=per_root_paths,
                answer_terms=answer_terms,
                entity_text=entity_text,
                answer_type=answer_type,
            ))
        seen_paths: set[tuple[str, ...]] = set()
        paths = []
        for path in sorted(candidates, key=lambda item: -item.score):
            key = tuple(hop.relation.id for hop in path.hops)
            if key in seen_paths:
                continue
            seen_paths.add(key)
            paths.append(path)
            if len(paths) >= final_path_limit:
                break
    aggregate = bool(answer_type == "count" and roots
                     and relation_index is not None
                     and not _TEMPORAL_RE.search(question))
    temporal_count = bool(answer_type == "count"
                          and _TEMPORAL_RE.search(question))
    if temporal_count:
        # "How many ... by 1980" needs the full prose timeline, not a bounded
        # graph neighborhood.  Keep the root documents and let the reader count
        # from evidence instead of emitting a misleading partial aggregate.
        paths = []
        roots = roots[:3]
    if aggregate:
        # Count questions get a real aggregate step over the open relation
        # catalog: count distinct endpoints, or use an explicit numeric value
        # when the corpus states the count directly.
        steps = [PlanStep(
            step_id="s1",
            op="aggregate",
            anchor=roots[0],
            output_slot="$count",
            relation_intent=question,
            target_type="count",
        )]
        paths = []
        plan_anchors = roots[:1]
    else:
        steps = _steps_from_paths(paths, answer_type)
        steps = _augment_terminal_attribute(question, steps, answer_type)
        steps = steps[:max_steps]
        plan_anchors = roots or anchors[:3]

    if steps:
        if aggregate:
            shape = "aggregate"
        elif any(step.op == "ordinal" for step in steps):
            shape = "ordinal_path"
        else:
            shape = "relation_path" if any(path.hops for path in paths) \
                else "relation_lookup"
        status = "planned"
    elif roots:
        # No grounded path: keep all high-confidence surface anchors, not just
        # the single best root.  A question like "what role did X play in Y?"
        # often needs X's own passage even when Y's title scores higher.
        shape = "lookup"
        status = "planned"
        lookup_anchors = [
            row["canonical"] for row in root_rows
            if row["surface_score"] >= 0.55
        ][:3]
        if not lookup_anchors:
            lookup_anchors = [row["canonical"] for row in root_rows][:3]
        lookup_anchors = list(dict.fromkeys(lookup_anchors)) or roots[:1]
        plan_anchors = lookup_anchors
        steps = [
            PlanStep(
                step_id=f"s{index}",
                op="lookup",
                anchor=anchor,
                output_slot=f"$v{index}",
                relation_intent=question,
                target_type=answer_type,
            )
            for index, anchor in enumerate(lookup_anchors, start=1)
        ]
    else:
        shape = "scan"
        status = "planned"
        steps = [PlanStep(
            step_id="s1",
            op="scan",
            anchor="",
            output_slot="$scan",
            relation_intent=question,
            target_type=answer_type,
        )]

    diagnostics: dict[str, Any] = {
        "planner": "relation_catalog",
        "shape": shape,
        "root_policy": "top3_surface_relation",
        "anchor_rows": root_rows,
        "path_count": len(paths),
        "paths": [path.as_payload() for path in paths],
        "subquestions": [
            {
                "step_id": step.step_id,
                "anchor": step.anchor,
                "relation_intent": step.relation_intent,
                "output_slot": step.output_slot,
                "op": step.op,
            }
            for step in steps
        ],
        "aggregate": bool(_AGGREGATE_RE.search(question)),
        "list": bool(_LIST_RE.search(question)),
        "ordinal": ordinal_position(question),
        "answer_role": answer_role,
        "step_count": len(steps),
    }
    return QueryPlan(
        question=question,
        status=status,
        shape=shape,
        answer_type=answer_type,
        answer_role=answer_role,
        anchors=plan_anchors,
        steps=steps,
        diagnostics=diagnostics,
    )
