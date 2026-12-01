"""v3 general GraphRAG data model.

The core unit is a document/chunk anchored relation assertion, not a canonical
entity cluster.  Relations keep their raw predicate and may optionally carry a
normalized predicate; this is what makes open text and typed queries coexist.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EvidenceSpan(StrictModel):
    chunk_id: str
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    quote: str = Field(min_length=1)

    @model_validator(mode="after")
    def _span_order(self) -> "EvidenceSpan":
        if self.end < self.start:
            raise ValueError("evidence end < start")
        return self


class Document(StrictModel):
    id: str
    title: str
    source_uri: str
    content_hash: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(StrictModel):
    id: str
    document_id: str
    text: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    order: int = Field(ge=0)
    heading_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _span_order(self) -> "Chunk":
        if self.end < self.start:
            raise ValueError("chunk end < start")
        return self


class Mention(StrictModel):
    id: str
    chunk_id: str
    surface: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    entity_id: str | None = None
    entity_type: str | None = None
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _span_order(self) -> "Mention":
        if self.end < self.start:
            raise ValueError("mention end < start")
        return self


class Entity(StrictModel):
    """Optional cross-document identity.

    Page-anchored corpora may leave this unused.  v3 never merges entities by
    vector similarity; aliases and external ids are explicit.
    """

    id: str
    canonical_name: str
    aliases: list[str] = Field(default_factory=list)
    entity_type: str | None = None
    external_ids: dict[str, str] = Field(default_factory=dict)
    description: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SubjectRef(StrictModel):
    kind: Literal["mention", "entity", "document"]
    id: str
    name: str | None = None


class ObjectRef(StrictModel):
    kind: Literal["mention", "entity", "value"]
    id: str | None = None
    name: str | None = None
    value: str | None = None
    value_type: Literal["date", "number", "text", "country"] | None = None

    @model_validator(mode="after")
    def _required_fields(self) -> "ObjectRef":
        if self.kind in {"mention", "entity"} and not (self.id or self.name):
            raise ValueError(f"{self.kind} object requires id or name")
        if self.kind == "value" and (self.value is None or not self.value_type):
            raise ValueError("value object requires value and value_type")
        return self


RelationStatus = Literal["typed", "open", "quarantine"]


class RelationAssertion(StrictModel):
    id: str
    subject_ref: SubjectRef
    predicate_raw: str = Field(min_length=1)
    predicate_norm: str | None = None
    object_ref: ObjectRef
    qualifiers: dict[str, str] = Field(default_factory=dict)
    evidence: EvidenceSpan
    status: RelationStatus = "open"
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    extractor_version: str = "open-ie-v1"

    @model_validator(mode="after")
    def _typed_requires_norm(self) -> "RelationAssertion":
        if self.status == "typed" and not self.predicate_norm:
            raise ValueError("typed relation requires predicate_norm")
        return self


class RejectedRelation(StrictModel):
    chunk_id: str
    index: int = Field(ge=0)
    reason: str
    detail: str | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


class RelationExtractionStats(StrictModel):
    chunks: int = 0
    relations: int = 0
    rejected: int = 0
    llm_calls: int = 0
    llm_failures: int = 0
    cache_hits: int = 0


class RelationExtractionResult(StrictModel):
    relations: list[RelationAssertion] = Field(default_factory=list)
    rejected: list[RejectedRelation] = Field(default_factory=list)
    stats: RelationExtractionStats = Field(default_factory=RelationExtractionStats)


class ValidationIssue(StrictModel):
    check: str
    detail: str
    ids: list[str] = Field(default_factory=list)


class ValidationReport(StrictModel):
    passed: bool
    issues: list[ValidationIssue] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)


class BuildManifest(StrictModel):
    version: str = "v3-general"
    build_time: str
    documents: int = 0
    chunks: int = 0
    mentions: int = 0
    entities: int = 0
    relations: int = 0
    typed_relations: int = 0
    open_relations: int = 0
    quarantine_relations: int = 0
    rejected_relations: int = 0
    relation_extraction: RelationExtractionStats = Field(
        default_factory=RelationExtractionStats
    )
    validation: ValidationReport
    input_hashes: dict[str, str] = Field(default_factory=dict)
    config: dict[str, Any] = Field(default_factory=dict)


GraphNodeType = Literal[
    "document", "chunk", "mention", "entity", "relation", "value"
]


class GraphHit(StrictModel):
    node_id: str
    node_type: GraphNodeType
    score: float
    document_id: str | None = None
    chunk_id: str | None = None
    relation_id: str | None = None
    title: str | None = None
    quote: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedEvidence(StrictModel):
    evidence_id: str
    document_id: str
    chunk_id: str
    title: str | None = None
    text: str
    score: float = 0.0
    channels: list[str] = Field(default_factory=list)
    relation_ids: list[str] = Field(default_factory=list)


ValueType = Literal["date", "number", "text", "country"]


class NormalizedValue(StrictModel):
    """A typed literal attached to an evidence card.

    ``earliest`` / ``latest`` are ISO dates and intentionally form an interval:
    "24 July 1955" is a day, "1955" is a year, and "before 953" is an open
    interval.  A comparison may only answer when the intervals are disjoint.
    """

    raw: str
    value_type: ValueType
    earliest: str | None = None
    latest: str | None = None
    precision: Literal["day", "month", "year", "range", "unknown"] = "unknown"
    numeric: float | None = None


class EvidenceCard(StrictModel):
    """A compact, citation-addressable evidence unit for the reader."""

    card_id: str
    evidence_id: str
    document_id: str
    chunk_id: str
    title: str | None = None
    kind: Literal["passage", "relation"]
    quote: str = Field(min_length=1)
    relation_id: str | None = None
    subject: str | None = None
    predicate_raw: str | None = None
    predicate_norm: str | None = None
    object: str | None = None
    value_type: ValueType | None = None
    normalized_value: NormalizedValue | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    channels: list[str] = Field(default_factory=list)


class Claim(StrictModel):
    claim_id: str
    text: str = Field(min_length=1)
    evidence_ids: list[str] = Field(default_factory=list)
    importance: Literal["critical", "supporting"] = "critical"


class ClaimVerification(StrictModel):
    claim_id: str
    text: str
    status: Literal["supported", "unsupported", "contradicted", "insufficient"]
    evidence_ids: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    support_score: float = Field(default=0.0, ge=0.0, le=1.0)
    importance: Literal["critical", "supporting"] = "critical"


class Citation(StrictModel):
    evidence_id: str
    document_id: str
    chunk_id: str
    quote: str = Field(min_length=1)
    relation_id: str | None = None


class AnswerVerification(StrictModel):
    passed: bool
    issues: list[str] = Field(default_factory=list)
    claims: list[ClaimVerification] = Field(default_factory=list)
    answer_claim_id: str | None = None


class V3Answer(StrictModel):
    question: str
    status: Literal["answered", "insufficient"]
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    evidence_cards: list[EvidenceCard] = Field(default_factory=list)
    verification: AnswerVerification = Field(
        default_factory=lambda: AnswerVerification(passed=False)
    )
    diagnostics: dict[str, Any] = Field(default_factory=dict)
