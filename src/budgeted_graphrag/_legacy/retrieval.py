"""Hybrid v3 retrieval: BM25 + dense + graph PPR."""
from __future__ import annotations

import logging
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .graph import EvidenceGraph
from .ids import normalize_surface
from .relation_match import RelationIndex
from .schema import (
    Chunk,
    Document,
    GraphHit,
    Mention,
    RelationAssertion,
    RetrievedEvidence,
)

log = logging.getLogger(__name__)


def tokenize(text: str) -> list[str]:
    """Small, dependency-free bilingual tokenizer for BM25."""
    text = text.lower()
    latin = re.findall(r"[a-z0-9]+", text)
    cjk = re.findall(r"[\u4e00-\u9fff]", text)
    return latin + cjk


def _normalize_score(score: float) -> float:
    if score <= 0:
        return 0.0
    return score / (1.0 + score)


class _BM25:
    """Small standard BM25 with positive Robertson/Sparck-Jones IDF.

    rank_bm25's BM25Plus adds a delta to every document, which makes scores for
    unrelated documents nearly identical on small corpora.  This implementation
    keeps absolute scores discriminative and avoids that baseline bias.
    """

    def __init__(self, documents: list[list[str]], k1: float = 1.5,
                 b: float = 0.75):
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.doc_len = [len(document) for document in documents]
        self.avgdl = sum(self.doc_len) / len(documents) if documents else 0.0
        self.df = Counter()
        for document in documents:
            self.df.update(set(document))
        self.n = len(documents)

    def get_scores(self, query: list[str]) -> list[float]:
        if not self.documents or self.avgdl <= 0:
            return [0.0] * len(self.documents)
        scores = [0.0] * len(self.documents)
        for term in query:
            df = self.df.get(term, 0)
            if df <= 0:
                continue
            idf = math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))
            for index, document in enumerate(self.documents):
                tf = document.count(term)
                if tf <= 0:
                    continue
                norm = self.k1 * (
                    1.0 - self.b + self.b * self.doc_len[index] / self.avgdl
                )
                scores[index] += idf * tf * (self.k1 + 1.0) / (tf + norm)
        return scores



@dataclass
class RetrievalDiagnostics:
    route: str
    bm25_hits: int = 0
    dense_hits: int = 0
    graph_hits: int = 0
    graph_seeds: int = 0
    channels: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class RetrievalResult:
    evidence: list[RetrievedEvidence]
    diagnostics: RetrievalDiagnostics


class V3Retriever:
    def __init__(self, index_dir: str | Path, embedder=None,
                 vector_store=None, *, graph_enabled=True):
        self.index_dir = Path(index_dir)
        self.documents = _read_models(self.index_dir / "documents.jsonl", Document)
        self.chunks = _read_models(self.index_dir / "chunks.jsonl", Chunk)
        self.mentions = _read_models(self.index_dir / "mentions.jsonl", Mention)
        self.relations = _read_models(self.index_dir / "relations.jsonl",
                                      RelationAssertion)
        self.graph = EvidenceGraph.load(self.index_dir / "graph")
        self.graph_enabled = graph_enabled
        self.embedder = embedder
        self.vector_store = vector_store
        self.document_by_id = {item.id: item for item in self.documents}
        self.chunk_by_id = {item.id: item for item in self.chunks}
        self.relation_by_id = {item.id: item for item in self.relations}
        self.relation_ids_by_chunk: dict[str, list[str]] = defaultdict(list)
        for relation in self.relations:
            self.relation_ids_by_chunk[relation.evidence.chunk_id].append(relation.id)
        self._build_plan_surfaces()
        self._bm25 = _BM25([tokenize(chunk.text) for chunk in self.chunks]) \
            if self.chunks else None

    def _build_plan_surfaces(self) -> None:
        """Build the deterministic surface index used by the planner.

        Document titles are canonical; a mention surface becomes an alias only
        when it points to exactly one document.  Ambiguous aliases stay out,
        matching the bridge layer's refusal to guess.
        """
        aliases: dict[str, str] = {}
        for document in self.documents:
            aliases[normalize_surface(document.title)] = document.title
        mention_docs: dict[str, set[str]] = defaultdict(set)
        mention_surfaces: dict[str, str] = {}
        for mention in self.mentions:
            chunk = self.chunk_by_id.get(mention.chunk_id)
            if chunk is None:
                continue
            document = self.document_by_id.get(chunk.document_id)
            if document is None:
                continue
            key = normalize_surface(mention.surface)
            mention_docs[key].add(document.title)
            mention_surfaces.setdefault(key, mention.surface.strip())
        for surface, titles in mention_docs.items():
            if len(titles) == 1:
                aliases.setdefault(surface, next(iter(titles)))
        self.surface_aliases = aliases
        titles = {document.title for document in self.documents}
        surfaces = set(titles)
        surfaces.update(
            mention.surface for mention in self.mentions
            if len(mention.surface.strip()) >= 2
        )
        self.surface_names = sorted(
            surfaces, key=lambda value: (-len(normalize_surface(value)), value)
        )

        def _looks_named(value: str) -> bool:
            words = value.split()
            if not words:
                return False
            if len(words) == 1:
                return (words[0][:1].isupper()
                        and words[0].lower() not in {
                            "the", "a", "an", "this", "that", "who", "what",
                        })
            # Generic spans such as "High school" or "The team" only capitalize
            # the first word; real multi-word names capitalize a later token.
            return any(word[:1].isupper() for word in words[1:])

        # Planner surfaces are stricter than retrieval surfaces: titles plus
        # named aliases.  Ambiguous aliases stay candidates rather than being
        # silently collapsed; free-form spans such as "the place of birth" are
        # useful for graph edges but should not become query-plan roots.
        named_aliases = {
            mention_surfaces[key].strip()
            for key in mention_docs
            if key in mention_surfaces
            and _looks_named(mention_surfaces[key])
        }
        self.plan_surfaces = sorted(
            set(titles) | named_aliases,
            key=lambda value: (-len(normalize_surface(value)), value),
        )
        text_by_document: dict[str, list[str]] = defaultdict(list)
        for chunk in self.chunks:
            text_by_document[chunk.document_id].append(chunk.text)
        self.entity_text = {
            document.title: " ".join(text_by_document.get(document.id, []))
            for document in self.documents
        }
        self.relation_index = RelationIndex(
            self.relations, aliases=self.surface_aliases,
        )

    # ------------------------------------------------------------------
    def retrieve(self, question: str, top_k: int = 8) -> RetrievalResult:
        route = route_question(question)
        diagnostics = RetrievalDiagnostics(route=route)
        channel_rank: dict[str, list[str]] = defaultdict(list)
        channel_seen: dict[str, set[str]] = defaultdict(set)

        def add_rank(channel: str, chunk_id: str) -> None:
            if chunk_id in channel_seen[channel]:
                return
            channel_seen[channel].add(chunk_id)
            channel_rank[channel].append(chunk_id)

        bm25_hits = self._bm25_hits(question, top_k=max(12, top_k * 2))
        diagnostics.bm25_hits = len(bm25_hits)
        for chunk, _score in bm25_hits:
            add_rank("bm25", chunk.id)

        dense_hits: list[tuple[Chunk, float]] = []
        if self.embedder is not None and self.vector_store is not None:
            dense_hits = self._dense_hits(question, top_k=max(12, top_k * 2))
            diagnostics.dense_hits = len(dense_hits)
            for chunk, _score in dense_hits:
                add_rank("dense", chunk.id)
        else:
            diagnostics.notes.append("dense_disabled")

        seeds = self.graph.text_seeds(question) if self.graph_enabled else {}
        if self.graph_enabled and not seeds:
            for chunk, _score in bm25_hits[:5]:
                seeds[chunk.document_id] = 0.5
        diagnostics.graph_seeds = len(seeds)
        graph_hits: list[GraphHit] = []
        if seeds:
            graph_hits = self.graph.ppr_hits(seeds, top_k=max(16, top_k * 3))
            diagnostics.graph_hits = len(graph_hits)
            for hit in graph_hits:
                chunk_id = hit.chunk_id
                if chunk_id is None and hit.node_type == "document":
                    chunk_id = self._best_chunk_for_document(hit.node_id, bm25_hits)
                if chunk_id is not None:
                    add_rank("graph", chunk_id)

        channel_weights = {"bm25": 1.0, "dense": 1.0, "graph": 2.0}
        fused_scores: dict[str, float] = defaultdict(float)
        for channel, chunk_ids in channel_rank.items():
            weight = channel_weights[channel]
            for rank, chunk_id in enumerate(chunk_ids):
                fused_scores[chunk_id] += weight / (60.0 + rank + 1.0)

        fused: list[RetrievedEvidence] = []
        for chunk_id, score in fused_scores.items():
            chunk = self.chunk_by_id.get(chunk_id)
            if chunk is None:
                continue
            document = self.document_by_id.get(chunk.document_id)
            fused.append(RetrievedEvidence(
                evidence_id=f"evidence:{chunk.id}",
                document_id=chunk.document_id,
                chunk_id=chunk.id,
                title=document.title if document else None,
                text=chunk.text,
                score=round(float(score), 6),
                channels=[name for name in ("bm25", "dense", "graph")
                          if chunk_id in channel_seen[name]],
                relation_ids=sorted(self.relation_ids_by_chunk.get(chunk.id, [])),
            ))

        fused.sort(key=lambda item: (-item.score, item.chunk_id))
        diagnostics.channels = sorted(channel_rank)
        return RetrievalResult(evidence=fused[:top_k], diagnostics=diagnostics)

    # ------------------------------------------------------------------
    def _bm25_hits(self, question: str, top_k: int) -> list[tuple[Chunk, float]]:
        if self._bm25 is None:
            return []
        query = tokenize(question)
        if not query:
            return []
        scores = self._bm25.get_scores(query)
        order = sorted(range(len(self.chunks)), key=lambda index: -scores[index])
        return [(self.chunks[index], float(scores[index]))
                for index in order[:top_k] if scores[index] > 0]

    def _dense_hits(self, question: str, top_k: int) -> list[tuple[Chunk, float]]:
        try:
            vector = self.embedder.embed_query(question)
            hits = self.vector_store.search("chunks", vector, top_k=top_k)
        except Exception as exc:  # noqa: BLE001
            log.warning("v3_dense_search_failed err=%s", type(exc).__name__)
            return []
        result: list[tuple[Chunk, float]] = []
        for hit in hits:
            chunk = self.chunk_by_id.get(hit.hit_id)
            if chunk is not None:
                result.append((chunk, float(hit.score)))
        return result

    def _best_chunk_for_document(self, document_id: str,
                                 bm25_hits: list[tuple[Chunk, float]]) -> str | None:
        for chunk, _score in bm25_hits:
            if chunk.document_id == document_id:
                return chunk.id
        for chunk in self.chunks:
            if chunk.document_id == document_id:
                return chunk.id
        return None


def route_question(question: str) -> str:
    """Cheap query router; it never changes retrieval, only diagnostics."""
    lowered = normalize_surface(question)
    multi_hop = ("both", "compare", "difference", "same", "which", "list",
                 "分别", "共同", "相同", "哪些", "列出", "比较")
    relation = ("who", "whom", "whose", "father", "mother", "parent", "born",
                "country", "nationality", "performer", "director", "author",
                "spouse", "child", "哪", "谁", "父", "母", "国籍", "出生")
    if any(keyword in lowered for keyword in multi_hop):
        return "multi_hop"
    if any(keyword in lowered for keyword in relation):
        return "relation"
    return "general"


def _read_models(path: Path, model):
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                records.append(model.model_validate_json(text))
    return records


def load_retriever(index_dir: str | Path, *, graph_enabled=True) -> V3Retriever:
    return V3Retriever(index_dir, graph_enabled=graph_enabled)
