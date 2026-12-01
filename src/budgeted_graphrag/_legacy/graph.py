"""v3 heterogeneous evidence graph and Personalized PageRank.

The graph is document/chunk anchored.  Relation nodes connect a subject and an
object to their evidence chunk, so a query seed can reach multi-hop evidence
without requiring a fixed predicate path.  Typed and open relations share the
graph; only typed relations are eligible for typed slot coverage.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from .ids import normalize_surface, value_node_id
from .schema import Chunk, Document, GraphHit, RelationAssertion

GRAPH_VERSION = "v3-general-graph"


@dataclass
class GraphNode:
    id: str
    node_type: str
    label: str
    document_id: str | None = None
    chunk_id: str | None = None
    relation_id: str | None = None
    quote: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphEdge:
    source: str
    target: str
    edge_type: str
    weight: float


def _digest(value: str, length: int = 16) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def _object_label(relation: RelationAssertion) -> str:
    obj = relation.object_ref
    if obj.kind == "value":
        return f"{obj.value_type}:{obj.value}"
    return obj.name or obj.id or obj.kind


def _relation_weight(relation: RelationAssertion, base: float) -> float:
    if relation.status == "typed":
        return base
    if relation.status == "open":
        return base * 0.7
    return 0.0


def _title_keys(title: str) -> set[str]:
    """Exact-title alias keys, including a trailing disambiguation suffix."""
    keys = {normalize_surface(title)}
    stripped = re.sub(r"\s*\([^)]*\)\s*$", "", title or "")
    if stripped:
        keys.add(normalize_surface(stripped))
    return {key for key in keys if key}


class EvidenceGraph:
    def __init__(self, nodes: list[GraphNode], edges: list[GraphEdge],
                 adjacency: sparse.csr_matrix | None = None):
        self.nodes = list(nodes)
        self.edges = list(edges)
        self.node_index = {node.id: index for index, node in enumerate(self.nodes)}
        if len(self.node_index) != len(self.nodes):
            raise ValueError("duplicate graph node id")
        self.adjacency = adjacency if adjacency is not None else self._build_adjacency()
        if self.adjacency.shape != (len(self.nodes), len(self.nodes)):
            raise ValueError("adjacency shape does not match node count")
        degree = np.asarray(self.adjacency.sum(axis=1)).ravel()
        inv_degree = np.where(degree > 0, 1.0 / np.maximum(degree, 1e-12), 0.0)
        self._transition = self.adjacency.multiply(inv_degree[:, None]).tocsr()
        self._degree = degree

    @classmethod
    def from_index(cls, index_dir: str | Path) -> "EvidenceGraph":
        root = Path(index_dir)
        documents = _read_jsonl(root / "documents.jsonl", Document)
        chunks = _read_jsonl(root / "chunks.jsonl", Chunk)
        relations = _read_jsonl(root / "relations.jsonl", RelationAssertion)
        return cls.from_records(documents, chunks, relations)

    @classmethod
    def from_records(cls, documents: list[Document], chunks: list[Chunk],
                     relations: list[RelationAssertion]) -> "EvidenceGraph":
        nodes: dict[str, GraphNode] = {}
        edges: list[GraphEdge] = []
        seen_edges: set[tuple[str, str, str]] = set()
        chunk_by_id = {chunk.id: chunk for chunk in chunks}

        def add_node(node: GraphNode) -> None:
            nodes.setdefault(node.id, node)

        def add_edge(source: str, target: str, edge_type: str,
                     weight: float) -> None:
            if weight <= 0 or source not in nodes or target not in nodes:
                return
            if source == target:
                return
            key = (min(source, target), max(source, target), edge_type)
            if key in seen_edges:
                return
            seen_edges.add(key)
            edges.append(GraphEdge(source=source, target=target,
                                   edge_type=edge_type, weight=float(weight)))

        for document in documents:
            add_node(GraphNode(
                id=document.id,
                node_type="document",
                label=document.title,
                document_id=document.id,
                metadata={
                    "title": document.title,
                    "source_uri": document.source_uri,
                    "content_hash": document.content_hash,
                },
            ))
        for chunk in chunks:
            add_node(GraphNode(
                id=chunk.id,
                node_type="chunk",
                label=chunk.text[:160],
                document_id=chunk.document_id,
                chunk_id=chunk.id,
                quote=chunk.text,
                metadata={
                    "order": chunk.order,
                    "heading_path": chunk.heading_path,
                },
            ))
        for chunk in chunks:
            add_edge(chunk.document_id, chunk.id, "contains", 0.5)

        for relation in relations:
            if relation.status == "quarantine":
                continue
            chunk = chunk_by_id.get(relation.evidence.chunk_id)
            document_id = chunk.document_id if chunk else None
            add_node(GraphNode(
                id=relation.id,
                node_type="relation",
                label=f"{relation.predicate_raw} -> {_object_label(relation)}",
                document_id=document_id,
                chunk_id=relation.evidence.chunk_id,
                relation_id=relation.id,
                quote=relation.evidence.quote,
                metadata={
                    "predicate_raw": relation.predicate_raw,
                    "predicate_norm": relation.predicate_norm,
                    "status": relation.status,
                    "confidence": relation.confidence,
                    "object_kind": relation.object_ref.kind,
                },
            ))
            add_edge(relation.id, relation.evidence.chunk_id,
                     "relation_evidence", 1.0)

            subject = relation.subject_ref
            subject_weight = _relation_weight(relation, 0.9)
            if subject.kind == "mention":
                add_node(GraphNode(
                    id=subject.id,
                    node_type="mention",
                    label=subject.name or subject.id,
                    document_id=document_id,
                    chunk_id=relation.evidence.chunk_id,
                    metadata={"role": "subject"},
                ))
                add_edge(relation.id, subject.id, "relation_subject", subject_weight)
                add_edge(relation.evidence.chunk_id, subject.id, "mentions", 0.6)
            elif subject.kind == "document":
                add_edge(relation.id, subject.id, "relation_subject", subject_weight)

            obj = relation.object_ref
            object_weight = _relation_weight(relation, 0.9)
            if obj.kind == "mention":
                add_node(GraphNode(
                    id=obj.id,
                    node_type="mention",
                    label=obj.name or obj.id,
                    document_id=document_id,
                    chunk_id=relation.evidence.chunk_id,
                    metadata={"role": "object"},
                ))
                add_edge(relation.id, obj.id, "relation_object", object_weight)
                add_edge(relation.evidence.chunk_id, obj.id, "mentions", 0.6)
            elif obj.kind == "entity":
                if obj.id:
                    add_node(GraphNode(
                        id=obj.id,
                        node_type="entity",
                        label=obj.name or obj.id,
                        metadata={"role": "object"},
                    ))
                    add_edge(relation.id, obj.id, "relation_object", object_weight)
            elif obj.kind == "value" and obj.value_type and obj.value:
                node_id = value_node_id(obj.value_type, obj.value)
                add_node(GraphNode(
                    id=node_id,
                    node_type="value",
                    label=obj.value,
                    document_id=document_id,
                    chunk_id=relation.evidence.chunk_id,
                    metadata={"value_type": obj.value_type, "value": obj.value},
                ))
                add_edge(relation.id, node_id, "relation_object", object_weight * 0.8)

        # Exact-title alias bridge: a chunk-local mention whose surface equals a
        # document title links to that document.  This is deliberately not
        # global vector ER: it only uses exact normalized aliases, and it gives
        # multi-hop queries a path from a film/entity page to the director page.
        title_documents: dict[str, str] = {}
        for document in documents:
            for key in _title_keys(document.title):
                title_documents.setdefault(key, document.id)
        for node in list(nodes.values()):
            if node.node_type != "mention" or not node.label:
                continue
            target = title_documents.get(normalize_surface(node.label))
            if target and target != node.document_id:
                add_edge(node.id, target, "same_entity", 0.8)

        # Consecutive chunks of the same document get a low-weight context edge.
        by_document: dict[str, list[Chunk]] = defaultdict(list)
        for chunk in chunks:
            by_document[chunk.document_id].append(chunk)
        for items in by_document.values():
            items.sort(key=lambda item: (item.order, item.id))
            for left, right in zip(items, items[1:]):
                add_edge(left.id, right.id, "same_document", 0.15)

        return cls(list(nodes.values()), edges)

    def _build_adjacency(self) -> sparse.csr_matrix:
        rows: list[int] = []
        cols: list[int] = []
        values: list[float] = []
        for edge in self.edges:
            source = self.node_index.get(edge.source)
            target = self.node_index.get(edge.target)
            if source is None or target is None:
                continue
            rows.extend([source, target])
            cols.extend([target, source])
            values.extend([edge.weight, edge.weight])
        matrix = sparse.coo_matrix(
            (values, (rows, cols)), shape=(len(self.nodes), len(self.nodes))
        ).tocsr()
        matrix.sum_duplicates()
        return matrix

    def save(self, out_dir: str | Path) -> dict[str, Any]:
        root = Path(out_dir)
        root.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(root / "graph.npz", self.adjacency)
        _write_jsonl(root / "graph_nodes.jsonl", [
            {
                "id": node.id,
                "node_type": node.node_type,
                "label": node.label,
                "document_id": node.document_id,
                "chunk_id": node.chunk_id,
                "relation_id": node.relation_id,
                "quote": node.quote,
                "metadata": node.metadata,
            }
            for node in self.nodes
        ])
        _write_jsonl(root / "graph_edges.jsonl", [
            {
                "source": edge.source,
                "target": edge.target,
                "edge_type": edge.edge_type,
                "weight": edge.weight,
            }
            for edge in self.edges
        ])
        meta = {"version": GRAPH_VERSION, **self.stats()}
        _write_json(root / "graph_meta.json", meta)
        return meta

    @classmethod
    def load(cls, graph_dir: str | Path) -> "EvidenceGraph":
        root = Path(graph_dir)
        nodes = [GraphNode(**record)
                 for record in _read_jsonl(root / "graph_nodes.jsonl")]
        edges = [GraphEdge(**record)
                 for record in _read_jsonl(root / "graph_edges.jsonl")]
        adjacency = sparse.load_npz(root / "graph.npz")
        return cls(nodes, edges, adjacency=adjacency)

    def stats(self) -> dict[str, Any]:
        node_types = Counter(node.node_type for node in self.nodes)
        edge_types = Counter(edge.edge_type for edge in self.edges)
        components = connected_components(self.adjacency, directed=False,
                                          return_labels=False)
        degree = np.asarray(self.adjacency.sum(axis=1)).ravel()
        relation_status = Counter(
            node.metadata.get("status")
            for node in self.nodes if node.node_type == "relation"
        )
        return {
            "nodes": len(self.nodes),
            "edges": len(self.edges),
            "by_node_type": dict(sorted(node_types.items())),
            "by_edge_type": dict(sorted(edge_types.items())),
            "relation_status": dict(sorted(relation_status.items())),
            "components": int(components),
            "max_degree": int(degree.max()) if len(degree) else 0,
            "avg_degree": round(float(degree.mean()), 3) if len(degree) else 0.0,
        }

    def seed_weights(self, surfaces: Iterable[str],
                     weight: float = 1.0) -> dict[str, float]:
        normalized = {
            normalize_surface(surface): weight
            for surface in surfaces if normalize_surface(surface)
        }
        seeds: dict[str, float] = {}
        for node in self.nodes:
            if node.node_type not in {"document", "mention", "entity"}:
                continue
            keys = {normalize_surface(node.label)}
            keys.update(normalize_surface(alias)
                        for alias in node.metadata.get("aliases", []))
            matched = [normalized[key] for key in keys if key in normalized]
            if matched:
                seeds[node.id] = max(matched)
        return seeds

    def text_seeds(self, text: str, min_chars: int = 3) -> dict[str, float]:
        text_folded = normalize_surface(text)
        candidates = []
        for node in self.nodes:
            if node.node_type not in {"document", "mention", "entity"}:
                continue
            best = None
            for surface in [node.label, *node.metadata.get("aliases", [])]:
                normalized = normalize_surface(surface)
                if len(normalized) < min_chars:
                    continue
                start = text_folded.find(normalized)
                if start < 0:
                    continue
                end = start + len(normalized)
                if best is None or len(normalized) > best[0]:
                    best = (len(normalized), start, end, normalized)
            if best:
                candidates.append((node.id, *best))
        if not candidates:
            return {}

        # Keep maximal, non-overlapping spans.  "Juan Carlos" is dropped when
        # the question contains the longer "Juan Carlos Gumucio", while two
        # different film titles in one question are both retained.
        candidates.sort(key=lambda item: (-item[1], item[2], item[0]))
        kept = []
        for candidate in candidates:
            _node_id, length, start, end, surface = candidate
            if any(start >= other[2] and end <= other[3]
                   or surface in other[4] for other in kept):
                continue
            kept.append(candidate)
        longest = max(item[1] for item in kept)
        return {
            node_id: max(0.5, length / longest)
            for node_id, length, _start, _end, _surface in kept
        }

    def personalized_pagerank(self, seeds: dict[str, float],
                              alpha: float = 0.85, max_iter: int = 100,
                              tol: float = 1e-9) -> np.ndarray:
        vector = np.zeros(len(self.nodes), dtype=np.float64)
        for node_id, weight in seeds.items():
            index = self.node_index.get(node_id)
            if index is not None and weight > 0:
                vector[index] = float(weight)
        total = float(vector.sum())
        if total <= 0:
            return vector
        vector /= total
        dangling = self._degree <= 0
        rank = vector.copy()
        for _ in range(max(1, max_iter)):
            dangling_mass = float(rank[dangling].sum())
            next_rank = alpha * (self._transition.T @ rank)
            if dangling_mass:
                next_rank += alpha * dangling_mass * vector
            next_rank += (1.0 - alpha) * vector
            if np.abs(next_rank - rank).sum() < tol:
                rank = next_rank
                break
            rank = next_rank
        return rank

    def ppr_hits(self, seeds: dict[str, float], top_k: int = 20,
                 alpha: float = 0.85, max_per_document: int = 4,
                 exclude_seeds: bool = True,
                 allowed_types: set[str] | None = None) -> list[GraphHit]:
        allowed = allowed_types or {"document", "chunk", "relation", "mention"}
        rank = self.personalized_pagerank(seeds, alpha=alpha)
        if not len(rank):
            return []
        order = np.argsort(-rank)
        hits: list[GraphHit] = []
        per_document: Counter[str] = Counter()
        for index in order:
            score = float(rank[int(index)])
            if score <= 0:
                break
            node = self.nodes[int(index)]
            if node.node_type not in allowed:
                continue
            if exclude_seeds and node.id in seeds:
                continue
            document_key = node.document_id or node.id
            if node.node_type in {"chunk", "relation"}:
                if per_document[document_key] >= max_per_document:
                    continue
                per_document[document_key] += 1
            hits.append(GraphHit(
                node_id=node.id,
                node_type=node.node_type,
                score=score,
                document_id=node.document_id,
                chunk_id=node.chunk_id,
                relation_id=node.relation_id,
                title=node.label if node.node_type == "document" else None,
                quote=node.quote,
                metadata={"label": node.label, **node.metadata},
            ))
            if len(hits) >= top_k:
                break
        return hits


def _read_jsonl(path: Path, model=None) -> list[Any]:
    records: list[Any] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            payload = json.loads(text)
            records.append(model.model_validate(payload) if model else payload)
    return records


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")))
            handle.write("\n")
    temporary.replace(path)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                                    sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)
