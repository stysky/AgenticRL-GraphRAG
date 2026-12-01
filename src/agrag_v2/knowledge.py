"""Case-scoped, immutable knowledge capabilities."""
from collections import defaultdict
from dataclasses import dataclass
from time import perf_counter
from types import MappingProxyType
from typing import Mapping

from .contracts import GRAPH_BYTES, GRAPH_RECORDS, VISIBLE, digest, index, require, strict_json
from .data import load_content, occurrence, read_manifest, validate_graph_record
from .platform import rows, safe_child, verify_file


@dataclass(frozen=True)
class CaseTask:
    case_id: str
    question: str
    snapshot_id: str
    visibility_digest: str


@dataclass(frozen=True)
class Occurrence:
    occurrence_id: str
    case_id: str
    paragraph_id: str
    source_idx: int
    ordinal: int
    legacy_evidence_id: str

    @property
    def ref(self):
        return f"E{self.ordinal:03d}"


@dataclass(frozen=True)
class CaseView:
    task: CaseTask
    occurrences: tuple[Occurrence, ...]
    paragraphs: Mapping
    vectors: Mapping
    graph: tuple[Mapping, ...]
    graph_records: int
    graph_bytes: int
    graph_status: str
    encoder_signature: str


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(map(_freeze, value))
    return value


class KnowledgeStore:
    def _validate_family(self, family_id, row, tasks):
        cases = row["case_ids"]
        require(isinstance(cases, list) and len(cases) == 2 and len(set(cases)) == 2
                and row["split"] in {"train", "dev"}
                and self.manifest["scope"] in {row["split"], "synthetic"}, "Invalid Family")

    def _occurrence_ordinal(self, position, source_idx):
        return position

    def __init__(self, manifest_path):
        start = perf_counter()
        self.manifest = read_manifest(manifest_path)
        root = manifest_path.parent
        self._source_root = root
        self.snapshot_id = self.manifest["snapshot_id"]
        tasks = index(rows(root / "tasks.jsonl"), "case_id")
        families = index(rows(root / "families.jsonl"), "family_id")
        members = {}
        for family_id, row in families.items():
            self._validate_family(family_id, row, tasks)
            cases = row["case_ids"]
            for case in cases:
                require(case in tasks and case not in members, "Invalid Family coverage")
                members[case] = family_id
        require(members.keys() == tasks.keys(), "Incomplete Family coverage")
        self.families = MappingProxyType(members)
        corpus, vectors = load_content(root)
        visibility = {case: [] for case in tasks}
        seen_ids = index(rows(root / "visibility.jsonl"), "occurrence_id")
        for row in seen_ids.values():
            require(row["case_id"] in visibility and row["paragraph_id"] in corpus
                    and type(row["source_idx"]) is int and row["source_idx"] >= 0
                    and type(row["ordinal"]) is int and row["ordinal"] >= 1, "Invalid occurrence")
            visibility[row["case_id"]].append(row)
        require({r["paragraph_id"] for r in seen_ids.values()} == corpus.keys(), "Invalid corpus coverage")
        graph_index = index((r for r in rows(root / "provenance-map.jsonl") if r["kind"] == "graph_index"),
                            "paragraph_id")
        require(graph_index.keys() <= corpus.keys() and all(
            type(r[k]) is int and r[k] > 0 for r in graph_index.values() for k in ("records", "bytes")),
            "Invalid graph index")
        self._case_data = {}
        needed_graph = set()
        for case, entries in visibility.items():
            entries.sort(key=lambda r: r["source_idx"])
            split = self.manifest["dataset_split_version"]
            require(len(entries) <= VISIBLE and len({r["source_idx"] for r in entries}) == len(entries),
                    "Case source_idx duplicates or visible occurrence limit exceeded")
            for position, r in enumerate(entries, 1):
                ordinal = self._occurrence_ordinal(position, r["source_idx"])
                expected = occurrence(split, case, r["source_idx"], r["paragraph_id"], ordinal, r["legacy_evidence_id"])
                require(r == expected, "Occurrence identity mismatch")
            task = tasks[case]
            require(isinstance(task["question"], str) and task["question"].strip(), "Missing question")
            vd = digest(entries)
            require(task["visibility_digest"] == vd, "Visibility digest mismatch")
            allowed = {r["paragraph_id"] for r in entries}
            metadata = [graph_index[p] for p in allowed if p in graph_index]
            records = sum(x["records"] for x in metadata)
            size = sum(x["bytes"] for x in metadata)
            if records <= GRAPH_RECORDS and size <= GRAPH_BYTES:
                needed_graph.update(allowed)
            self._case_data[case] = (CaseTask(case, task["question"], self.snapshot_id, vd),
                                     tuple(Occurrence(**r) for r in entries), allowed, records, size)
        # Validate source records during admission. Ranking reads pre-admitted records only
        # after checking the complete per-Case record and byte totals.
        graph = defaultdict(list)
        actual_graph_index = defaultdict(lambda: {"records": 0, "bytes": 0})
        endpoints = {}
        asserted = set()
        with (root / "graph.jsonl").open("rb") as stream:
            while line := stream.readline(GRAPH_BYTES + 1):
                require(len(line) <= GRAPH_BYTES, "Invalid graph source: one JSON record exceeds the row limit")
                row = strict_json(line)
                pid = row["paragraph_id"]
                validate_graph_record(row, corpus, endpoints)
                if row["kind"] == "mention":
                    require(row["mention_id"] not in endpoints, "Duplicate mention")
                    endpoints[row["mention_id"]] = pid
                else:
                    require(row["assertion_id"] not in asserted, "Duplicate assertion")
                    asserted.add(row["assertion_id"])
                meta = actual_graph_index[pid]
                meta["records"] += 1
                meta["bytes"] += len(line)
                if pid in needed_graph:
                    graph[pid].append(_freeze(row))
        count = len(endpoints) + len(asserted)
        require(graph_index.keys() == actual_graph_index.keys() and all(
            all(graph_index[pid][key] == value for key, value in meta.items())
            for pid, meta in actual_graph_index.items()
        ), "Graph index counts or bytes differ from source")
        require(self.manifest["graph_status"] != "absent" or not count, "Absent graph contains records")
        require(self.manifest["counts"] == {"cases": len(tasks), "families": len(families),
                "paragraphs": len(corpus), "occurrences": len(seen_ids), "graph_records": count},
                "Manifest counts mismatch")
        self._corpus = _freeze(corpus)
        self._vectors = vectors
        self._graph = graph
        self.admission_cost = {"wall_ms": (perf_counter() - start) * 1000,
                               "graph_records_validated": count,
                               "graph_bytes_validated": sum(m["bytes"] for m in actual_graph_index.values())}

    def open_case(self, snapshot_id: str, case_id: str) -> CaseView:
        require(snapshot_id == self.snapshot_id and case_id in self._case_data, "Unknown snapshot or Case")
        task, occurrences, possible, records, size = self._case_data[case_id]
        allowed = sorted(possible)
        graph = ()
        if records <= GRAPH_RECORDS and size <= GRAPH_BYTES:
            graph = tuple(r for pid in allowed for r in self._graph.get(pid, ()))
        return CaseView(task, occurrences, MappingProxyType({p: self._corpus[p] for p in allowed}),
                        MappingProxyType({p: self._vectors[p] for p in allowed}), graph, records, size,
                        self.manifest["graph_status"], self.manifest["encoder_signature"])

    def graph_source_records(self):
        """Reopen the validated source payload for offline derivation and admission only."""
        entry = next(item for item in self.manifest["files"] if item["path"] == "graph.jsonl")
        source = verify_file(safe_child(self._source_root, entry["path"]), entry["sha256"], entry["bytes"])
        with source.open("rb") as stream:
            while line := stream.readline(GRAPH_BYTES + 1):
                require(len(line) <= GRAPH_BYTES, "Invalid graph source: oversized record")
                yield strict_json(line)
