"""Frozen BM25/PPR ranking adapter."""
from threading import Event
from time import perf_counter

from agrag_v2.contracts import require
from agrag_v2.retrieval import RankedItem, RankedResult


NAME = "sys-2wiki-clean-v36-agent-v1"


BACKEND = "clean_v36_bm25_ppr_v1"


ROOT_SEED = 20261208


INDEX = ("documents.jsonl", "chunks.jsonl", "mentions.jsonl", "relations.jsonl", "manifest.json",
         "graph/graph_edges.jsonl", "graph/graph_meta.json", "graph/graph_nodes.jsonl", "graph/graph.npz")


class LegacyRanker:
    def __init__(self, store, bridge):
        self.store, self.bridge = store, bridge
        self.cancelled = Event()

    def new_episode(self):
        return LegacyRanker(self.store, self.bridge)

    def cancel(self):
        self.cancelled.set()

    def rank(self, view, query, profile, *, excluded=frozenset()):
        require(view.task.snapshot_id == self.store.snapshot_id and view.paragraphs is self.store.paragraphs
                and excluded <= view.paragraphs.keys(), "Legacy retrieval exceeded its authorized library")
        started = perf_counter()
        result = self.bridge.request({"query": query})
        if self.cancelled.is_set():
            raise TimeoutError("Legacy retrieval was cancelled")
        diagnostics = result["diagnostics"]
        require(diagnostics["dense_hits"] == 0 and set(diagnostics["channels"]) <= {"bm25", "graph"}, "Historical retrieval channels changed")
        refs = {o.paragraph_id: o for o in view.occurrences}
        ranked = {}
        for cid, score in result["hits"]:
            pid = self.store.chunks[cid]
            if pid not in excluded:
                ranked.setdefault(pid, RankedItem(refs[pid], score))
        cost = {"legacy_bm25_hits": diagnostics["bm25_hits"], "legacy_graph_hits": diagnostics["graph_hits"], "encoder_calls": 0}
        work = {"actual": cost, "logical": dict(cost), "ranked_occurrences": len(ranked),
                "wall_ms": (perf_counter()-started)*1000, "legacy": diagnostics, "excluded_delivered_paragraphs": sorted(excluded)}
        return RankedResult(BACKEND, BACKEND, tuple(ranked.values()), profile.candidate_k, work,
                            status=None if ranked else "no_remaining_evidence" if excluded else "no_visible_evidence")
