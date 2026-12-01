"""C03 Case-local Dense, graph propagation, and explicit BM25 diagnostics."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import log
from threading import Event
from time import perf_counter
import unicodedata

from .contracts import (BGE_LIMIT, BM25, DENSE, DENSE_FACT, FACT_DIRECT, GRAPH, GRAPH_V2, GRAPH_ARCS, GRAPH_BYTES, GRAPH_NODES,
                        GRAPH_RECORDS, PPR_ITERATIONS, VISIBLE, digest, require, unit)

PRONOUNS = frozenset(
    "i me my mine we us our ours you your yours he him his she her hers it its "
    "they them their theirs this that these those who whom which what".split())


class QueryTooLong(ValueError):
    def __init__(self, tokens):
        self.tokens = tokens


class GraphLimit(ValueError):
    def __init__(self, reason, nodes=0, arcs=0):
        super().__init__(reason)
        self.nodes = nodes
        self.arcs = arcs


@dataclass(frozen=True)
class RankedItem:
    occurrence: object
    score: float
    dense_score: float | None = None
    graph_score: float | None = None


@dataclass(frozen=True)
class RankedResult:
    requested_backend: str
    effective_backend: str
    items: tuple[RankedItem, ...]
    candidate_k: int
    work: dict
    reason: str | None = None
    graph_trace_digest: str | None = None
    graph_trace: dict | None = None
    status: str | None = None


def normalize_name(text):
    folded = unicodedata.normalize("NFKC", text).casefold()
    return " ".join("".join(c if c.isalnum() else " " for c in folded).split())


def _private(name, df):
    return (name in PRONOUNS or name.isnumeric() or
            (len(name) == 1 and name.isalpha()) or df > 4)


def graph_scope(view):
    if view.graph_status == "absent":
        return "graph_absent"
    if view.graph_records > GRAPH_RECORDS:
        return "graph_record_limit"
    if view.graph_bytes > GRAPH_BYTES:
        return "graph_byte_limit"
    if not view.graph:
        return "graph_empty"
    return None


def build_graph(view):
    return build_topology(view)[:4]


def build_topology(view):
    buckets = defaultdict(set)
    names = {}
    for row in view.graph:
        if row["kind"] == "mention":
            name = normalize_name(row["surface"])
            if name:
                names[row["mention_id"]] = name
                buckets[name].add(row["paragraph_id"])

    nodes = {("P", pid) for pid in view.paragraphs}
    arcs = defaultdict(set)
    shared = {}
    mention_nodes = {}

    def add_node(node):
        if node not in nodes and len(nodes) >= GRAPH_NODES:
            raise GraphLimit("graph_node_limit", len(nodes), len(arcs))
        nodes.add(node)

    def add_edge(left, right, kind, source):
        if left == right:
            return
        for head, tail in ((left, right), (right, left)):
            key = (head, tail, kind)
            if key not in arcs and len(arcs) >= GRAPH_ARCS:
                raise GraphLimit("graph_arc_limit", len(nodes), len(arcs))
            arcs[key].add(source)

    for row in view.graph:
        if row["kind"] != "mention" or row["mention_id"] not in names:
            continue
        pid, key = row["paragraph_id"], row["mention_id"]
        name = names[key]
        if _private(name, len(buckets[name])):
            node = ("A", view.task.case_id, name, pid)
        else:
            node = ("A", view.task.case_id, name)
            shared[name] = node
        add_node(node)
        add_edge(("P", pid), node, "mention", (pid, key, row["source_record_sha256"]))
        mention_nodes[key] = node
    for row in view.graph:
        if row["kind"] != "assertion":
            continue
        left = mention_nodes.get(row["subject_mention_id"])
        right = mention_nodes.get(row["object_mention_id"])
        if left is not None and right is not None:
            add_edge(left, right, "assertion",
                     (row["paragraph_id"], row["assertion_id"], row["source_record_sha256"]))
    ordered_arcs = [(src, dst, kind, sorted(provenance))
                    for (src, dst, kind), provenance in sorted(arcs.items())]
    adjacency = {node: [] for node in sorted(nodes)}
    for src, dst, _, _ in ordered_arcs:
        adjacency[src].append(dst)
    return adjacency, ordered_arcs, shared, {name: len(pids) for name, pids in buckets.items()}, mention_nodes


def ppr(adjacency, seed, cancelled=None):
    x = dict(seed)
    for _ in range(PPR_ITERATIONS):
        if cancelled is not None and cancelled.is_set():
            raise TimeoutError("Search cancelled")
        dangling = sum(x[v] for v, edges in adjacency.items() if not edges)
        next_x = {v: 0.5 * seed[v] + 0.5 * dangling * seed[v] for v in adjacency}
        for src, neighbors in adjacency.items():
            if neighbors:
                contribution = 0.5 * x[src] / len(neighbors)
                for dst in neighbors:
                    next_x[dst] += contribution
        residual = sum(abs(next_x[v] - x[v]) for v in adjacency)
        x = next_x
    return x, residual


def _alias_seeds(query, shared, df):
    tokens = normalize_name(query).split()

    def matches(name):
        sequence = name.split()
        n = len(sequence)
        return any(tokens[i:i + n] == sequence for i in range(len(tokens) - n + 1))

    return sorted((name for name in shared if matches(name)),
                  key=lambda name: (-len(name.split()), df[name], name))[:8]


def _bm25(view, query):
    words = normalize_name(query).split()
    counters = {p: Counter(normalize_name(body["title"] + " " + body["text"]).split())
                for p, body in view.paragraphs.items()}
    lengths = {p: sum(counts.values()) for p, counts in counters.items()}
    if not counters:
        return {}
    avg = sum(lengths.values()) / len(counters) or 1
    df = Counter(term for c in counters.values() for term in c)
    idf = {w: log(1 + (len(counters) - df[w] + 0.5) / (df[w] + 0.5)) for w in words}
    return {
        p: sum(idf[w] * c[w] * 2.2 / (c[w] + 1.2 * (0.25 + 0.75 * lengths[p] / avg))
               for w in words)
        for p, c in counters.items()
    }


class Ranker:
    def __init__(self, encoder=None, fact_index=None):
        self.encoder = encoder
        self.fact_index = fact_index
        self._cancelled = Event()
        self._graph_key = None
        self._graph_cache = None
        self._ranks = {}

    def new_episode(self):
        return Ranker(self.encoder, self.fact_index)

    def cancel(self):
        self._cancelled.set()

    def rank(self, view, query, profile, *, excluded=frozenset()):
        start = perf_counter()
        query = query.strip()
        require(query, "Empty query")
        backend = profile.backend
        reader_rank = backend == DENSE_FACT
        require(not excluded or reader_rank, "Delivered filters apply only to dense_fact_v1")
        require(set(excluded) <= view.paragraphs.keys(), "Excluded passage outside CaseView")
        eligible = view.paragraphs.keys() - excluded
        derived = backend in (GRAPH_V2, FACT_DIRECT, DENSE_FACT)
        key = (view.task.snapshot_id, view.task.case_id, view.task.visibility_digest,
               view.encoder_signature, backend, profile.candidate_k, query.encode("utf-8"))
        if reader_rank:
            key += (tuple(sorted(eligible)),)
        if derived:
            from .graph_profile import PROFILE_SHA256

            require(len(view.occurrences) <= VISIBLE, "Graph v2 occurrence limit exceeded")
            f = self.fact_index
            require(f is not None or not reader_rank and view.graph_status == "absent", "Published fact sidecar required")
            if f is not None:
                require(f.parent_snapshot_id == view.task.snapshot_id and f.encoder_signature == view.encoder_signature,
                        "Fact sidecar mismatch for CaseView")
            key += (f.derived_id if f else None, PROFILE_SHA256)
        if key in self._ranks:
            prior = self._ranks[key]
            from dataclasses import replace
            return replace(prior, work={**prior.work, "wall_ms": (perf_counter()-start)*1000,
                                       "cache_hit": True, "actual": dict.fromkeys(prior.work["actual"], 0)})
        logical = {"encoder_calls": 0, "dot_products": 0, "graph_records_scanned": 0,
                   "graph_bytes_read": 0, "graph_nodes": 0, "graph_arcs": 0,
                   "ppr_iterations": 0, "graph_arc_visits": 0}
        work = {"query_bge_tokens": 0, "visible_occurrences": len(view.occurrences),
                "unique_paragraphs": len(view.paragraphs), "graph_cache_hit": False,
                "cache_hit": False, "ranked_occurrences": 0, "logical": logical}
        if derived:
            work.update(derived_id=key[-2], profile_digest=key[-1],
                        sidecar_load_ms=self.fact_index.load_ms if self.fact_index else 0)
            logical.update(fact_rows_viewed=0, fact_dot_products=0, fact_coverage_records=0)
        if reader_rank:
            work.update(eligible_paragraphs=len(eligible), eligible_digest=digest(sorted(eligible)),
                        excluded_delivered_paragraphs=sorted(excluded))
        items = ()
        effective = backend
        reason = status = graph_trace = trace_digest = None
        if view.occurrences and backend == BM25:
            scores = _bm25(view, query)
            items = tuple(RankedItem(o, scores[o.paragraph_id]) for o in sorted(
                view.occurrences, key=lambda o: (-round(scores[o.paragraph_id], 8), o.source_idx, o.paragraph_id)))
        elif eligible:
            require(self.encoder is not None, "blocked: encoder_asset_unavailable")
            logical["encoder_calls"] = 1
            try:
                encoded, count = self.encoder.encode(query)
                work["query_bge_tokens"] = count
                if count > BGE_LIMIT:
                    raise QueryTooLong(count)
                vector = unit(encoded)
            except QueryTooLong as exc:
                work["query_bge_tokens"] = exc.tokens
                status = "query_too_long"
            else:
                if self._cancelled.is_set():
                    raise TimeoutError("Search cancelled")
                scores = {pid: sum(q * v for q, v in zip(vector, values, strict=True))
                          for pid, values in view.vectors.items() if pid in eligible}
                logical["dot_products"] = len(scores)
                first_idx = {}
                for o in view.occurrences:
                    if o.paragraph_id in eligible:
                        first_idx.setdefault(o.paragraph_id, o.source_idx)
                dense = sorted(scores, key=lambda p: (-round(scores[p], 8), first_idx[p], p))
                if derived:
                    from .graph_v2 import rank_derived

                    items, effective, reason, graph_trace = rank_derived(
                        self, view, vector, dense, scores, first_idx, _dense_items(view, scores, reader_rank),
                        backend, work, key)
                    trace_digest = digest(graph_trace)
                if backend == GRAPH:
                    reason = graph_scope(view)
                    if reason is None:
                        logical.update(graph_records_scanned=view.graph_records, graph_bytes_read=view.graph_bytes)
                        try:
                            graph_key = key[:5]
                            work["graph_cache_hit"] = self._graph_key == graph_key
                            if not work["graph_cache_hit"]:
                                self._graph_cache = build_graph(view)
                                self._graph_key = graph_key
                            graph = self._graph_cache
                            adjacency, arcs, shared, df = graph
                            if not arcs:
                                raise GraphLimit("graph_empty", len(adjacency))
                            items, graph_trace = self._graph_rank(
                                view, query, dense, scores, first_idx, adjacency, arcs, shared, df)
                            logical.update(graph_nodes=len(adjacency), graph_arcs=len(arcs),
                                           ppr_iterations=PPR_ITERATIONS, graph_arc_visits=len(arcs)*PPR_ITERATIONS)
                            trace_digest = digest(graph_trace)
                        except GraphLimit as exc:
                            reason = str(exc)
                            logical.update(graph_nodes=exc.nodes, graph_arcs=exc.arcs)
                    if reason is not None:
                        effective = DENSE
                if effective == DENSE and not derived:
                    items = _dense_items(view, scores)
        else:
            status = "no_remaining_evidence" if reader_rank and excluded else "no_visible_evidence"
            if reader_rank:
                reason, effective = "no_facts", DENSE
            elif backend == GRAPH or derived:
                reason = graph_scope(view) or "graph_empty"
                effective = DENSE
        work["ranked_occurrences"] = len(items)
        work["actual"] = dict(logical)
        # Case records are already in memory. Physical source bytes belong to Store admission.
        work["actual"]["graph_bytes_read"] = 0
        if work["graph_cache_hit"]:
            work["actual"].update(graph_records_scanned=0, graph_bytes_read=0, graph_nodes=0, graph_arcs=0)
        work["wall_ms"] = (perf_counter() - start) * 1000
        ranked = RankedResult(backend, effective, items, profile.candidate_k, work,
                              reason, trace_digest, graph_trace, status)
        self._ranks[key] = ranked
        return ranked

    def _graph_rank(self, view, query, dense, scores, first_idx, adjacency, arcs, shared, df):
        aliases = _alias_seeds(query, shared, df)
        weights = [1 / i for i in range(1, min(3, len(dense)) + 1)]
        total = sum(weights)
        seed = dict.fromkeys(adjacency, 0.0)
        for p, weight in zip(dense, weights):
            seed[("P", p)] = (0.8 if aliases else 1.0) * weight / total
        for alias in aliases:
            seed[shared[alias]] = 0.2 / len(aliases)
        ppr_scores, residual = ppr(adjacency, seed, self._cancelled)
        passage = {p: ppr_scores[("P", p)] for p in dense}
        graph_rank = sorted(dense, key=lambda p: (-round(passage[p], 12), first_idx[p], p))
        r_d = {p: i for i, p in enumerate(dense, 1)}
        r_g = {p: i for i, p in enumerate(graph_rank, 1)}
        fused = {p: 0.75/(60+r_d[p]) + 0.25/(60+r_g[p]) for p in dense}
        order = sorted(view.occurrences, key=lambda o: (
            -round(fused[o.paragraph_id], 12), r_d[o.paragraph_id], o.source_idx, o.paragraph_id))
        result = tuple(RankedItem(o, fused[o.paragraph_id], scores[o.paragraph_id], passage[o.paragraph_id])
                       for o in order)
        trace = {"edges": arcs, "case_df": df, "aliases": aliases, "seed": list(seed.items()),
                 "scores": list(ppr_scores.items()), "residual_l1": residual,
                 "dense_rank": dense, "graph_rank": graph_rank}
        return result, trace


def _dense_items(view, scores, physical=False):
    ordered = sorted((o for o in view.occurrences if o.paragraph_id in scores), key=lambda o: (
        -round(scores[o.paragraph_id], 8), o.source_idx, o.paragraph_id))
    if physical:
        first = {}
        for o in ordered:
            first.setdefault(o.paragraph_id, o)
        ordered = list(first.values())
    return tuple(RankedItem(o, scores[o.paragraph_id], scores[o.paragraph_id]) for o in ordered)
