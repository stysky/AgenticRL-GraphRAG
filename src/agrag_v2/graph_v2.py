"""ADR-013 fact matching, bounded probability propagation, and DDG selection."""
from collections import defaultdict, deque
from fractions import Fraction
from math import fsum, isfinite

from .contracts import DENSE, DENSE_FACT, FACT_DIRECT, GRAPH_V2, require
from .graph_profile import PROFILE, PROFILE_SHA256
from .retrieval import GraphLimit, RankedItem, build_topology, graph_scope

GRAPH_CONFIG = PROFILE["graph"]
FACT_TOP_K = PROFILE["facts"]["top_k"]


def merge_streams(dense, other, pattern):
    """Return physical paragraphs with actual selection source, in DDG or DDT order."""
    letter = pattern[-1]
    streams = {"D": iter(dense), letter: iter(other)}
    selected = set()
    result = []
    while len(result) < len(dense):
        for source in pattern:
            actual = source
            pid = next((p for p in streams[source] if p not in selected), None)
            if pid is None:
                actual = letter if source == "D" else "D"
                pid = next((p for p in streams[actual] if p not in selected), None)
            require(pid is not None, "Selector streams did not cover visible paragraphs")
            result.append((pid, actual))
            selected.add(pid)
            if len(result) == len(dense):
                break
    return result


def _components(adjacency):
    ids = {}
    passages = []
    for node in adjacency:
        if node in ids:
            continue
        current = len(passages)
        found = []
        queue = deque([node])
        ids[node] = current
        while queue:
            here = queue.popleft()
            if here[0] == "P":
                found.append(here[1])
            for there in adjacency[here]:
                if there not in ids:
                    ids[there] = current
                    queue.append(there)
        passages.append(found)
    return ids, passages


def _entity_scores(top, mention_nodes, shareable, component, passages):
    by_entity = defaultdict(list)
    for rank, (_, fact) in enumerate(top, 1):
        endpoints = {mention_nodes.get(fact[f"{end}_mention_id"]) for end in ("subject", "object")}
        for node in (endpoints & shareable):
            if len(passages[component[node]]) >= 2:
                by_entity[node].append((rank, fact["fact_id"]))
    strength = {node: sum(Fraction(1, rank) for rank, _ in fs) / len(fs) for node, fs in by_entity.items()}
    selected = sorted(strength, key=lambda n: (-round(float(strength[n]), 12), n))
    return [(node, strength[node], by_entity[node]) for node in selected[:GRAPH_CONFIG["entity_seed_max"]]]


def propagate(adjacency, reset, cancelled=None):
    """Row-normalized FP64 PPR over stable nodes and source-ordered incoming arcs."""
    nodes = sorted(adjacency)
    incoming = {node: [] for node in nodes}
    degree = {node: len(adjacency[node]) for node in nodes}
    for src in nodes:
        for dst in sorted(adjacency[src]):
            incoming[dst].append(src)
    x = dict(reset)
    mass = []
    minima = []
    rho = GRAPH_CONFIG["restart_probability"]
    residual = 0.0
    for step in range(GRAPH_CONFIG["iterations"] + 1):
        if cancelled is not None and cancelled.is_set():
            raise TimeoutError("Search cancelled")
        mass.append(fsum(x.values()))
        minima.append(min(x.values()))
        require(all(isfinite(v) and v >= 0 for v in x.values())
                and abs(mass[-1] - 1) <= GRAPH_CONFIG["mass_error_limit"], "Invalid PPR probability mass")
        if step == GRAPH_CONFIG["iterations"]:
            break
        dangling = fsum(x[v] for v in nodes if not degree[v])
        updated = {v: rho * reset[v] + (1 - rho) * (
            fsum(x[u] / degree[u] for u in incoming[v]) + dangling * reset[v]) for v in nodes}
        residual = fsum(abs(updated[v] - x[v]) for v in nodes)
        x = updated
    return x, mass, minima, residual


def _paths(adjacency, arcs, sources, targets):
    sources_by_edge = defaultdict(list)
    for left, right, kind, provenance in arcs:
        sources_by_edge[left, right].append({"kind": kind, "records": provenance})
    predecessor = dict.fromkeys(sources)
    queue = deque(sources)
    while queue:
        left = queue.popleft()
        for right in sorted(set(adjacency[left])):
            if right not in predecessor:
                predecessor[right] = left
                queue.append(right)
    result = {}
    for pid in targets:
        node = ("P", pid)
        path = []
        while (prev := predecessor[node]) is not None:
            path.append({"from": prev, "to": node, "provenance": sources_by_edge[prev, node]})
            node = prev
        result[pid] = {"seed": node, "edges": path[::-1]}
    return result


def _top_facts(index, view, vector, first_idx, logical, eligible=None):
    ranked = []
    total = 0
    logical["fact_coverage_records"] = len(view.graph)
    for row, fact_vector in index.case_vectors(view, eligible):
        total += 1
        if fact_vector is not None:
            score = sum(x * y for x, y in zip(vector, fact_vector, strict=True))
            require(isfinite(score), "Invalid fact inner product")
            ranked.append((score, row))
    logical["fact_rows_viewed"] = total
    logical["fact_dot_products"] = len(ranked)
    ranked.sort(key=lambda item: (-round(item[0], 8), first_idx[item[1]["paragraph_id"]], item[1]["fact_id"]))
    return ranked[:FACT_TOP_K], total, len(ranked)


def rank_derived(ranker, view, vector, dense, scores, first_idx, dense_items, backend, work, key):
    index = ranker.fact_index
    logical = work["logical"]
    trace = {
        "profile_digest": PROFILE_SHA256, "parent_snapshot_id": view.task.snapshot_id,
        "derived_id": index.derived_id if index else None, "visibility_digest": view.task.visibility_digest,
        "requested_backend": backend, "dense_order": dense,
        "dense_occurrences": [x.occurrence.source_idx for x in dense_items],
        "graph_source_records": view.graph_records, "graph_source_bytes": view.graph_bytes,
        "graph_order": [], "seeds": [], "facts": None,
    }

    def finish(items, reason=None):
        effective = DENSE if reason else backend
        trace.update(effective_backend=effective, fallback_reason=reason,
                     final_occurrences=[x.occurrence.source_idx for x in items],
                     output_equals_dense=[x.occurrence for x in items] == [x.occurrence for x in dense_items])
        return items, effective, reason, trace

    route = graph_scope(view)
    if backend == DENSE_FACT:
        require(route not in ("graph_record_limit", "graph_byte_limit"), "Fact source exceeds qualified CaseView limits")
    elif route is not None:
        return finish(dense_items, route)

    other = []
    graph_scores = {}
    source = "G" if backend == GRAPH_V2 else "T"
    if backend == GRAPH_V2:
        logical.update(graph_records_scanned=view.graph_records, graph_bytes_read=view.graph_bytes)
        try:
            graph_key = (*key[:5], index.derived_id, PROFILE_SHA256)
            work["graph_cache_hit"] = ranker._graph_key == graph_key
            if not work["graph_cache_hit"]:
                ranker._graph_cache = build_topology(view)
                ranker._graph_key = graph_key
            topology = ranker._graph_cache
            adjacency, arcs, shared, df, mention_nodes = topology
            logical.update(graph_nodes=len(adjacency), graph_arcs=len(arcs))
            trace.update(shareable_names=len(shared), name_case_df=df)
            if not arcs:
                return finish(dense_items, "graph_empty")
        except GraphLimit as exc:
            logical.update(graph_nodes=exc.nodes, graph_arcs=exc.arcs)
            return finish(dense_items, str(exc))

    top, total, ready = _top_facts(index, view, vector, first_idx, logical,
                                  first_idx.keys() if backend == DENSE_FACT else None)
    trace["facts"] = {"total": total, "ready": ready, "skipped": total - ready,
                      "top": [{"rank": i, "score": score, **fact,
                               "support_spans": [dict(span) for span in fact["support_spans"]]}
                              for i, (score, fact) in enumerate(top, 1)]}
    if not top:
        return finish(dense_items, "no_facts")
    if backend in (FACT_DIRECT, DENSE_FACT):
        direct_scores = {}
        for rank, (_, fact) in enumerate(top, 1):
            direct_scores.setdefault(fact["paragraph_id"], 1 / rank)
        other = sorted(direct_scores, key=lambda p: (-direct_scores[p], first_idx[p], p))
        trace.update(direct_order=other, direct_scores=direct_scores)
    else:
        component, passages = _components(adjacency)
        selected = _entity_scores(top, mention_nodes, set(shared.values()), component, passages)
        trace["components"] = [{"paragraphs": sorted(p),
                                "nodes": sum(i == ix for i in component.values())}
                               for ix, p in enumerate(passages)]
        if not selected:
            return finish(dense_items, "no_cross_paragraph_seed")
        entity_total = sum(strength for _, strength, _ in selected)
        passage_total = sum(Fraction(1, i) for i in range(1, len(dense) + 1))
        reset = dict.fromkeys(adjacency, 0.0)
        for node, strength, facts in selected:
            reset[node] = GRAPH_CONFIG["entity_mass"] * float(strength / entity_total)
            trace["seeds"].append({"node": node, "score": float(strength), "facts": facts, "reset": reset[node]})
        for i, pid in enumerate(dense, 1):
            reset["P", pid] = GRAPH_CONFIG["passage_mass"] * float(Fraction(1, i) / passage_total)
        output, mass, minima, residual = propagate(adjacency, reset, ranker._cancelled)
        eligible = {pid for node, _, _ in selected for pid in passages[component[node]]}
        graph_scores = {pid: output["P", pid] for pid in dense}
        other = sorted(eligible, key=lambda p: (-round(graph_scores[p], 12), first_idx[p], p))
        iterations = GRAPH_CONFIG["iterations"]
        logical.update(ppr_iterations=iterations, graph_arc_visits=iterations * len(arcs))
        trace.update(graph_order=other, graph_scores=graph_scores, mass_by_iteration=mass,
                     min_by_iteration=minima, residual_l1=residual, reset=list(reset.items()),
                     final_node_scores=list(output.items()))

    pattern = PROFILE["selection"]["pattern"] if source == "G" else PROFILE["comparison"]["control_pattern"]
    selected_order = merge_streams(dense, other, pattern)
    dense_ranks = {p: i for i, p in enumerate(dense, 1)}
    graph_ranks = {p: i for i, p in enumerate(other, 1)}
    trace["selection"] = [{"paragraph_id": pid, "selection_rank": rank, "selection_source": stream,
                           "dense_rank": dense_ranks[pid], "dense_score": scores[pid],
                           "graph_rank": graph_ranks.get(pid) if source == "G" else None,
                           "graph_score": graph_scores.get(pid)}
                          for rank, (pid, stream) in enumerate(selected_order, 1)]
    if source == "G":
        trace["navigation_paths"] = _paths(adjacency, arcs, [node for node, _, _ in selected],
                                           [p for p, stream in selected_order if stream == "G"])

    if [pid for pid, _ in selected_order] == dense:
        return finish(dense_items)

    if backend == DENSE_FACT:
        by_pid = {item.occurrence.paragraph_id: item for item in dense_items}
        return finish(tuple(by_pid[pid] for pid, _ in selected_order))

    occurrences = defaultdict(list)
    for occurrence in sorted(view.occurrences, key=lambda o: o.source_idx):
        occurrences[occurrence.paragraph_id].append(occurrence)
    items = tuple(RankedItem(o, scores[pid], scores[pid], graph_scores.get(pid))
                  for pid, _ in selected_order for o in occurrences[pid])
    return finish(items)
