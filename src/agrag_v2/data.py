"""Publish and verify C02 snapshots without runtime access to scoring data."""
from collections import defaultdict
from pathlib import Path
import tempfile

from .contracts import ENCODER, SNAPSHOT, digest, index, require, sha_text, unit
from .platform import describe, load_json, readonly, rows, safe_child, verify_file, write_json, write_rows

PAYLOADS = {
    "tasks.jsonl", "families.jsonl", "corpus.jsonl", "visibility.jsonl", "graph.jsonl",
    "vectors.jsonl", "encoder-lock.json", "provenance-map.jsonl",
}


def paragraph(title, text, legacy_id, legacy_hash):
    content = digest({"title": title, "text": text})
    return {"paragraph_id": "p_" + content, "content_digest": content,
            "title": title, "text": text, "legacy_paragraph_id": legacy_id,
            "legacy_content_hash": legacy_hash}


def occurrence(split, case, source_idx, pid, ordinal, legacy_id):
    return {"case_id": case, "source_idx": source_idx, "paragraph_id": pid, "ordinal": ordinal,
            "legacy_evidence_id": legacy_id,
            "occurrence_id": "o_" + digest([split, case, source_idx, pid])}


def verify_span(text, start, end):
    require(type(start) is int and type(end) is int and 0 <= start < end <= len(text),
            "Invalid Unicode source span")
    return text[start:end]


def graph_record(kind, **record):
    key = kind + "_id"
    return {"kind": kind, key: digest([kind, record]), **record}


def validate_graph_record(record, corpus, endpoints):
    pid = record["paragraph_id"]
    text = corpus[pid]["text"]
    kind = record["kind"]
    require(kind in {"mention", "assertion"}, "Unknown graph record kind")
    key = kind + "_id"
    require(sha_text(record["source_record_sha256"]) and
            record[key] == digest([kind, {k: v for k, v in record.items() if k not in (key, "kind")}]),
            "Invalid source graph identity")
    if kind == "mention":
        require(record["surface"] == verify_span(text, record["span_start"], record["span_end"]),
                "Mention surface differs from source span")
    else:
        require(all(endpoints.get(record[f"{end}_mention_id"]) == pid for end in ("subject", "object")),
                "Invalid assertion endpoints")
        require(isinstance(record["relation"], str) and isinstance(record["support_spans"], list)
                and bool(record["support_spans"]), "Invalid assertion provenance")
        for span in record["support_spans"]:
            verify_span(text, span["start"], span["end"])


def publish(out, *, scope, split_version, source, tasks, families, corpus, visibility,
            graph, vectors, provenance, graph_status="present", store_factory=None):
    """Publish a fully validated snapshot by a same-volume rename."""
    from .knowledge import KnowledgeStore

    require(not out.exists(), f"Snapshot output already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".publish-", dir=out.parent) as temp:
        stage = Path(temp) / "snapshot"
        stage.mkdir()
        graph_meta = defaultdict(lambda: {"records": 0, "bytes": 0})
        from .contracts import canonical
        with (stage / "graph.jsonl").open("wb") as stream:
            for row in graph:
                line = canonical(row) + b"\n"
                meta = graph_meta[row["paragraph_id"]]
                meta["records"] += 1
                meta["bytes"] += len(line)
                stream.write(line)
        graph_index = [{"kind": "graph_index", "paragraph_id": pid, **meta}
                       for pid, meta in sorted(graph_meta.items())]
        for name, value in {"tasks": tasks, "families": families, "corpus": corpus,
                            "visibility": visibility, "vectors": vectors,
                            "provenance-map": [*provenance, *graph_index]}.items():
            write_rows(stage / f"{name}.jsonl", value)
        write_json(stage / "encoder-lock.json", ENCODER)
        manifest = {
            "schema_version": SNAPSHOT, "dataset_split_version": split_version, "scope": scope,
            "source_manifest_digest": source, "graph_status": graph_status, "importer_version": "1",
            "encoder_signature": digest(ENCODER),
            "counts": {"cases": len(tasks), "families": len(families), "paragraphs": len(corpus),
                       "occurrences": len(visibility), "graph_records": len(graph)},
            "files": [describe(stage / name, jsonl=name.endswith(".jsonl")) for name in sorted(PAYLOADS)],
        }
        manifest["snapshot_id"] = "s_" + digest(manifest)
        write_json(stage / "manifest.json", manifest)
        (store_factory or KnowledgeStore)(stage / "manifest.json")
        for path in stage.iterdir():
            readonly(path)
        stage.rename(out)
    return manifest


def read_manifest(path):
    manifest = load_json(path)
    require(manifest["schema_version"] == SNAPSHOT and manifest["scope"] in {"train", "dev", "synthetic"}
            and manifest["graph_status"] in {"present", "absent"}
            and sha_text(manifest["source_manifest_digest"]), "Incompatible snapshot manifest")
    require(manifest["snapshot_id"] == "s_" + digest({k: v for k, v in manifest.items() if k != "snapshot_id"}),
            "Snapshot identity mismatch")
    names = [entry["path"] for entry in manifest["files"]]
    require(names == sorted(PAYLOADS), "Unexpected snapshot file set or ordering")
    for entry in manifest["files"]:
        child = verify_file(safe_child(path.parent, entry["path"]), entry["sha256"], entry["bytes"])
        require(describe_line_count(child) == entry["lines"], f"Invalid line count: {child.name}")
    require(load_json(path.parent / "encoder-lock.json") == ENCODER and manifest["encoder_signature"] == digest(ENCODER),
            "Incompatible encoder lock")
    return manifest


def describe_line_count(path):
    if path.suffix != ".jsonl":
        return 0
    lines = 0
    last = b""
    with path.open("rb") as stream:
        while block := stream.read(65536):
            lines += block.count(b"\n")
            last = block[-1:]
    return lines + bool(last and last != b"\n")


def load_content(root):
    corpus = index(rows(root / "corpus.jsonl"), "paragraph_id")
    for pid, row in corpus.items():
        require(isinstance(row["title"], str) and isinstance(row["text"], str), "Invalid title or text")
        expected = paragraph(row["title"], row["text"], row["legacy_paragraph_id"], row["legacy_content_hash"])
        require(pid == expected["paragraph_id"] and row["content_digest"] == expected["content_digest"],
                "Paragraph identity mismatch")
    vectors = {pid: unit(row["vector"]) for pid, row in index(rows(root / "vectors.jsonl"), "paragraph_id").items()}
    require(vectors.keys() == corpus.keys(), "Invalid vector coverage")
    return corpus, vectors
