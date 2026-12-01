"""Content-addressed ids for the v3 general evidence index.

Ids depend only on source identity, text location and relation payload.  They
never depend on array order or mutable entity clusters, so rebuilding the
index does not silently re-key the graph.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata

V3_ID_VERSION = "v3-general"


def _digest(*parts: object, length: int = 16) -> str:
    payload = "\x1f".join(str(part) for part in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def normalize_surface(value: str) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = text.replace("_", " ")
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text.strip(" \t\r\n.,;:")


def hash_text(value: str) -> str:
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def document_id(source_uri: str, content_hash: str) -> str:
    return f"doc:{V3_ID_VERSION}:{_digest(normalize_surface(source_uri), content_hash)}"


def chunk_id(document_id_value: str, start: int, end: int, text_hash: str) -> str:
    return (
        f"chunk:{V3_ID_VERSION}:{document_id_value}:"
        f"{_digest(str(int(start)), str(int(end)), text_hash)}"
    )


def mention_id(chunk_id_value: str, start: int, end: int, surface: str) -> str:
    return (
        f"mention:{V3_ID_VERSION}:{chunk_id_value}:"
        f"{_digest(normalize_surface(surface), str(int(start)), str(int(end)))}"
    )


def entity_id(canonical_name: str, external_id: str | None = None) -> str:
    return (
        f"entity:{V3_ID_VERSION}:"
        f"{_digest(normalize_surface(canonical_name), external_id or '')}"
    )


def ref_key(kind: str, id_value: str | None = None,
            name: str | None = None, value: str | None = None,
            value_type: str | None = None) -> str:
    if kind == "value":
        return f"value:{value_type or 'text'}:{normalize_surface(value or '')}"
    return f"{kind}:{id_value or normalize_surface(name or '')}"


def relation_id(chunk_id_value: str, subject_key: str, predicate_raw: str,
                object_key: str, evidence_start: int, evidence_end: int,
                quote: str) -> str:
    return (
        f"rel:{V3_ID_VERSION}:{chunk_id_value}:"
        f"{_digest(subject_key, normalize_surface(predicate_raw), object_key, str(int(evidence_start)), str(int(evidence_end)), quote)}"
    )


def value_node_id(value_type: str, value: str) -> str:
    return (
        f"value:{V3_ID_VERSION}:{value_type}:"
        f"{_digest(normalize_surface(value))}"
    )
