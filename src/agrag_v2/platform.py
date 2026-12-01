"""Strict files, explicit local paths, and artifact manifests."""
from hashlib import file_digest
from pathlib import Path
import stat

from .contracts import canonical, require, sha_text, strict_json


def file_sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_json(path):
    return strict_json(path.read_bytes())


def write_json(path, obj):
    path.write_bytes(canonical(obj) + b"\n")


def rows(path):
    with path.open("rb") as stream:
        for line in stream:
            yield strict_json(line)


def write_rows(path, entries):
    with path.open("wb") as stream:
        for row in entries:
            stream.write(canonical(row) + b"\n")


def safe_child(root, name):
    require(isinstance(name, str) and name and not any(x in name for x in "\\:*?[]"),
            "Invalid asset path")
    parts = name.split("/")
    require(all(part and part not in (".", "..") for part in parts), "Path traversal")
    result = root
    for part in parts:
        result /= part
        require(not result.is_symlink() and not result.is_junction(), "Linked asset path")
    require(result.resolve().is_relative_to(root.resolve()), "Asset outside allowed root")
    return result


def verify_file(path, expected, size=None):
    require(path.is_file(), f"Missing asset: {path}")
    require(sha_text(expected) and (size is None or path.stat().st_size == size)
            and file_sha(path) == expected, f"Asset integrity mismatch: {path.name}")
    return path


def public_input(path):
    resolved = path.resolve()
    restricted = {"restricted", "gold.jsonl", "restricted_registry.json"}
    require(not restricted.intersection(part.casefold() for part in (*path.parts, *resolved.parts)),
            "Restricted inputs are only available to the offline scorer")
    return resolved


def describe(path, *, jsonl=False):
    lines = 0
    if jsonl:
        with path.open("rb") as stream:
            lines = sum(1 for _ in stream)
    return {"path": path.name, "bytes": path.stat().st_size, "sha256": file_sha(path), "lines": lines}


def readonly(path):
    path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
