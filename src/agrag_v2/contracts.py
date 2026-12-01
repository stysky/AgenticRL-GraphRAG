"""Shared C00–C07 wire types, identities, and budget constants."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import isfinite, sqrt
import re
from typing import Protocol
import unicodedata

BASELINE = "v2.0.0-rc.1"
ACTION = "agrag.search-finish/2.0"
READER = "agrag.reader-text/2.1.0"
READER_BASELINE = "v2.1.0"
SNAPSHOT = "agrag.snapshot/2.0"
TRACE = "agrag.trace/2.0"
REGISTRY = "agrag.registry/2.0"
RESTRICTED = "agrag.restricted/2.0"
BGE_MODEL = "BAAI/bge-small-en-v1.5"
BGE_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
DENSE = "dense_text_v1"
GRAPH = "graph_local_v1"
GRAPH_V2 = "graph_local_v2"
FACT_DIRECT = "fact_direct_control_v1"
DENSE_FACT = "dense_fact_v1"
BM25 = "bm25_debug_v1"
DIMENSIONS = 384
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
BGE_LIMIT = 512
ENCODER = {
    "model": BGE_MODEL, "revision": BGE_REVISION, "dimensions": DIMENSIONS,
    "query_prefix": QUERY_PREFIX, "dtype": "float32", "pooling": "CLS",
    "normalization": "L2", "max_length": BGE_LIMIT, "passage_format": "{title}\n{text}",
}
CONTEXT = 8192
INITIAL = 1536
SEARCHES = 4
DECISIONS = 6
TURN_OUTPUT = 256
TOTAL_OUTPUT = 1536
FINAL_RESERVE = 256
EVIDENCE_TOKENS = 4096
OBSERVATION_TOKENS = 4224
FEEDBACK_TOKENS = 128
PARAGRAPHS = 12
ACTION_TEXT_LIMIT = 512
CITATION_LIMIT = 12
CITATION_PATTERN = "E[0-9]{3,}"
VISIBLE = 64
GENERATION_TIMEOUT = 120
SEARCH_TIMEOUT = 10
GRAPH_RECORDS = 4096
GRAPH_BYTES = 4 * 1024 * 1024
GRAPH_NODES = 1024
GRAPH_ARCS = 4096
PPR_ITERATIONS = 20
GENERATION_SAMPLING: dict[str, object] = {
    "temperature": 1, "top_p": 1, "top_k": -1, "min_p": 0,
    "repetition_penalty": 1, "presence_penalty": 0, "frequency_penalty": 0,
    "grammar": None, "bad_words": None, "logit_bias": None, "stop": [],
}


def _reject_constant(token):
    raise ValueError(f"Nonfinite JSON constant: {token}")


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def strict_json(data):
    if isinstance(data, bytes):
        data = data.decode("utf-8")
    data.encode("utf-8", errors="strict")
    result = json.loads(data, object_pairs_hook=_unique_keys, parse_constant=_reject_constant)
    # Also reject unpaired escaped surrogate code points and float overflow.
    canonical(result)
    return result


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(obj):
    return sha256(canonical(obj)).hexdigest()


def render(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c").replace(">", r"\u003e")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fields(row, required, optional=()):
    require(isinstance(row, dict) and set(required) <= set(row) <= set(required) | set(optional),
            f"Expected fields {sorted(required)} with optional {sorted(optional)}")
    return row


def index(rows, field):
    result = {}
    for row in rows:
        key = row[field]
        require(isinstance(key, str) and bool(key) and key not in result, f"Invalid/duplicate {field}")
        result[key] = row
    return result


def sha_text(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def unit(vector):
    require(len(vector) == DIMENSIONS and all(type(x) in (int, float) and isfinite(x) for x in vector)
            and abs(sqrt(sum(x * x for x in vector)) - 1) <= 1e-4, "Invalid unit 384-vector")
    return tuple(vector)


def query_key(raw):
    return " ".join(unicodedata.normalize("NFKC", raw).casefold().split())


def paired_seed(root, plan, case, repeat, slot, turn):
    return int(digest([root, plan, case, repeat, slot, turn])[:16], 16) % (2**63 - 1)


class ActionError(ValueError):
    pass


def abstain_action():
    return {"action": "finish", "answerable": False, "answer": "", "citations": []}


def parse_action(raw):
    if not isinstance(raw, (str, bytes)):
        raise ActionError("invalid_json")
    try:
        action = strict_json(raw)
    except (ValueError, RecursionError) as exc:
        raise ActionError("invalid_json") from exc
    return validate_action(action)


def validate_action(action):
    """Validate the shared internal Search/Finish shape without text serialization."""
    if not isinstance(action, dict):
        raise ActionError("invalid_action")
    if action.get("action") == "search" and set(action) == {"action", "query"}:
        query = action["query"]
        if isinstance(query, str) and len(query) <= ACTION_TEXT_LIMIT and query.strip():
            return action
    elif action.get("action") == "finish" and set(action) == {"action", "answerable", "answer", "citations"}:
        label, answer, refs = (action[k] for k in ("answerable", "answer", "citations"))
        if label is False and answer == "" and refs == []:
            return action
        if label is True and isinstance(answer, str) and len(answer) <= ACTION_TEXT_LIMIT and answer.strip():
            if isinstance(refs, list) and 1 <= len(refs) <= CITATION_LIMIT:
                if not all(isinstance(ref, str) and re.fullmatch(CITATION_PATTERN, ref) for ref in refs):
                    raise ActionError("invalid_citation")
                if len(set(refs)) != len(refs):
                    raise ActionError("invalid_citation")
                return action
    raise ActionError("invalid_action")


def validate_action_permissions(action, mode, delivered):
    """Apply execution constraints to an action after schema validation."""
    if action["action"] == "search" and mode == "final_only":
        raise ActionError("action_not_allowed")
    if action["action"] == "finish" and not set(action["citations"]) <= delivered.keys():
        raise ActionError("invalid_citation")
    return action


@dataclass(frozen=True)
class RetrievalProfile:
    backend: str = DENSE
    static: bool = False
    initial_k: int | None = None

    def __post_init__(self):
        require(self.backend in (DENSE, GRAPH, BM25, GRAPH_V2, FACT_DIRECT, DENSE_FACT), "Unknown retrieval backend")
        require(self.initial_k is None or (self.backend == DENSE_FACT and
                (self.initial_k == 6 or self.static and self.initial_k == 12)), "Invalid initial physical Top-K")

    @property
    def candidate_k(self):
        return self.initial_k or (12 if self.static else 3)


@dataclass(frozen=True)
class GenerationRequest:
    request_id: str
    episode_id: str
    turn_index: int
    policy_version: str
    prompt_token_ids: tuple[int, ...]
    prompt_digest: str
    max_new_tokens: int
    seed: int
    sampling_config_digest: str
    tokenizer_signature: str
    interaction: dict | None = None


@dataclass(frozen=True)
class GenerationResult:
    request_id: str
    actual_prompt_token_ids: tuple[int, ...] | None
    generated_token_ids: tuple[int, ...]
    generated_text: str
    sampled_logprobs: tuple[float, ...] | None
    finish_reason: str
    sampled_eos: bool
    policy_version: str
    sampling_config_digest: str
    backend_signature: str
    elapsed_ms: float
    interaction: dict | None = None


def generation_payload(record: GenerationRequest | GenerationResult):
    payload = asdict(record)
    if record.interaction is None:
        del payload["interaction"]
    return payload


class Policy(Protocol):
    version: str
    backend_signature: str

    def generate(self, request: GenerationRequest) -> GenerationResult: ...
    def cancel(self, request_id: str) -> None: ...
    def close(self) -> dict: ...


class RetrievalEngine(Protocol):
    def rank(self, view, query: str, profile: RetrievalProfile): ...
    def cancel(self) -> None: ...
