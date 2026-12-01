
"""Strict v2.1 Reader text boundary and the frozen RAG-First profile."""
from importlib.resources import files
import re

from .contracts import ActionError, abstain_action, validate_action

PROMPT = files("agrag_v2").joinpath("reader-prompt.txt").read_bytes().decode("utf-8")
PROFILE = "rag_first_8k_v1"
SEARCH_LIMIT = 2
DECISION_LIMIT = 3
OUTPUT_LIMIT = 768
INITIAL_K = {"rag_first_agent": 6, "static_6": 6, "static_12": 12}
MATRIX_PLAN_DIGEST = "06d009ab79dad2ded8e7019f71aacf8435d8a9a5b6a508833193ccb936b14045"
NATURAL_PLAN_DIGEST = "adfed8fed57479c42bce72f9b5d1aa6fae10cdb3757b1394d958f25869cb5ddd"
_RESERVED = re.compile(r"^(SEARCH|ANSWER|CITE|ABSTAIN)(?![A-Za-z0-9_])")
_OTHER_BREAKS = "\r\v\f\x85\u2028\u2029"
CONTROL_FORMAT = ("Allowed now: {allowed}.\nRemaining: searches {searches_left}, decisions {decisions_left}, "
                  "output tokens {generation_tokens_left}, evidence tokens {evidence_tokens_left}.")


def control_text(control):
    allowed = "ANSWER or ABSTAIN" if control["mode"] == "final_only" else "SEARCH, ANSWER or ABSTAIN"
    return CONTROL_FORMAT.format(allowed=allowed, **control)


def parse_reader_action(raw):
    return _parse_reader_action(raw, allow_answer_gap=False)


def parse_answer_gap_v1(raw):
    """The P2 candidate accepts ASCII blank lines only between ANSWER and CITE."""
    return _parse_reader_action(raw, allow_answer_gap=True)


def _parse_reader_action(raw, *, allow_answer_gap):
    wire = raw.replace("\r\n", "\n")
    if any(c in wire for c in _OTHER_BREAKS):
        raise ActionError("invalid_reader_text")
    lines = [line.strip(" \t") for line in wire.split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    markers = [i for i, line in enumerate(lines) if _RESERVED.match(line)]
    last = len(lines) - 1
    if markers == [last]:
        if lines[last] == "ABSTAIN":
            return abstain_action()
        if lines[last].startswith("SEARCH:"):
            return validate_action({"action": "search", "query": lines[last][7:].strip(" \t")})
    if len(markers) == 2 and markers[1] == last:
        answer = markers[0]
        adjacent = answer == last - 1
        if (adjacent or allow_answer_gap and not any(lines[answer + 1:last])) and (
            lines[answer].startswith("ANSWER:") and lines[last].startswith("CITE:")
        ):
            return validate_action({"action": "finish", "answerable": True,
                                    "answer": lines[answer][7:].strip(" \t"),
                                    "citations": lines[last][5:].split()})
    raise ActionError("invalid_reader_text")
