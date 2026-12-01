
"""Accepted and historical model wire protocols over the shared C04 actions."""
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256

from .contracts import ACTION, ACTION_TEXT_LIMIT, CITATION_LIMIT, CITATION_PATTERN, READER, parse_action, require
from .reader import parse_answer_gap_v1, parse_reader_action

LEGACY = ACTION
STRUCTURED = "agrag.search-finish-xgrammar/2.1-rc.1"
P1_THINKING = "p1-mq.think-reader/1"
P1_NON_THINKING = "p1-eq.non-thinking-reader/1"
P2_ANSWER_GAP = "p2-ab.non-thinking-reader-answer-gap/1"
CURRENT = READER
XGRAMMAR = "0.1.23"
ENGINE_GUIDANCE = {
    "guided_decoding_backend": "xgrammar",
    "guided_decoding_disable_fallback": True,
}
TURN_INSTRUCTIONS = {
    "active": "Choose Search for a missing fact, or Finish. Give only the requested answer and cite supplied passages.",
    "final_only": "Finish now. Give only the requested answer and cite supplied passages. If evidence is insufficient, refuse.",
}

JSON_FEEDBACK = ("invalid_json", "invalid_action", "invalid_citation", "action_not_allowed")
READER_FEEDBACK = ("invalid_reader_text", "invalid_action", "invalid_citation", "action_not_allowed")


@dataclass(frozen=True)
class ProtocolSpec:
    id: str
    parser: Callable[[str], dict]
    parser_version: str
    prompt_version: str
    feedback: tuple[str, ...]
    wire: str
    usage: str

    @property
    def special_token_error(self):
        return "invalid_json" if self.wire == "json" else "invalid_reader_text"


PROTOCOLS = {
    LEGACY: ProtocolSpec(LEGACY, parse_action, "c04-json-strict/1", "c07-json/2.0", JSON_FEEDBACK, "json", "historical"),
    STRUCTURED: ProtocolSpec(STRUCTURED, parse_action, "c04-json-strict/1", "c07-xgrammar-cue/2.1-rc.1",
                             JSON_FEEDBACK, "json", "historical"),
    READER: ProtocolSpec(READER, parse_reader_action, "c14-reader-strict/1", READER, READER_FEEDBACK, "text", "current"),
    P1_THINKING: ProtocolSpec(P1_THINKING, parse_reader_action, "c14-reader-strict/1", READER,
                              READER_FEEDBACK, "text", "study"),
    P1_NON_THINKING: ProtocolSpec(P1_NON_THINKING, parse_reader_action, "c14-reader-strict/1", READER,
                                  READER_FEEDBACK, "text", "study"),
    P2_ANSWER_GAP: ProtocolSpec(P2_ANSWER_GAP, parse_answer_gap_v1, "c16-answer-gap/1", READER,
                               READER_FEEDBACK, "text", "study"),
}


def protocol_spec(protocol, *, runtime=False):
    require(isinstance(protocol, str) and protocol in PROTOCOLS, "Unknown interaction protocol")
    spec = PROTOCOLS[protocol]
    require(not runtime or spec.usage != "study", "Study protocol requires its explicit historical adapter")
    return spec

# Limit decoded Unicode scalars, including standard JSON escapes and paired surrogates.
# XGrammar 0.1.23's JSON Schema maxLength translation does not accept escaped quotes.
_STRING_RULES = r'''
char ::= [^"\\\x00-\x1F] | "\\" escape
escape ::= ["\\/bfnrt] | "u" (bmp | [dD] [89a-bA-B] hex hex "\\u" [dD] [c-fC-F] hex hex)
bmp ::= [0-9a-cA-Ce-fE-F] hex hex hex | [dD] [0-7] hex hex
hex ::= [0-9a-fA-F]
'''


def guided_grammar(mode):
    require(mode in TURN_INSTRUCTIONS, "Invalid guided generation mode")
    branches = "answered | refused"
    search = ""
    if mode == "active":
        branches = "search | " + branches
        search = r'search ::= "{\"action\":\"search\",\"query\":" text "}"' + "\n"
    return (
        "root ::= " + branches + "\n" + search
        + r'answered ::= "{\"action\":\"finish\",\"answerable\":true,\"answer\":" text ",\"citations\":[" ref ("," ref)'
        + f'{{0,{CITATION_LIMIT - 1}}} "]' + '}"\n'
        + r'refused ::= "{\"action\":\"finish\",\"answerable\":false,\"answer\":\"\",\"citations\":[]}"' + "\n"
        + r'text ::= "\"" char' + f'{{1,{ACTION_TEXT_LIMIT}}} ' + r'"\""' + "\n"
        + r'ref ::= "\"" "' + CITATION_PATTERN[0] + '" ' + CITATION_PATTERN[1:] + r' "\""' + "\n"
        + _STRING_RULES
    )


def turn_binding(protocol, mode):
    protocol_spec(protocol, runtime=True)
    require(mode in TURN_INSTRUCTIONS, "Invalid generation mode")
    if protocol == LEGACY:
        return None
    if protocol == READER:
        return {"protocol": protocol, "mode": mode}
    grammar_hash = sha256(guided_grammar(mode).encode("utf-8")).hexdigest()
    return {"protocol": protocol, "mode": mode, "grammar_sha256": grammar_hash}


def sampled_turn_end(ids, eos, finish_reason, protocol):
    # vLLM V1 checks the length cap before checking the EOS token.
    return bool(ids and ids[-1] == eos and (finish_reason == "stop"
                or protocol in (STRUCTURED, READER) and finish_reason == "length"))


def sampling_profile(protocol, base):
    protocol_spec(protocol, runtime=True)
    if protocol in (LEGACY, READER):
        return base
    return {**base, "grammar": {"protocol": protocol, "engine": ENGINE_GUIDANCE, "xgrammar": XGRAMMAR,
                               "turns": {mode: turn_binding(protocol, mode) for mode in TURN_INSTRUCTIONS},
                               "probability_evidence": "unavailable", "training_eligible": False}}
