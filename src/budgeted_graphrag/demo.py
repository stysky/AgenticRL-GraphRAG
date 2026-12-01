"""Synthetic, offline demonstration of the same search and Reader pipeline."""

from pathlib import Path
import re
from tempfile import TemporaryDirectory

from agrag_v2.contracts import digest, require
from agrag_v2.platform import write_json, write_rows

from ._legacy.graph import EvidenceGraph
from ._legacy.schema import Chunk, Document, RelationAssertion
from .app import GraphAssets, answer
from .codec import CHAT_EOS, CHAT_START, CLOSE_THINK, MODEL_EOS, NATIVE_SUFFIX, NonThinkingCodec, OPEN_THINK


QUESTION = "In what city was the director of the film Glass Signal born?"
FILM = "Glass Signal is a fictional film directed by Mira Vale."
PERSON = "Mira Vale was born in Lake Rowan."


class FixtureCodec:
    signature = digest("scripted unicode demonstration")
    eos_id = eos = CHAT_EOS
    eos_ids = frozenset((CHAT_EOS, MODEL_EOS))
    vocab_size = tokenizer_vocab_size = 248320
    markers = {"<|im_start|>": CHAT_START, "<|im_end|>": CHAT_EOS, "<|endoftext|>": MODEL_EOS,
               "<think>": OPEN_THINK, "</think>": CLOSE_THINK}
    marker_text = {v: k for k, v in markers.items()}
    parts = re.compile("|".join(map(re.escape, markers)) + r"|[\s\S]")
    special_ids = frozenset(markers.values())

    def encode(self, text):
        return self.encode_offsets(text)[0]

    def decode(self, ids):
        return "".join(self.marker_text[t] if t in self.marker_text else chr(t) for t in ids)

    def encode_offsets(self, text):
        tokens, offsets = [], []
        for match in self.parts.finditer(text):
            part = match.group()
            tokens.append(self.markers[part] if part in self.markers else ord(part))
            offsets.append(match.span())
        return tuple(tokens), tuple(offsets)

    def native(self, messages):
        frames = [f'<|im_start|>{m["role"]}\n{m["content"]}<|im_end|>\n' for m in NonThinkingCodec.project(messages)]
        return list(self.encode("".join(frames)+NATIVE_SUFFIX))


def build_demo_index(path):
    passages = ["Glass Signal", "Mira Vale", *[f"Glass Signal production note {i}" for i in range(1,10)]]
    notes = [FILM, PERSON, *[f"This Glass Signal film production note {i} describes the prop display and the location of the set."
                             for i in range(1,10)]]
    docs, chunks = [], []
    for i, (title, text) in enumerate(zip(passages, notes, strict=True)):
        docs.append(Document(id=f"d{i}", title=title, source_uri=f"urn:fixture:{i}", content_hash=digest(text)))
        chunks.append(Chunk(id=f"c{i}", document_id=f"d{i}",text=text,start=0,end=len(text),order=0))
    facts = [RelationAssertion.model_validate(row) for row in (
        {"id":"r-director","subject_ref":{"kind":"document","id":"d0","name":"Glass Signal"},
         "predicate_raw":"directed by","predicate_norm":"directed_by","status":"typed",
         "object_ref":{"kind":"entity","name":"Mira Vale"},"evidence":{"chunk_id":"c0","start":0,"end":len(FILM),"quote":FILM}},
        {"id":"r-birthplace","subject_ref":{"kind":"document","id":"d1","name":"Mira Vale"},
         "predicate_raw":"born in","predicate_norm":"place_of_birth","status":"typed",
         "object_ref":{"kind":"value","value":"Lake Rowan","value_type":"text"},
         "evidence":{"chunk_id":"c1","start":0,"end":len(PERSON),"quote":PERSON}},
    )]
    for name, entries in (("documents",docs),("chunks",chunks),("relations",facts),("mentions",[])):
        write_rows(path / f"{name}.jsonl", (item.model_dump(mode="json") for item in entries))
    write_json(path / "manifest.json", {"type":"synthetic-demo","source":"fictional examples defined in demo.py"})
    EvidenceGraph.from_records(docs,chunks,facts).save(path / "graph")


def demo(decisions=None):
    native = FixtureCodec()
    scripted = iter(decisions or (
        "Known: Mira Vale directed Glass Signal.\nMissing: Mira Vale's birthplace.\nSEARCH: Mira Vale birthplace", "STOP",
    ))

    def generate(ids, _seed, cap):
        line = next(scripted)
        tokens = [*native.encode(line), native.eos_id]
        require(len(tokens) <= cap, "Fixture generation exceeds the standard budget")
        return {"prompt_token_ids":ids,"output_token_ids":tokens,"finish_reason":"stop","stop_reason":None,
                "latency_s":0.0,"sampled_logprobs":[0.0]*len(tokens)}

    def reader_draft(request):
        require(FILM in request["user"] and PERSON in request["user"], "Reader did not receive both passages")
        return {"status":"answered","answer":"Lake Rowan","answer_claim_id":"c2","used_relation_ids":[],
                "claims":[{"claim_id":"c1","text":"Glass Signal was directed by Mira Vale.","importance":"supporting",
                           "evidence_ids":["evidence:c0"]},
                          {"claim_id":"c2","text":PERSON,"importance":"critical","evidence_ids":["evidence:c1"]}],
                "citations":[{"evidence_id":"evidence:c0","quote":FILM},{"evidence_id":"evidence:c1","quote":PERSON}]}

    with TemporaryDirectory(prefix="budgeted-graphrag-") as temp:
        path = Path(temp)
        build_demo_index(path)
        return answer(QUESTION, GraphAssets(path, verified_release=False), native, generate, reader_draft)
