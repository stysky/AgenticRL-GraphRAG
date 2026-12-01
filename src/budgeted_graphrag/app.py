"""Assemble the frozen search and Reader workflow without lab paths or credentials."""

from pathlib import Path
from types import MappingProxyType

from agrag_v2.contracts import digest, index, require
from agrag_v2.data import occurrence, paragraph
from agrag_v2.knowledge import CaseTask, CaseView, Occurrence
from agrag_v2.platform import file_sha, load_json, rows, write_json, write_rows

from ._legacy.retrieval import load_retriever
from .profile import EQ_BUDGET, EQ_SAMPLING
from .ranking import BACKEND, INDEX, NAME, ROOT_SEED, LegacyRanker
from .reader_scope import scoped_answer
from .workflow import DEFAULT_PROTOCOL, FORMAT_PROMPT, SECOND_SEARCH_GUIDANCE, ReaderOutputError, SearchReaderEpisode


def release_profile():
    profile = load_json(Path(__file__).with_name("release-lock.json"))
    require(profile["profile"] == DEFAULT_PROTOCOL and profile["budget"] == EQ_BUDGET and profile["sampling"] == EQ_SAMPLING
            and profile["prompts"] == {"main": digest(FORMAT_PROMPT), "followup": digest(SECOND_SEARCH_GUIDANCE)},
            "The installed runtime differs from the release lock")
    return profile


class GraphAssets:
    def __init__(self, path, *, verified_release):
        profile = release_profile()
        identities = {name: file_sha(path / name) for name in INDEX}
        self.snapshot_id = "s_" + digest(identities)
        if verified_release:
            require(identities == profile["index_files"] and self.snapshot_id == profile["snapshot"],
                    "Graph files do not match the frozen release")
        documents = index(rows(path / "documents.jsonl"), "id")
        self.chunks, bodies = {}, {}
        for item in rows(path / "chunks.jsonl"):
            chunk_id = item["id"]
            require(chunk_id not in self.chunks, "Duplicate original chunk ID")
            body = paragraph(documents[item["document_id"]]["title"], item["text"], chunk_id, digest(item["text"]))
            pid = body["paragraph_id"]
            self.chunks[chunk_id] = pid
            bodies.setdefault(pid, MappingProxyType(body))
        require(0 < len(bodies) <= 999, "The case corpus exceeds the stable reference range")
        if verified_release:
            require(len(self.chunks) == 827 and len(documents) == 772, "Frozen corpus capacity changed")
        self.paragraphs = MappingProxyType(bodies)
        self.visibility = digest(list(bodies))
        self.ranker = load_retriever(path, graph_enabled=True)
        self.reader = load_retriever(path, graph_enabled=False)

    def request(self, frame):
        ranked = self.ranker.retrieve(frame["query"], top_k=12)
        return {"hits": [[hit.chunk_id, hit.score] for hit in ranked.evidence], "diagnostics": vars(ranked.diagnostics)}

    def open_case(self, question):
        case_id = digest(question)[:32]
        task = CaseTask(case_id, question, self.snapshot_id, self.visibility)
        occurrences = tuple(Occurrence(**occurrence(NAME, case_id, i, pid, i + 1, body["legacy_paragraph_id"]))
                            for i, (pid, body) in enumerate(self.paragraphs.items()))
        return CaseView(task, occurrences, self.paragraphs, MappingProxyType({}), (), 0, 0, "absent", BACKEND)


class ReaderWire:
    def __init__(self, invoke):
        self.invoke = invoke

    def chat_json(self, system, user, max_tokens, purpose):
        draft = self.invoke({"system": system, "user": user, "max_tokens": max_tokens, "purpose": purpose})
        if not isinstance(draft, dict) or draft.get("status") not in ("answered", "insufficient"):
            raise ReaderOutputError("Invalid Reader response")
        return draft


def answer(question, graph, native, generate, invoke_reader):
    require(question.strip(), "Please supply a nonempty question")
    view = graph.open_case(question)
    slot = {"episode_id": view.task.case_id, "plan_id": DEFAULT_PROTOCOL, "root_seed": ROOT_SEED,
            "repeat": 0, "slot": 0, "first_bodies": None}

    def read(q, delivered, invoke):
        return scoped_answer(graph.reader, q, delivered, ReaderWire(invoke))

    episode = SearchReaderEpisode(slot, view, LegacyRanker(graph, graph), native, generate, read, invoke_reader)
    return episode.run()


def result_payload(result, *, execution):
    terminal = result.terminal
    action = terminal["final_action"]
    reader = next((e["payload"] for e in result.trace.events if e["event_type"] == "reader_result"), {})
    citations = []
    if action:
        for cite in reader.get("citations", []):
            if cite["ref"] in action["citations"]:
                citations.append({**cite, "title": terminal["delivered"][cite["ref"]]["title"]})
    return {"execution": execution, "profile": DEFAULT_PROTOCOL, "state": terminal["state"],
            "reason": terminal["termination_reason"], "answer": action["answer"] if action else None,
            "answerable": action["answerable"] if action else None, "citations": citations,
            "searches": terminal["searches"], "model_decisions": terminal["decisions"]}


def save_trace(path, result, summary):
    path.mkdir(parents=True, exist_ok=False)
    write_json(path / "result.json", summary)
    write_json(path / "episode.json", result.terminal)
    write_rows(path / "events.jsonl", result.trace.events)
    write_rows(path / "generations.jsonl", result.trace.generations)
