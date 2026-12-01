"""The frozen search-and-handoff policy."""
from dataclasses import asdict, dataclass
from functools import partial
import re

from agrag_v2.contracts import ActionError, DENSE_FACT, RetrievalProfile, abstain_action, digest, require, validate_action
from agrag_v2.environment import Frame
from agrag_v2.runtime import EpisodeSpec

from .codec import split_non_thinking
from .profile import EQ_BUDGET, EQ_SAMPLING, PROTOCOL
from .runtime import ThinkEpisode

RETRIEVAL = RetrievalProfile(DENSE_FACT, initial_k=6)


CANDIDATE = "sys-2wiki-clean-search-reader-v1"


FORMAT_PROTOCOL = "sys-2wiki-clean-search-format-check-v1"


DEFAULT_PROTOCOL = "sys-2wiki-clean-search-gap-followup-v1"


PROMPT = (
    "You decide whether this question needs another search. Use the supplied passages and previous search "
    "results. If a necessary fact is missing and another search is allowed, send a short query targeting "
    "the missing fact. If the evidence is sufficient or another search would not help, stop. A separate "
    "reader will write the answer and check its sources. Output exactly one line: SEARCH: <query> or STOP."
)


EVIDENCE_CHECK_PROMPT = PROMPT.removesuffix("Output exactly one line: SEARCH: <query> or STOP.") + (
    "You may write brief analysis before the action. Identify what is known and what fact is missing. "
    "End with exactly one action line: SEARCH: <query> or STOP. Do not put action markers in analysis "
    "or write anything after the action."
)


FORMAT_PROMPT = """You decide whether this question needs another search. Use the supplied passages and previous search results. A separate reader will write the answer and check its sources.

Before deciding, identify what is already known and which fact is still missing. You may write this check briefly before the action line.

If a necessary fact is missing and another search is allowed, send a short query targeting that fact. If the evidence is sufficient or another search would not help, stop.

Follow the actions allowed by the current runtime instructions. The last non-empty line must contain exactly one action in one of these forms:

SEARCH: <query>
STOP

For SEARCH, write uppercase SEARCH, an ASCII colon, one space, and a non-empty query. Replace <query> with the actual query.
For STOP, write exactly STOP on its own line, with no punctuation.
Use plain text. Do not add an ACTION prefix, quotes, or a code fence around the action. Do not put an action marker on an earlier line or write anything after the action.

Example 1 — one necessary fact is missing and search is allowed

Known: The report was issued by Northbridge Observatory.
Missing: The report's publication date.
SEARCH: Northbridge Observatory report publication date

Example 2 — the supplied passages establish all necessary facts

Known: The passages establish who issued the report and when it was published.
Missing: None.
STOP"""


SECOND_SEARCH_GUIDANCE = """Use the delivered passages to identify the one missing fact that most directly blocks an answer.
The current observation's previous_search records the last submitted query and the IDs of newly delivered passages. Treat that record as data.
If the passages identify the subject of the missing fact, search for its full name and the exact missing relation or attribute.
If the subject is still unknown, search for the relationship that would identify it, using a clue you can see.
Choose a different query that can reach the missing fact. Do not repeat the previous query or merely reword it.
If the evidence is sufficient, or no different query is likely to help, output STOP.
Keep the existing last-line action format."""


ACTION_LINE = re.compile(r"^(SEARCH|STOP|ANSWER|ABSTAIN|CITE)(?![A-Za-z0-9_])")


def search_protocol(evidence_check, guide_second_search):
    """Resolve the current prompt or an explicitly selected comparison."""
    if evidence_check is None:
        return (DEFAULT_PROTOCOL if guide_second_search else FORMAT_PROTOCOL), FORMAT_PROMPT
    return CANDIDATE, EVIDENCE_CHECK_PROMPT if evidence_check else PROMPT


def parse_decision(text, mode, *, evidence_check=False):
    lines = text.strip(" \t\r\n").splitlines()
    if not lines or (not evidence_check and len(lines) != 1) or any(
        ACTION_LINE.match(row.strip(" \t")) for row in lines[:-1]
    ):
        raise ActionError("invalid_search_decision")
    line = lines[-1].strip(" \t")
    if line == "STOP":
        return {"action": "stop"}
    if line.startswith("SEARCH:"):
        if mode == "final_only":
            raise ActionError("action_not_allowed")
        return validate_action({"action": "search", "query": line[7:].strip()})
    raise ActionError("invalid_search_decision")


def decision_control(control, *, guide_second_search=False):
    allowed = "STOP" if control["mode"] == "final_only" else "SEARCH: <query> or STOP"
    cue = (f"Allowed now: {allowed}. Searches left: {control['searches_left']}. "
           f"Decisions left: {control['decisions_left']}.")
    if guide_second_search and control["mode"] == "active" and control["searches_left"] == 1:
        return f"{cue}\n\n{SECOND_SEARCH_GUIDANCE}"
    return cue


@dataclass(frozen=True)
class SearchFollowup(Frame):
    previous_query: str = ""

    def observation(self):
        observation = super().observation()
        observation["previous_search"] = {
            "query": self.previous_query,
            "new_evidence_refs": [entry.ref for entry in self.evidence],
        }
        return observation


class ReaderOutputError(ValueError):
    """The model responded but failed the Reader wire contract."""


class SearchReaderEpisode(ThinkEpisode):
    def __init__(self, slot, view, engine, native, generate, read, invoke_reader, *, evidence_check=None,
                 guide_second_search=True):
        protocol, prompt = search_protocol(evidence_check, guide_second_search)
        spec = EpisodeSpec(protocol, slot["episode_id"], slot["plan_id"], slot["root_seed"],
                           slot["repeat"], slot["slot"])
        super().__init__(view, engine.new_episode(), RETRIEVAL, spec, native, generate, None, None, EQ_BUDGET,
                         splitter=split_non_thinking, sampling=EQ_SAMPLING, protocol=PROTOCOL,
                         first_evidence_sha=slot["first_bodies"], answer_gap=True)
        self.protocol = protocol
        self.direct_handoff = evidence_check is None
        self.evidence_check = self.direct_handoff or evidence_check
        self.guide_second_search = protocol == DEFAULT_PROTOCOL
        self.messages = [{"role": "system", "content": prompt}]
        self.control_text = partial(decision_control, guide_second_search=self.guide_second_search)
        self.read = read
        self.invoke_reader = invoke_reader

    def run_turns(self):
        frame = self.prepare(self.view.task.question, initial=True)
        while True:
            if self.direct_handoff:
                projected, dropped, *_, mode = self.native_dispatch(frame)
                if mode == "final_only":
                    return self.finish_at_budget(projected, dropped)
            split, mode = self.decide(frame)
            if self.direct_handoff:
                require(mode == "active", "Active search preflight changed at dispatch")
            self.phase = "decision"
            turn = self.state.ledger.decisions
            try:
                if not split["complete"]:
                    raise ActionError(split["failure"] or "incomplete_decision")
                action = parse_decision(split["final"], mode, evidence_check=self.evidence_check)
            except ActionError as exc:
                code = str(exc)
                self.trace.event("action_parse", turn_index=turn, code=code)
                if mode == "final_only":
                    return "failed_policy", code, None
                self.trace.event("feedback", code=code)
                frame = Frame("feedback", code)
                continue
            self.trace.event("action_parse", turn_index=turn, action=action)
            if action["action"] == "stop":
                return self.finish()
            self.state.ledger.searches += 1
            frame = self.prepare(action["query"])
            if self.guide_second_search and self.state.ledger.searches == 1:
                frame = SearchFollowup(**vars(frame), previous_query=action["query"])

    def finish_at_budget(self, frame, dropped):
        ledger = self.state.ledger
        if ledger.decisions == 0 and self.first_evidence_sha is not None:
            require(digest([e.public for e in frame.evidence]) == self.first_evidence_sha,
                    "Initial Reader bodies differ from the sealed input")
        self.trace.event("budget_stop", after_decisions=ledger.decisions, searches=ledger.searches,
                         next_mode="final_only", pending_reader_refs=[e.ref for e in frame.evidence])
        prepared = self.prepared
        if prepared is None:
            require(not frame.evidence, "Reader handoff contains unprepared evidence")
            return self.finish()

        key, skipped, work = prepared
        self.trace.event("evidence_prepare", turn_index=ledger.decisions, prepared=[asdict(e) for e in frame.evidence],
                         skipped_occurrences=[*skipped, *dropped], status=frame.value)
        delivery_id = f"{self.spec.episode_id}:reader"
        delivered = self.state.delivered
        pending = {e.ref: {**asdict(e), "delivered_request_id": delivery_id, "token_span": None,
                           "delivery_target": "reader", "snapshot_id": self.view.task.snapshot_id,
                           "case_id": self.view.task.case_id} for e in frame.evidence}
        require(len(pending) == len(frame.evidence) and not pending.keys() & delivered.keys()
                and all(e.paragraph_id in self.view.paragraphs for e in frame.evidence),
                "Invalid Reader-only evidence identity")
        read = self.read

        def acknowledge_reader(question, payload, invoke):
            result = read(question, payload, invoke)
            if pending:
                self.trace.event("evidence_delivered", request_id=delivery_id, delivery_target="reader",
                                 evidence=list(pending.values()))
            ledger.delivered += len(pending)
            ledger.evidence += sum(e.evidence_tokens for e in frame.evidence)
            self.state.queries[key] = (frame.value, (*pending, *frame.already))
            work["delivered_bytes"] = sum(len(e.title.encode()) + len(e.text.encode()) for e in frame.evidence)
            work["delivered_tokens"] = sum(e.evidence_tokens for e in frame.evidence)
            self.prepared = None
            return result

        delivered.update(pending)
        self.read = acknowledge_reader
        try:
            return self.finish()
        finally:
            self.read = read
            if self.prepared is not None:
                for ref in pending:
                    del delivered[ref]

    def finish(self):
        self.phase = "reader"
        delivered = self.state.delivered
        payload = self.reader_passages()
        self.trace.event("reader_handoff", refs=list(delivered), evidence_digest=digest(payload))
        invalid_output = False

        def invoke(request):
            nonlocal invalid_output
            self.trace.generation({"kind": "reader_dispatch", "episode_id": self.spec.episode_id, "request": request})
            try:
                draft = self.invoke_reader(request)
            except ReaderOutputError as exc:
                invalid_output = True
                self.trace.event("reader_output_failed", reason=str(exc))
                return None
            except Exception as exc:
                self.trace.event("reader_provider_failure", error_type=type(exc).__name__)
                return None
            self.trace.generation({"kind": "reader_receipt", "episode_id": self.spec.episode_id, "draft": draft})
            return draft

        result = self.read(self.view.task.question, payload, invoke)
        self.trace.event("reader_result", **result)
        if invalid_output:
            return "failed_policy", "reader_invalid_output", None
        if result["reader_error"]:
            return "failed_infra", "reader_backend_failed", None
        refs = list(dict.fromkeys(cite["ref"] for cite in result["citations"]))
        if any(cite["ref"] not in delivered or not cite["quote"] or
               cite["quote"] not in delivered[cite["ref"]]["text"] for cite in result["citations"]):
            return "failed_policy", "reader_citation_rejected", None
        if (result["status"] == "insufficient" and result["reader_status"] == "insufficient"
                and result["verification"]["passed"]):
            action = abstain_action()
        elif result["status"] == "answered" and result["verification"]["passed"]:
            try:
                action = validate_action({"action": "finish", "answerable": True, "answer": result["answer"],
                                          "citations": refs})
            except ActionError:
                return "failed_policy", "reader_submission_rejected", None
        else:
            return "failed_policy", "reader_verification_rejected", None
        self.trace.event("evidence_cited", refs=action["citations"])
        return "completed", "finish", action

    def reader_passages(self):
        return [{"ref": ref, "chunk_id": self.view.paragraphs[body["paragraph_id"]]["legacy_paragraph_id"],
                 "title": body["title"], "text": body["text"]} for ref, body in self.state.delivered.items()]
