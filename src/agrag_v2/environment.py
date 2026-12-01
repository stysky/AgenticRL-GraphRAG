"""Prepare C04 model frames and account for C05 budget before dispatch."""
from dataclasses import dataclass, field, replace
from importlib.resources import files

from . import reader
from .contracts import (ACTION, CONTEXT, DECISIONS, EVIDENCE_TOKENS, FEEDBACK_TOKENS, FINAL_RESERVE, READER,
                        INITIAL, OBSERVATION_TOKENS, PARAGRAPHS, SEARCHES, TOTAL_OUTPUT,
                        TURN_OUTPUT, digest, render, require)
from .interaction import LEGACY, TURN_INSTRUCTIONS, protocol_spec

PROMPT = files("agrag_v2").joinpath("prompt.txt").read_bytes().decode("utf-8")
START = "<|im_start|>"
END = "<|im_end|>"
USER_FRAME = START + "user\n"
ASSISTANT_FRAME = START + "assistant\n"
SYSTEM_FRAME = START + "system\n"
FRAME_END = END + "\n"
PROMPT_DIGEST = digest({"system_prompt": PROMPT, "system_frame": SYSTEM_FRAME, "user_frame": USER_FRAME,
                        "assistant_frame": ASSISTANT_FRAME, "frame_end": FRAME_END,
                        "append_closing_frame": "omit end when the backend sampled EOS, retain newline",
                        "serialization": "C04.2 ordered, compact, angle-escaped JSON"})


def prompt_signature(protocol):
    protocol_spec(protocol, runtime=True)
    if protocol == LEGACY:
        return PROMPT_DIGEST
    if protocol == READER:
        return digest({"parent_frames": PROMPT_DIGEST, "protocol": READER, "prompt": reader.PROMPT,
                       "control_format": reader.CONTROL_FORMAT})
    return digest({"parent": PROMPT_DIGEST, "protocol": protocol, "system_cue_before_assistant": TURN_INSTRUCTIONS})


def protocol_receipt(protocol):
    spec = protocol_spec(protocol, runtime=True)
    return {"id": protocol, "wire": spec.wire, "action_schema": ACTION, "parser_version": spec.parser_version,
            "prompt_version": spec.prompt_version, "prompt_digest": prompt_signature(protocol),
            "feedback_codes": list(spec.feedback)}


@dataclass
class TokenLedger:
    decisions: int = 0
    searches: int = 0
    generated: int = 0
    evidence: int = 0
    prompt_total: int = 0
    max_prompt: int = 0
    delivered: int = 0


@dataclass(frozen=True)
class Evidence:
    ref: str
    title: str
    text: str
    occurrence_id: str
    paragraph_id: str
    source_idx: int
    content_digest: str
    prepared_turn: int
    evidence_tokens: int
    raw_text_tokens: int

    @property
    def public(self):
        return {"ref": self.ref, "title": self.title, "text": self.text}


@dataclass
class EpisodeState:
    mode: str = "created"
    ledger: TokenLedger = field(default_factory=TokenLedger)
    delivered: dict = field(default_factory=dict)
    queries: dict = field(default_factory=dict)
    prepared: tuple | None = None


@dataclass(frozen=True)
class Frame:
    kind: str
    value: str
    evidence: tuple[Evidence, ...] = ()
    already: tuple[str, ...] = ()
    skipped: int = 0
    question: str | None = None

    def payload(self, ctl):
        if self.kind == "initial":
            return {"question": self.value, "control": ctl}
        if self.kind == "feedback":
            return {"type": "feedback", "code": self.value, "control": ctl}
        observation = self.observation()
        if self.question is not None:
            return {"question": self.question, "observation": observation, "control": ctl}
        return {**observation, "control": ctl}

    def observation(self):
        return {"type": "observation", "status": self.value,
                "evidence": [e.public for e in self.evidence],
                "already_delivered_refs": list(self.already), "skipped_budget": self.skipped}


@dataclass(frozen=True)
class Dispatch:
    ids: tuple[int, ...]
    exact_frame_tokens: int
    evidence_spans: tuple[tuple[int, int], ...]
    max_new: int
    mode: str
    frame_text: str
    appended_frame_span: tuple[int, int]
    wrapper_close_span: tuple[int, int] | None
    trusted_control: str | None = None


@dataclass
class History:
    tokenizer: object
    prefix: tuple[int, ...] = ()
    sampled_eos: bool = False
    protocol: str = LEGACY

    def append(self, frame, control, max_new, *, spans=True):
        model_frame = frame.payload(control)
        is_reader = self.protocol == READER
        if is_reader:
            model_frame.pop("control")
        payload = render(model_frame)
        system_prompt = reader.PROMPT if is_reader else PROMPT
        if frame.kind == "initial" or frame.question is not None:
            require(not self.prefix, "Initial frame must start an Episode")
            header = SYSTEM_FRAME + system_prompt + FRAME_END + USER_FRAME
            close = None
        else:
            header = ("" if self.sampled_eos else END) + "\n" + USER_FRAME
            close = None if self.sampled_eos else (len(self.prefix), len(self.prefix) + 1)
        instruction = (reader.control_text(control) if is_reader else
                       TURN_INSTRUCTIONS[control["mode"]] if self.protocol != LEGACY else None)
        cue = "" if instruction is None else SYSTEM_FRAME + instruction + FRAME_END
        text = header + payload + FRAME_END + cue + ASSISTANT_FRAME
        render_initial = getattr(self.tokenizer, "initial_prompt", None)
        if not self.prefix and render_initial is not None:
            locked = (render_initial(system_prompt, payload) if instruction is None
                      else render_initial(system_prompt, payload, instruction=instruction))
            require(locked == text, "Initial frame differs from the locked tokenizer chat template")
            text = locked
        tokens, offsets = self.tokenizer.encode_offsets(text)
        if close is not None:
            require(tokens[0] == self.tokenizer.eos, "Append wrapper does not start with the locked EOS")
        evidence_spans = []
        if frame.evidence and spans:
            # C04 evidence array begins at a fixed field position. Match ordered JSON objects
            # after that key so source text cannot supply a false span.
            cursor = len(header) + payload.index('"evidence":[') + len('"evidence":[')
            for entry in frame.evidence:
                item = render(entry.public)
                end = cursor + len(item)
                require(text[cursor:end] == item, "Evidence serialization span mismatch")
                touched = [i for i, (left, right) in enumerate(offsets) if left < end and right > cursor]
                require(touched, "No token offsets for evidence object")
                evidence_spans.append((len(self.prefix) + touched[0], len(self.prefix) + touched[-1] + 1))
                cursor = end + 1
        end = len(self.prefix) + len(tokens)
        return Dispatch(self.prefix + tokens, len(tokens), tuple(evidence_spans), max_new,
                        control["mode"], payload, (len(self.prefix), end), close, instruction if is_reader else None)


@dataclass(frozen=True)
class PackAllowance:
    history: History
    static: bool = False
    visible_paragraphs: int | None = None


def _control(ledger, mode, frame, allowance):
    is_reader = allowance.history.protocol == READER
    static = allowance.static
    return {"mode": mode, "searches_left": 0 if static else (reader.SEARCH_LIMIT if is_reader else SEARCHES) - ledger.searches,
            "decisions_left": (1 if static else reader.DECISION_LIMIT if is_reader else DECISIONS) - ledger.decisions,
            "generation_tokens_left": (TURN_OUTPUT if static else reader.OUTPUT_LIMIT if is_reader else TOTAL_OUTPUT) - ledger.generated,
            "evidence_tokens_left": EVIDENCE_TOKENS - ledger.evidence - sum(e.evidence_tokens for e in frame.evidence)}


def plan_dispatch(frame, state, allowance, *, enforce=True, spans=True):
    ledger = state.ledger
    ctl = _control(ledger, "active", frame, allowance)
    max_new = min(TURN_OUTPUT, ctl["generation_tokens_left"])
    history = allowance.history
    exhausted = (allowance.visible_paragraphs is not None
                 and ledger.delivered + len(frame.evidence) >= allowance.visible_paragraphs)
    force_final = (allowance.static or state.mode == "final_only" or exhausted or frame.value == "no_visible_evidence"
                   and frame.kind == "observation" or ctl["searches_left"] == 0 or ctl["decisions_left"] < 2
                   or ctl["evidence_tokens_left"] <= 0 or ctl["generation_tokens_left"] < max_new + FINAL_RESERVE)
    if not force_final:
        active = history.append(frame, ctl, max_new, spans=spans)
        force_final = len(active.ids) + max_new + FEEDBACK_TOKENS + FINAL_RESERVE > CONTEXT
    if force_final:
        ctl["mode"] = "final_only"
        result = history.append(frame, ctl, max_new, spans=spans)
    else:
        result = active
    if enforce:
        require(max_new > 0 and len(result.ids) + max_new <= CONTEXT, "Context/output reservation exceeded")
        if frame.kind == "initial" or frame.question is not None:
            initial = result if frame.question is None else history.append(
                Frame("initial", frame.question), ctl, max_new, spans=False)
            require(len(initial.ids) <= INITIAL, "Initial prompt exceeds profile limit")
        elif frame.kind == "feedback" or not frame.evidence:
            require(result.exact_frame_tokens <= FEEDBACK_TOKENS, "Feedback or empty Observation exceeds frame limit")
        if result.trusted_control is not None and history.prefix:
            require(len(history.tokenizer.encode(SYSTEM_FRAME + result.trusted_control + FRAME_END + ASSISTANT_FRAME))
                    <= FEEDBACK_TOKENS, "Reader control exceeds frame limit")
        require(observation_tokens(frame, result, history) <= OBSERVATION_TOKENS,
                "Observation exceeds profile limit")
    return result


def observation_tokens(frame, dispatch, history):
    if frame.kind != "observation":
        return 0
    text = dispatch.frame_text
    if dispatch.trusted_control is not None:
        payload = render(frame.observation())
        return len(history.tokenizer.encode(payload + FRAME_END + SYSTEM_FRAME + dispatch.trusted_control + FRAME_END))
    if frame.question is not None:
        from .contracts import strict_json
        text = render({**frame.observation(), "control": strict_json(text)["control"]})
    return len(history.tokenizer.encode(text))


@dataclass(frozen=True)
class PreparedObservation:
    frame: Frame
    candidates: tuple
    skipped_occurrences: tuple[str, ...]
    body_materializations: int


class EvidencePackager:
    def prepare(self, view, ranked, state, allowance, *, initial=False, max_paragraphs=PARAGRAPHS):
        question = view.task.question if allowance.static or initial else None
        candidates = () if ranked.status is not None else ranked.items[:ranked.candidate_k]
        canonical = {}
        for occurrence in view.occurrences:
            canonical.setdefault(occurrence.paragraph_id, occurrence)
        seen = set()
        delivered_by_pid = {record["paragraph_id"]: ref for ref, record in state.delivered.items()}
        frame = Frame("observation", ranked.status or "no_new_evidence", question=question)
        skipped = []
        materializations = 0
        tokenizer = allowance.history.tokenizer
        allowances = ((allowance, replace(allowance, static=not allowance.static))
                      if initial and ranked.candidate_k == reader.INITIAL_K["static_6"] else (allowance,))

        def fits_frame(candidate_frame):
            for limits in allowances:
                sent = plan_dispatch(candidate_frame, state, limits, enforce=False, spans=False)
                if (len(sent.ids) + TURN_OUTPUT > CONTEXT
                        or observation_tokens(candidate_frame, sent, limits.history) > OBSERVATION_TOKENS):
                    return False
                if initial:
                    control = _control(state.ledger, sent.mode, candidate_frame, limits)
                    base = limits.history.append(Frame("initial", question), control, sent.max_new, spans=False)
                    if len(base.ids) > INITIAL:
                        return False
            return True
        for candidate in candidates:
            pid = candidate.occurrence.paragraph_id
            if pid in seen:
                continue
            seen.add(pid)
            if pid in delivered_by_pid:
                frame = replace(frame, already=frame.already + (delivered_by_pid[pid],))
                continue
            occ = canonical[pid]
            body = view.paragraphs[pid]
            public = {"ref": occ.ref, "title": body["title"], "text": body["text"]}
            count = len(tokenizer.encode(render(public)))
            materializations += 1
            fits = (state.ledger.evidence + sum(e.evidence_tokens for e in frame.evidence) + count <= EVIDENCE_TOKENS
                    and state.ledger.delivered + len(frame.evidence) < max_paragraphs)
            if fits:
                entry = Evidence(**public, paragraph_id=pid, occurrence_id=occ.occurrence_id,
                                 source_idx=occ.source_idx, content_digest=body["content_digest"],
                                 prepared_turn=state.ledger.decisions, evidence_tokens=count,
                                 raw_text_tokens=len(tokenizer.encode(body["text"])))
                trial = replace(frame, value="ok", evidence=frame.evidence + (entry,))
                if fits_frame(trial):
                    frame = trial
                    continue
            skipped.append(candidate.occurrence.occurrence_id)
            frame = replace(frame, skipped=len(skipped))
        if not frame.evidence and skipped:
            frame = replace(frame, value="evidence_budget_blocked")
        # Counts/status and already-delivered refs can grow the final suffix. If the
        # final frame crosses a boundary, remove trailing prepared items only.
        while frame.evidence:
            if fits_frame(frame):
                break
            skipped.append(frame.evidence[-1].occurrence_id)
            evidence = frame.evidence[:-1]
            frame = replace(frame, evidence=evidence, skipped=len(skipped),
                            value="ok" if evidence else "evidence_budget_blocked")
        if initial:
            require(fits_frame(frame), "Initial frame exceeds the shared Reader budget")
        return PreparedObservation(frame, tuple(c.occurrence for c in candidates), tuple(skipped), materializations)
