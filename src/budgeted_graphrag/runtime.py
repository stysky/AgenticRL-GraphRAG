"""Original native decision, budget, and evidence handoff core."""
from dataclasses import asdict, replace
from time import perf_counter

from agrag_v2 import reader
from agrag_v2.contracts import (
    DENSE_FACT, FEEDBACK_TOKENS, READER, SEARCH_TIMEOUT,
    ActionError, digest, paired_seed, query_key, render, require, validate_action_permissions,
)
from agrag_v2.environment import FRAME_END, USER_FRAME, EpisodeState, EvidencePackager, Frame, History, PackAllowance
from agrag_v2.interaction import P2_ANSWER_GAP, protocol_spec
from agrag_v2.runtime import AlignmentError, DeadlineExceeded, EpisodeResult, EpisodeTrace, timed_call

from .profile import verify_sampled_logprobs


def checked_action(split, mode, delivered, parser):
    if not split["complete"]:
        raise ActionError(split["failure"] or "incomplete_final")
    return validate_action_permissions(parser(split["final"]), mode, delivered)


def action_outcome(split, mode, delivered, parser):
    try:
        return {"action": checked_action(split, mode, delivered, parser)}
    except ActionError as exc:
        return {"code": str(exc)}


class ThinkEpisode:
    def __init__(self, view, engine, profile, spec, codec, generate, event_sink, generation_sink, budget,
                 *, splitter, sampling, protocol, first_evidence_sha=None,
                 answer_gap=False):
        self.contract = protocol_spec(protocol)
        require(self.contract.usage == "study" and answer_gap == (protocol == P2_ANSWER_GAP),
                "Study adapter and parser do not match the explicit protocol")
        require(profile.backend == DENSE_FACT and (
            profile.initial_k in {6, 12} and answer_gap if profile.static else profile.initial_k == 6
        ), "Unexpected candidate retrieval profile")
        self.view = view
        self.engine = engine
        self.profile = profile
        self.spec = spec
        self.codec = codec
        self.generate = generate
        self.budget = budget
        self.splitter = splitter
        self.sampling = sampling
        self.protocol = protocol
        self.answer_gap = answer_gap
        self.first_evidence_sha = first_evidence_sha
        self.control_text = reader.control_text
        self.state = EpisodeState(mode="active")
        self.trace = EpisodeTrace(spec, event_sink, generation_sink)
        self.messages = [{"role": "system", "content": reader.PROMPT}]
        self.cost = {"search": [], "generation": [], "initial_searches": 0}
        self.phase = "initial_retrieval"
        self.prepared = None

    def prepare(self, raw, *, initial=False):
        self.phase = "initial_retrieval" if initial else "search"
        key = query_key(raw)
        phase = "initial" if initial else "followup"
        if key in self.state.queries:
            first_status, refs = self.state.queries[key]
            frame = Frame("observation", "repeat_query", already=refs)
            cost = {"cache_hit": True, "logical": {}, "actual": {}, "ranked_occurrences": 0,
                    "operation_wall_ms": 0.0}
            self.cost["search"].append(cost)
            self.trace.event("search_rank", retrieval_phase=phase, raw_query=raw, encoder_query=raw.strip(),
                             query_key=key, repeat=True, first_status=first_status, status=frame.value,
                             candidates=[], cost=cost)
            return frame

        start = perf_counter()
        profile = self.profile if initial else replace(self.profile, initial_k=None)
        excluded = frozenset(e["paragraph_id"] for e in self.state.delivered.values())

        def rank_and_pack():
            ranked = self.engine.rank(self.view, raw.strip(), profile, excluded=excluded)
            # Project only the next frame into the deployed whole-passage packager.
            # The candidate checks its actual native history separately below.
            projection = replace(self.state, ledger=replace(self.state.ledger, generated=0))
            allowance = PackAllowance(History(self.codec, protocol=READER), static=self.profile.static,
                                      visible_paragraphs=len(self.view.paragraphs))
            packed = EvidencePackager().prepare(self.view, ranked, projection, allowance, initial=initial,
                                                max_paragraphs=self.budget["paragraphs"])
            return ranked, packed

        ranked, packed = timed_call(rank_and_pack, self.engine.cancel, SEARCH_TIMEOUT)
        frame = packed.frame
        work = {**ranked.work, "body_materializations": packed.body_materializations,
                "requested_backend": ranked.requested_backend, "effective_backend": ranked.effective_backend,
                "operation_wall_ms": (perf_counter() - start) * 1000, "delivered_bytes": 0, "delivered_tokens": 0}
        self.cost["search"].append(work)
        self.cost["initial_searches"] += int(initial)
        self.trace.event("search_rank", retrieval_phase=phase, raw_query=raw, encoder_query=raw.strip(),
                         query_key=key, repeat=False, candidates=[asdict(o) for o in packed.candidates],
                         ranking=[asdict(item) for item in ranked.items], status=frame.value,
                         graph_trace_digest=ranked.graph_trace_digest, reason=ranked.reason, cost=dict(work))
        self.prepared = (key, packed.skipped_occurrences, work)
        return frame

    def native_dispatch(self, frame):
        ledger = self.state.ledger
        active, final, context = (self.budget[k] for k in ("active", "final", "context"))
        remaining = self.budget["episode"] - ledger.generated
        dropped = []
        while True:
            evidence_tokens = sum(e.evidence_tokens for e in frame.evidence)
            delivered_count = ledger.delivered + len(frame.evidence)
            require(ledger.evidence + evidence_tokens <= self.budget["evidence"] and delivered_count <= self.budget["paragraphs"],
                    "Candidate evidence budget exceeded")
            control = {
                "mode": "active",
                "searches_left": self.budget["searches"] - ledger.searches,
                "decisions_left": self.budget["decisions"] - ledger.decisions,
                "generation_tokens_left": remaining,
                "evidence_tokens_left": self.budget["evidence"] - ledger.evidence - evidence_tokens,
            }
            body = frame.payload(control)
            del body["control"]
            payload = render(body)
            user = {"role": "user", "content": payload}
            force_final = (control["searches_left"] == 0 or control["decisions_left"] < 2
                           or control["evidence_tokens_left"] <= 0 or delivered_count >= self.budget["paragraphs"]
                           or delivered_count >= len(self.view.paragraphs)
                           or frame.value == "no_visible_evidence"
                           or remaining < active + final)
            if not force_final:
                cue, messages, ids = self.native_frames(user, control)
                if len(ids) + active + FEEDBACK_TOKENS + final <= context:
                    return frame, dropped, payload, cue, messages, ids, active, control["mode"]
            control["mode"] = "final_only"
            cue, messages, ids = self.native_frames(user, control)
            if remaining >= final and len(ids) + final <= context:
                return frame, dropped, payload, cue, messages, ids, final, control["mode"]
            require(frame.evidence, "Native prompt cannot reserve its terminal generation budget")
            last = frame.evidence[-1]
            dropped.append(last.occurrence_id)
            frame = replace(frame, evidence=frame.evidence[:-1], skipped=frame.skipped + 1,
                            value="ok" if len(frame.evidence) > 1 else "evidence_budget_blocked")

    def native_frames(self, user, control):
        cue = self.control_text(control)
        messages = [*self.messages, user, {"role": "system", "content": cue}]
        return cue, messages, tuple(self.codec.native(messages))

    def acknowledge(self, frame, payload, ids, request_id):
        text = self.codec.decode(ids)
        wrapper = USER_FRAME + payload + FRAME_END
        index = text.rfind(wrapper)
        if index < 0:
            raise AlignmentError("Native prompt did not contain the full current user frame")
        if any(render({k: e[k] for k in ("ref", "title", "text")}) not in text
               for e in self.state.delivered.values()):
            raise AlignmentError("Prior delivered body missing from the actual native history")
        if self.prepared is None:
            return
        key, _, work = self.prepared
        delivered = {}
        if frame.evidence:
            encoded, offsets = self.codec.encode_offsets(text)
            if tuple(encoded) != ids:
                raise AlignmentError("Native receipt does not round-trip for evidence offsets")
            cursor = index + len(USER_FRAME) + payload.index('"evidence":[') + len('"evidence":[')
            for entry in frame.evidence:
                item = render(entry.public)
                end = cursor + len(item)
                touched = [i for i, (left, right) in enumerate(offsets) if left < end and right > cursor]
                if not touched or text[cursor:end] != item:
                    raise AlignmentError("Exact passage not found at its observation position")
                span = (touched[0], touched[-1] + 1)
                if item not in self.codec.decode(ids[span[0]:span[1]]):
                    raise AlignmentError("Complete original passage missing from actual input")
                delivered[entry.ref] = {**asdict(entry), "delivered_request_id": request_id, "token_span": span,
                                        "snapshot_id": self.view.task.snapshot_id, "case_id": self.view.task.case_id}
                cursor = end + 1
        require(not delivered.keys() & self.state.delivered.keys(), "Evidence already acknowledged")
        if delivered:
            self.trace.event("evidence_delivered", request_id=request_id, evidence=list(delivered.values()))
        ledger = self.state.ledger
        self.state.delivered.update(delivered)
        self.state.queries[key] = (frame.value, (*delivered, *frame.already))
        ledger.evidence += sum(e.evidence_tokens for e in frame.evidence)
        ledger.delivered += len(delivered)
        work["delivered_bytes"] = sum(len(e.title.encode("utf-8")) + len(e.text.encode("utf-8"))
                                      for e in frame.evidence)
        work["delivered_tokens"] = sum(e.evidence_tokens for e in frame.evidence)
        self.prepared = None

    def decide(self, frame):
        self.phase = "prompt"
        frame, dropped, payload, cue, messages, ids, cap, mode = self.native_dispatch(frame)
        ledger = self.state.ledger
        if ledger.decisions == 0 and self.first_evidence_sha is not None:
            require(digest([e.public for e in frame.evidence]) == self.first_evidence_sha,
                    "Initial delivered bodies or references differ from the sealed input")
        if self.prepared is not None:
            self.trace.event("evidence_prepare", turn_index=ledger.decisions, prepared=[asdict(e) for e in frame.evidence],
                             skipped_occurrences=[*self.prepared[1], *dropped], status=frame.value)
        ledger.decisions += 1
        turn = ledger.decisions
        request_id = f"{self.spec.episode_id}:{turn}"
        seed = paired_seed(self.spec.root_seed, self.spec.plan_id, self.view.task.case_id,
                           self.spec.repeat, self.spec.slot, turn)
        request = {"request_id": request_id, "turn_index": turn, "seed": seed, "max_new_tokens": cap,
                   "prompt_token_ids": ids, "prompt_digest": digest(ids), "protocol": self.protocol, "mode": mode,
                   "tokenizer_signature": self.codec.signature, "sampling_config_digest": digest(self.sampling)}
        self.trace.event("generation_dispatch", request_id=request_id, turn_index=turn, max_new_tokens=cap,
                         prompt_digest=request["prompt_digest"], mode=mode, trusted_control=cue)
        dispatch = {"kind": "dispatch", "episode_id": self.spec.episode_id, "request": request, "message_history": messages}
        if self.first_evidence_sha is not None:
            dispatch["native_messages"] = self.codec.project(messages)
        self.trace.generation(dispatch)
        ledger.prompt_total += len(ids)
        ledger.max_prompt = max(ledger.max_prompt, len(ids))
        self.phase = "generation"
        rpc_started = perf_counter()
        receipt = self.generate(list(ids), seed, cap)
        record = {**receipt, "local_rpc_wall_s": perf_counter() - rpc_started}
        self.trace.generation({"kind": "receipt", "episode_id": self.spec.episode_id, "request_id": request_id,
                               "turn_index": turn, "receipt": record})
        if self.sampling.get("logprobs") == 0:
            verify_sampled_logprobs(record)
        if tuple(record["prompt_token_ids"]) != ids:
            raise AlignmentError("Actual Think prompt differs from dispatch")
        self.acknowledge(frame, payload, ids, request_id)
        split = self.splitter(self.codec, record, list(ids), cap)
        self.messages = messages
        if split["complete"]:
            self.messages = [*messages, {"role": "assistant", "content": split["final"]}]
        output_count = len(record["output_token_ids"])
        ledger.generated += output_count
        self.cost["generation"].append({"turn_index": turn, "input_tokens": len(ids), "output_tokens": output_count,
                                        "thinking_tokens": len(split["thinking_token_ids"]),
                                        "final_tokens": len(split["final_token_ids"]),
                                        "latency_s": record["latency_s"], "complete": split["complete"]})
        self.trace.generation({"kind": "split", "episode_id": self.spec.episode_id, "request_id": request_id,
                               "turn_index": turn, **split})
        self.trace.event("generation_receipt", request_id=request_id, output_tokens=output_count,
                         finish_reason=record["finish_reason"], stop_reason=record["stop_reason"],
                         sampled_eos=split["sampled_eos"], actual_prompt_digest=request["prompt_digest"])
        return split, mode

    def run_turns(self):
        frame = self.prepare(self.view.task.question, initial=True)
        while True:
            split, mode = self.decide(frame)
            turn = self.state.ledger.decisions
            outcome = action_outcome(split, mode, self.state.delivered, self.contract.parser)
            if self.answer_gap:
                strict = action_outcome(split, mode, self.state.delivered, reader.parse_reader_action)
                require("action" not in strict or strict == outcome, "Candidate changed an original legal action")
                self.trace.event("reader_dual_parse", turn_index=turn, strict=strict, compatible=outcome)
            self.trace.event("action_parse", turn_index=turn, **outcome)
            if "code" in outcome:
                code = outcome["code"]
                if mode == "final_only":
                    return "failed_policy", code, None
                self.trace.event("feedback", code=code)
                frame = Frame("feedback", code)
                continue
            action = outcome["action"]
            if action["action"] == "finish":
                self.trace.event("evidence_cited", refs=action["citations"])
                return "completed", "finish", action
            self.state.ledger.searches += 1
            frame = self.prepare(action["query"])

    def run(self):
        start = perf_counter()
        self.trace.event("reset", case_id=self.view.task.case_id, snapshot_id=self.view.task.snapshot_id,
                         visibility_digest=self.view.task.visibility_digest, protocol=self.protocol)
        pending, interrupted = None, False
        try:
            state, reason, action = self.run_turns()
        except (ValueError, TypeError, RuntimeError, OSError, KeyError, TimeoutError, KeyboardInterrupt) as exc:
            state, action = "failed_infra", None
            interrupted = isinstance(exc, KeyboardInterrupt) or isinstance(exc, DeadlineExceeded) and exc.interrupted
            reason = ("interrupted" if interrupted else "alignment" if isinstance(exc, AlignmentError)
                      else f"{self.phase}_timeout" if isinstance(exc, TimeoutError) else f"{self.phase}_failure")
            if isinstance(exc, DeadlineExceeded) and exc.thread.is_alive():
                pending = exc
            self.trace.event("infrastructure_error", reason=reason, detail=str(exc))
            if self.prepared is not None:
                self.trace.event("evidence_unconfirmed", status="unknown" if self.phase == "generation" else "prepared")
        ledger = self.state.ledger
        self.cost.update(asdict(ledger), wall_ms=(perf_counter() - start) * 1000)
        terminal = {"episode_id": self.spec.episode_id, "case_id": self.view.task.case_id, "state": state,
                    "termination_reason": reason, "final_action": action, "valid_submission": action is not None,
                    "decisions": ledger.decisions, "searches": ledger.searches,
                    "delivered_refs": list(self.state.delivered), "delivered": self.state.delivered,
                    "evidence_bundle": [self.state.delivered[r] for r in action["citations"]] if action else [],
                    "cost": self.cost}
        self.trace.event("terminal", state=state, reason=reason, valid_submission=action is not None,
                         final_action=action)
        terminal["trace_digest"] = self.trace.events[-1]["event_digest"]
        return EpisodeResult(terminal, self.trace, pending, interrupted)
