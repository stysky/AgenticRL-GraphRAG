"""Execute one bounded Search/Finish Episode against injected adapters."""
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from threading import Thread
from time import perf_counter

from .contracts import (DENSE_FACT, GENERATION_TIMEOUT, READER, SEARCH_TIMEOUT, TRACE, ActionError, GenerationRequest,
                        digest, generation_payload, paired_seed, query_key, render, require, validate_action_permissions)
from .environment import EpisodeState, EvidencePackager, Frame, History, PackAllowance, plan_dispatch, protocol_receipt
from .interaction import protocol_spec, sampled_turn_end, turn_binding


class AlignmentError(ValueError):
    pass


class DeadlineExceeded(TimeoutError):
    def __init__(self, thread, outcome, cleanup, interrupted=False):
        super().__init__("Request interrupted" if interrupted else "Request exceeded its watchdog")
        self.thread = thread
        self.outcome = outcome
        self.cleanup = cleanup
        self.interrupted = interrupted


def timed_call(call, cancel, seconds):
    outcome = []

    def invoke():
        try:
            outcome.append((True, call()))
        except BaseException as exc:
            outcome.append((False, exc))

    worker = Thread(target=invoke, daemon=True)
    worker.start()
    interrupted = False
    try:
        worker.join(seconds)
    except KeyboardInterrupt:
        interrupted = True
    if worker.is_alive() or interrupted:
        try:
            cancel()
            cleanup = "cancel_requested"
        except Exception:
            cleanup = "cancel_failed"
        worker.join(1)
        raise DeadlineExceeded(worker, outcome, cleanup, interrupted)
    ok, value = outcome[0]
    if not ok:
        if isinstance(value, TimeoutError):
            cancel()
        raise value
    return value


@dataclass(frozen=True)
class EpisodeSpec:
    run_id: str
    episode_id: str
    plan_id: str
    root_seed: int
    repeat: int = 0
    slot: int = 0


class EpisodeTrace:
    def __init__(self, spec, event_sink=None, generation_sink=None):
        self.spec = spec
        self.events = []
        self.generations = []
        self.event_sink = event_sink
        self.generation_sink = generation_sink

    def event(self, kind, **payload):
        event = {
            "schema_version": TRACE, "run_id": self.spec.run_id, "episode_id": self.spec.episode_id,
            "sequence": len(self.events) + 1, "event_type": kind,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "payload": payload,
            "previous_event_digest": self.events[-1]["event_digest"] if self.events else None,
        }
        event["event_digest"] = digest(event)
        if self.event_sink is not None:
            self.event_sink(event)
        self.events.append(event)

    def generation(self, record):
        if self.generation_sink is not None:
            self.generation_sink(record)
        self.generations.append(record)


@dataclass
class EpisodeResult:
    terminal: dict
    trace: EpisodeTrace
    pending: DeadlineExceeded | None
    interrupted: bool


class Runtime:
    def __init__(self, engine, policy, tokenizer, sampling_digest, *, protocol, event_sink=None,
                 generation_sink=None, watchdog=timed_call, receipt_check=None, stop_on_action_error=False):
        self.contract = protocol_spec(protocol, runtime=True)
        require(getattr(policy, "protocol", protocol) == protocol, "Runtime and policy protocol mismatch")
        self.protocol_binding = protocol_receipt(protocol)
        self.engine = engine
        self.policy = policy
        self.tokenizer = tokenizer
        self.sampling_digest = sampling_digest
        self.protocol = protocol
        self.event_sink = event_sink
        self.generation_sink = generation_sink
        self.watchdog = watchdog
        self.receipt_check = receipt_check
        self.stop_on_action_error = stop_on_action_error

    def run(self, view, profile, spec, *, fixed_reading=None):
        episode = _Episode(self, view, profile, spec, fixed_reading)
        return episode.run()


class _Episode:
    def __init__(self, runtime, view, profile, spec, fixed_reading):
        self.runtime = runtime
        self.view = view
        self.profile = profile
        self.spec = spec
        self.fixed_reading = fixed_reading
        self.state = EpisodeState()
        self.history = History(runtime.tokenizer, protocol=runtime.protocol)
        self.reader = runtime.protocol == READER
        self.allowance = PackAllowance(self.history, profile.static, len(view.paragraphs) if self.reader else None)
        self.trace = EpisodeTrace(spec, runtime.event_sink, runtime.generation_sink)
        self.cost = {"search": [], "generation": []}
        self.search_rank_bindings = {}
        self.pending = None
        self.interrupted = False
        self.generation_started = False
        self.phase = "initialization"

    def _prepare(self, raw, *, static=False, initial=False):
        state, ledger = self.state, self.state.ledger
        require(state.mode in {"active", "initial_retrieval"}, "Current state does not allow retrieval")
        encoder_query = raw.strip()
        key = query_key(raw)
        retrieval_phase = ({"retrieval_phase": "initial" if initial else "followup"} if self.reader else {})
        if key in state.queries:
            first_status, refs = state.queries[key]
            frame = Frame("observation", "repeat_query" if self.reader else "no_new_evidence",
                          already=tuple(ref for ref in refs if ref in state.delivered))
            work = {"cache_hit": True, "logical": {}, "actual": {}, "ranked_occurrences": 0}
            self.cost["search"].append(work)
            self.trace.event("search_rank", raw_query=raw, encoder_query=encoder_query, query_key=key,
                             repeat=True, first_status=first_status, candidates=[], cost=work,
                             **({**retrieval_phase, "status": frame.value} if self.reader else {}),
                             **({"first_search_rank_digest": self.search_rank_bindings[key]}
                                if key in self.search_rank_bindings else {}))
            return frame
        self.phase = "initial_retrieval" if initial else "search"
        if initial:
            self.cost["initial_searches"] = 1
        engine = self.runtime.engine
        start = perf_counter()
        def prepare():
            if self.reader:
                profile = self.profile if initial else replace(self.profile, initial_k=None)
                excluded = frozenset(e["paragraph_id"] for e in state.delivered.values())
                ranked_result = engine.rank(self.view, encoder_query, profile, excluded=excluded)
            else:
                ranked_result = engine.rank(self.view, encoder_query, self.profile)
            observation = EvidencePackager().prepare(self.view, ranked_result, state, self.allowance, initial=initial)
            return ranked_result, observation

        ranked, prepared = self.runtime.watchdog(prepare, engine.cancel, SEARCH_TIMEOUT)
        frame = prepared.frame
        work = {**ranked.work, "body_materializations": prepared.body_materializations,
                "requested_backend": ranked.requested_backend, "effective_backend": ranked.effective_backend,
                "operation_wall_ms": (perf_counter() - start) * 1000, "delivered_bytes": 0, "delivered_tokens": 0}
        self.cost["search"].append(work)
        self.trace.event("search_rank", raw_query=raw, encoder_query=encoder_query, query_key=key, static=static,
                         repeat=False, candidates=[asdict(o) for o in prepared.candidates],
                         ranking=[asdict(item) for item in ranked.items], status=frame.value,
                         graph_trace_digest=ranked.graph_trace_digest, graph_trace=ranked.graph_trace,
                         reason=ranked.reason, cost=dict(work), **retrieval_phase)
        if ranked.work.get("profile_digest"):
            self.search_rank_bindings[key] = self.trace.events[-1]["event_digest"]
        self.trace.event("evidence_prepare", turn_index=ledger.decisions,
                         prepared=[asdict(e) for e in frame.evidence],
                         skipped_occurrences=prepared.skipped_occurrences, status=frame.value, **retrieval_phase)
        self.state.prepared = (key, frame.value, frame.evidence, frame.already, work)
        return frame

    def _ack(self, request, result, dispatch):
        if result.actual_prompt_token_ids != request.prompt_token_ids:
            raise AlignmentError("Actual prompt IDs differ from dispatch or are unavailable")
        if self.state.prepared is None:
            return
        key, status, evidence, already, work = self.state.prepared
        if self.reader:
            for entry, (start, end) in zip(evidence, dispatch.evidence_spans, strict=True):
                if not (0 <= start < end <= len(request.prompt_token_ids)
                        and render(entry.public) in self.runtime.tokenizer.decode(request.prompt_token_ids[start:end])):
                    raise AlignmentError("Complete original passage missing from actual input")
        delivered = {
            e.ref: {**asdict(e), "delivered_request_id": request.request_id, "token_span": span,
                    "snapshot_id": self.view.task.snapshot_id, "case_id": self.view.task.case_id}
            for e, span in zip(evidence, dispatch.evidence_spans, strict=True)
        }
        require(not delivered.keys() & self.state.delivered.keys(), "Evidence already committed")
        if delivered:
            self.trace.event("evidence_delivered", request_id=request.request_id, evidence=list(delivered.values()))
        self.state.delivered.update(delivered)
        self.state.ledger.evidence += sum(e.evidence_tokens for e in evidence)
        self.state.ledger.delivered += len(evidence)
        self.state.queries[key] = (status, tuple(e.ref for e in evidence) + already)
        work["delivered_bytes"] = sum(len(e.title.encode("utf-8")) + len(e.text.encode("utf-8")) for e in evidence)
        work["delivered_tokens"] = sum(e.evidence_tokens for e in evidence)
        self.state.prepared = None

    def _generate(self, dispatch):
        require(self.state.mode == dispatch.mode and dispatch.mode in {"active", "final_only"},
                "Current state does not allow generation")
        self.phase = "generation"
        self.generation_started = False
        policy = self.runtime.policy
        ledger = self.state.ledger
        ledger.decisions += 1
        turn = ledger.decisions
        request = GenerationRequest(
            request_id=f"{self.spec.episode_id}:{turn}", episode_id=self.spec.episode_id,
            turn_index=turn, policy_version=policy.version,
            prompt_token_ids=dispatch.ids, prompt_digest=digest(dispatch.ids), max_new_tokens=dispatch.max_new,
            seed=paired_seed(self.spec.root_seed, self.spec.plan_id, self.view.task.case_id,
                             self.spec.repeat, self.spec.slot, turn),
            sampling_config_digest=self.runtime.sampling_digest, tokenizer_signature=self.runtime.tokenizer.signature,
            interaction=turn_binding(self.runtime.protocol, dispatch.mode),
        )
        dispatch_log = {"request": generation_payload(request), "frame": dispatch.frame_text,
                        "evidence_spans": dispatch.evidence_spans, "append_span": dispatch.appended_frame_span,
                        "wrapper_close_span": dispatch.wrapper_close_span, "mode": dispatch.mode,
                        "protocol": self.runtime.protocol,
                        "protocol_digest": digest(self.runtime.protocol_binding)}
        if self.reader:
            dispatch_log["trusted_control"] = dispatch.trusted_control
        self.trace.event("generation_dispatch", **dispatch_log)
        self.trace.generation({"kind": "dispatch", "episode_id": request.episode_id, **dispatch_log})
        ledger.prompt_total += len(dispatch.ids)
        ledger.max_prompt = max(ledger.max_prompt, len(dispatch.ids))
        start = perf_counter()
        self.generation_started = True
        result = self.runtime.watchdog(lambda: policy.generate(request), lambda: policy.cancel(request.request_id),
                                       GENERATION_TIMEOUT)
        record = {"kind": "receipt", "episode_id": request.episode_id, "turn_index": turn,
                  "receipt": generation_payload(result),
                  "protocol": self.runtime.protocol, "protocol_digest": dispatch_log["protocol_digest"],
                  "policy_span": (len(dispatch.ids), len(dispatch.ids) + len(result.generated_token_ids))}
        self.trace.generation(record)
        self.trace.event("generation_receipt", request_id=result.request_id, finish_reason=result.finish_reason,
                         output_tokens=len(result.generated_token_ids), actual_prompt_digest=(
                             None if result.actual_prompt_token_ids is None else digest(result.actual_prompt_token_ids)),
                         sampled_eos=result.sampled_eos)
        ledger.generated += len(result.generated_token_ids)
        self.cost["generation"].append({
            "turn_index": turn, "input_tokens": len(dispatch.ids), "output_tokens": len(result.generated_token_ids),
            "elapsed_ms": result.elapsed_ms, "wall_ms": (perf_counter() - start) * 1000,
            "policy_version": result.policy_version, "device": getattr(policy, "device", "cpu"),
        })
        if (result.request_id != request.request_id or result.policy_version != request.policy_version
                or result.sampling_config_digest != request.sampling_config_digest
                or result.interaction != request.interaction
                or result.backend_signature != policy.backend_signature):
            raise AlignmentError("Request or policy identity mismatch")
        if self.runtime.receipt_check is not None:
            self.runtime.receipt_check(request, result, dispatch)
        self._ack(request, result, dispatch)
        tokenizer = self.runtime.tokenizer
        ids = result.generated_token_ids
        if (result.finish_reason not in {"length", "stop"} or len(ids) > request.max_new_tokens
                or tokenizer.decode(ids) != result.generated_text
                or result.sampled_eos != sampled_turn_end(ids, tokenizer.eos, result.finish_reason,
                                                          self.runtime.protocol)):
            raise AlignmentError("Invalid generated IDs/text/EOS receipt")
        self.history.prefix = request.prompt_token_ids + ids
        self.history.sampled_eos = result.sampled_eos
        payload_ids = ids[:-1] if result.sampled_eos else ids
        return tokenizer.decode(payload_ids), any(t in tokenizer.special_ids for t in payload_ids)

    def _run_turns(self):
        require(self.reader == (self.profile.backend == DENSE_FACT), "Reader protocol/backend mismatch")
        self.state.mode = "active"
        fixed_dispatch = None
        if self.fixed_reading is not None:
            fixed_dispatch, evidence = self.fixed_reading
            require(not self.reader and self.profile.static and fixed_dispatch.mode == "final_only",
                    "Fixed reading requires a single static final_only dispatch")
            self.trace.event("evidence_prepare", turn_index=0, prepared=[asdict(e) for e in evidence],
                             skipped_occurrences=[], status="fixed_reading")
            self.state.prepared = (None, "fixed_reading", evidence, (), {})
        elif self.reader:
            require(self.profile.initial_k is not None, "Missing Reader initial Top-K")
            self.state.mode = "initial_retrieval"
            frame = self._prepare(self.view.task.question, static=self.profile.static, initial=True)
            self.state.mode = "active"
        elif self.profile.static:
            frame = self._prepare(self.view.task.question, static=True)
            self.phase = "initialization"
        else:
            frame = Frame("initial", self.view.task.question)
        while True:
            self.phase = "prompt"
            self.generation_started = False
            dispatch = fixed_dispatch if fixed_dispatch is not None else plan_dispatch(frame, self.state, self.allowance)
            self.state.mode = dispatch.mode
            raw, special = self._generate(dispatch)
            try:
                if special:
                    raise ActionError(self.runtime.contract.special_token_error)
                action = self.runtime.contract.parser(raw)
                validate_action_permissions(action, self.state.mode, self.state.delivered)
            except ActionError as exc:
                code = str(exc)
                require(code in self.runtime.contract.feedback, "Unregistered feedback code")
                self.trace.event("action_parse", code=code, turn_index=self.state.ledger.decisions, mode=dispatch.mode)
                if self.runtime.stop_on_action_error:
                    return "failed_policy", code, None
                if self.state.mode == "final_only":
                    return "failed_policy", "final_invalid", None
                self.trace.event("feedback", code=code)
                frame = Frame("feedback", code)
                continue
            self.trace.event("action_parse", action=action, turn_index=self.state.ledger.decisions, mode=dispatch.mode)
            if action["action"] == "finish":
                self.trace.event("evidence_cited", refs=action["citations"])
                return "completed", "finish", action
            self.state.ledger.searches += 1
            frame = self._prepare(action["query"])

    def run(self):
        require(self.state.mode == "created", "Episode has already started")
        start = perf_counter()
        self.trace.event("reset", case_id=self.view.task.case_id, snapshot_id=self.view.task.snapshot_id,
                         visibility_digest=self.view.task.visibility_digest, policy_version=self.runtime.policy.version,
                         protocol=self.runtime.protocol, protocol_binding=self.runtime.protocol_binding,
                         tokenizer_signature=self.runtime.tokenizer.signature,
                         chat_template_digest=getattr(self.runtime.tokenizer, "template_digest", None))
        try:
            state, reason, action = self._run_turns()
        except (ValueError, TimeoutError, RuntimeError, OSError, KeyError, TypeError) as exc:
            state, action = "failed_infra", None
            if isinstance(exc, TimeoutError):
                reason = f"{self.phase}_timeout"
            elif isinstance(exc, AlignmentError):
                reason = "alignment"
            else:
                reason = f"{self.phase}_failure"
            self.trace.event("infrastructure_error", reason=reason, detail=str(exc))
            if isinstance(exc, DeadlineExceeded):
                self.interrupted = exc.interrupted
                self.pending = exc if exc.thread.is_alive() else None
                self.trace.event("request_cancel", cleanup=exc.cleanup, released=self.pending is None,
                                 interrupted=self.interrupted)
                if self.pending is None and exc.outcome:
                    ok, late = exc.outcome[0]
                    if ok and self.phase == "generation":
                        self.trace.generation({"kind": "late_receipt", "episode_id": self.spec.episode_id,
                                               "receipt": generation_payload(late)})
                    self.trace.event("late_result", phase=self.phase, returned=ok)
            if self.state.prepared is not None:
                self.trace.event("evidence_unconfirmed", refs=[e.ref for e in self.state.prepared[2]],
                                 status="unknown" if self.generation_started else "prepared")
        self.state.mode = state
        self.cost.update(asdict(self.state.ledger), wall_ms=(perf_counter() - start) * 1000)
        result = {"episode_id": self.spec.episode_id, "case_id": self.view.task.case_id,
                  "state": state, "termination_reason": reason, "final_action": action,
                  "valid_submission": action is not None, "last_policy_version": self.runtime.policy.version,
                  "decisions": self.state.ledger.decisions, "searches": self.state.ledger.searches,
                  "delivered_refs": list(self.state.delivered), "delivered": self.state.delivered,
                  "evidence_bundle": [self.state.delivered[r] for r in action["citations"]] if action else [],
                  "cost": self.cost}
        self.trace.event("terminal", state=state, reason=reason, valid_submission=action is not None,
                         final_action=action)
        result["trace_digest"] = self.trace.events[-1]["event_digest"]
        return EpisodeResult(result, self.trace, self.pending, self.interrupted)
