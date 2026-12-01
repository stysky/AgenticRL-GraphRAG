"""Frozen 165 Qwen runtime and a single-attempt DeepSeek Reader transport."""

from importlib.metadata import version
import os
import sys
from time import perf_counter

from agrag_v2.contracts import digest, require, strict_json
from agrag_v2.platform import load_json, verify_file

from .app import release_profile
from .codec import NonThinkingCodec, UPSTREAM
from .engine_config import ENGINE, GPU_FRACTION, chosen_logprobs, effective_engine
from .profile import CONTEXT, EQ_REVISION, EQ_SAMPLING, PROTOCOL, verify_eq_model
from .workflow import ReaderOutputError


class LiveQwen:
    def __init__(self, model, adapter):
        self.model = model.resolve()
        self.adapter = adapter.resolve()

    def __enter__(self):
        require(sys.platform.startswith("linux"), "The live vLLM profile needs Linux with a compatible CUDA GPU")
        require(version("vllm") == "0.25.1" and version("transformers") == "5.5.4"
                and version("tokenizers") == "0.22.2", "Live inference needs the locked runtime dependencies")
        from vllm import LLM
        from vllm.lora.request import LoRARequest

        asset = release_profile()["checkpoint"]
        meta = load_json(verify_file(self.adapter / "checkpoint.json", asset["checkpoint_sha256"]))
        files = {name: meta["files"][name] for name in ("adapter_config.json", "adapter_model.safetensors")}
        require(meta["policy"] == asset["policy"] == digest([EQ_REVISION, PROTOCOL, EQ_SAMPLING, files]),
                "Adapter metadata did not identify batch 165")
        for name, sha in files.items():
            verify_file(self.adapter / name, sha)
        verify_eq_model(self.model, UPSTREAM)
        self.native = NonThinkingCodec(self.model)
        options = {**ENGINE, "enable_lora": True, "max_lora_rank": 8,
                   "worker_extension_cls": "budgeted_graphrag.attestation.P3AdapterAttestation"}
        self.llm = LLM(model=str(self.model), tokenizer=str(self.model), max_model_len=CONTEXT, **options)
        self.engine = self.llm.llm_engine
        try:
            self.actual = effective_engine(self.llm, self.native, CONTEXT, lora=True, gpu_fraction=GPU_FRACTION)
            self.request_adapter = LoRARequest(asset["policy"], 1, str(self.adapter))
            require(self.engine.add_lora(self.request_adapter) is True and set(self.engine.list_loras()) == {1},
                    "Frozen Adapter failed to load into the live engine")
            actual, = self.engine.collective_rpc("check_p3_active_adapter", args=(1, str(self.adapter)))
            require(len(actual) == 32, "Wrong packed Q/V adapter tensors")
            self.calls = 0
            self.identity = asset["policy"]
        except BaseException:
            self.engine.engine_core.shutdown(timeout=8)
            raise
        return self

    def generate(self, ids, seed, cap):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        require(not self.engine.has_unfinished_requests(), "Overlapping live Qwen decisions")
        sampling = SamplingParams(**EQ_SAMPLING, seed=seed, max_tokens=cap, output_kind=RequestOutputKind.FINAL_ONLY)
        sampling.update_from_generation_config(self.engine.input_processor.generation_config_fields, self.actual["eos"])
        require(all(getattr(sampling, k) == v for k,v in EQ_SAMPLING.items())
                and sampling.all_stop_token_ids == self.native.eos_ids and sampling.structured_outputs is None,
                "A sampling setting changed during dispatch")
        rid = f"qwen-{self.calls:03d}"
        self.calls += 1
        started = perf_counter()
        self.engine.add_request(rid, {"prompt_token_ids": ids}, sampling, lora_request=self.request_adapter)
        finished = []
        while self.engine.has_unfinished_requests():
            finished.extend(r for r in self.engine.step() if r.finished)
        reply, = finished
        generated, = reply.outputs
        require(reply.request_id == rid and reply.prompt_token_ids == ids, "Live prompt IDs differ from dispatch")
        output = list(generated.token_ids)
        return {"request_id": rid, "prompt_token_ids": ids, "output_token_ids": output,
                "finish_reason": generated.finish_reason, "stop_reason": generated.stop_reason,
                "latency_s": perf_counter() - started, "policy": self.identity,
                "sampled_logprobs": chosen_logprobs(output, generated.logprobs)}

    def __exit__(self, *_):
        self.engine.engine_core.shutdown(timeout=8)


class DeepSeekReader:
    def __enter__(self):
        from openai import OpenAI

        key = os.environ.get("DEEPSEEK_API_KEY")
        require(key is not None and key.strip(), "Set DEEPSEEK_API_KEY in the process environment")
        self.settings = release_profile()["reader"]
        self.client = OpenAI(base_url=self.settings["base_url"], api_key=key, timeout=self.settings["timeout_seconds"],
                             max_retries=self.settings["max_retries"])
        return self

    def invoke(self, request):
        s = self.settings
        require(request["purpose"] == "v3-reader" and request["max_tokens"] == s["max_tokens"],
                "Frozen Reader request contract changed")
        reply = self.client.chat.completions.create(
            model=s["model"], temperature=s["temperature"], seed=s["seed"], max_tokens=s["max_tokens"],
            response_format={"type": "json_object"}, extra_body={"thinking": {"type": s["thinking"]}},
            messages=[{"role": "system", "content": request["system"]}, {"role": "user", "content": request["user"]}],
        )
        choice, = reply.choices
        if choice.finish_reason != "stop" or not isinstance(choice.message.content, str):
            raise ReaderOutputError("Incomplete Reader response")
        try:
            draft = strict_json(choice.message.content)
        except ValueError as exc:
            raise ReaderOutputError("Invalid Reader JSON") from exc
        if not isinstance(draft, dict) or draft.get("status") not in ("answered", "insufficient"):
            raise ReaderOutputError("Invalid Reader response")
        return draft

    def __exit__(self, *_):
        self.client.close()
