"""BF16 vLLM settings and chosen-token receipts."""
from math import isfinite

from agrag_v2.contracts import require

GPU_FRACTION = .52


ENGINE = {"dtype": "bfloat16", "enforce_eager": True, "language_model_only": True,
          "enable_prefix_caching": False, "gpu_memory_utilization": GPU_FRACTION,
          "tensor_parallel_size": 1, "max_num_seqs": 1, "enable_lora": False,
          "generation_config": "vllm", "logprobs_mode": "processed_logprobs", "trust_remote_code": False}


def effective_engine(llm, codec, context, *, lora=False, max_num_seqs=1, gpu_fraction=None):
    engine = llm.llm_engine
    cfg = engine.vllm_config
    token = llm.get_tokenizer()
    text_only = cfg.model_config.multimodal_config
    actual = {"dtype": str(cfg.model_config.dtype), "context": cfg.model_config.max_model_len,
              "eager": cfg.model_config.enforce_eager, "prefix_caching": cfg.cache_config.enable_prefix_caching,
              "gpu_memory_utilization": cfg.cache_config.gpu_memory_utilization,
              "tensor_parallel_size": cfg.parallel_config.tensor_parallel_size,
              "max_num_seqs": cfg.scheduler_config.max_num_seqs, "lora": cfg.lora_config is not None,
              "guided_decoding": None, "eos": token.eos_token_id,
              "language_model_only": text_only is not None and text_only.language_model_only,
              "generation_config": cfg.model_config.generation_config, "logprobs_mode": cfg.model_config.logprobs_mode}
    expected = {"dtype": "torch.bfloat16", "context": context, "eager": True,
                "prefix_caching": False, "gpu_memory_utilization": GPU_FRACTION if gpu_fraction is None else gpu_fraction,
                "tensor_parallel_size": 1, "max_num_seqs": max_num_seqs, "lora": lora, "guided_decoding": None, "eos": codec.eos_id,
                "language_model_only": True, "generation_config": "vllm", "logprobs_mode": "processed_logprobs"}
    require(actual == expected and not cfg.structured_outputs_config.reasoning_parser and cfg.speculative_config is None
            and token.chat_template == codec.chat_template and engine.renderer.get_eos_token_id() == codec.eos_id,
            "Effective Qwen3.5 inference configuration differs from the fixed lexical profile")
    return actual


def chosen_logprobs(output_ids, engine_rows):
    if engine_rows is None or len(engine_rows) != len(output_ids):
        return None
    result = []
    for token, row in zip(output_ids, engine_rows, strict=True):
        entry = row.get(token) if hasattr(row, "get") else None
        value = getattr(entry, "logprob", None)
        if type(value) not in (int, float) or not isfinite(value) or value > 0:
            return None
        result.append(float(value))
    return result
