"""Release asset and sampling identity."""

from hashlib import sha1

from agrag_v2.contracts import digest, require
from agrag_v2.interaction import P2_ANSWER_GAP
from agrag_v2.platform import file_sha, load_json, safe_child, verify_file

EQ_BUDGET = {'active': 1024, 'context': 16384, 'decisions': 3, 'episode': 3072, 'evidence': 4096, 'final': 1024, 'paragraphs': 12, 'searches': 2}
EQ_SAMPLING = {'detokenize': False, 'frequency_penalty': 0, 'ignore_eos': False, 'logprobs': 0, 'min_p': 0, 'min_tokens': 0, 'n': 1, 'presence_penalty': 0, 'repetition_penalty': 1, 'stop': [], 'stop_token_ids': [248044], 'temperature': 1, 'top_k': -1, 'top_p': 1}
CONTEXT = EQ_BUDGET["context"]
PROTOCOL = P2_ANSWER_GAP

EQ_REPO = "Qwen/Qwen3.5-4B"


EQ_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


EQ_MODEL_SHA = "752f776231adbad03fc41bbaf87cca92684f4c335a9133a795e825bb80600927"


EQ_VOCAB_SIZE = 248320


def verify_eq_model(model, lock_path, *, tokenizer_only=False):
    up = load_json(verify_file(lock_path, EQ_MODEL_SHA))
    require((up["repo"], up["revision"]) == (EQ_REPO, EQ_REVISION), "Wrong official Qwen3.5 identity")
    identity = {}
    for entry in up["files"]:
        name = entry["path"]
        if tokenizer_only and name.endswith(".safetensors"):
            continue
        local = safe_child(model, name)
        require(local.is_file() and local.stat().st_size == entry["bytes"], f"Wrong size or missing model file: {name}")
        hashed = file_sha(local)
        if entry["sha256"]:
            require(hashed == entry["sha256"], f"Official LFS hash mismatch: {name}")
        else:
            content = local.read_bytes()
            blob = sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
            require(blob == entry["blob_id"], f"Official Git blob mismatch: {name}")
        identity[name] = hashed
    config = load_json(model / "config.json")
    text = config["text_config"]
    index = load_json(model / "model.safetensors.index.json")
    weight_files = {row["path"] for row in up["files"] if row["path"].endswith(".safetensors")}
    require(config["architectures"] == ["Qwen3_5ForConditionalGeneration"] and config["model_type"] == "qwen3_5"
            and text["model_type"] == "qwen3_5_text" and text["dtype"] == "bfloat16" and text["eos_token_id"] == 248044
            and text["vocab_size"] == EQ_VOCAB_SIZE and text["max_position_embeddings"] >= EQ_BUDGET["context"]
            and set(index["weight_map"].values()) == weight_files,
            "Unexpected Qwen3.5 BF16 architecture or weight index")
    return identity

def verify_sampled_logprobs(record):
    from math import isfinite
    values = record.get("sampled_logprobs")
    require(isinstance(values, list) and len(values) == len(record["output_token_ids"])
            and all(type(value) in (int, float) and isfinite(value) and value <= 0 for value in values),
            "Missing or invalid selected-token behavior probabilities")
