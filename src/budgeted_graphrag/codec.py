"""Locked Qwen3.5 native text prompts and actual Non-Thinking receipt boundaries."""

from pathlib import Path

from agrag_v2 import reader
from agrag_v2.contracts import digest, require
from agrag_v2.platform import load_json

from .profile import CONTEXT, EQ_REVISION, EQ_VOCAB_SIZE, verify_eq_model

UPSTREAM = Path(__file__).with_name("model-lock.json")
MODEL_EOS = 248044
CHAT_START = 248045
CHAT_EOS = 248046
OPEN_THINK, CLOSE_THINK = 248068, 248069
NATIVE_SUFFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
PROJECTION = "latest-trusted-cue-in-leading-system/1"


class NonThinkingCodec:
    eos_id = eos = CHAT_EOS
    open_id, close_id = OPEN_THINK, CLOSE_THINK
    eos_ids = frozenset({MODEL_EOS, CHAT_EOS})
    vocab_size = EQ_VOCAB_SIZE

    def __init__(self, model, upstream=UPSTREAM):
        from transformers import AddedToken, PreTrainedTokenizerFast

        verified = verify_eq_model(model, upstream, tokenizer_only=True)
        tokenizer_config = load_json(model / "tokenizer_config.json")
        self.chat_template = (model / "chat_template.jinja").read_bytes().decode("utf-8")
        added = {int(i): AddedToken(**item) for i, item in tokenizer_config["added_tokens_decoder"].items()}
        self._tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=str(model / "tokenizer.json"), chat_template=self.chat_template,
            eos_token=tokenizer_config["eos_token"], pad_token=tokenizer_config["pad_token"],
            model_max_length=tokenizer_config["model_max_length"], clean_up_tokenization_spaces=False,
            added_tokens_decoder=added,
        )
        declared = {i: item.content for i, item in added.items()}
        self.special_ids = frozenset(declared)
        self.tokenizer_vocab_size = len(self._tokenizer)
        expected = {MODEL_EOS: "<|endoftext|>", CHAT_START: "<|im_start|>", CHAT_EOS: "<|im_end|>",
                    OPEN_THINK: "<think>", CLOSE_THINK: "</think>"}
        require(self._tokenizer.is_fast and self._tokenizer.eos_token_id == CHAT_EOS
                and self.tokenizer_vocab_size == max(declared) + 1 <= self.vocab_size
                and all(declared.get(i) == marker and self.encode(marker) == (i,) for i, marker in expected.items())
                and all(self._tokenizer.convert_tokens_to_ids(marker) == i for i, marker in declared.items()),
                "Qwen3.5 text vocabulary, EOS or native protocol marks differ")
        self.template_sha256 = verified["chat_template.jinja"]
        self.signature = digest({"revision": EQ_REVISION, "template_sha256": self.template_sha256,
                                 "tokenizer_sha256": verified["tokenizer.json"],
                                 "tokenizer_config_sha256": verified["tokenizer_config.json"],
                                 "projection": PROJECTION, "enable_thinking": False,
                                 "eos_ids": sorted(self.eos_ids), "special_ids": sorted(self.special_ids)})

    def encode(self, text):
        return tuple(self._tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False))

    def decode(self, token_ids):
        return self._tokenizer.decode(list(token_ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def encode_offsets(self, text):
        encoded = self._tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                                  truncation=False, verbose=False)
        return tuple(encoded["input_ids"]), tuple(encoded["offset_mapping"])

    @staticmethod
    def project(messages):
        """Preserve the latest trusted cue in the system role the official template supports."""
        require(messages and messages[0]["role"] == "system", "Missing leading Reader system message")
        lead, *history = messages
        projected = [lead.copy()]
        cue = None
        for message in history:
            if message["role"] == "system":
                cue = message["content"]
            else:
                projected.append(message)
        if cue is not None:
            projected[0]["content"] = lead["content"] + "\n\n" + cue
        return projected

    def native(self, messages):
        rendered = self._tokenizer.apply_chat_template(self.project(messages), tokenize=False,
                                                       add_generation_prompt=True, enable_thinking=False)
        ids = self.encode(rendered)
        require(rendered.endswith(NATIVE_SUFFIX) and self.decode(ids) == rendered,
                "Unexpected native Non-Thinking generation prefix or tokenization")
        return list(ids)


def _visible_analysis(codec, body, raw):
    offset = 0
    for line in raw.split("\n"):
        stripped = line.lstrip(" \t")
        if reader._RESERVED.match(stripped):
            offset += len(line) - len(stripped)
            break
        offset += len(line) + 1
    else:
        return "", [], len(body)

    # A token crossing the action character boundary stays outside the analysis count.
    # Decode actual prefixes to handle generated segmentations that differ from re-encoding.
    low, high = 0, len(body)
    while low < high:
        mid = (low + high + 1) // 2
        if len(codec.decode(body[:mid])) <= offset:
            low = mid
        else:
            high = mid - 1
    while low and not raw.startswith(codec.decode(body[:low])):
        low -= 1
    prefix = raw[:offset]
    return (prefix, body[:low], 0) if prefix.strip() else ("", [], 0)


def split_non_thinking(codec, record, prompt_ids, cap):
    """Keep the sampled body intact, with separate optional visible-analysis accounting."""
    output = record["output_token_ids"]
    finish = record["finish_reason"]
    require(record["prompt_token_ids"] == list(prompt_ids) and 0 < len(output) <= cap
            and len(prompt_ids) + cap <= CONTEXT and finish in {"stop", "length"}
            and all(type(i) is int and 0 <= i < codec.vocab_size for i in output),
            "vLLM receipt differs from actual dispatch or model vocabulary")
    eos = output[-1] if output[-1] in codec.eos_ids else None
    require(not (set(output[:-1]) & codec.eos_ids) and (finish != "stop" or eos is not None)
            and (finish != "length" or len(output) == cap), "Actual sampled EOS and finish reason disagree")
    body = list(output[:-1] if eos is not None else output)
    raw = codec.decode(body)
    failure = None
    if finish == "length" and eos is None:
        failure = "length_final"
    elif any(i >= codec.tokenizer_vocab_size for i in body):
        failure = "invalid_non_thinking_tokens"
    elif codec.special_ids.intersection(body) or codec.special_ids.intersection(codec.encode(raw)):
        failure = "invalid_non_thinking_markers"
    elif not raw.strip():
        failure = "final_empty"
    analysis, analysis_ids, unclassified = _visible_analysis(codec, body, raw)
    return {
        "thinking_token_ids": [], "final_token_ids": body, "delimiter_token_ids": [],
        "sampled_eos": eos is not None, "eos_token_id": eos, "thinking_closed": True,
        "complete": failure is None, "failure": failure, "thinking": "", "final": raw,
        "analysis": analysis, "analysis_token_ids": analysis_ids, "unclassified_token_count": unclassified,
    }
