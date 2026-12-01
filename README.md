# Budgeted Agentic GraphRAG

Qwen chooses whether to search again or stop. BM25 and personalized PageRank retrieve passages. A separate DeepSeek Reader answers from the passages actually delivered and verifies the quoted evidence.

```mermaid
flowchart LR
    Q[Question] --> R[BM25 + PPR]
    R --> P[Pack original passages]
    P --> A[Qwen search policy]
    A -->|SEARCH| R
    A -->|STOP| D[DeepSeek Reader]
    P -->|Search budget exhausted| D
    D --> V[Verify citations]
    V --> F[Answer or abstain]
```

## Run the offline demo

Use Python 3.12. The demo builds a fictional corpus, runs the packaged graph retriever and evidence checks, and uses scripted model outputs. It runs on CPU.

```bash
python -m pip install . -c requirements-demo.txt
python -m budgeted_graphrag demo --out artifacts/demo
python -m budgeted_graphrag config
```

The demo writes the final response, evidence, actions, and dispatch receipts when `--out` is supplied. Choose a new output directory for each run.

## Run the frozen live configuration

The live profile uses Linux CUDA, vLLM 0.25.1, and Qwen3.5-4B Non-Thinking in BF16. It checks the original base model files, the batch-165 Adapter, and the original graph snapshot before asking the live Qwen policy for an action.

| Component | Frozen setting |
| --- | --- |
| Qwen policy | `Qwen/Qwen3.5-4B` revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, Adapter from training batch 165 |
| Search | `clean_v36_bm25_ppr_v1`, initial Top-6, at most two Top-3 follow-ups |
| Model-facing protocol | `SEARCH: query` or `STOP`, strict last-line parsing and evidence-gap guidance for the second search |
| Qwen budget | Context 16,384, generation 1,024 per call and 3,072 per episode |
| Evidence budget | Up to 12 passages and 4,096 evidence tokens |
| Reader | `deepseek-flash`, scoped to the passages handed off by the controller |

Supply these assets from your authorized local storage.

- The pinned Qwen model directory, with tokenizer, chat template, configuration, and full weight shards.
- The batch-165 checkpoint directory containing `checkpoint.json`, `adapter_config.json`, and `adapter_model.safetensors`.
- The frozen V3.6.2 `legacy/index` directory. The complete file list and hashes are in [`release-lock.json`](src/budgeted_graphrag/release-lock.json).
- Set `DEEPSEEK_API_KEY` in your process environment. A live Reader request sends its question and scoped evidence to DeepSeek and may incur charges.

```bash
python -m pip install '.[live]'
python -m budgeted_graphrag run "Your question" \
  --model /path/to/qwen3.5-4b \
  --adapter /path/to/batch-165/checkpoint \
  --index /path/to/legacy/index \
  --out artifacts/live-1
```

The public source snapshot includes the runtime and synthetic fixture. Original corpus files, weights, credentials, and experiment traces are supplied separately where authorized. The model revision lock is in [`model-lock.json`](src/budgeted_graphrag/model-lock.json). The origin and adaptations of reused code are recorded in [`PROVENANCE.json`](PROVENANCE.json).

## Verify or publish the snapshot

Run the release tests after installation.

```bash
python -m unittest discover -s tests
```

The export was compared locally with the original BM25/PPR bridge on 15 queries. It also replayed six archived Reader results from recorded drafts and matched the Reader requests, final payloads, and citations. The packaged demo uses fictional content and scripted model outputs. Live model requests are a separate deployment check.

To push the local `main` branch and its `default-v1` tag, create an empty GitHub repository and substitute its URL below.

```bash
git remote add origin "https://github.com/YOUR-USER/YOUR-REPO.git"
git push -u origin main
git push origin default-v1
```
