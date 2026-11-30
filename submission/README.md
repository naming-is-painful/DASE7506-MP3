# SQL repair agent — export

Feedback-driven repair of imperfect SQL drafts for the DASE7506 MP3 benchmark.
Shipped route: a deterministic controller plus a LoRA adapter on Qwen3-0.6B.
CPU-only inference, no network, adapter-only weights.

## Contents

| File | Purpose |
|---|---|
| `submission.py` | `create_agent(checkpoint=None)`, the deterministic controller |
| `llm.py` | Qwen3-0.6B + LoRA inference route, prompt, correction loop, logging |
| `config.json` | Shipped switches (LLM route; model paths come from env) |
| `config_deterministic.json` | No-model fallback switches |
| `training/` | `train_config.json`, `training_log.json`, `PROVENANCE.md` |
| `adapter/` | `adapter_model.safetensors`, `adapter_config.json` (also in `adapter.zip`) |
| `requirements.txt` | `sqlglot==27.29.0` |
| `requirements-model.txt` | `torch/transformers/peft` (LLM route only) |
| `report.pdf` | Write-up: loop, ablations, results, failures, safety, training |

## How the agent works

1. `check` the exact draft (the protocol requires this before hints).
2. Fetch the shared hint cache, drop duplicates and unparseable hints.
3. `check` each remaining hint. A matching hint becomes the answer.
4. If a candidate fails, derive a new one from its feedback:
   - **column-order alignment** when the visible rows are the example rows under
     one permutation of the output list;
   - **schema-graph synthesis** when the failure is schema-shaped: an unknown
     column is mapped to the nearest schema column, an ambiguous column is
     qualified per candidate table, and a column in a table the query never
     joins pulls in the shortest foreign-key path.
5. Submit the best-supported candidate (a matching hint beats a matching draft;
   otherwise rank partial evidence).
6. **Only if nothing matched**, fetch the schema and ask the LoRA adapter for a
   query, then `check` it and feed the result back (up to 2 completions of 96
   tokens). The model never displaces a verified answer.

`act(observation)` is a pure function of the observation history and the
configuration, always returns exactly one valid action dictionary, and never
raises: any internal error degrades to `submit(best known SQL)`.

SQL screening and row identity are imported from the official package
(`validate_sql`, `result_fingerprint`, `MAX_SQL_BYTES`, `BUDGET`) rather than
re-implemented, so the agent's view of a valid statement and of an identical
result is exactly the executor's and the scorer's.

## Measured results (official predictor and scorer)

| Split | Starter | Deterministic | + LoRA (shipped) | Mean calls |
|---|---|---|---|---|
| Validation (120) | 47 (39.17%) | 91 (75.83%) | **101 (84.17%)** | 3.40 |
| Test (240) | 88 (36.67%) | 170 (70.83%) | **182 (75.83%)** | 3.38 |

Runtime: LoRA route 1115 s prediction (4 threads) + 57 s scoring on test,
4.9 GiB peak resident. Deterministic route 32 s + 73 s, 43.5 MiB.

## Reproduce

From the extracted archive's top-level directory. The export directory must be
on `PYTHONPATH` because `submission.py` is the method file, not a package.

### Shipped route (the reported score)

```bash
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt -r requirements-model.txt
python -m mp3_sql.check_data

# provision the base (not shipped) and the adapter (separate ZIP, two files)
huggingface-cli download Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir /path/to/qwen3-0.6b
unzip adapter.zip -d /path/to/adapter
export MP3_BASE_MODEL=/path/to/qwen3-0.6b
export MP3_ADAPTER_DIR=/path/to/adapter
export OMP_NUM_THREADS=4

PYTHONPATH="$PWD/submission" python -m mp3_sql.predict --split validation --workers 1 \
  --method submission/submission.py --checkpoint submission/config.json \
  --output outputs/my-validation.json
python -m mp3_sql.score --split validation \
  --predictions outputs/my-validation.json --output outputs/my-validation-score.json

PYTHONPATH="$PWD/submission" python -m mp3_sql.predict --split test --workers 1 \
  --method submission/submission.py --checkpoint submission/config.json --output outputs/test.json
python -m mp3_sql.score --split test \
  --predictions outputs/test.json --output outputs/test-score.json
```

Expected: validation `correct: 101, n: 120, accuracy: 84.1667`; test
`correct: 182, n: 240, accuracy: 75.8333`.

### No-model fallback

```bash
PYTHONPATH="$PWD/submission" python -m mp3_sql.predict --split test \
  --method submission/submission.py --checkpoint submission/config_deterministic.json \
  --output outputs/deterministic-test.json
```

Expected: `correct: 170, n: 240, accuracy: 70.8333`. If `MP3_BASE_MODEL` is
unset, the shipped config degrades to this fallback instead of failing.

The scorer recomputes every fingerprint and replays every recorded tool trace,
so a reproduced run also re-verifies that the traces are genuine.

## LoRA training

- Base `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca`
  (596,049,920 parameters). Adapter: 10,092,544 parameters, 38.5 MiB.
- LoRA rank 16, alpha 32, dropout 0.05, bias none, on all seven linear
  projections. No embeddings, `lm_head`, biases or `modules_to_save` were trained.
- 480 training tasks only, prompt identical to inference, target = gold SQL.
- 4 epochs, batch 1 × grad-accum 8, lr 2e-4 cosine, bf16, max length 1024,
  seed 751110: 240 steps, 1835 s on one 4 GiB GPU, loss 1.53 → 0.06.

Loading:

```python
base = os.environ["MP3_BASE_MODEL"]
adapter = os.environ["MP3_ADAPTER_DIR"]
tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True,
                                             trust_remote_code=False, use_safetensors=True)
model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
```

Ablation configs live in `runs/` (`r0_full`, `A_no_rules`, `B_draft_shortcut`,
`C_no_hints`, `D_retrieval_on`, `E_no_rules_no_hints`, `F_no_schema_repair`,
`llm_base`); `runs/summary.json` holds their scores, call counts and timings.

## Compliance notes

- The deterministic route uses only the standard library, `sqlglot` and the
  official `mp3_sql` helpers. The LLM route adds the pinned
  `requirements-model.txt` packages and a locally provisioned base model.
- Only LoRA A/B matrices were trained, on the training split only. No dataset,
  database, base weights or merged checkpoint is redistributed here.
- The hint cache is used only through the `repair_hint` tool. A public support
  file is read solely to confirm a task id and SHA-256 before that call, so the
  tool cannot raise mid-run.
- Candidate SQL is parsed, never executed as code. Question, hint, retrieved and
  model-generated text can only influence the agent by being valid, read-only
  SQL; schema identifiers are used only as table and column names.
- Inference is CPU-only, offline, one model per process, at most 6 completions
  per task (config uses 2) of at most 2048 new tokens (config uses 96).
