# Reproduction — readme-new.md

Steps to reproduce the reported scores for the SQL repair agent. Run from the
extracted archive's top-level directory. The export directory must be on
`PYTHONPATH`, because `submission.py` is the method file rather than a package.

## 1. Environment

Python 3.11 or 3.12. Inference is CPU-only and runs offline; no GPU is used.

```bash
python3 -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt -r requirements-model.txt
python -m mp3_sql.check_data
```

`requirements.txt` pins `sqlglot==27.29.0`. `requirements-model.txt` pins the
inference stack (`torch`, `transformers`, `peft`, `accelerate`, `safetensors`,
`huggingface-hub`) and is needed only for the model route.

## 2. Provision the model and the adapter

The base weights are not part of the export; only the adapter ships, in
`adapter.zip`.

```bash
huggingface-cli download Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --local-dir /path/to/qwen3-0.6b

unzip adapter.zip -d /path/to/adapter     # adapter_model.safetensors, adapter_config.json

export MP3_BASE_MODEL=/path/to/qwen3-0.6b
export MP3_ADAPTER_DIR=/path/to/adapter
export OMP_NUM_THREADS=4                  # matches the 4-thread reproduction budget
```

The agent loads the base with `local_files_only=True`,
`trust_remote_code=False` and `use_safetensors=True`, then applies the adapter
with `PeftModel.from_pretrained(base, adapter_dir, is_trainable=False)`. The
model is loaded once per process and reused across tasks, so `predict` must run
with `--workers 1`.

## 3. Reported route (controller plus adapter)

```bash
PYTHONPATH="$PWD/submission" python -m mp3_sql.predict \
  --split validation --workers 1 \
  --method submission/submission.py \
  --checkpoint submission/config.json \
  --output outputs/my-validation.json

python -m mp3_sql.score --split validation \
  --predictions outputs/my-validation.json \
  --output outputs/my-validation-score.json

PYTHONPATH="$PWD/submission" python -m mp3_sql.predict \
  --split test --workers 1 \
  --method submission/submission.py \
  --checkpoint submission/config.json \
  --output outputs/test.json

python -m mp3_sql.score --split test \
  --predictions outputs/test.json \
  --output outputs/test-score.json
```

Expected values:

- Validation: `correct: 101`, `n: 120`, `accuracy: 84.1667`, mean tool calls 3.40.
- Test: `correct: 182`, `n: 240`, `accuracy: 75.8333`, mean tool calls 3.38.

Measured cost on the test split with four threads: about 1115 s of prediction and
57 s of scoring, with 4.9 GiB peak resident memory. This is inside the two-hour
prediction allowance for a live-model route.

`outputs/test-score.json` is the file to submit. It is produced by the official
scorer and has not been edited.

## 4. Fallback without a model

The controller alone needs no model weights and fits the no-model budget (four
threads, 2 GiB, 180 s including scoring).

```bash
PYTHONPATH="$PWD/submission" python -m mp3_sql.predict \
  --split test --workers 4 \
  --method submission/submission.py \
  --checkpoint submission/config_deterministic.json \
  --output outputs/deterministic-test.json

python -m mp3_sql.score --split test \
  --predictions outputs/deterministic-test.json \
  --output outputs/deterministic-test-score.json
```

Expected: `correct: 170`, `n: 240`, `accuracy: 70.8333`. About 32 s of prediction
and 73 s of scoring, 43.5 MiB peak resident memory.

The shipped `config.json` also degrades to this route when `MP3_BASE_MODEL` is
unset, so a machine without the weights still produces a valid score instead of
failing.

## 5. Retraining the adapter (optional)

Training is not required to reproduce a score, because the adapter is included.
The exact setup is recorded in `submission/training/train_config.json` and the
loss curve in `submission/training/training_log.json`: 480 training tasks, LoRA
rank 16 on all seven linear projections, four epochs at batch 1 with gradient
accumulation 8, learning rate 2e-4 with cosine decay, bfloat16, maximum sequence
length 1024, seed 751110. The provenance record is
`submission/training/PROVENANCE.md`.

## 6. Notes

- `--checkpoint` is optional; without it the agent loads the `config.json` next
  to `submission.py`. `create_agent` also accepts a configuration dictionary.
- The scorer recomputes every result fingerprint and replays each recorded tool
  call, so a reproduced run also verifies that the traces are genuine.
- No network access is used during prediction or scoring.
