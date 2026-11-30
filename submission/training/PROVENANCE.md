# LoRA adapter: provenance, training record and loading

## What was trained

A LoRA adapter on `Qwen/Qwen3-0.6B` (immutable revision
`c1899de289a04d12100db370d81485cdf75e47ca`). Only the LoRA A/B matrices were
trained: `bias="none"`, no embeddings, no `lm_head`, no `modules_to_save`, no
merged weights. Rank 16, alpha 32, dropout 0.05, applied to all seven linear
projections of every layer (`q_proj k_proj v_proj o_proj gate_proj up_proj
down_proj`). 10,092,544 trainable parameters (1.7% of the 596,049,920 base).

## Data provenance

| Use | Split | Files |
|---|---|---|
| LoRA training | **train only** | `mp3_sql/data/train.jsonl`, `train_memory.jsonl` (480 tasks) |
| Design choices (rules, check caps, adapter vs base) | validation | `validation.jsonl` |
| Final measurement | test | `test.jsonl` (scored by the official scorer) |

Training pairs are `(question, schema, draft, public example) -> gold_sql` from
the training split. The schema is the training task's own database schema from
the manifest. The prompt is built by `llm.build_chat_prompt`, the same function
inference uses, so there is no train/serve skew. Loss is computed only on the
gold SQL tokens plus the end-of-turn token; the prompt is masked with `-100`.

No validation or test task, fingerprint, reference SQL or grading database was
used to train, hard-code or select anything. The adapter selection (base vs
adapter) was made on validation only.

## Training configuration

`train_config.json` and `training_log.json` in this directory hold the full
configuration and the loss curve:

- 480 examples, 4 epochs, 240 optimizer steps
- max sequence length 1024, batch 1 x gradient accumulation 8
- lr 2e-4 with cosine decay and 5% warmup, AdamW, gradient norm 1.0
- bf16, gradient checkpointing, seed 751110
- trained on one RTX 3050 Laptop GPU (4 GiB), 1835 s wall clock
- training loss 1.53 -> 0.06

Inference is CPU-only, as required: the adapter is loaded onto the frozen base
with `PeftModel.from_pretrained(base, adapter_dir, is_trainable=False)` and the
model runs in float32 on the CPU.

## Loading command

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

base = os.environ["MP3_BASE_MODEL"]          # local Qwen3-0.6B directory
adapter = os.environ["MP3_ADAPTER_DIR"]      # directory holding the two files
tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True,
                                          trust_remote_code=False)
model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True,
                                             trust_remote_code=False,
                                             use_safetensors=True,
                                             torch_dtype=torch.float32)
model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
model.eval()
```

`submission/llm.py` does exactly this; set `MP3_BASE_MODEL` and
`MP3_ADAPTER_DIR` (or `llm.base_model` / `llm.adapter_dir` in the config) and
run `predict` with `--workers 1`.

## Adapter files

The submission includes a separate ZIP with exactly two files:

- `adapter_model.safetensors` (38.5 MiB)
- `adapter_config.json`

The base weights are **not** included; they are the public Qwen3-0.6B release.
