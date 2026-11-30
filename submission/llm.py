"""Qwen3-0.6B CPU inference backend and a perceive-plan-act repair agent.

This module implements the README's optional live-LLM route:

- ``AutoTokenizer.from_pretrained(..., local_files_only=True, trust_remote_code=False)``
- ``AutoModelForCausalLM.from_pretrained(..., local_files_only=True, trust_remote_code=False,
  use_safetensors=True)``
- ``PeftModel.from_pretrained(base, adapter_dir, is_trainable=False)`` when a LoRA adapter is given
- ``MP3_BASE_MODEL`` / ``MP3_ADAPTER_DIR`` resolve the local paths when the config leaves them empty
- the model is loaded once and reused across every task (predict runs with ``--workers 1``)
- at most ``max_completions`` completions per task, each at most ``max_new_tokens`` new tokens
- every completion is logged (prompt, generated text, token counts, model/adapter identity)

The agent composes the deterministic controller as a cheap first pass and only
invokes the model when that pass produced no answer, so the (expensive) model
runs exactly on the hard residue and the whole thing stays a single tool loop.
``llm.py`` imports only the official package helpers, never ``submission``, so
loading it cannot re-import the entry module.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

from mp3_sql.common import MAX_SQL_BYTES
from mp3_sql.sqlite_tool import validate_sql

DEFAULT_LLM = {
    "repo": "Qwen/Qwen3-0.6B",
    "revision": "c1899de289a04d12100db370d81485cdf75e47ca",
    "base_model": None,       # falls back to MP3_BASE_MODEL
    "adapter_dir": None,      # falls back to MP3_ADAPTER_DIR
    "device": "cpu",          # "cpu" | "cuda" | "auto"
    "max_new_tokens": 512,
    "max_completions": 6,
    "temperature": 0.0,       # 0.0 -> greedy (deterministic, reproducible)
    "log_path": None,         # e.g. "outputs/llm_traces.jsonl"
}

SAFE_SQL_BYTES = 15000

SYSTEM_PROMPT = (
    "You are an expert SQLite query writer. Given a question, a database schema, an "
    "imperfect draft query and a public example result, output a single SQLite SELECT "
    "query that answers the question on every database instance. Output only the SQL, "
    "with no explanation and no markdown fences."
)


# --------------------------------------------------------------------------- #
# Small SQL helpers (the dedupe key must match the deterministic agent's)
# --------------------------------------------------------------------------- #
def _key(sql: str) -> str:
    if not isinstance(sql, str):
        return ""
    return re.sub(r"\s+", " ", sql.strip()).rstrip(";").strip()


def _parse_tree(sql):
    try:
        return validate_sql(sql)
    except Exception:
        return None


def _truncate(sql: str) -> str:
    encoded = sql.encode()
    if len(encoded) <= SAFE_SQL_BYTES:
        return sql
    return encoded[:MAX_SQL_BYTES - 4].decode("utf-8", "ignore") + " ;"


# --------------------------------------------------------------------------- #
# Model backend (loaded once per process)
# --------------------------------------------------------------------------- #
_BACKEND = None


def get_backend(cfg: dict):
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = LLMBackend(cfg or {})
    return _BACKEND


class LLMBackend:
    def __init__(self, cfg: dict):
        import torch  # noqa: WPS433 - lazy: the deterministic route stays dependency-free
        from transformers import AutoTokenizer, AutoModelForCausalLM

        self.cfg = dict(cfg)
        self.base_model = self.cfg.get("base_model") or os.environ.get("MP3_BASE_MODEL")
        self.adapter_dir = self.cfg.get("adapter_dir") or os.environ.get("MP3_ADAPTER_DIR")
        self.repo = self.cfg.get("repo", DEFAULT_LLM["repo"])
        self.revision = self.cfg.get("revision", DEFAULT_LLM["revision"])
        self.device = "cpu"
        if self.cfg.get("device") != "cpu" and torch.cuda.is_available():
            self.device = "cuda"
        self.max_new_tokens = int(self.cfg.get("max_new_tokens", DEFAULT_LLM["max_new_tokens"]))
        self.temperature = float(self.cfg.get("temperature", DEFAULT_LLM["temperature"]))
        self.log_path = self.cfg.get("log_path")

        started = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model, local_files_only=True, trust_remote_code=False)
        # Qwen3's pad defaults to bos; pad with eos (<|im_end|>) so padding is
        # neutral to generation.
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            self.base_model, local_files_only=True, trust_remote_code=False,
            use_safetensors=True, torch_dtype=dtype, low_cpu_mem_usage=True)
        if self.adapter_dir:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, self.adapter_dir, is_trainable=False)
        self.model.eval()
        if self.device == "cuda":
            self.model = self.model.to("cuda")
        self.load_seconds = time.perf_counter() - started
        self.n_params = sum(p.numel() for p in self.model.parameters())
        self._log_handle = None

    # -- generation ------------------------------------------------------ #
    def generate(self, prompt: str):
        import torch
        tokenizer = self.tokenizer
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=8192)
        prompt_tokens = int(inputs["input_ids"].shape[1])
        if self.device == "cuda":
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
        with torch.no_grad():
            output = self.model.generate(
                inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_new_tokens=self.max_new_tokens,
                do_sample=self.temperature > 0,
                temperature=self.temperature if self.temperature > 0 else 1.0,
                repetition_penalty=1.1,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        new_ids = output[0][prompt_tokens:]
        new_tokens = int(new_ids.shape[0])
        text = tokenizer.decode(new_ids, skip_special_tokens=True)
        return text, prompt_tokens, new_tokens

    # -- identity / logging --------------------------------------------- #
    def identity(self):
        return {
            "repo": self.repo, "revision": self.revision, "base_model": self.base_model,
            "adapter_dir": self.adapter_dir, "device": self.device, "n_params": self.n_params,
            "load_seconds": round(self.load_seconds, 3),
        }

    def record(self, entry: dict):
        entry.update(self.identity())
        if not self.log_path:
            return
        try:
            if self._log_handle is None:
                Path(self.log_path).parent.mkdir(parents=True, exist_ok=True)
                self._log_handle = open(self.log_path, "a", encoding="utf-8")
            self._log_handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self._log_handle.flush()
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# Prompt building
# --------------------------------------------------------------------------- #
def _schema_to_ddl(schema):
    lines = []
    for table in schema or []:
        if not isinstance(table, dict):
            continue
        name = table.get("name")
        if not name:
            continue
        columns = []
        for column in table.get("columns") or []:
            if not isinstance(column, dict):
                continue
            col = column.get("name")
            if not col:
                continue
            kind = column.get("type")
            columns.append(f"{col} {kind}" if kind else str(col))
        lines.append(f"Table {name}({', '.join(columns)})")
    return "\n".join(lines)


def _format_attempt(sql, feedback):
    feedback = feedback or {}
    if feedback.get("ok"):
        rows = feedback.get("rows") or []
        return (f"SQL: {sql}\nColumns: {feedback.get('columns')}\n"
                f"Rows ({feedback.get('row_count')}): {rows[:5]}")
    error = feedback.get("error") or {}
    message = error.get("message") if isinstance(error, dict) else str(error)
    return f"SQL: {sql}\nError: {message}"


def build_user_content(question, schema, draft, example, attempts=None):
    """The single user-turn body, shared by inference and LoRA training."""
    example = example or {}
    parts = [
        f"### Question\n{question or ''}",
        f"### Schema\n{_schema_to_ddl(schema)}",
        f"### Imperfect draft\n{draft or ''}",
        f"### Public example columns\n{example.get('columns') or []}",
        f"### Public example rows\n{(example.get('rows') or [])[:5]}",
    ]
    if attempts:
        parts.append("### Previous attempts\n" + "\n\n".join(attempts))
    return "\n\n".join(parts)


def build_chat_prompt(tokenizer, question, schema, draft, example, attempts=None):
    """Chat-templated prompt with thinking disabled (Qwen3 answers directly)."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",
         "content": build_user_content(question, schema, draft, example, attempts)},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        return SYSTEM_PROMPT + "\n\n" + messages[1]["content"] + "\n"


def _extract_sql(text):
    """Lift the first SELECT/WITH statement out of a model reply."""
    if not text:
        return None
    cleaned = text.strip()
    cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"(?is)\b(SELECT|WITH)\b", cleaned)
    if not match:
        return None
    start = match.start()
    semi = cleaned.find(";", start)
    end = semi + 1 if semi != -1 else len(cleaned)
    return cleaned[start:end].strip()


# --------------------------------------------------------------------------- #
# The LLM repair agent
# --------------------------------------------------------------------------- #
class LLMRepairAgent:
    """Deterministic controller first, model second.

    The deterministic controller runs the free, high-precision path (draft,
    hints, the column-order and schema repairs).  Only when it wants to submit
    an answer that matched nothing do we spend a model completion, ask for the
    schema if needed, and run the generate -> check -> feed-back loop.
    """

    def __init__(self, config: dict, deterministic_factory):
        self.cfg = config
        self._det = deterministic_factory(config)
        self._llm_cfg = dict(config.get("llm") or {})
        self._backend = None
        base = self._llm_cfg.get("base_model") or os.environ.get("MP3_BASE_MODEL")
        if base:
            self._backend = get_backend(self._llm_cfg)
        self._max_gen = max(1, int(self._llm_cfg.get("max_completions", 6)))
        self._n_gen = 0

    # -- public API ------------------------------------------------------ #
    def act(self, observation):
        try:
            action = self._decide(observation)
        except Exception:
            action = None
        if not isinstance(action, dict) or action.get("tool") not in (
                "schema", "execute", "check", "retrieve", "repair_hint", "submit"):
            return self._det.act(observation)
        return action

    # -- decision -------------------------------------------------------- #
    def _decide(self, observation):
        action = self._det.act(observation)
        if action is None or action.get("tool") != "submit":
            return action
        state = self._det._read_history(observation.get("history"))
        if any(record["feedback"].get("matches_example")
               for record in state["tested"].values()):
            return action  # a real answer, not an exhausted fallback
        if self._backend is None:
            return action
        return self._llm_step(observation, state, action)

    def _llm_step(self, observation, state, action):
        remaining = observation.get("remaining", 0)
        if remaining <= 0 or self._n_gen >= self._max_gen:
            return action
        if state["schema"] is None:
            if not state["schema_requested"] and remaining >= 2:
                return {"tool": "schema"}
            return action

        tested_keys = set(state["tested"].keys())
        while self._n_gen < self._max_gen:
            prompt = self._build_prompt(observation, state)
            started = time.perf_counter()
            text, prompt_tokens, new_tokens = self._backend.generate(prompt)
            self._n_gen += 1
            self._backend.record({
                "task_id": (observation.get("task") or {}).get("id"),
                "completion": self._n_gen,
                "prompt": prompt, "generated": text,
                "prompt_tokens": prompt_tokens, "new_tokens": new_tokens,
                "seconds": round(time.perf_counter() - started, 3),
            })
            sql = _extract_sql(text)
            if sql and _parse_tree(sql) is not None and _key(sql) not in tested_keys:
                return {"tool": "check", "sql": _truncate(sql) or sql}
            if self._n_gen >= 2:
                break  # do not spend the whole completion budget in one call
        return action

    # -- prompt ---------------------------------------------------------- #
    def _build_prompt(self, observation, state):
        task = observation.get("task") or {}
        example = observation.get("example") or {}
        user = "\n\n".join([
            f"### Question\n{task.get('question') or ''}",
            f"### Schema\n{_schema_to_ddl(state['schema'])}",
            f"### Imperfect draft\n{observation.get('issue_sql') or ''}",
            f"### Public example columns\n{example.get('columns') or []}",
            f"### Public example rows\n{(example.get('rows') or [])[:5]}",
        ])
        attempts = []
        for event in observation.get("history") or []:
            if event.get("tool") in ("check", "execute"):
                attempts.append(_format_attempt(event.get("sql"), event.get("observation")))
        if attempts:
            user += "\n\n### Previous attempts\n" + "\n\n".join(attempts[-6:])
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]
        try:
            return self._backend.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=False)
        except TypeError:
            # Older tokenizers without the enable_thinking argument.
            return self._backend.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            # Very old tokenizers without a chat template: plain concatenation.
            return SYSTEM_PROMPT + "\n\n" + user + "\n"
