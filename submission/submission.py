"""DASE7506 Mini-project 3 -- a feedback-driven SQL repair agent.

The agent is a deterministic, CPU-only controller.  It never calls a live model.
Each task is repaired by reading real execution feedback:

  1. ``check`` the exact draft (required before the hint tool will answer).
  2. Fetch the shared hint cache and ``check`` every distinct, parseable hint.
  3. If a candidate fails, derive a *new* candidate from its feedback:
     - column-order alignment, when the visible rows are the example rows under
       one permutation of the output list;
     - schema-graph synthesis, when the failure is a schema-shaped error: an
       unknown column is mapped to the nearest schema column, an ambiguous
       column is qualified with each holder table, and a column that lives in a
       table the query does not join pulls in the shortest foreign-key path.
  4. Submit the best-supported candidate: a matching hint beats a matching
     draft; when nothing matches, rank the partial evidence.

``act`` is a pure function of the observation's ``history`` plus the config, so
it is replayable and cannot leak state across tasks.  It never raises.

Only the standard library plus the official package are used.  SQL screening,
row identity and result fingerprints are imported from ``mp3_sql`` rather than
re-implemented, so the agent's view of a result is exactly the executor's and
the scorer's.  Question text, hint text, retrieval output and database cells are
treated as untrusted data: they are parsed as SQL, never executed as prose.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
from collections import deque
from pathlib import Path

import sqlglot
from sqlglot import exp

# Official helpers: the same screen the executor applies, and the same result
# fingerprint the scorer compares.  The runner always imports this module from
# inside ``mp3_sql.predict``, so the package is importable here.
from mp3_sql.common import BUDGET, MAX_SQL_BYTES, ROOT, result_fingerprint
from mp3_sql.sqlite_tool import validate_sql

# Generated SQL must stay comfortably below the executor limit.
SAFE_SQL_BYTES = 15000

DEFAULT_CONFIG = {
    # Tool-use switches (used by the ablations in the report).
    "use_hints": True,
    "use_rules": True,
    "use_schema_repair": True,
    "use_retrieve": False,
    "draft_shortcut": False,
    # Live-LLM route (see llm.py).  base_model / adapter_dir fall back to the
    # MP3_BASE_MODEL / MP3_ADAPTER_DIR environment variables when left empty.
    "use_llm": False,
    "llm": {
        "repo": "Qwen/Qwen3-0.6B",
        "revision": "c1899de289a04d12100db370d81485cdf75e47ca",
        "base_model": None,
        "adapter_dir": None,
        "device": "cpu",
        "max_new_tokens": 512,
        "max_completions": 6,
        "temperature": 0.0,
        "log_path": None,
    },
    # Budget guards.
    "max_checks": 6,
    # Rule switches.
    "rules": {
        "permute_columns": True,
        "add_distinct": False,
        "null_safe_neq": False,
        "count_distinct": False,
    },
}

# Priority bands: lower runs first.  The draft is always checked first because
# the protocol requires it; a matching hint outranks a matching draft.
PRIO_DRAFT = 0
PRIO_HINT = 10
PRIO_HINT_RULE = 20
PRIO_HINT_SCHEMA = 30
PRIO_DRAFT_RULE = 70
PRIO_DRAFT_SCHEMA = 75


# --------------------------------------------------------------------------- #
# SQL helpers (thin wrappers over the official ones)
# --------------------------------------------------------------------------- #
def _key(sql: str) -> str:
    """Identity of a candidate for deduplication (whitespace-insensitive)."""
    if not isinstance(sql, str):
        return ""
    return re.sub(r"\s+", " ", sql.strip()).rstrip(";").strip()


def _parses(sql) -> bool:
    """True when the official read-only screen accepts the statement."""
    try:
        validate_sql(sql)
    except Exception:
        return False
    return True


def _parse_tree(sql):
    """Parsed statement as accepted by the official screen, else ``None``."""
    try:
        return validate_sql(sql)
    except Exception:
        return None


def _rows_digest(rows, width, ordered=False) -> str:
    """Official result fingerprint over a (possibly partial) row list."""
    try:
        return result_fingerprint(
            {"ok": True, "columns": [""] * width, "rows": list(rows)}, ordered)
    except Exception:
        return ""


def _row_digest(row, ordered=False) -> str:
    return _rows_digest([row], len(row), ordered)


def _to_sql(tree):
    """Serialise a rewritten tree, refusing anything the executor would reject."""
    try:
        sql = tree.sql(dialect="sqlite")
    except Exception:
        return None
    if not sql or len(sql.encode()) > SAFE_SQL_BYTES:
        return None
    return sql


def _dedupe(values, limit):
    out, seen = [], set()
    for value in values:
        if not value:
            continue
        key = _key(value)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(value)
        if len(out) >= limit:
            break
    return out


def _clean_candidate(sql: str) -> str:
    """Normalise untrusted candidate text: strip code fences, surrounding space."""
    if not isinstance(sql, str):
        return ""
    text = sql.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _output_selects(tree):
    """Every SELECT node that contributes to the final output column list."""
    if isinstance(tree, exp.Select):
        return [tree]
    if isinstance(tree, exp.SetOperation):
        return _output_selects(tree.this) + _output_selects(tree.expression)
    return []


def _edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (char_a != char_b)))
        previous = current
    return previous[-1]


# --------------------------------------------------------------------------- #
# Column-order alignment
# --------------------------------------------------------------------------- #
def _permutation_variants(sql: str, feedback: dict, example: dict, ordered=False):
    """Return SQL with the output column order aligned to the example.

    Fires only when the visible result rows are exactly the example rows under a
    single column permutation.  The rewrite is self-verifying: the next
    ``check`` either matches the public example or discards the candidate.

    An empty example is deliberately excluded: permuting columns cannot change
    the fingerprint of a zero-row result, so that call would be wasted.
    """
    if not isinstance(feedback, dict) or not feedback.get("ok"):
        return []
    columns = feedback.get("columns") or []
    n = len(columns)
    example_columns = example.get("columns") or []
    example_rows = example.get("rows") or []
    result_rows = feedback.get("rows") or []
    if n < 2 or n != len(example_columns) or not example_rows:
        return []
    if len(result_rows) != len(example_rows):
        return []
    if not example.get("truncated") and feedback.get("row_count") != example.get("row_count"):
        return []
    if n > 6:  # keep the search cheap and unambiguous
        return []
    target = _rows_digest(example_rows, n, ordered)
    if not target or target == _rows_digest(result_rows, n, ordered):
        return []  # the row multiset already agrees: reordering cannot help
    found = []
    for perm in itertools.permutations(range(n)):
        if perm == tuple(range(n)):
            continue
        permuted = [[row[i] for i in perm] for row in result_rows]
        if _rows_digest(permuted, n, ordered) == target:
            found.append(perm)
            if len(found) > 1:
                break
    if len(found) != 1:
        return []
    tree = _parse_tree(sql)
    if tree is None:
        return []
    selects = _output_selects(tree)
    if not selects:
        return []
    for node in selects:
        items = node.expressions
        if len(items) != n or any(isinstance(item, exp.Star) for item in items):
            return []
    for node in selects:
        items = node.expressions
        node.set("expressions", [items[i] for i in found[0]])
    sql_out = _to_sql(tree)
    return [sql_out] if sql_out else []


def _wants_distinct(feedback: dict, example: dict, patterns: dict | None, ordered=False) -> bool:
    """DISTINCT is tried when the row evidence (or retrieved patterns) asks."""
    rows = feedback.get("rows") or []
    if rows:
        unique = {_row_digest(row, ordered) for row in rows}
        if len(unique) < len(rows):
            return True
    if not example.get("truncated") and isinstance(example.get("row_count"), int):
        if feedback.get("row_count", 0) > example["row_count"]:
            return True
    return bool(patterns and patterns.get("distinct", 0) >= 2)


def _rule_variants(sql: str, feedback: dict, example: dict, cfg: dict,
                   patterns: dict | None = None, ordered=False):
    """Derive new candidates from one failed candidate and its feedback."""
    rules = cfg.get("rules") or {}
    out = []
    if rules.get("permute_columns", True):
        out.extend(_permutation_variants(sql, feedback, example, ordered))
    if not feedback.get("ok"):
        return out[:3]
    tree = _parse_tree(sql)
    if tree is None:
        return out[:3]

    if rules.get("add_distinct") and _wants_distinct(feedback, example, patterns, ordered):
        try:
            probe = tree.copy()
            changed = False
            for node in _output_selects(probe):
                if not node.args.get("distinct"):
                    node.set("distinct", exp.Distinct())
                    changed = True
            if changed:
                candidate = _to_sql(probe)
                if candidate:
                    out.append(candidate)
        except Exception:
            pass

    if rules.get("count_distinct"):
        changed = [False]
        try:
            probe = tree.copy()

            def _bump(node):
                if isinstance(node, exp.Count) and isinstance(node.this, exp.Column):
                    node.set("this", exp.Distinct(expressions=[node.this.copy()]))
                    changed[0] = True
                return node

            for node in _output_selects(probe):
                for item in list(node.expressions):
                    item.transform(_bump)
            if changed[0]:
                candidate = _to_sql(probe)
                if candidate:
                    out.append(candidate)
        except Exception:
            pass

    if rules.get("null_safe_neq"):
        changed = [False]
        try:
            probe = tree.copy()

            def _wrap(node):
                if isinstance(node, exp.NEQ):
                    changed[0] = True
                    return exp.Paren(this=exp.Or(
                        this=node.copy(),
                        expression=exp.Is(this=node.this.copy(), expression=exp.Null())))
                return node

            for node in _output_selects(probe):
                node.transform(_wrap)
            if changed[0]:
                candidate = _to_sql(probe)
                if candidate:
                    out.append(candidate)
        except Exception:
            pass
    return out[:3]


# --------------------------------------------------------------------------- #
# Schema-graph synthesis
# --------------------------------------------------------------------------- #
_SCHEMA_ERROR = re.compile(r"(no such column|no such table|ambiguous column name):\s*(\S+)")
_SCHEMA_KIND = {"no such column": "column", "no such table": "table",
                "ambiguous column name": "ambiguous"}


def _error_text(feedback) -> str:
    if not isinstance(feedback, dict):
        return ""
    error = feedback.get("error")
    if isinstance(error, dict):
        message = error.get("message")
        if isinstance(message, str):
            return message
    return ""


def _schema_error(feedback):
    """Return ``(kind, token)`` for a schema-shaped execution error, else None."""
    match = _SCHEMA_ERROR.search(_error_text(feedback))
    if not match:
        return None
    return _SCHEMA_KIND[match.group(1)], match.group(2).strip('`"[]')


def _schema_index(schema):
    """Table / column / foreign-key lookups from a ``schema`` observation."""
    tables, holders = {}, {}
    if not isinstance(schema, list):
        return {"tables": tables, "by_column": holders}
    for table in schema:
        if not isinstance(table, dict):
            continue
        name = table.get("name")
        if not isinstance(name, str) or not name:
            continue
        columns = {}
        for column in table.get("columns") or []:
            if not isinstance(column, dict):
                continue
            col = column.get("name")
            if isinstance(col, str) and col:
                columns[col.lower()] = col
                holders.setdefault(col.lower(), []).append((name.lower(), col))
        fks = []
        for fk in table.get("foreign_keys") or []:
            if not isinstance(fk, dict):
                continue
            target, source, destination = fk.get("table"), fk.get("from"), fk.get("to")
            if isinstance(target, str) and isinstance(source, str) and isinstance(destination, str):
                fks.append((source, target.lower(), destination))
        tables[name.lower()] = {"name": name, "columns": columns, "fks": fks}
    return {"tables": tables, "by_column": holders}


def _query_context(tree):
    """Referenced tables, alias map and a stable table order from one query."""
    context = {"referenced": set(), "order": [], "alias": {}, "qualifier": {}}
    for table in tree.find_all(exp.Table):
        name = (table.name or "").lower()
        if not name:
            continue
        if name not in context["referenced"]:
            context["referenced"].add(name)
            context["order"].append(name)
        alias = table.alias
        if alias:
            context["alias"][alias.lower()] = name
            context["qualifier"].setdefault(name, alias)
    return context


def _qualifier(context, index, table_lower):
    """How to refer to a table in this query: its alias, else its real name."""
    if table_lower in context["qualifier"]:
        return context["qualifier"][table_lower]
    info = index["tables"].get(table_lower)
    return info["name"] if info else table_lower


def _column_targets(index, column, referenced, limit=3):
    """Rank schema columns that could be what an unknown column meant.

    Tables already used by the query rank first, then edit distance.  The table
    the failing qualifier pointed at is deliberately *not* excluded: when the
    error is a typo, the right column is in that same table, and when it is a
    wrong table the correct column simply is not offered for the wrong one.
    """
    wanted = column.lower()
    scored = []
    for table_lower, actual in index["by_column"].get(wanted, []):
        scored.append((0 if table_lower in referenced else 1, 0, table_lower, actual))
    if not scored:  # tolerate a typo or a singular/plural slip
        for name, entries in index["by_column"].items():
            distance = _edit_distance(wanted, name)
            if distance > 2:
                continue
            for table_lower, actual in entries:
                scored.append((0 if table_lower in referenced else 1, distance,
                               table_lower, actual))
    scored.sort(key=lambda item: (item[0], item[1], item[2]))
    out, seen = [], set()
    for _, _, table_lower, actual in scored:
        if table_lower not in index["tables"]:
            continue
        key = (table_lower, actual.lower())
        if key in seen:
            continue
        seen.add(key)
        out.append((table_lower, actual))
        if len(out) >= limit:
            break
    return out


def _rewrite_columns(tree, column, actual, qualifier, only_unqualified=False):
    changed = False
    for node in list(tree.find_all(exp.Column)):
        if node.name.lower() != column.lower():
            continue
        if only_unqualified and node.table:
            continue
        node.replace(exp.column(actual, table=qualifier))
        changed = True
    return changed


def _adjacency(index):
    adjacency = {}
    for table_lower, info in index["tables"].items():
        for source, target, destination in info["fks"]:
            if target not in index["tables"]:
                continue
            adjacency.setdefault(table_lower, []).append((target, source, destination))
            adjacency.setdefault(target, []).append((table_lower, destination, source))
    return adjacency


def _join_paths(index, start, target, limit=2, max_depth=3):
    """Shortest foreign-key paths from any already-referenced table to target."""
    adjacency = _adjacency(index)
    paths = []
    queue = deque((node, []) for node in sorted(start) if node in index["tables"])
    seen = {node: 0 for node in start}
    while queue and len(paths) < limit:
        node, path = queue.popleft()
        if len(path) >= max_depth:
            continue
        for neighbour, here_column, there_column in adjacency.get(node, []):
            edge = (node, here_column, neighbour, there_column)
            if neighbour == target:
                paths.append(path + [edge])
                if len(paths) >= limit:
                    break
                continue
            price = len(path) + 1
            if neighbour not in seen or seen[neighbour] > price:
                seen[neighbour] = price
                queue.append((neighbour, path + [edge]))
    return paths


def _join_plan(context, path):
    """Order a path so each step joins a table that is not yet in the query."""
    joined = set(context["referenced"])
    plan, remaining = [], list(path)
    while remaining:
        advanced = False
        for edge in list(remaining):
            left, left_column, right, right_column = edge
            if left in joined and right not in joined:
                new_table, new_column, old_table, old_column = right, right_column, left, left_column
            elif right in joined and left not in joined:
                new_table, new_column, old_table, old_column = left, left_column, right, right_column
            else:
                continue
            plan.append((new_table, new_column, old_table, old_column))
            joined.add(new_table)
            remaining.remove(edge)
            advanced = True
        if not advanced:
            return None
    return plan


def _apply_joins(tree, index, context, plan):
    """Append INNER JOIN steps for a join plan, then return the tree."""
    joins = list(tree.args.get("joins") or [])
    for new_table, new_column, old_table, old_column in plan:
        new_name = index["tables"][new_table]["name"]
        condition = exp.EQ(this=exp.column(old_column, table=_qualifier(context, index, old_table)),
                           expression=exp.column(new_column, table=new_name))
        joins.append(exp.Join(this=exp.to_table(new_name), on=condition))
    tree.set("joins", joins)
    return tree


def _repair_column(tree, token, index, limit):
    """Unknown column: re-point it at the nearest schema column, joining if needed."""
    column = token.rpartition(".")[2].strip('`"[]')
    if not column:
        return []
    if not any(node.name.lower() == column.lower() for node in tree.find_all(exp.Column)):
        return []
    context = _query_context(tree)
    variants = []
    for table_lower, actual in _column_targets(index, column, context["referenced"], limit=2):
        if table_lower in context["referenced"]:
            probe = tree.copy()
            if _rewrite_columns(probe, column, actual,
                                _qualifier(context, index, table_lower)):
                variants.append(_to_sql(probe))
        else:
            for path in _join_paths(index, context["referenced"], table_lower, limit=2):
                plan = _join_plan(context, path)
                if plan is None:
                    continue
                probe = tree.copy()
                _apply_joins(probe, index, context, plan)
                if _rewrite_columns(probe, column, actual, index["tables"][table_lower]["name"]):
                    variants.append(_to_sql(probe))
        if len(variants) >= limit:
            break
    return _dedupe(variants, limit)


def _repair_ambiguous(tree, token, index, limit):
    """Ambiguous column: produce one qualified variant per holder table."""
    column = token.rpartition(".")[2].strip('`"[]')
    if not column:
        return []
    if not any(node.name.lower() == column.lower() and not node.table
               for node in tree.find_all(exp.Column)):
        return []
    context = _query_context(tree)
    variants = []
    for table_lower in context["order"]:
        info = index["tables"].get(table_lower)
        if not info or column.lower() not in info["columns"]:
            continue
        probe = tree.copy()
        if _rewrite_columns(probe, column, info["columns"][column.lower()],
                            _qualifier(context, index, table_lower), only_unqualified=True):
            variants.append(_to_sql(probe))
        if len(variants) >= limit:
            break
    return _dedupe(variants, limit)


def _repair_table(tree, token, index, limit):
    """Unknown table: correct the name to the nearest schema table."""
    name = token.rpartition(".")[2].strip('`"[]')
    if not name:
        return []
    target = None
    if name.lower() in index["tables"]:
        target = index["tables"][name.lower()]["name"]
    else:
        best = None
        for table_lower in index["tables"]:
            distance = _edit_distance(name.lower(), table_lower)
            if distance <= 2 and (best is None or distance < best[0]):
                best = (distance, table_lower)
        if best is None:
            return []
        target = index["tables"][best[1]]["name"]
    probe = tree.copy()
    changed = False
    for table in probe.find_all(exp.Table):
        if (table.name or "").lower() == name.lower():
            table.set("this", exp.to_identifier(target))
            changed = True
    if not changed:
        return []
    sql_out = _to_sql(probe)
    return _dedupe([sql_out], limit)


def _schema_variants(sql, feedback, schema, limit=3):
    """Repair one schema-shaped failure using the reported schema."""
    error = _schema_error(feedback)
    if error is None:
        return []
    kind, token = error
    tree = _parse_tree(sql)
    if tree is None:
        return []
    index = _schema_index(schema)
    if not index["tables"]:
        return []
    if kind == "column":
        return _repair_column(tree, token, index, limit)
    if kind == "ambiguous":
        return _repair_ambiguous(tree, token, index, limit)
    return _repair_table(tree, token, index, limit)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def _merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(checkpoint=None) -> dict:
    """Accept ``None``, a mapping, or a path.  Never raise on bad input."""
    cfg = dict(DEFAULT_CONFIG)
    raw = None
    try:
        if isinstance(checkpoint, dict):
            raw = checkpoint
        elif checkpoint is not None:
            path = Path(checkpoint)
            if path.is_file():
                # utf-8-sig tolerates the byte-order mark a Windows editor adds.
                raw = json.loads(path.read_text(encoding="utf-8-sig"))
        else:
            path = Path(__file__).resolve().parent / "config.json"
            if path.is_file():
                raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        raw = None
    if isinstance(raw, dict):
        cfg = _merge(cfg, raw)
    try:
        cfg["max_checks"] = max(1, min(BUDGET - 1, int(cfg.get("max_checks", 6))))
    except Exception:
        cfg["max_checks"] = 6
    return cfg


# --------------------------------------------------------------------------- #
# Hint bank availability (prevents a fatal tool error mid-run)
# --------------------------------------------------------------------------- #
_HINT_STATE = {"loaded": None, "index": {}}


def _hint_available(task_id, issue_sql) -> bool:
    """Mirror ``Tools.repair_hint`` preconditions.

    ``repair_hint`` raises when a task has no cached hint or when the draft hash
    does not match, and ``predict.py`` has no per-task error handling, so one
    such call would abort the whole run.  Reading the public support file lets
    the agent skip that call instead of gambling on it.
    """
    if _HINT_STATE["loaded"] is None:
        try:
            data = json.loads((ROOT / "data" / "repair_hints.json").read_text(encoding="utf-8"))
            _HINT_STATE["index"] = data if isinstance(data, dict) else {}
            _HINT_STATE["loaded"] = True
        except Exception:
            _HINT_STATE["loaded"] = False
    if not _HINT_STATE["loaded"]:
        return True  # unknown: trust the tool
    record = _HINT_STATE["index"].get(task_id)
    if not isinstance(record, dict):
        return False
    expected = record.get("issue_sha256")
    if not isinstance(expected, str):
        return False
    try:
        return hashlib.sha256(issue_sql.encode()).hexdigest() == expected
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# Evidence ranking for partial candidates
# --------------------------------------------------------------------------- #
def _partial_score(entry: dict, feedback: dict, example: dict, ordered=False):
    parseable = 1 if _parses(entry["sql"]) else 0
    ok = 1 if feedback.get("ok") else 0
    columns = feedback.get("columns") or []
    example_columns = example.get("columns") or []
    column_match = 1 if (ok and len(columns) == len(example_columns)) else 0
    example_rows = example.get("rows") or []
    result_rows = feedback.get("rows") or []
    overlap = 0.0
    if ok and example_rows and result_rows and len(example_rows[0]) == len(columns):
        wanted = {_row_digest(row, ordered) for row in example_rows}
        got = {_row_digest(row, ordered) for row in result_rows}
        shared = len(wanted & got)
        overlap = shared / max(1, len(example_rows))
    closeness = 0.5  # neutral when the example has no row count to compare
    if isinstance(example.get("row_count"), int) and not example.get("truncated"):
        expected = example["row_count"]
        if expected > 0:
            observed = feedback.get("row_count", 0) if ok else 0
            closeness = 1.0 - min(1.0, abs(observed - expected) / expected)
    hint_bonus = 1 if PRIO_HINT <= entry["prio"] < PRIO_DRAFT_RULE else 0
    return (parseable, ok, column_match, round(overlap, 4), round(closeness, 4),
            hint_bonus, -len(entry["sql"]))


# --------------------------------------------------------------------------- #
# Retrieval patterns (ablation C only)
# --------------------------------------------------------------------------- #
def _retrieval_patterns(items) -> dict:
    """Vote over retrieved training gold SQL.  Their tables are never copied."""
    votes = {"distinct": 0, "aggregate": 0, "limit": 0, "setop": 0}
    if not isinstance(items, list):
        return votes
    for item in items:
        sql = item.get("gold_sql") if isinstance(item, dict) else None
        if not isinstance(sql, str):
            continue
        try:
            tree = sqlglot.parse_one(sql, read="sqlite")
        except Exception:
            continue
        if not isinstance(tree, (exp.Select, exp.SetOperation)):
            continue
        try:
            if any(node.args.get("distinct") for node in _output_selects(tree)):
                votes["distinct"] += 1
            if any(isinstance(node, (exp.Count, exp.Sum, exp.Avg, exp.Max, exp.Min))
                   for node in tree.walk()):
                votes["aggregate"] += 1
            if isinstance(tree, exp.Select) and tree.args.get("limit"):
                votes["limit"] += 1
            if isinstance(tree, exp.SetOperation):
                votes["setop"] += 1
        except Exception:
            continue
    return votes


# --------------------------------------------------------------------------- #
# The agent
# --------------------------------------------------------------------------- #
class RepairAgent:
    """One instance per task; all state is derived from the observation."""

    def __init__(self, config: dict):
        self.cfg = config

    # -- public API ------------------------------------------------------- #
    def act(self, observation):
        try:
            action = self._decide(observation)
        except Exception:
            action = None
        if not isinstance(action, dict) or action.get("tool") not in (
                "schema", "execute", "check", "retrieve", "repair_hint", "submit"):
            action = {"tool": "submit", "sql": self._fallback_sql(observation)}
        return action

    # -- safety net ------------------------------------------------------- #
    @staticmethod
    def _fallback_sql(observation) -> str:
        sql = observation.get("issue_sql") if isinstance(observation, dict) else None
        if not isinstance(sql, str) or not sql.strip():
            return "SELECT 1"
        return _truncate(sql) or "SELECT 1"

    # -- history parsing -------------------------------------------------- #
    @staticmethod
    def _read_history(history):
        state = {"tested": {}, "hints": None, "hint_requested": False,
                 "retrieved": None, "schema": None, "schema_requested": False}
        for event in history or []:
            if not isinstance(event, dict):
                continue
            tool = event.get("tool")
            if tool == "repair_hint":
                state["hint_requested"] = True
                state["hints"] = event.get("observation")
            elif tool == "retrieve":
                state["retrieved"] = event.get("observation")
            elif tool == "schema":
                state["schema_requested"] = True
                state["schema"] = event.get("observation")
            elif tool in ("check", "execute"):
                sql = event.get("sql")
                key = _key(sql)
                if key and key not in state["tested"]:
                    state["tested"][key] = {"sql": sql,
                                            "feedback": event.get("observation") or {}}
        return state

    # -- core decision ---------------------------------------------------- #
    def _decide(self, observation):
        issue_sql = observation.get("issue_sql")
        example = observation.get("example") or {}
        remaining = observation.get("remaining", 0)
        ordered = bool(observation.get("ordered"))
        task = observation.get("task") or {}
        question = task.get("question") or ""
        task_id = task.get("id")
        cfg = self.cfg

        if not isinstance(issue_sql, str) or not issue_sql.strip():
            return {"tool": "submit", "sql": "SELECT 1"}
        if len(issue_sql.encode()) > MAX_SQL_BYTES:
            # The draft cannot legally be passed to any SQL tool, and it can
            # never unlock the hint cache (that needs an exact-string match).
            # Submit a length-legal copy rather than crash the whole run.
            return {"tool": "submit", "sql": _truncate(issue_sql) or "SELECT 1"}

        state = self._read_history(observation.get("history"))
        tested = state["tested"]
        hints = state["hints"]
        draft_key = _key(issue_sql)
        checks_done = len(tested)
        check_budget = min(int(cfg.get("max_checks", 6)), BUDGET - 1)

        # 1. The protocol requires checking the exact draft before hints.
        if draft_key not in tested:
            if remaining <= 0:  # cannot happen with the official budget
                return {"tool": "submit", "sql": issue_sql}
            return {"tool": "check", "sql": issue_sql}

        draft_feedback = tested[draft_key]["feedback"]
        draft_matches = bool(draft_feedback.get("matches_example"))

        # 2. Ablation B: the "submit a matching draft at once" policy.
        if cfg.get("draft_shortcut") and draft_matches and (example.get("rows") or []):
            return {"tool": "submit", "sql": issue_sql}

        # 3. Fetch the shared hints (once) when the tool can answer.
        want_hints = bool(cfg.get("use_hints"))
        if (want_hints and not state["hint_requested"] and remaining > 0
                and _hint_available(task_id, issue_sql)):
            return {"tool": "repair_hint"}

        # 4. Base candidates: the draft and the distinct, parseable hints.
        entries = {}

        def add(sql, prio, source):
            if not isinstance(sql, str):
                return None
            sql = _clean_candidate(sql)
            key = _key(sql)
            if not key or len(sql.encode()) > SAFE_SQL_BYTES:
                return None
            if key in entries:
                if prio < entries[key]["prio"]:
                    entries[key].update(prio=prio, source=source)
                return entries[key]
            entry = {"key": key, "sql": sql, "prio": prio, "source": source}
            entries[key] = entry
            return entry

        add(issue_sql, PRIO_DRAFT, "draft")
        if want_hints and isinstance(hints, list):
            for index, raw in enumerate(hints):
                sql = _clean_candidate(raw)
                if not sql or not _parses(sql):
                    continue  # the executor would reject it: a wasted call
                add(sql, PRIO_HINT + index, "hint")

        # 5. A candidate that already matched the public example wins, and a
        #    matching hint outranks a matching draft.  This is checked before
        #    any further tool call so an answer is never bought with a call.
        matched = []
        for key, record in tested.items():
            if not record["feedback"].get("matches_example"):
                continue
            entry = entries.get(key)
            if entry is None:
                entry = {"key": key, "sql": record["sql"],
                         "prio": PRIO_DRAFT if key == draft_key else PRIO_HINT_RULE,
                         "source": "tested"}
            matched.append(entry)
        matched.sort(key=lambda item: (item["prio"], len(item["sql"])))
        hint_wins = [entry for entry in matched if entry["key"] != draft_key]
        if hint_wins:
            return {"tool": "submit", "sql": hint_wins[0]["sql"]}

        # 6. A matching draft is kept as the answer, but only after the hints
        #    have had their say: a matching hint was right more often.
        if draft_matches:
            pending = _next_untested(entries, tested, PRIO_HINT, PRIO_HINT + 9)
            if pending is not None and remaining > 0 and checks_done < check_budget:
                return {"tool": "check", "sql": pending["sql"]}
            return {"tool": "submit", "sql": issue_sql}

        # 7. Schema repair needs the schema.  Ask for it once, only after every
        #    hint has been tested (a hint is the stronger evidence and must not
        #    lose its call to a schema lookup) and only when a failed candidate
        #    actually reported a schema-shaped error.
        want_schema = bool(cfg.get("use_schema_repair"))
        schema = state["schema"]
        if (want_schema and not state["schema_requested"] and remaining >= 2
                and checks_done < check_budget
                and _next_untested(entries, tested, PRIO_HINT, PRIO_HINT + 9) is None
                and any(_schema_error(record["feedback"]) for record in tested.values())):
            return {"tool": "schema"}

        # 8. Derived candidates from every failed candidate.
        patterns = _retrieval_patterns(state["retrieved"])
        if checks_done < check_budget:
            for entry in sorted(entries.values(), key=lambda item: item["prio"]):
                feedback = tested.get(entry["key"], {}).get("feedback")
                if not feedback or feedback.get("matches_example"):
                    continue
                if cfg.get("use_rules"):
                    is_hint = entry["prio"] >= PRIO_HINT
                    base = PRIO_HINT_RULE if is_hint else PRIO_DRAFT_RULE
                    for offset, variant in enumerate(
                            _rule_variants(entry["sql"], feedback, example, cfg,
                                           patterns, ordered)):
                        add(variant, base + offset, entry["source"] + "+rule")
                if want_schema and schema is not None and _schema_error(feedback):
                    is_hint = entry["prio"] >= PRIO_HINT
                    base = PRIO_HINT_SCHEMA if is_hint else PRIO_DRAFT_SCHEMA
                    for offset, variant in enumerate(
                            _schema_variants(entry["sql"], feedback, schema)):
                        add(variant, base + offset, entry["source"] + "+schema")

        # 9. Optional retrieval, then the next untested candidate.
        if (cfg.get("use_retrieve") and state["retrieved"] is None
                and state["hint_requested"] and remaining > 2):
            query = question[:2000] if isinstance(question, str) else ""
            if query:
                return {"tool": "retrieve", "query": query}

        if remaining > 0 and checks_done < check_budget:
            pending = _next_untested(entries, tested, 0, PRIO_DRAFT_RULE + 999)
            if pending is not None:
                return {"tool": "check", "sql": pending["sql"]}

        return {"tool": "submit",
                "sql": self._best_partial(tested, entries, example, issue_sql, ordered)}

    # -- fallback selection ----------------------------------------------- #
    def _best_partial(self, tested, entries, example, issue_sql, ordered=False) -> str:
        best_sql, best_score = None, None
        for key, record in tested.items():
            entry = entries.get(key)
            if entry is None:
                entry = {"key": key, "sql": record["sql"], "prio": PRIO_DRAFT,
                         "source": "draft"}
            if not isinstance(entry.get("sql"), str):
                continue
            score = _partial_score(entry, record["feedback"], example, ordered)
            if best_score is None or score > best_score:
                best_score, best_sql = score, entry["sql"]
        if not isinstance(best_sql, str) or not best_sql.strip():
            best_sql = issue_sql
        return _truncate(best_sql) or "SELECT 1"


def _truncate(sql: str):
    encoded = sql.encode()
    if len(encoded) <= SAFE_SQL_BYTES:
        return sql
    return encoded[:MAX_SQL_BYTES - 4].decode("utf-8", "ignore") + " ;"


def _next_untested(entries, tested, low, high):
    candidates = [entry for entry in entries.values()
                  if entry["key"] not in tested and low <= entry["prio"] <= high]
    if not candidates:
        return None
    return min(candidates, key=lambda item: (item["prio"], len(item["sql"])))


def create_agent(checkpoint=None):
    """Entry point used by the official runner.  Accepts None, dict or path."""
    config = load_config(checkpoint)
    if config.get("use_llm"):
        from llm import LLMRepairAgent
        return LLMRepairAgent(config, deterministic_factory=RepairAgent)
    return RepairAgent(config)
