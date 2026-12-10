"""Tools exposed to the Gemini agent.

Three tools force a genuine choice between fuzzy retrieval and deterministic lookup:
  1. hybrid_log_search   - semantic + keyword search over resolved historical cases
  2. exact_delta_filter  - deterministic match on (signed_delta, day_offset)
  3. lookup_fee_schedule - deterministic rail rules (fees, cutoffs, return codes)

Everything returned here is re-scrubbed with the sanitizer (defence in depth) because
tool output goes straight into the LLM context. Tool errors are returned as data, never
raised, so one bad tool call cannot crash a run.

This module imports no third-party packages (the retriever is imported lazily).
"""
from __future__ import annotations

import inspect
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from .sanitizer import redact_text

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
HISTORICAL_PATH = DATA_DIR / "historical_logs.json"
FEE_SCHEDULE_PATH = DATA_DIR / "fee_schedule.json"
MAX_EXACT_MATCHES = 5
MAX_TOP_K = 5

_RAIL_ALIASES = {
    "SWIFT": "SWIFT_MT103", "MT103": "SWIFT_MT103", "SWIFT_MT_103": "SWIFT_MT103",
    "WIRE": "FEDWIRE", "FED_WIRE": "FEDWIRE", "FED": "FEDWIRE",
    "CARD": "CARD_SETTLEMENT", "CARD_SETTLE": "CARD_SETTLEMENT",
    "CHEQUE": "CHECK", "CHK": "CHECK",
}


@lru_cache(maxsize=None)
def _load_json(path_str: str) -> Any:
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


def load_historical_logs() -> list[dict[str, Any]]:
    return _load_json(str(HISTORICAL_PATH))


def _scrub(obj: Any) -> Any:
    """Recursively copy `obj`, redacting PII in every string."""
    if isinstance(obj, str):
        return redact_text(obj, "tool_output")[0]
    if isinstance(obj, list):
        return [_scrub(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _scrub(v) for k, v in obj.items()}
    return obj


_RETRIEVER = None


def get_retriever():
    """Build the HybridRetriever once per process (index + embedding model load)."""
    global _RETRIEVER
    if _RETRIEVER is None:
        from .retriever import HybridRetriever

        _RETRIEVER = HybridRetriever(HISTORICAL_PATH)
    return _RETRIEVER


# --------------------------------------------------------------------------- #
# The three tools
# --------------------------------------------------------------------------- #
async def hybrid_log_search(query: str, top_k: int = 3) -> list[dict]:
    """Search resolved historical reconciliation cases by meaning AND exact keywords.

    Combines BM25 keyword search (great for exact tokens such as R01, SHA, FEDWIRE, MT103,
    amounts like 25.00) with semantic vector search (great for messy bank memos and analyst
    narratives), fused with reciprocal rank fusion. Returns the top_k full historical
    records, each with rrf_score, bm25_rank and faiss_rank.
    """
    query = (query or "").strip()
    if not query:
        return [{"error": "query must be a non-empty string"}]
    clean_query, _ = redact_text(query, "tool_query")
    top_k = max(1, min(int(round(float(top_k))), MAX_TOP_K))
    results = await get_retriever().search(clean_query, top_k=top_k)
    return _scrub(results)


def exact_delta_filter(signed_delta: float, day_offset: int) -> list[dict]:
    """Deterministically find historical cases with the same dollar delta and day offset.

    Matches cases where abs(case.signed_delta - signed_delta) < 0.01 AND
    case.day_offset == day_offset. Use the pre-computed forensic values from the payload.
    Returns at most 5 matching historical records (empty list if none).
    """
    delta = float(signed_delta)
    offset = int(round(float(day_offset)))
    matches = [r for r in load_historical_logs()
               if abs(float(r["signed_delta"]) - delta) < 0.01 and int(r["day_offset"]) == offset]
    return _scrub(matches[:MAX_EXACT_MATCHES])


def lookup_fee_schedule(rail: str) -> dict:
    """Look up deterministic rules for a payment rail: fee tiers, cutoff windows, return codes.

    Valid rails: FEDWIRE, SWIFT_MT103, ACH_CCD, ACH_PPD, CHECK, CARD_SETTLEMENT.
    """
    schedule = _load_json(str(FEE_SCHEDULE_PATH))
    rails = [k for k in schedule if not k.startswith("_")]
    key = str(rail or "").strip().upper().replace(" ", "_").replace("-", "_")
    key = _RAIL_ALIASES.get(key, key)
    if key not in rails:
        return {"error": f"Unknown rail '{rail}'", "available_rails": rails}
    return _scrub(schedule[key])


# --------------------------------------------------------------------------- #
# Payload compaction (Version 2, flag `compact_tools`)
# --------------------------------------------------------------------------- #
# Evidence: in logs/runs_v1.jsonl each hybrid_log_search result averaged ~2.5k characters and was
# replayed on every later turn (MIS-024: 18,616 tokens). The fields below carry the decision-relevant
# signal; memos, dates, amounts and counterparty are dropped because the model already has the
# mismatch's own values and the root-cause summary restates what mattered in the old memos.
# root_cause_summary is kept whole (13 of 70 logged records exceed 220 chars; truncating them
# could cut the discriminating sentence). gl_adjustment_action is kept: it is the answer template.
COMPACT_KEEP = ("case_id", "rail", "return_code", "signed_delta", "day_offset", "resolution_code",
                "gl_adjustment_action", "root_cause_summary", "rrf_score", "bm25_rank", "faiss_rank")
COMPACTED_TOOLS = ("hybrid_log_search", "exact_delta_filter")


def compact_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Keep only decision-critical fields of one historical case (key order preserved)."""
    return {k: rec[k] for k in COMPACT_KEEP if k in rec}


def compact_result(name: str, result: Any) -> Any:
    """Compact the list-of-cases results of the two retrieval tools; pass everything else through."""
    if name in COMPACTED_TOOLS and isinstance(result, list):
        return [compact_record(r) if isinstance(r, dict) and "case_id" in r else r for r in result]
    return result


# --------------------------------------------------------------------------- #
# Registry + Gemini-facing specs (kept as plain dicts; agent.py converts them)
# --------------------------------------------------------------------------- #
TOOL_REGISTRY = {
    "hybrid_log_search": hybrid_log_search,
    "exact_delta_filter": exact_delta_filter,
    "lookup_fee_schedule": lookup_fee_schedule,
}

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "hybrid_log_search",
        "description": (
            "Search resolved historical reconciliation cases using keyword (BM25) and semantic (vector) "
            "search fused together. Write the query from the mismatch's memos, rail, return code, delta and "
            "any hint; include exact tokens such as R01, SHA, MT103, FEDWIRE or amounts like 25.00. "
            "Returns the top_k full historical cases with their resolution_code and root_cause_summary."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Free-text search query."},
                "top_k": {"type": "integer", "description": "Number of cases to return (1-5, default 3)."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "exact_delta_filter",
        "description": (
            "Deterministic filter: historical cases whose signed_delta equals the given value (within 0.01) "
            "and whose day_offset equals the given integer. Pass the pre-computed forensics.signed_delta and "
            "forensics.day_offset. Returns up to 5 cases, or an empty list."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "signed_delta": {"type": "number", "description": "bank_amount - ledger_amount."},
                "day_offset": {"type": "integer", "description": "Days between ledger entry and bank posting."},
            },
            "required": ["signed_delta", "day_offset"],
        },
    },
    {
        "name": "lookup_fee_schedule",
        "description": (
            "Look up deterministic rules for a payment rail: standard fee tiers, cutoff windows and return-code "
            "definitions. Valid rails: FEDWIRE, SWIFT_MT103, ACH_CCD, ACH_PPD, CHECK, CARD_SETTLEMENT."
        ),
        "parameters": {
            "type": "object",
            "properties": {"rail": {"type": "string", "description": "Payment rail identifier."}},
            "required": ["rail"],
        },
    },
]


async def execute_tool(name: str, args: dict[str, Any], *, compact: bool = False) -> Any:
    """Run a tool by name. Never raises: failures come back as {"error": ...} so the LLM can adapt.

    With compact=True the retrieval tools return trimmed records (see compact_record).
    """
    fn = TOOL_REGISTRY.get(name)
    if fn is None:
        return {"error": f"Unknown tool '{name}'", "available_tools": sorted(TOOL_REGISTRY)}
    try:
        result = fn(**(args or {}))
        if inspect.isawaitable(result):
            result = await result
        return compact_result(name, result) if compact else result
    except TypeError as exc:
        return {"error": f"Bad arguments for {name}: {exc}"}
    except Exception as exc:  # noqa: BLE001 - tool failures must never crash the agent loop
        return {"error": f"{type(exc).__name__}: {exc}"}
