"""Version-2 feature flags and the deterministic citation / grounding check.

Why this exists (evidence from logs/runs_v1.jsonl)
--------------------------------------------------
4 of 25 V1 runs (MIS-010, MIS-016, MIS-017, MIS-020) made zero tool calls, cited historical
case IDs that do not exist in the knowledge base (HIST-104, HIST-208, HIST-042, HIST-089,
HIST-903, HIST-902, HIST-905; the KB ends at HIST-035) and still reported confidence 0.95-0.99.
All four resolutions happened to be correct, so accuracy hid the problem.

The check below is plain Python (no LLM, no third-party imports): a cited case_id is only
trusted if it actually appeared in a tool result of the same run.
"""
from __future__ import annotations

from typing import Any, Iterable

FORCE_FIRST_TOOL = "force_first_tool"   # turn 1 must call a tool (function-calling mode ANY)
CITATION_CHECK = "citation_check"       # drop citations not seen in tool results, cap confidence
COMPACT_TOOLS = "compact_tools"         # shrink historical records returned to the LLM
ALL_FEATURES = (FORCE_FIRST_TOOL, CITATION_CHECK, COMPACT_TOOLS)   # what `v2` enables

CONFIDENCE_CAP = 0.5


def resolve_features(version: str, override: Iterable[str] | None = None) -> frozenset[str]:
    """`v1` reproduces Version 1 (no features). Any other tag (default `v2`) enables ALL_FEATURES.

    `override` (from --features) replaces that default, which allows ablation runs such as
    `--features compact_tools` to attribute a token or behaviour change to a single feature.
    """
    if override is not None:
        chosen = {f.strip() for f in override if f and f.strip()}
        unknown = chosen - set(ALL_FEATURES)
        if unknown:
            raise ValueError(f"Unknown feature(s) {sorted(unknown)}; valid: {list(ALL_FEATURES)}")
        return frozenset(chosen)
    return frozenset() if version == "v1" else frozenset(ALL_FEATURES)


def _norm(case_id: Any) -> str:
    return str(case_id).strip().upper()


def collect_retrieved_ids(tool_calls: list[dict[str, Any]]) -> set[str]:
    """Every case_id that appeared anywhere in this run's tool outputs."""
    found: set[str] = set()

    def walk(obj: Any) -> None:
        if isinstance(obj, dict):
            if "case_id" in obj:
                found.add(_norm(obj["case_id"]))
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)

    for call in tool_calls:
        walk(call.get("tool_output"))
    return found


def check_citations(
    cited: list[str], tool_calls: list[dict[str, Any]], confidence: float
) -> dict[str, Any]:
    """Compare the model's cited case_ids with what the run actually retrieved.

    Returns a self-describing record for the trace. `confidence_after` is capped at
    CONFIDENCE_CAP when the run made no tool calls or cited anything it never retrieved.
    A run that consulted only lookup_fee_schedule and cited no case is NOT penalised.
    """
    retrieved = collect_retrieved_ids(tool_calls)
    supported: list[str] = []
    unsupported: list[str] = []
    for cid in cited:
        bucket = supported if _norm(cid) in retrieved else unsupported
        if _norm(cid) not in {_norm(x) for x in bucket}:
            bucket.append(str(cid).strip())
    tools_called = len(tool_calls)
    grounded = tools_called >= 1
    capped = (not grounded) or bool(unsupported)
    after = min(float(confidence), CONFIDENCE_CAP) if capped else float(confidence)
    reasons = []
    if not grounded:
        reasons.append("no tool calls were made, so nothing was verified against historical cases")
    if unsupported:
        reasons.append(f"cited case_id(s) never returned by any tool: {', '.join(unsupported)}")
    return {
        "tools_called": tools_called,
        "grounded": grounded,
        "cited_case_ids": [str(c).strip() for c in cited],
        "supported_case_ids": supported,
        "unsupported_case_ids": unsupported,
        "retrieved_case_ids": sorted(retrieved),
        "confidence_original": float(confidence),
        "confidence_after": after,
        "confidence_capped": capped and after < float(confidence),
        "reasons": reasons,
    }
