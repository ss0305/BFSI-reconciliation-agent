#!/usr/bin/env python3
"""Summarise one or more run logs and compare them (V1 vs V2). Standard library only.

    python scripts/analyze_logs.py logs/runs_v1.jsonl [logs/runs_v2.jsonl] [--runs]

Reproduces the evidence behind the two Version 2 changes:
  * ungrounded runs: zero tool calls, and/or cited case_ids that no tool returned (or that do not
    exist in data/historical_logs.json)
  * payload cost: tokens per run, tool-output size per call, prompt-token growth across tool turns
Works on V1 logs (no citation_check field) and V2 logs alike: citations are re-derived from
tool_calls, using the pre-strip list stored in citation_check when it is present.
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.grounding import check_citations  # noqa: E402  (pure Python, no third-party imports)

KB_IDS = {r["case_id"] for r in json.loads((ROOT / "data" / "historical_logs.json").read_text())}


def load(path: Path) -> list[dict]:
    runs = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                runs.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"  warning: {path.name} line {n} is not valid JSON, skipped", file=sys.stderr)
    return runs


def cited_ids(run: dict) -> list[str]:
    chk = run.get("citation_check")
    if chk:                                   # V2 stores the model's original list before stripping
        return chk["cited_case_ids"]
    return (run.get("final_output") or {}).get("matched_case_ids", [])


def analyse(runs: list[dict]) -> dict:
    ok = [r for r in runs if not r.get("error")]
    judged = [r for r in ok if r.get("matched_expected") is not None]
    ungrounded, unsupported, nonexistent = [], {}, {}
    for r in ok:
        mid = r["raw_input"]["mismatch_id"]
        calls = r.get("tool_calls", [])
        if not calls:
            ungrounded.append(mid)
        chk = check_citations(cited_ids(r), calls, 1.0)
        if chk["unsupported_case_ids"]:
            unsupported[mid] = chk["unsupported_case_ids"]
        fake = [c for c in chk["cited_case_ids"] if c not in KB_IDS]
        if fake:
            nonexistent[mid] = fake
    tokens = [r["token_usage"]["total_tokens"] for r in ok]
    peak = max(ok, key=lambda r: r["token_usage"]["total_tokens"]) if ok else None
    chars = [c["tool_output_chars"] if c.get("tool_output_chars") is not None else len(json.dumps(c["tool_output"]))
             for r in ok for c in r.get("tool_calls", []) if c["tool_name"] in ("hybrid_log_search", "exact_delta_filter")]
    prompt_by_turn: dict[int, list[int]] = {}
    for r in ok:
        for s in r["steps"]:
            if s["kind"] == "tool_calling":
                prompt_by_turn.setdefault(int(s["turn"]), []).append(s["token_usage"]["prompt_tokens"])
    retries = {r["raw_input"]["mismatch_id"]: sum(s.get("retries", 0) for s in r["steps"]) for r in ok}
    return {
        "runs": len(runs), "errors": len(runs) - len(ok),
        "accuracy": f"{sum(1 for r in judged if r['matched_expected'])}/{len(judged)}",
        "total_tokens": sum(tokens), "avg_tokens_per_run": round(st.mean(tokens)) if tokens else 0,
        "peak_run": f"{peak['raw_input']['mismatch_id']} ({peak['token_usage']['total_tokens']} tokens)" if peak else "-",
        "avg_latency_s": round(st.mean(r["total_duration_sec"] for r in ok), 2) if ok else 0,
        "avg_tool_calls": round(st.mean(len(r.get("tool_calls", [])) for r in ok), 2) if ok else 0,
        "runs_with_tools=0": f"{len(ungrounded)} {ungrounded}",
        "runs_citing_unretrieved_ids": f"{len(unsupported)} {unsupported}",
        "runs_citing_nonexistent_ids": f"{len(nonexistent)} {nonexistent}",
        "retrieval_tool_output_chars_avg": round(st.mean(chars)) if chars else 0,
        "avg_prompt_tokens_by_tool_turn": {t: round(st.mean(v)) for t, v in sorted(prompt_by_turn.items())},
        "runs_with_empty_agent_plan": sum(1 for r in ok if not (r.get("agent_plan") or "").strip()),
        "runs_with_llm_retries": f"{sum(1 for v in retries.values() if v)} (total retries {sum(retries.values())})",
        "versions": sorted({r.get("version", "?") for r in runs}), "models": sorted({r.get("model", "?") for r in runs}),
        "features": sorted({f for r in runs for f in r.get("features", [])}) or "none",
        "ungrounded_ids": ungrounded,
    }


def main(argv: list[str]) -> int:
    show_runs = "--runs" in argv
    paths = [Path(a) for a in argv if not a.startswith("--")]
    if not paths:
        print(__doc__)
        return 2
    results = {}
    for p in paths:
        if not p.exists():
            print(f"error: {p} not found", file=sys.stderr)
            return 2
        results[p.name] = analyse(load(p))
    keys = [k for k in next(iter(results.values())) if k != "ungrounded_ids"]
    width = max(len(k) for k in keys) + 2
    col = max(24, max(len(str(res[k])) for res in results.values() for k in keys) + 2)
    col = min(col, 110)
    print(f"{'metric':<{width}}" + "".join(f"{name:<{col}}" for name in results))
    for k in keys:
        print(f"{k:<{width}}" + "".join(f"{str(res[k]):<{col}}" for res in results.values()))
    if show_runs:
        for name, p in zip(results, paths):
            print(f"\n== {name} ==")
            for r in load(p):
                fo = r.get("final_output") or {}
                print(f"{r['raw_input']['mismatch_id']}  tools={len(r.get('tool_calls', []))} "
                      f"tokens={r['token_usage']['total_tokens']:>6}  conf={fo.get('confidence_score')}  "
                      f"cited={cited_ids(r)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
