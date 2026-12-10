"""Streamlit dashboard: Live Reconciliation Agent + Log & Telemetry Inspector.

    streamlit run src/app.py
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import html
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # `streamlit run src/app.py` only puts src/ on the path
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.grounding import check_citations
from src.sanitizer import TEXT_FIELDS, sanitize_and_enrich

load_dotenv(ROOT / ".env")

CASES_PATH = ROOT / "data" / "eval_cases.json"
LOGS_DIR = ROOT / "logs"
LIVE_LOG_TEMPLATE = "live_runs_{version}.jsonl"
_REDACTION_MARK = re.compile(r"\[REDACTED_[A-Z_]+\]|ACCT-XXXX\d{4}")

st.set_page_config(page_title="Bank Reconciliation Agent", page_icon="🏦", layout="wide")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
@st.cache_data
def load_cases() -> list[dict]:
    return json.loads(CASES_PATH.read_text(encoding="utf-8"))


def highlight(text: str | None) -> str:
    """HTML-escape text and mark redaction tokens."""
    if text is None:
        return "<i>null</i>"
    safe = html.escape(str(text))
    return _REDACTION_MARK.sub(
        lambda m: f"<mark style='background:#ffd54f;color:#000;padding:0 3px;border-radius:3px'>{m.group(0)}</mark>", safe)


def run_async(coro):
    """Run a coroutine from Streamlit's script thread (falls back to a worker thread if a loop is running)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def load_jsonl(path: Path) -> tuple[list[dict], int]:
    runs, bad = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            runs.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
    return runs, bad


def render_trace(trace: dict, show_inputs: bool = True) -> None:
    """Render one run: plan (when logged), each step with its tool calls, and the final resolution card."""
    if trace.get("error"):
        st.error(f"Run failed — {trace['error']['type']}: {trace['error']['message']}")

    if (trace.get("agent_plan") or "").strip():      # V1 logs carry a plan sentence; V2 runs do not
        st.markdown("##### Agent plan")
        st.info(trace["agent_plan"])

    st.markdown("##### Reasoning steps")
    calls_by_turn: dict = {}
    for tc in trace.get("tool_calls", []):
        calls_by_turn.setdefault(tc["turn"], []).append(tc)
    for step in trace.get("steps", []):
        tu = step.get("token_usage", {})
        with st.container(border=True):
            st.markdown(
                f"**Turn {step['turn']}** · {step['kind']} · {step['latency_ms']:.0f} ms · "
                f"{tu.get('total_tokens', 0)} tokens" + (f" · {step['retries']} retries" if step.get("retries") else ""))
            if step.get("model_text") and step["kind"] != "final_synthesis":
                st.caption(step["model_text"])
            for tc in calls_by_turn.get(step["turn"], []):
                size = tc.get("tool_output_chars")
                size_txt = f" · {size} chars{' (compacted)' if tc.get('compacted') else ''}" if size is not None else ""
                with st.expander(f"🔧 {tc['tool_name']} · {tc['latency_ms']:.0f} ms{size_txt}"):
                    c1, c2 = st.columns(2)
                    c1.markdown("**Input**")
                    c1.json(tc["tool_input"])
                    c2.markdown("**Output**")
                    c2.json(tc["tool_output"], expanded=False)

    fo = trace.get("final_output")
    if fo:
        st.markdown("##### Final resolution")
        with st.container(border=True):
            st.subheader(fo["resolution_code"])
            st.progress(min(max(float(fo["confidence_score"]), 0.0), 1.0),
                        text=f"Confidence {float(fo['confidence_score']):.0%}")
            st.markdown(f"**GL adjustment:** {fo['gl_adjustment_action']}")
            st.markdown(f"**Justification:** {fo['justification']}")
            st.caption("Matched historical cases: " + (", ".join(fo["matched_case_ids"]) or "none"))
            chk = trace.get("citation_check")
            if chk:
                if chk["reasons"]:
                    st.error("Grounding check failed: " + "; ".join(chk["reasons"]))
                    st.caption(f"Confidence capped {chk['confidence_original']:.2f} → {chk['confidence_after']:.2f}. "
                               f"Cited by the model: {', '.join(chk['cited_case_ids']) or 'none'}.")
                else:
                    st.caption(f"Grounding check passed: {chk['tools_called']} tool call(s), all cited cases were "
                               f"returned by a tool.")
            if trace.get("matched_expected") is True:
                st.success(f"Matches expected resolution ({trace['expected_resolution_code']})")
            elif trace.get("matched_expected") is False:
                st.warning(f"Differs from expected resolution ({trace['expected_resolution_code']})")

    if show_inputs:
        with st.expander("Raw input (local audit only)"):
            st.json(trace.get("raw_input"), expanded=False)
        with st.expander("Sanitized input sent to LLM"):
            st.json(trace.get("sanitized_input_sent_to_llm"), expanded=False)
            st.write("Redactions applied:", trace.get("redactions_applied") or "none")
    tu = trace.get("token_usage", {})
    st.caption(f"run_id `{trace.get('run_id')}` · version {trace.get('version')} "
               f"(features: {', '.join(trace.get('features') or []) or 'none'}) · model {trace.get('model')} · "
               f"{trace.get('total_duration_sec')}s · tokens p/c/t = {tu.get('prompt_tokens')}/"
               f"{tu.get('candidates_tokens')}/{tu.get('total_tokens')}")


def _cited_ids(run: dict) -> list[str]:
    chk = run.get("citation_check")
    return chk["cited_case_ids"] if chk else (run.get("final_output") or {}).get("matched_case_ids", [])


def summarize(runs: list[dict]) -> dict:
    ok = [r for r in runs if not r.get("error")]
    judged = [r for r in ok if r.get("matched_expected") is not None]
    n = max(len(ok), 1)
    ungrounded = sum(1 for r in ok if not r.get("tool_calls"))
    bad_cites = sum(1 for r in ok if check_citations(_cited_ids(r), r.get("tool_calls", []), 1.0)["unsupported_case_ids"])
    sizes = [c.get("tool_output_chars") if c.get("tool_output_chars") is not None else len(json.dumps(c["tool_output"]))
             for r in ok for c in r.get("tool_calls", []) if c["tool_name"] in ("hybrid_log_search", "exact_delta_filter")]
    return {
        "Total runs": len(runs),
        "Errors": len(runs) - len(ok),
        "Avg latency (s)": round(sum(r["total_duration_sec"] for r in ok) / n, 2),
        "Total tokens": sum(r["token_usage"]["total_tokens"] for r in ok),
        "Avg tool calls/run": round(sum(len(r["tool_calls"]) for r in ok) / n, 2),
        "Accuracy vs expected": (f"{sum(r['matched_expected'] for r in judged)}/{len(judged)}" if judged else "n/a"),
        "Ungrounded runs (tools=0)": ungrounded,
        "Runs citing unretrieved IDs": bad_cites,
        "Avg retrieval payload (chars)": round(sum(sizes) / len(sizes)) if sizes else 0,
    }


# --------------------------------------------------------------------------- #
# Tab 1: live agent
# --------------------------------------------------------------------------- #
def tab_live() -> None:
    cases = load_cases()
    source = st.radio("Input source", ["Evaluation case", "Custom JSON"], horizontal=True)
    raw: dict | None = None

    if source == "Evaluation case":
        sel = st.selectbox("Mismatch", [c["mismatch_id"] for c in cases])
        base = next(c for c in cases if c["mismatch_id"] == sel)
        note = st.text_area("Optional Analyst Context / Note", value=base.get("analyst_note") or "", key=f"note_{sel}",
                            help="Edit freely, e.g. paste a misleading hint to test the agent's reasoning.")
        raw = {**base, "analyst_note": note.strip() or None}
    else:
        example = {k: v for k, v in cases[0].items() if k not in ("expected_resolution_code", "scenario_tag", "edge_tags")}
        text = st.text_area("Mismatch JSON", value=json.dumps(example, indent=2), height=300)
        note = st.text_area("Optional Analyst Context / Note (overrides analyst_note if filled)", value="")
        try:
            raw = json.loads(text)
            if note.strip():
                raw["analyst_note"] = note.strip()
        except json.JSONDecodeError as exc:
            st.error(f"Invalid JSON: {exc}")

    if raw is None:
        return
    try:
        san = sanitize_and_enrich(raw)
    except (ValueError, KeyError, TypeError) as exc:
        st.error(f"Input rejected by sanitizer: {exc}")
        return

    left, right = st.columns(2)
    with left:
        st.markdown("#### Raw input (local only)")
        st.caption("Never leaves this machine.")
        st.json(raw, expanded=True)
    with right:
        st.markdown("#### Sanitized payload (sent to LLM)")
        st.caption("PII redactions highlighted. Answer-key labels removed.")
        rows = "".join(
            f"<tr><td style='padding:2px 10px 2px 0;opacity:.7'>{f}</td><td>{highlight(san.payload.get(f))}</td></tr>"
            for f in TEXT_FIELDS)
        st.markdown(f"<table>{rows}</table>", unsafe_allow_html=True)
        st.write("**Redactions applied (local audit):**", san.redactions_applied or "none")

    st.markdown("##### Pre-computed forensic flags (deterministic Python, not the LLM)")
    fx = san.payload["forensics"]
    cols = st.columns(7)
    for col, (k, v) in zip(cols, fx.items()):
        col.metric(k, "—" if v is None else (("yes" if v else "no") if isinstance(v, bool) else v))

    st.divider()
    version = st.radio("Agent version", ["v2", "v1"], horizontal=True,
                       format_func=lambda v: "v2 (grounding fix + compact payloads)" if v == "v2"
                       else "v1 (original behaviour)",
                       help="v1 reproduces the first version: the model may skip tools and cite invented case IDs.")
    if st.button("▶ Run agent", type="primary"):
        if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
            st.error("GEMINI_API_KEY is not set. Add it to a .env file (see .env.example) and restart Streamlit.")
        else:
            from src.agent import run_case  # imported lazily so Tab 2 works without the LLM stack

            with st.spinner("Agent investigating…"):
                st.session_state["last_trace"] = run_async(run_case(
                    raw, version=version, log_path=LOGS_DIR / LIVE_LOG_TEMPLATE.format(version=version)))
    if "last_trace" in st.session_state:
        render_trace(st.session_state["last_trace"])


# --------------------------------------------------------------------------- #
# Tab 2: telemetry
# --------------------------------------------------------------------------- #
def tab_logs() -> None:
    files = sorted(LOGS_DIR.glob("*.jsonl"))
    if not files:
        st.info("No logs yet. Run `python -m src.agent --batch data/eval_cases.json --out logs/runs_v1.jsonl`, "
                "or use the Live tab.")
        return
    default = next((i for i, f in enumerate(files) if f.name == "runs_v1.jsonl"), 0)
    chosen = st.selectbox("Log file", files, index=default, format_func=lambda p: p.name)
    runs, bad = load_jsonl(chosen)
    if bad:
        st.warning(f"{bad} malformed line(s) skipped.")
    if not runs:
        st.info("This log file is empty.")
        return

    kpis = list(summarize(runs).items())
    for row in (kpis[:5], kpis[5:]):
        for col, (k, v) in zip(st.columns(len(row)), row):
            col.metric(k, v)

    codes = pd.Series([(r.get("final_output") or {}).get("resolution_code", "ERROR") for r in runs]).value_counts()
    st.markdown("##### Resolution code distribution")
    st.bar_chart(codes)

    if len(files) > 1:
        st.markdown("##### Compare log files (Version 1 vs Version 2)")
        table = {}
        for f in files:
            r, _ = load_jsonl(f)
            if r:
                table[f.name] = summarize(r)
        st.dataframe(pd.DataFrame(table).T, use_container_width=True)

    st.markdown("##### Trace inspector")
    labels = [f"{r['raw_input'].get('mismatch_id')} · "
              f"{(r.get('final_output') or {}).get('resolution_code', 'ERROR')} · {r['run_id']}" for r in runs]
    idx = st.selectbox("Run", range(len(runs)), format_func=lambda i: labels[i])
    render_trace(runs[idx])


# --------------------------------------------------------------------------- #
st.title("🏦 Bank Reconciliation Exception-Matching Agent")
st.caption("Given an unreconciled bank-to-ledger mismatch, retrieve the top matching historical cases and output a "
           "resolution code, GL adjustment action and confidence justification.")
live, logs = st.tabs(["Live Reconciliation Agent", "Log & Telemetry Inspector"])
with live:
    tab_live()
with logs:
    tab_logs()
