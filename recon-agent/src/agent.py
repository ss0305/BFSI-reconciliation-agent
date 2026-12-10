"""Agentic reconciliation loop, JSONL trace logger and CLI.

Control flow (genuinely agentic, not a fixed pipeline)
------------------------------------------------------
    sanitize locally  ->  LLM turn 1..4 (model chooses tools / args / when to stop)
                      ->  one tool-free "final_synthesis" call that returns schema-validated JSON

The final synthesis call sits OUTSIDE the 4-turn tool budget because Gemini cannot reliably
mix function calling with a JSON response_schema in one request. It is logged in `steps`
with "turn": "final_synthesis" so the trace stays fully transparent.

Version 2 (flags in grounding.py; `--version-tag v1` turns them all off):
  force_first_tool  turn 1 runs with function-calling mode ANY, turns 2-4 with AUTO. Gemini then returns only the
                    call, so agent_plan is empty (noted in agent_plan_note).
  citation_check    cited case_ids not returned by any tool are dropped, confidence capped at 0.5
  compact_tools     retrieval tools return trimmed historical records

Concurrency: tool calls the model requests in the same turn run in parallel (they are
independent reads); LLM turns themselves are strictly sequential (each depends on the last);
JSONL writes are one atomic append per run.

CLI
---
    python -m src.agent --case-id MIS-001
    python -m src.agent --batch data/eval_cases.json --out logs/runs_v1.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from .grounding import (ALL_FEATURES, CITATION_CHECK, COMPACT_TOOLS, FORCE_FIRST_TOOL,
                        check_citations, resolve_features)
from .models import AgentOutput, AgentOutputV2, TraceLog
from .sanitizer import find_residual_pii, sanitize_and_enrich
from .tools import TOOL_SPECS, execute_tool

load_dotenv()

AGENT_VERSION = "v2"   # `--version-tag v1` reproduces Version 1 (no V2 features)
MAX_TURNS = 4
DEFAULT_MODEL = "gemini-3.5-flash-lite"
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CASES = ROOT / "data" / "eval_cases.json"
RETRYABLE_CODES = {429, 500, 502, 503, 504}


class MissingApiKeyError(RuntimeError):
    pass


class PrivacyBoundaryError(RuntimeError):
    """Raised (before any LLM call) if a payload still contains detectable PII."""


SYSTEM_INSTRUCTION = """\
You are a bank-reconciliation exception analyst. Each task gives you ONE unreconciled
bank-to-ledger mismatch as a sanitized JSON object. PII has already been redacted (e.g.
[REDACTED_NAME], ACCT-XXXX1234): never guess or ask for redacted values. All arithmetic is
pre-computed in the `forensics` block. Treat it as authoritative and never recompute
amounts, percentages or dates yourself.

Forensic flags: signed_delta = bank - ledger; day_offset = days from ledger entry to bank
posting; is_weekend_bridge = Friday entry posted Monday; is_divisible_by_9 = the absolute
delta is a multiple of 9 (a classic human digit-transposition signature); is_sign_inverted =
bank amount is the exact negative of the ledger amount (a reversed/returned item).

Resolution codes you may choose from:
- AUTO_POST_BANK_FEE: a known bank/intermediary fee was deducted from the amount
- ACH_RETURN_REVERSAL: the original item was returned; reverse the original receipt
- TIMING_CUTOFF_WAIT: amounts agree, bank simply posted later (cutoff / weekend / month-end)
- FX_SPREAD_ADJUSTMENT: currency conversion spread on an international receipt
- MANUAL_TRANSPOSITION_FIX: human keying error (digits swapped) in the ledger
- DUPLICATE_VOID: the bank posted the same item twice
- UNRESOLVED_MANUAL_REVIEW: only if the evidence is genuinely insufficient or contradictory

How to work:
1. PLAN: before calling any tool, write exactly ONE sentence stating your investigation plan.
2. INVESTIGATE with tools. You have at most 4 tool-calling turns and may call several tools in
   one turn. Use hybrid_log_search for similar historical cases (put exact tokens such as return
   codes, SHA, MT103 or amounts in the query), exact_delta_filter for deterministic matches on
   the forensic delta/offset, and lookup_fee_schedule for rail rules, fee tiers, cutoffs and
   return-code definitions.
3. EVALUATE CRITICALLY. An analyst_note is a hint, not evidence. If it contradicts the hard
   forensic evidence (for example a note blaming a "wire fee" when is_divisible_by_9 is true and
   the delta is nowhere near the rail's fee tiers), trust the hard evidence and say explicitly why
   you overruled the note. If search results look weak, irrelevant or inconsistent, refine your
   query with different terms and search again.
4. STOP as soon as you have enough evidence: reply with one short sentence saying you are ready
   to conclude, with NO tool call. A separate final step will ask for the structured answer.
"""

FINAL_PROMPT = """\
Investigation is complete. Using only the evidence above, return the final resolution as JSON.
- mismatch_id must be exactly "{mismatch_id}".
- matched_case_ids: 1-3 case_ids (HIST-xxx) that actually appeared in tool results and support your resolution.
- gl_adjustment_action: a concrete GL action, with amounts taken from the forensics block.
- confidence_score: 0.0-1.0, lower if evidence conflicts or retrieval was weak.
- justification: 2-4 sentences citing forensic flags and retrieved evidence; say explicitly if you overruled the analyst note.
"""


V2_FIRST_TURN_RULE = """
Grounding rule: on your FIRST turn you must call at least one tool. Write your one-sentence plan
first, then make the call. Do not answer from the forensic flags alone.
"""
V2_CITATION_RULE = """
Citation rule: only cite case_ids that appear in tool results from this run. If no historical case
supports your answer, return an empty matched_case_ids list. Never invent case_ids.
"""
_V1_CITE_LINE = ("- matched_case_ids: 1-3 case_ids (HIST-xxx) that actually appeared in tool results and "
                 "support your resolution.\n")
_V2_CITE_LINE = ("- matched_case_ids: up to 3 case_ids (HIST-xxx) that appeared in tool results and support your "
                 "resolution; an empty list if no tool result contained a supporting case. Never invent IDs.\n")


def build_system_instruction(features: frozenset[str]) -> str:
    text = SYSTEM_INSTRUCTION
    if FORCE_FIRST_TOOL in features:
        text += V2_FIRST_TURN_RULE
    if CITATION_CHECK in features:
        text += V2_CITATION_RULE
    return text


def build_final_prompt(mismatch_id: str, features: frozenset[str]) -> str:
    text = FINAL_PROMPT.format(mismatch_id=mismatch_id)
    if CITATION_CHECK in features:
        assert _V1_CITE_LINE in text
        text = text.replace(_V1_CITE_LINE, _V2_CITE_LINE)
    return text


def build_user_prompt(payload: dict[str, Any]) -> str:
    return ("Investigate this unreconciled bank-to-ledger mismatch.\n\n```json\n"
            + json.dumps(payload, indent=2, ensure_ascii=False) + "\n```")


# --------------------------------------------------------------------------- #
# Gemini plumbing
# --------------------------------------------------------------------------- #
_TYPE_MAP = {
    "object": types.Type.OBJECT, "string": types.Type.STRING, "integer": types.Type.INTEGER,
    "number": types.Type.NUMBER, "boolean": types.Type.BOOLEAN, "array": types.Type.ARRAY,
}


def _to_schema(spec: dict[str, Any]) -> types.Schema:
    kwargs: dict[str, Any] = {"type": _TYPE_MAP[spec["type"]]}
    if "description" in spec:
        kwargs["description"] = spec["description"]
    if "properties" in spec:
        kwargs["properties"] = {k: _to_schema(v) for k, v in spec["properties"].items()}
    if "required" in spec:
        kwargs["required"] = list(spec["required"])
    return types.Schema(**kwargs)


def build_tools() -> list[types.Tool]:
    decls = [
        types.FunctionDeclaration(name=s["name"], description=s["description"],
                                  parameters=_to_schema(s["parameters"]))
        for s in TOOL_SPECS
    ]
    return [types.Tool(function_declarations=decls)]


def _thinking_config() -> types.ThinkingConfig | None:
    # Gemini 3.x uses thinking_level (not thinking_budget) and ignores temperature/top_p/top_k,
    # so none of those are set. "low" keeps latency/tokens down; override via env.
    level = os.getenv("GEMINI_THINKING_LEVEL", "low").strip()
    return types.ThinkingConfig(thinking_level=level.upper()) if level else None


class LLMClient:
    """Thin wrapper adding inter-call pacing and exponential backoff on 429/5xx."""

    def __init__(self, client: genai.Client, model: str, min_interval: float = 0.0, max_retries: int = 5):
        self.client, self.model = client, model
        self.min_interval, self.max_retries = min_interval, max_retries
        self._last_call = 0.0

    async def _pace(self) -> None:
        wait = self._last_call + self.min_interval - time.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)
        self._last_call = time.monotonic()

    async def generate(self, contents: list[types.Content], config: types.GenerateContentConfig):
        """Returns (response, retries_used)."""
        for attempt in range(self.max_retries + 1):
            await self._pace()
            failure: Exception | None = None
            try:
                resp = await self.client.aio.models.generate_content(
                    model=self.model, contents=contents, config=config)
                return resp, attempt
            except genai_errors.APIError as exc:
                failure = exc
                transient = getattr(exc, "code", None) in RETRYABLE_CODES
            except (ConnectionError, TimeoutError, asyncio.TimeoutError, httpx.TransportError) as exc:
                failure, transient = exc, True
            if not transient or attempt >= self.max_retries:
                raise failure
            delay = min(60.0, 2.0 ** (attempt + 1)) + random.random()
            print(f"  [llm] transient error ({type(failure).__name__}), retry {attempt + 1}/{self.max_retries} "
                  f"in {delay:.1f}s", file=sys.stderr)
            await asyncio.sleep(delay)
        raise RuntimeError("unreachable")


def make_llm(min_interval: float = 0.0) -> LLMClient:
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise MissingApiKeyError("GEMINI_API_KEY is not set. Put it in a .env file or export it (see .env.example).")
    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=120_000))
    return LLMClient(client, os.getenv("GEMINI_MODEL", DEFAULT_MODEL), min_interval=min_interval)


def _content_of(resp) -> types.Content | None:
    cands = getattr(resp, "candidates", None) or []
    return cands[0].content if cands and cands[0].content else None


def _text_of(content: types.Content | None) -> str:
    if content is None:
        return ""
    return "".join(p.text for p in (content.parts or []) if getattr(p, "text", None) and not getattr(p, "thought", False)).strip()


def _function_calls(content: types.Content | None) -> list[Any]:
    if content is None:
        return []
    return [p.function_call for p in (content.parts or []) if getattr(p, "function_call", None)]


def _usage(resp) -> dict[str, int]:
    um = getattr(resp, "usage_metadata", None)

    def g(name: str) -> int:
        return int(getattr(um, name, 0) or 0) if um else 0

    return {"prompt_tokens": g("prompt_token_count"), "candidates_tokens": g("candidates_token_count"),
            "total_tokens": g("total_token_count"), "thoughts_tokens": g("thoughts_token_count")}


def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t[3:]
        t = t.rsplit("```", 1)[0]
    return t.strip()


async def _run_tool(turn: int | str, fc, compact: bool = False) -> dict[str, Any]:
    args = dict(fc.args or {})
    t0 = time.perf_counter()
    output = await execute_tool(fc.name, args, compact=compact)
    return {"turn": turn, "tool_name": fc.name, "tool_input": args, "tool_output": output,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "call_id": getattr(fc, "id", None),
            "tool_output_chars": len(json.dumps(output, ensure_ascii=False, default=str)), "compacted": compact}


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """One self-contained JSON line per run, flushed to disk immediately."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, default=str)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


# --------------------------------------------------------------------------- #
# One full run
# --------------------------------------------------------------------------- #
async def run_case(
    raw_mismatch: dict[str, Any],
    *,
    llm: LLMClient | None = None,
    log_path: str | Path | None = None,
    version: str = AGENT_VERSION,
    max_turns: int = MAX_TURNS,
    features: frozenset[str] | set[str] | list[str] | None = None,
) -> dict[str, Any]:
    """Run the agent on one mismatch, append its trace to `log_path`, and return the trace dict.

    `features` defaults from `version` (see grounding.resolve_features): `v1` = none, otherwise all.
    """
    llm = llm or make_llm()
    feats = resolve_features(version, features)
    start = time.perf_counter()
    trace: dict[str, Any] = {
        "run_id": f"{version}-{raw_mismatch.get('mismatch_id', 'unknown')}-{uuid.uuid4().hex[:8]}",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "version": version,
        "model": llm.model,
        "raw_input": raw_mismatch,                      # local audit only
        "sanitized_input_sent_to_llm": None,
        "redactions_applied": [],
        "agent_plan": "",
        "steps": [],
        "tool_calls": [],
        "final_output": None,
        "expected_resolution_code": None,
        "matched_expected": None,
        "features": sorted(feats),
        "total_duration_sec": 0.0,
        "token_usage": {"prompt_tokens": 0, "candidates_tokens": 0, "total_tokens": 0, "thoughts_tokens": 0},
        "error": None,
    }
    steps: list[dict[str, Any]] = trace["steps"]

    def record_step(turn, kind, resp, content, latency_ms, retries) -> None:
        use = _usage(resp)
        steps.append({"turn": turn, "kind": kind, "model_text": _text_of(content),
                      "requested_tools": [fc.name for fc in _function_calls(content)],
                      "latency_ms": round(latency_ms, 1), "retries": retries, "token_usage": use})
        for k in trace["token_usage"]:
            trace["token_usage"][k] += use[k]

    try:
        # ---- 1. local sanitization + forensics (privacy boundary) -------------------------
        san = sanitize_and_enrich(raw_mismatch)
        trace["sanitized_input_sent_to_llm"] = san.payload
        trace["redactions_applied"] = san.redactions_applied
        trace["expected_resolution_code"] = san.ground_truth.get("expected_resolution_code")
        leaks = find_residual_pii(san.payload)
        if leaks:
            raise PrivacyBoundaryError(f"payload still contains PII after sanitization: {leaks}")
        payload = san.payload

        # ---- 2. bounded tool-calling loop --------------------------------------------------
        system_text = build_system_instruction(feats)
        declared_tools = build_tools()

        def tool_cfg(mode: str | None) -> types.GenerateContentConfig:
            """mode None = SDK default (V1). V2 uses AUTO, and ANY only for the forced retry below."""
            kw: dict[str, Any] = {}
            if mode:
                kw["tool_config"] = types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode=mode))
            return types.GenerateContentConfig(
                system_instruction=system_text,
                tools=declared_tools,
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                thinking_config=_thinking_config(),
                **kw,
            )

        contents: list[types.Content] = [
            types.Content(role="user", parts=[types.Part(text=build_user_prompt(payload))])]

        def mode_for(turn: int) -> str | None:
            if FORCE_FIRST_TOOL not in feats:
                return None                                    # V1: SDK default
            return "ANY" if turn == 1 else "AUTO"              # V2: turn 1 must call a tool

        for turn in range(1, max_turns + 1):
            t0 = time.perf_counter()
            resp, retries = await llm.generate(contents, tool_cfg(mode_for(turn)))
            content = _content_of(resp)
            record_step(turn, "tool_calling", resp, content, (time.perf_counter() - t0) * 1000, retries)
            if turn == 1:
                trace["agent_plan"] = _text_of(content)   # empty in mode ANY: Gemini returns only the call
            if content is not None:
                contents.append(content)            # keep full content (incl. thought signatures)
            calls = _function_calls(content)
            call_turn: int | str = turn
            if turn == 1 and FORCE_FIRST_TOOL in feats and not trace["agent_plan"]:
                trace["agent_plan_note"] = "no plan text was emitted on the forced tool-calling turn"
            if not calls:
                break                               # model decided it has enough evidence
            results = await asyncio.gather(*[_run_tool(call_turn, fc, COMPACT_TOOLS in feats) for fc in calls])  # parallel, independent reads
            trace["tool_calls"].extend(results)
            contents.append(types.Content(role="user", parts=[
                types.Part(function_response=types.FunctionResponse(
                    id=getattr(fc, "id", None), name=fc.name, response={"result": r["tool_output"]}))
                for fc, r in zip(calls, results)
            ]))

        # ---- 3. tool-free structured synthesis (outside the 4-turn budget) -------------------
        schema_cls = AgentOutputV2 if CITATION_CHECK in feats else AgentOutput
        final_cfg = types.GenerateContentConfig(
            system_instruction=system_text,
            response_mime_type="application/json",
            response_schema=schema_cls,
            thinking_config=_thinking_config(),
        )
        ask = types.Part(text=build_final_prompt(payload["mismatch_id"], feats))
        if contents[-1].role == "user":
            contents[-1].parts.append(ask)
        else:
            contents.append(types.Content(role="user", parts=[ask]))

        output: AgentOutput | None = None
        last_err: Exception | None = None
        for attempt in range(2):
            t0 = time.perf_counter()
            resp, retries = await llm.generate(contents, final_cfg)
            content = _content_of(resp)
            record_step("final_synthesis" if attempt == 0 else "final_synthesis_retry", "final_synthesis",
                        resp, content, (time.perf_counter() - t0) * 1000, retries)
            raw_text = _text_of(content)
            try:
                output = schema_cls.model_validate_json(_strip_fences(raw_text))
                break
            except ValueError as exc:               # pydantic.ValidationError subclasses ValueError
                last_err = exc
                contents.append(types.Content(role="model", parts=[types.Part(text=raw_text or "(empty)")]))
                contents.append(types.Content(role="user", parts=[types.Part(
                    text=f"That output was invalid ({str(exc)[:300]}). Return ONLY valid JSON matching the schema.")]))
        if output is None:
            raise RuntimeError(f"final synthesis failed schema validation twice: {last_err}")

        output.mismatch_id = payload["mismatch_id"]  # never trust the model to echo the id
        final = output.model_dump(mode="json")
        if CITATION_CHECK in feats:
            # Deterministic grounding check: trust only citations that a tool actually returned.
            check = check_citations(final["matched_case_ids"], trace["tool_calls"], final["confidence_score"])
            final["matched_case_ids"] = check["supported_case_ids"]
            final["confidence_score"] = check["confidence_after"]
            trace["citation_check"] = check
        trace["final_output"] = final
        expected = trace["expected_resolution_code"]
        if expected:
            trace["matched_expected"] = trace["final_output"]["resolution_code"] == expected
    except Exception as exc:  # noqa: BLE001 - a failed run must still produce a log line
        trace["error"] = {"type": type(exc).__name__, "message": str(exc)[:1000]}
    finally:
        trace["total_duration_sec"] = round(time.perf_counter() - start, 3)
        try:
            TraceLog.model_validate(trace)
        except Exception as exc:  # noqa: BLE001 - never lose a trace over a schema nit
            trace["trace_validation_warning"] = str(exc)[:500]
        if log_path:
            append_jsonl(Path(log_path), trace)
    return trace


# --------------------------------------------------------------------------- #
# Batch + CLI
# --------------------------------------------------------------------------- #
def _done_ids(path: Path) -> set[str]:
    done: set[str] = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("error") is None:
                done.add(rec.get("raw_input", {}).get("mismatch_id"))
    return done


def _one_line(trace: dict[str, Any], idx: int, total: int) -> str:
    mid = trace["raw_input"].get("mismatch_id")
    if trace["error"]:
        return f"[{idx}/{total}] {mid}  ERROR {trace['error']['type']}: {trace['error']['message'][:120]}"
    fo = trace["final_output"]
    mark = {True: "OK ", False: "MISS", None: "-   "}[trace["matched_expected"]]
    return (f"[{idx}/{total}] {mid}  {mark} {fo['resolution_code']:<26} conf={fo['confidence_score']:.2f} "
            f"tools={len(trace['tool_calls'])} {trace['total_duration_sec']:.1f}s tokens={trace['token_usage']['total_tokens']}"
            + (f" UNSUPPORTED={trace['citation_check']['unsupported_case_ids']}"
               if (trace.get("citation_check") or {}).get("unsupported_case_ids") else ""))


async def run_batch(cases: list[dict[str, Any]], out_path: Path, *, version: str, delay: float,
                    resume: bool = False, features: list[str] | None = None) -> list[dict[str, Any]]:
    llm = make_llm(min_interval=delay)
    skip = _done_ids(out_path) if resume else set()
    todo = [c for c in cases if c.get("mismatch_id") not in skip]
    if skip:
        print(f"resuming: skipping {len(cases) - len(todo)} already-logged case(s)")
    traces = []
    for i, case in enumerate(todo, 1):
        trace = await run_case(case, llm=llm, log_path=out_path, version=version, features=features)  # sequential: LLM turns must not overlap
        traces.append(trace)
        print(_one_line(trace, i, len(todo)), flush=True)
    ok = [t for t in traces if not t["error"]]
    judged = [t for t in ok if t["matched_expected"] is not None]
    print("-" * 78)
    print(f"runs={len(traces)} errors={len(traces) - len(ok)} "
          f"accuracy={sum(t['matched_expected'] for t in judged)}/{len(judged)} "
          f"avg_latency={sum(t['total_duration_sec'] for t in ok) / max(len(ok), 1):.1f}s "
          f"total_tokens={sum(t['token_usage']['total_tokens'] for t in ok)}")
    print(f"log written to {out_path}")
    return traces


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m src.agent", description="Bank reconciliation exception-matching agent")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--case-id", help="run one mismatch_id from --cases")
    mode.add_argument("--batch", help="path to a JSON list of mismatches")
    p.add_argument("--cases", default=str(DEFAULT_CASES), help="cases file for --case-id (default: data/eval_cases.json)")
    p.add_argument("--out", help="JSONL log path (default: logs/runs_<version>.jsonl for --batch, logs/live_runs_<version>.jsonl for --case-id)")
    p.add_argument("--note", help="override/add an analyst note (single-case mode)")
    p.add_argument("--limit", type=int, help="only run the first N cases of a batch")
    p.add_argument("--append", action="store_true", help="append to an existing --out file (default: a batch starts a fresh file)")
    p.add_argument("--resume", action="store_true", help="skip mismatch_ids already logged without error (implies --append)")
    p.add_argument("--delay", type=float, default=float(os.getenv("GEMINI_MIN_INTERVAL_SEC", "1.5")),
                   help="minimum seconds between LLM calls (free-tier pacing)")
    p.add_argument("--version-tag", default=AGENT_VERSION,
                   help="value of the `version` field in the log. `v1` = Version 1 behaviour (no features); "
                        "any other tag (default v2) enables all V2 features")
    p.add_argument("--features", help=f"comma-separated override of the V2 features for ablation runs "
                                      f"(valid: {', '.join(ALL_FEATURES)}; empty string = none)")
    args = p.parse_args(argv)
    features = None if args.features is None else [f for f in args.features.split(",") if f.strip()]
    try:
        resolve_features(args.version_tag, features)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        if args.batch:
            cases = json.loads(Path(args.batch).read_text(encoding="utf-8"))
            if args.limit:
                cases = cases[: args.limit]
            out = Path(args.out or ROOT / "logs" / f"runs_{args.version_tag}.jsonl")
            if out.exists() and not (args.append or args.resume):
                out.unlink()
            asyncio.run(run_batch(cases, out, version=args.version_tag, delay=args.delay, resume=args.resume,
                                  features=features))
            return 0

        cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
        case = next((c for c in cases if c.get("mismatch_id") == args.case_id), None)
        if case is None:
            print(f"case-id {args.case_id!r} not found in {args.cases}", file=sys.stderr)
            return 2
        if args.note is not None:
            case = {**case, "analyst_note": args.note}
        out = Path(args.out or ROOT / "logs" / f"live_runs_{args.version_tag}.jsonl")
        trace = asyncio.run(run_case(case, llm=make_llm(), log_path=out, version=args.version_tag, features=features))
        print(json.dumps({k: trace[k] for k in ("run_id", "agent_plan", "tool_calls", "final_output",
                                                "matched_expected", "total_duration_sec", "token_usage", "error")},
                         indent=2, ensure_ascii=False))
        print(f"\nlog appended to {out}")
        return 1 if trace["error"] else 0
    except MissingApiKeyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
