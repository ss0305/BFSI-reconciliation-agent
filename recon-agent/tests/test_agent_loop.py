"""End-to-end agent-loop tests against a scripted fake LLM (no network, no API key).

Skipped automatically if google-genai is not installed. The fake LLM behaves like the model seen in
the logs: on AUTO it writes a plan and may answer without a tool (the V1 shortcut); on mode ANY it
must call a tool and writes no text (as observed in logs/runs_v2.jsonl). That lets these tests prove what the V2 flags change in the loop
and that `v1` still reproduces the original behaviour.
"""
import asyncio
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("google.genai")
from google.genai import types  # noqa: E402

from src.agent import run_case  # noqa: E402
from src.grounding import ALL_FEATURES, COMPACT_TOOLS, CONFIDENCE_CAP  # noqa: E402
from src.models import AgentOutput, AgentOutputV2  # noqa: E402
from src.tools import load_historical_logs  # noqa: E402

from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CASES = {c["mismatch_id"]: c for c in json.loads((ROOT / "data" / "eval_cases.json").read_text())}
FEE_CASE = next(r for r in load_historical_logs() if r["signed_delta"] == -25.0)


def mode_of(cfg):
    tc = getattr(cfg, "tool_config", None)
    if tc is None:
        return None
    m = tc.function_calling_config.mode
    return getattr(m, "value", m)


def response(parts):
    return SimpleNamespace(
        candidates=[SimpleNamespace(content=types.Content(role="model", parts=parts))],
        usage_metadata=SimpleNamespace(prompt_token_count=60, candidates_token_count=20,
                                       total_token_count=100, thoughts_token_count=5))


def final_json(cited, confidence=0.97, code="AUTO_POST_BANK_FEE"):
    return response([types.Part(text=json.dumps({
        "mismatch_id": "WRONG", "matched_case_ids": cited, "resolution_code": code,
        "gl_adjustment_action": "Dr Bank Charges 25.00", "confidence_score": confidence,
        "justification": "scripted"}))])


class FakeLLM:
    """AUTO turn 1: plan text, no tool (a skipper) unless `eager`. Mode ANY: a tool call and no text."""

    model = "fake-model"

    def __init__(self, cited, *, eager=False, disobey_force=False, confidence=0.97):
        self.cited, self.eager, self.disobey_force, self.confidence = cited, eager, disobey_force, confidence
        self.configs, self.contents = [], None

    def tool_modes(self):
        return [mode_of(c) for c in self.configs if getattr(c, "response_schema", None) is None]

    async def generate(self, contents, config):
        self.configs.append(config)
        self.contents = contents
        if getattr(config, "response_schema", None) is not None:      # final synthesis call
            return final_json(self.cited, self.confidence), 0
        n_tool_calls_so_far = len(self.tool_modes())
        call = types.FunctionCall(name="exact_delta_filter",
                                  args={"signed_delta": -25.0, "day_offset": FEE_CASE["day_offset"]})
        if mode_of(config) == "ANY" and not self.disobey_force:
            return response([types.Part(function_call=call)]), 0
        if n_tool_calls_so_far == 1:                                  # first turn
            parts = [types.Part(text="Plan: match the exact delta.")]
            if self.eager:
                parts.append(types.Part(function_call=call))
            return response(parts), 0
        return response([types.Part(text="Ready to conclude.")]), 0


def run(case_id, llm, **kw):
    return asyncio.run(run_case(CASES[case_id], llm=llm, **kw))


# ---------------------------- Version 1 (the bug) ------------------------------ #
def test_v1_reproduces_the_shortcut_and_keeps_invented_citations():
    llm = FakeLLM(["HIST-042", "HIST-089"], confidence=0.95)
    trace = run("MIS-016", llm, version="v1")
    assert trace["error"] is None and trace["features"] == []
    assert trace["tool_calls"] == []                                   # model skipped tools
    assert trace["final_output"]["matched_case_ids"] == ["HIST-042", "HIST-089"]   # invented, untouched
    assert trace["final_output"]["confidence_score"] == 0.95
    assert trace.get("citation_check") is None
    assert llm.tool_modes() == [None, ]                                # no tool config at all
    assert llm.configs[-1].response_schema is AgentOutput


# ---------------------------- Version 2 (the fix) ------------------------------ #
def test_v2_forces_a_tool_on_turn_one_and_checks_citations():
    real_id = FEE_CASE["case_id"]
    llm = FakeLLM([real_id, "HIST-903"], confidence=0.99)
    trace = run("MIS-016", llm, version="v2")
    assert trace["error"] is None and set(trace["features"]) == set(ALL_FEATURES)
    assert llm.tool_modes() == ["ANY", "AUTO"]                         # forced first turn, then free
    assert trace["agent_plan"] == "" and "forced tool-calling turn" in trace["agent_plan_note"]
    assert [s["turn"] for s in trace["steps"]] == [1, 2, "final_synthesis"]
    assert [t["turn"] for t in trace["tool_calls"]] == [1]
    chk = trace["citation_check"]
    assert chk["unsupported_case_ids"] == ["HIST-903"] and chk["supported_case_ids"] == [real_id]
    assert trace["final_output"]["matched_case_ids"] == [real_id]
    assert trace["final_output"]["confidence_score"] == CONFIDENCE_CAP and chk["confidence_original"] == 0.99
    assert llm.configs[-1].response_schema is AgentOutputV2


def test_v2_eager_model_is_grounded_and_keeps_confidence():
    llm = FakeLLM([FEE_CASE["case_id"]], eager=True, confidence=0.93)
    trace = run("MIS-001", llm, version="v2")
    assert llm.tool_modes() == ["ANY", "AUTO"]
    chk = trace["citation_check"]
    assert chk["grounded"] and chk["unsupported_case_ids"] == [] and not chk["confidence_capped"]
    assert trace["final_output"]["confidence_score"] == 0.93
    assert trace["final_output"]["mismatch_id"] == "MIS-001"           # echoed id is never trusted


def test_v2_model_that_ignores_forced_mode_is_still_caught_by_the_check():
    llm = FakeLLM(["HIST-104"], disobey_force=True, confidence=0.99)
    trace = run("MIS-010", llm, version="v2")
    assert trace["tool_calls"] == []
    assert trace["citation_check"]["grounded"] is False
    assert trace["final_output"]["matched_case_ids"] == []
    assert trace["final_output"]["confidence_score"] == CONFIDENCE_CAP


def test_v2_missing_plan_text_is_noted_not_invented():
    class NoPlanLLM(FakeLLM):
        async def generate(self, contents, config):
            self.configs.append(config)
            if getattr(config, "response_schema", None) is not None:
                return final_json([]), 0
            if len(self.tool_modes()) == 1:
                call = types.FunctionCall(name="lookup_fee_schedule", args={"rail": "FEDWIRE"})
                return response([types.Part(function_call=call)]), 0
            return response([types.Part(text="done")]), 0

    trace = run("MIS-001", NoPlanLLM([]), version="v2")
    assert trace["agent_plan"] == "" and "no plan text" in trace["agent_plan_note"]
    assert trace["citation_check"]["grounded"] and trace["final_output"]["matched_case_ids"] == []


# ------------------------------ compaction + ablation -------------------------- #
def test_compaction_is_applied_before_logging_and_only_in_v2():
    v1 = run("MIS-001", FakeLLM([], eager=True), version="v1")
    v2 = run("MIS-001", FakeLLM([], eager=True), version="v2")
    full, small = v1["tool_calls"][0], v2["tool_calls"][0]
    assert "bank_memo" in full["tool_output"][0] and not full["compacted"]
    assert "bank_memo" not in small["tool_output"][0] and small["compacted"]
    assert small["tool_output_chars"] < full["tool_output_chars"]
    assert small["tool_output_chars"] == len(json.dumps(small["tool_output"], ensure_ascii=False))


def test_ablation_compaction_only_changes_nothing_else():
    llm = FakeLLM(["HIST-903"], eager=True, confidence=0.99)
    trace = run("MIS-001", llm, version="v2", features={COMPACT_TOOLS})
    assert trace["features"] == [COMPACT_TOOLS]
    assert trace["tool_calls"][0]["compacted"] is True
    assert trace.get("citation_check") is None
    assert trace["final_output"]["matched_case_ids"] == ["HIST-903"]     # no citation check -> untouched
    assert llm.tool_modes() == [None, None]
    assert llm.configs[-1].response_schema is AgentOutput


def test_ablation_without_force_lets_the_model_skip_tools():
    trace = run("MIS-016", FakeLLM(["HIST-042"]), version="v2", features={"citation_check"})
    assert trace["tool_calls"] == []
    assert trace["citation_check"]["grounded"] is False


# --------------------------------- prompts + log ------------------------------- #
def test_v2_adds_grounding_rules_to_the_prompts_and_v1_does_not():
    l1, l2 = FakeLLM([], eager=True), FakeLLM([], eager=True)
    run("MIS-001", l1, version="v1")
    run("MIS-001", l2, version="v2")
    assert "Grounding rule" not in str(l1.configs[0].system_instruction)
    assert "Grounding rule" in str(l2.configs[0].system_instruction)
    assert "Never invent case_ids" in str(l2.configs[0].system_instruction)

    def final_ask(llm):
        texts = [p.text for c in llm.contents for p in (c.parts or []) if getattr(p, "text", None)]
        return next(t for t in texts if "Investigation is complete" in t)

    assert "1-3 case_ids" in final_ask(l1) and "Never invent IDs" not in final_ask(l1)
    assert "Never invent IDs" in final_ask(l2)


def test_each_run_appends_one_valid_json_line_with_new_fields(tmp_path):
    log = tmp_path / "runs.jsonl"
    run("MIS-001", FakeLLM([FEE_CASE["case_id"]]), version="v2", log_path=log)
    run("MIS-002", FakeLLM([], eager=True), version="v1", log_path=log)
    lines = [json.loads(x) for x in log.read_text().splitlines()]
    assert [l["version"] for l in lines] == ["v2", "v1"]
    assert lines[0]["features"] and lines[1]["features"] == []
    assert "citation_check" in lines[0]
    assert "tool_output_chars" in lines[1]["tool_calls"][0]
    assert lines[0].get("trace_validation_warning") is None


def test_privacy_unchanged_pii_case_leaks_nothing_in_v2():
    llm = FakeLLM([], eager=True)
    trace = run("MIS-002", llm, version="v2")
    blob = json.dumps(trace["sanitized_input_sent_to_llm"])
    for seed in ("DE89370400440532013000", "Priya Raman", "priya.raman@globexlogistics.com"):
        assert seed not in blob
    assert trace["redactions_applied"]
