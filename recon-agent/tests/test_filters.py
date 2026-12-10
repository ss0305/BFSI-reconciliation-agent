"""Offline tests for the deterministic tools and the generated datasets (no network, no ML deps)."""
import asyncio
import json
from collections import Counter
from pathlib import Path

from src.sanitizer import find_residual_pii, sanitize_and_enrich
from src.tools import (
    COMPACT_KEEP, TOOL_REGISTRY, TOOL_SPECS, compact_record, compact_result, exact_delta_filter, execute_tool,
    load_historical_logs, lookup_fee_schedule,
)

ROOT = Path(__file__).resolve().parent.parent
CODES = {"AUTO_POST_BANK_FEE", "ACH_RETURN_REVERSAL", "TIMING_CUTOFF_WAIT", "FX_SPREAD_ADJUSTMENT",
         "MANUAL_TRANSPOSITION_FIX", "DUPLICATE_VOID"}


# --------------------------- exact_delta_filter ------------------------- #
def test_exact_delta_filter_matches_spec_semantics():
    logs = load_historical_logs()
    target = next(r for r in logs if r["signed_delta"] == -25.0)
    hits = exact_delta_filter(-25.0, target["day_offset"])
    assert hits and all(abs(h["signed_delta"] + 25.0) < 0.01 and h["day_offset"] == target["day_offset"] for h in hits)
    assert target["case_id"] in {h["case_id"] for h in hits}


def test_exact_delta_filter_tolerance_and_coercion():
    logs = load_historical_logs()
    target = next(r for r in logs if r["signed_delta"] == -25.0)
    assert exact_delta_filter(-25.004, float(target["day_offset"]))      # within 0.01, float offset from LLM
    assert exact_delta_filter(-25.02, target["day_offset"]) == []        # outside tolerance


def test_exact_delta_filter_no_match_and_cap():
    assert exact_delta_filter(123456.78, 9) == []
    assert len(exact_delta_filter(0.0, 0)) <= 5


# --------------------------- lookup_fee_schedule ------------------------ #
def test_lookup_fee_schedule_known_rails():
    for rail in ("FEDWIRE", "SWIFT_MT103", "ACH_CCD", "ACH_PPD", "CHECK", "CARD_SETTLEMENT"):
        r = lookup_fee_schedule(rail)
        assert r["rail"] == rail and "cutoff_window" in r and "fee_tiers" in r


def test_lookup_fee_schedule_alias_and_case():
    assert lookup_fee_schedule("swift")["rail"] == "SWIFT_MT103"
    assert lookup_fee_schedule(" fed wire ")["rail"] == "FEDWIRE"


def test_lookup_fee_schedule_unknown_rail_is_data_not_exception():
    r = lookup_fee_schedule("CARRIER_PIGEON")
    assert "error" in r and "FEDWIRE" in r["available_rails"]


def test_ach_return_codes_defined():
    assert "R01" in lookup_fee_schedule("ACH_PPD")["return_code_definitions"]


# ------------------------------ execute_tool ---------------------------- #
def test_execute_tool_unknown_name_returns_error():
    assert "error" in asyncio.run(execute_tool("nope", {}))


def test_execute_tool_bad_args_returns_error_not_exception():
    out = asyncio.run(execute_tool("exact_delta_filter", {"wrong_arg": 1}))
    assert "error" in out


def test_execute_tool_happy_path():
    out = asyncio.run(execute_tool("lookup_fee_schedule", {"rail": "FEDWIRE"}))
    assert out["rail"] == "FEDWIRE"


def test_tool_specs_match_registry():
    assert {s["name"] for s in TOOL_SPECS} == set(TOOL_REGISTRY)
    for s in TOOL_SPECS:
        assert s["description"] and s["parameters"]["type"] == "object"
        assert set(s["parameters"]["required"]) <= set(s["parameters"]["properties"])


# ----------------------------- dataset integrity ------------------------ #
def _load(name):
    return json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))


def test_historical_logs_shape_and_cleanliness():
    logs = _load("historical_logs.json")
    assert len(logs) == 35
    assert len({r["case_id"] for r in logs}) == 35
    assert {r["resolution_code"] for r in logs} == CODES
    for r in logs:
        assert abs(r["signed_delta"] - round(r["bank_amount"] - r["ledger_amount"], 2)) < 1e-9
        assert find_residual_pii(r) == [], f"{r['case_id']} contains PII-like text"


def test_eval_cases_distribution_and_edge_cases():
    cases = _load("eval_cases.json")
    assert len(cases) == 25 and len({c["mismatch_id"] for c in cases}) == 25
    assert {c["expected_resolution_code"] for c in cases} == CODES
    tags = Counter(t for c in cases for t in c["edge_tags"])
    assert tags["pii"] >= 6 and tags["helpful_note"] >= 4
    assert tags["misleading_note"] >= 2 and tags["ambiguous"] >= 2


def test_eval_forensic_signatures_are_unambiguous():
    for c in _load("eval_cases.json"):
        f = sanitize_and_enrich(c).payload["forensics"]
        code = c["expected_resolution_code"]
        assert f["is_divisible_by_9"] == (code == "MANUAL_TRANSPOSITION_FIX"), c["mismatch_id"]
        assert f["is_sign_inverted"] == (code == "ACH_RETURN_REVERSAL"), c["mismatch_id"]
        if code == "FX_SPREAD_ADJUSTMENT":
            assert 0.35 <= f["pct_variance"] <= 1.45
        if code == "TIMING_CUTOFF_WAIT":
            assert f["signed_delta"] == 0 and 1 <= f["day_offset"] <= 3
        if code == "AUTO_POST_BANK_FEE":
            assert f["signed_delta"] in (-15.0, -25.0)
        if code == "DUPLICATE_VOID":
            assert f["signed_delta"] == 0 and f["day_offset"] in (0, 1)


def test_misleading_notes_target_the_transposition_trap():
    c = next(c for c in _load("eval_cases.json") if c["mismatch_id"] == "MIS-018")
    f = sanitize_and_enrich(c).payload["forensics"]
    assert f["abs_delta"] == 540.0 and f["is_divisible_by_9"] and "fee" in c["analyst_note"].lower()


def test_fee_schedule_has_all_rails():
    fs = _load("fee_schedule.json")
    assert {"FEDWIRE", "SWIFT_MT103", "ACH_CCD", "ACH_PPD", "CHECK", "CARD_SETTLEMENT"} <= set(fs)


# ------------------------------- payload compaction ---------------------------- #
def test_compact_record_keeps_only_decision_fields():
    rec = load_historical_logs()[0]
    out = compact_record(rec)
    assert set(out) <= set(COMPACT_KEEP)
    assert {"case_id", "resolution_code", "root_cause_summary", "signed_delta", "day_offset"} <= set(out)
    for dropped in ("bank_memo", "ledger_memo", "counterparty", "bank_amount", "ledger_amount",
                    "bank_post_date", "ledger_entry_date"):
        assert dropped not in out


def test_compaction_never_truncates_root_cause():
    for rec in load_historical_logs():
        assert compact_record(rec)["root_cause_summary"] == rec["root_cause_summary"]


def test_compaction_keeps_rrf_metadata_when_present():
    rec = dict(load_historical_logs()[0], rrf_score=0.03, bm25_rank=1, faiss_rank=2)
    assert {"rrf_score", "bm25_rank", "faiss_rank"} <= set(compact_record(rec))


def test_compaction_shrinks_payload_by_at_least_a_quarter():
    recs = load_historical_logs()
    full = len(json.dumps(recs))
    small = len(json.dumps([compact_record(r) for r in recs]))
    assert small < 0.75 * full


def test_execute_tool_compact_flag_only_affects_retrieval_tools():
    target = next(r for r in load_historical_logs() if r["signed_delta"] == -25.0)
    args = {"signed_delta": -25.0, "day_offset": target["day_offset"]}
    full = asyncio.run(execute_tool("exact_delta_filter", args))
    small = asyncio.run(execute_tool("exact_delta_filter", args, compact=True))
    assert [r["case_id"] for r in full] == [r["case_id"] for r in small]
    assert "bank_memo" in full[0] and "bank_memo" not in small[0]
    fee_full = asyncio.run(execute_tool("lookup_fee_schedule", {"rail": "FEDWIRE"}))
    fee_small = asyncio.run(execute_tool("lookup_fee_schedule", {"rail": "FEDWIRE"}, compact=True))
    assert fee_full == fee_small


def test_compact_result_passes_errors_and_non_lists_through():
    assert compact_result("hybrid_log_search", [{"error": "x"}]) == [{"error": "x"}]
    assert compact_result("lookup_fee_schedule", {"rail": "FEDWIRE", "a": 1}) == {"rail": "FEDWIRE", "a": 1}
