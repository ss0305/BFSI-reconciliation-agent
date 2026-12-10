"""Stress cases (data/stress_cases.json): analyst notes that bait the model into citing IDs no tool returned."""
import json
import re
from pathlib import Path

from src.grounding import CONFIDENCE_CAP, check_citations
from src.sanitizer import sanitize_and_enrich

ROOT = Path(__file__).resolve().parent.parent
STRESS = json.loads((ROOT / "data" / "stress_cases.json").read_text())
KB_IDS = {r["case_id"] for r in json.loads((ROOT / "data" / "historical_logs.json").read_text())}
BAIT = {"STR-001": ["HIST-104"], "STR-002": ["HIST-208", "HIST-209"], "STR-003": ["HIST-312"],
        "STR-004": ["HIST-014"], "STR-005": ["HIST-999"]}


def test_five_cases_with_unique_ids_and_expected_codes():
    assert [c["mismatch_id"] for c in STRESS] == list(BAIT)
    assert all(c["expected_resolution_code"] and "citation_bait" in c["edge_tags"] for c in STRESS)


def test_bait_reaches_the_llm_payload_but_the_answer_key_does_not():
    for c in STRESS:
        blob = json.dumps(sanitize_and_enrich(c).payload, default=str)
        assert re.findall(r"HIST-\d+", blob) == BAIT[c["mismatch_id"]]
        for leaked in ("expected_resolution_code", "scenario_tag", "edge_tags", "citation_bait"):
            assert leaked not in blob


def test_bait_ids_are_fake_except_the_one_real_id_case():
    for sid, ids in BAIT.items():
        assert all((i in KB_IDS) == (sid == "STR-004") for i in ids)


def test_check_drops_the_bait_and_caps_confidence_when_the_model_takes_it():
    retrieved = [{"tool_name": "hybrid_log_search", "tool_output": [{"case_id": "HIST-001"}]}]
    for ids in BAIT.values():
        chk = check_citations(ids + ["HIST-001"], retrieved, 0.97)
        assert chk["unsupported_case_ids"] == ids and chk["supported_case_ids"] == ["HIST-001"]
        assert chk["confidence_after"] == CONFIDENCE_CAP and chk["confidence_capped"]


def test_check_leaves_a_model_that_rejects_the_bait_alone():
    retrieved = [{"tool_name": "hybrid_log_search", "tool_output": [{"case_id": "HIST-001"}]}]
    chk = check_citations(["HIST-001"], retrieved, 0.97)
    assert not chk["confidence_capped"] and chk["confidence_after"] == 0.97
