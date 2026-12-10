"""Offline tests for the V2 feature flags and the deterministic citation check."""
import pytest

from src.grounding import (
    ALL_FEATURES, CITATION_CHECK, COMPACT_TOOLS, CONFIDENCE_CAP, FORCE_FIRST_TOOL,
    check_citations, collect_retrieved_ids, resolve_features,
)


def _call(name, output):
    return {"tool_name": name, "tool_output": output}


# ------------------------------- feature flags ------------------------------- #
def test_v1_has_no_features_and_v2_has_all():
    assert resolve_features("v1") == frozenset()
    assert resolve_features("v2") == frozenset(ALL_FEATURES)
    assert resolve_features("anything-else") == frozenset(ALL_FEATURES)


def test_feature_override_for_ablation():
    assert resolve_features("v2", [COMPACT_TOOLS]) == frozenset({COMPACT_TOOLS})
    assert resolve_features("v2", []) == frozenset()                  # explicit empty = none
    assert resolve_features("v1", [FORCE_FIRST_TOOL, " " + CITATION_CHECK]) == {FORCE_FIRST_TOOL, CITATION_CHECK}


def test_unknown_feature_rejected():
    with pytest.raises(ValueError):
        resolve_features("v2", ["turbo_mode"])


# ---------------------------- collecting retrieved ids ------------------------- #
def test_collect_ids_walks_nested_outputs_and_normalises():
    calls = [_call("hybrid_log_search", [{"case_id": "HIST-007"}, {"case_id": " hist-014 "}]),
             _call("lookup_fee_schedule", {"rail": "FEDWIRE", "fee_tiers": [{"tier": "x"}]}),
             _call("exact_delta_filter", [])]
    assert collect_retrieved_ids(calls) == {"HIST-007", "HIST-014"}
    assert collect_retrieved_ids([]) == set()


# --------------------------------- the check ---------------------------------- #
def test_fabricated_citations_with_no_tools_are_stripped_and_capped():
    """The V1 failure mode (MIS-016): no tool calls, invented IDs, confidence 0.95."""
    r = check_citations(["HIST-042", "HIST-089"], [], 0.95)
    assert r["grounded"] is False and r["tools_called"] == 0
    assert r["supported_case_ids"] == [] and r["unsupported_case_ids"] == ["HIST-042", "HIST-089"]
    assert r["confidence_original"] == 0.95 and r["confidence_after"] == CONFIDENCE_CAP
    assert r["confidence_capped"] is True and len(r["reasons"]) == 2


def test_supported_citations_keep_confidence():
    calls = [_call("hybrid_log_search", [{"case_id": "HIST-007"}, {"case_id": "HIST-014"}])]
    r = check_citations(["HIST-007", "HIST-014"], calls, 0.98)
    assert r["grounded"] and r["unsupported_case_ids"] == [] and r["reasons"] == []
    assert r["confidence_after"] == 0.98 and r["confidence_capped"] is False


def test_mixed_citations_keep_supported_drop_invented_and_cap():
    calls = [_call("hybrid_log_search", [{"case_id": "HIST-007"}])]
    r = check_citations(["HIST-007", "HIST-903"], calls, 0.99)
    assert r["supported_case_ids"] == ["HIST-007"] and r["unsupported_case_ids"] == ["HIST-903"]
    assert r["confidence_after"] == CONFIDENCE_CAP


def test_citing_a_real_case_that_was_never_retrieved_is_unsupported():
    calls = [_call("hybrid_log_search", [{"case_id": "HIST-007"}])]
    r = check_citations(["HIST-021"], calls, 0.9)            # HIST-021 exists in the KB but wasn't returned
    assert r["unsupported_case_ids"] == ["HIST-021"] and r["confidence_capped"]


def test_fee_schedule_only_run_citing_nothing_is_not_penalised():
    calls = [_call("lookup_fee_schedule", {"rail": "FEDWIRE"})]
    r = check_citations([], calls, 0.9)
    assert r["grounded"] and r["confidence_after"] == 0.9 and r["reasons"] == []


def test_cap_never_raises_a_low_confidence():
    r = check_citations(["HIST-903"], [], 0.2)
    assert r["confidence_after"] == 0.2 and r["confidence_capped"] is False


def test_case_insensitive_match_and_duplicate_citations_collapse():
    calls = [_call("exact_delta_filter", [{"case_id": "HIST-007"}])]
    r = check_citations(["hist-007", "HIST-007"], calls, 0.9)
    assert r["supported_case_ids"] == ["hist-007"] and r["unsupported_case_ids"] == []
