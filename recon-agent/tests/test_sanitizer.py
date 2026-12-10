"""Offline unit tests for PII redaction, ground-truth stripping and forensic math."""
import importlib.util
import json
from pathlib import Path

import pytest

from src.sanitizer import (
    compute_forensics, find_residual_pii, redact_text, sanitize_and_enrich,
)

ROOT = Path(__file__).resolve().parent.parent


def _base(**over):
    raw = {
        "mismatch_id": "T-1", "rail": "FEDWIRE", "return_code": None,
        "bank_amount": 975.00, "ledger_amount": 1000.00,
        "bank_post_date": "2026-03-10", "ledger_entry_date": "2026-03-10",
        "bank_memo": "memo", "ledger_memo": "memo", "counterparty": "Acme Corp", "analyst_note": None,
    }
    raw.update(over)
    return raw


# ------------------------------ redaction ------------------------------ #
def test_account_number_masked_keeps_last4():
    out, audit = redact_text("Remitter ACCT-88492011 paid", "bank_memo")
    assert out == "Remitter ACCT-XXXX2011 paid"
    assert "88492011" not in out and audit


def test_account_label_variants():
    assert redact_text("Account 12345678", "x")[0] == "ACCT-XXXX5678"
    assert redact_text("acct #99887766", "x")[0] == "ACCT-XXXX7766"


def test_iban_compact_and_spaced():
    assert redact_text("BEN DE89370400440532013000 SHA", "x")[0] == "BEN [REDACTED_IBAN] SHA"
    assert redact_text("BEN DE89 3704 0044 0532 0130 00 SHA", "x")[0] == "BEN [REDACTED_IBAN] SHA"


def test_spaced_iban_rule_does_not_eat_plain_words():
    assert redact_text("FY26 JUNE WIRE FEES", "x")[0] == "FY26 JUNE WIRE FEES"


def test_email_masked():
    out, _ = redact_text("mail sarah@acme.com now", "analyst_note")
    assert out == "mail [REDACTED_EMAIL] now"


def test_routing_number_masked():
    assert redact_text("ABA 021000021", "x")[0] == "[REDACTED_ROUTING]"


def test_person_name_after_trigger():
    out, _ = redact_text("Spoke to Sarah Jenkins at treasury ops", "analyst_note")
    assert out == "Spoke to [REDACTED_NAME] at treasury ops"
    assert redact_text("Keyed by Daniel Okafor; digit swap", "x")[0] == "Keyed by [REDACTED_NAME]; digit swap"
    assert redact_text("called Mary O'Neil today", "x")[0] == "called [REDACTED_NAME] today"


def test_labelled_uppercase_name():
    assert redact_text("POSTED TWICE ATTN: MARIA GONZALEZ", "x")[0] == "POSTED TWICE ATTN: [REDACTED_NAME]"


def test_company_names_are_kept():
    for text in ("Spoke to Acme Corp today", "ORIG ACME INDUSTRIAL SUPPLY", "Globex Logistics paid once"):
        assert redact_text(text, "x")[0] == text


def test_ach_trace_memo_not_mistaken_for_a_name():
    memo = "ACH RETURN R01 INSUFFICIENT FUNDS ORIG TRACE TRC-5058198 OSCORP CHEMICALS"
    assert redact_text(memo, "x")[0] == memo


def test_redaction_is_idempotent():
    text = "ACCT-88492011 DE89370400440532013000 sarah@acme.com Spoke to Sarah Jenkins"
    once, _ = redact_text(text, "x")
    twice, audit2 = redact_text(once, "x")
    assert once == twice and audit2 == []


def test_audit_never_contains_raw_values():
    _, audit = redact_text("ACCT-88492011 sarah@acme.com Spoke to Sarah Jenkins", "analyst_note")
    joined = " ".join(audit)
    assert len(audit) == 3
    assert "88492011" not in joined and "sarah" not in joined.lower() and "Jenkins" not in joined


def test_none_passthrough():
    assert redact_text(None, "x") == (None, [])


# ------------------------------- forensics ------------------------------ #
def test_basic_delta_math():
    f = compute_forensics(975.00, 1000.00, "2026-03-10", "2026-03-10")
    assert f["signed_delta"] == -25.0 and f["abs_delta"] == 25.0
    assert f["pct_variance"] == pytest.approx(2.5)
    assert f["day_offset"] == 0
    assert f["is_divisible_by_9"] is False and f["is_sign_inverted"] is False


def test_pct_variance_none_when_ledger_zero():
    assert compute_forensics(10.0, 0.0, "2026-03-10", "2026-03-10")["pct_variance"] is None


def test_weekend_bridge_friday_to_monday():
    # 2026-03-06 is a Friday, 2026-03-09 a Monday
    assert compute_forensics(5, 5, "2026-03-09", "2026-03-06")["is_weekend_bridge"] is True
    assert compute_forensics(5, 5, "2026-03-10", "2026-03-06")["is_weekend_bridge"] is False  # Friday -> Tuesday
    assert compute_forensics(5, 5, "2026-03-09", "2026-03-05")["is_weekend_bridge"] is False  # Thursday -> Monday


def test_divisible_by_9_signature():
    assert compute_forensics(3820, 3280, "2026-03-10", "2026-03-10")["is_divisible_by_9"] is True   # 540.00
    assert compute_forensics(1000, 973, "2026-03-10", "2026-03-10")["is_divisible_by_9"] is True    # 27.00
    assert compute_forensics(1000, 975, "2026-03-10", "2026-03-10")["is_divisible_by_9"] is False   # 25.00
    assert compute_forensics(1000, 1000, "2026-03-10", "2026-03-10")["is_divisible_by_9"] is False  # 0 delta


def test_sign_inversion():
    assert compute_forensics(-500.25, 500.25, "2026-03-12", "2026-03-10")["is_sign_inverted"] is True
    assert compute_forensics(0, 0, "2026-03-10", "2026-03-10")["is_sign_inverted"] is False
    assert compute_forensics(-500, 400, "2026-03-12", "2026-03-10")["is_sign_inverted"] is False


def test_float_noise_does_not_break_flags():
    f = compute_forensics(0.3, -0.3, "2026-03-10", "2026-03-10")
    assert f["is_sign_inverted"] is True
    assert compute_forensics(100.10, 100.00, "2026-03-10", "2026-03-10")["signed_delta"] == 0.1


# ------------------------------ end to end ------------------------------ #
def test_sanitize_and_enrich_strips_ground_truth_and_unknown_fields():
    raw = _base(expected_resolution_code="AUTO_POST_BANK_FEE", scenario_tag="wire_fee",
                edge_tags=["pii"], secret_customer_ssn="123-45-6789")
    res = sanitize_and_enrich(raw)
    blob = json.dumps(res.payload)
    assert "expected_resolution_code" not in blob and "AUTO_POST_BANK_FEE" not in blob
    assert "scenario_tag" not in blob and "secret_customer_ssn" not in blob and "123-45-6789" not in blob
    assert res.ground_truth["expected_resolution_code"] == "AUTO_POST_BANK_FEE"
    assert res.payload["forensics"]["signed_delta"] == -25.0


def test_missing_required_field_raises():
    with pytest.raises(ValueError):
        sanitize_and_enrich({"mismatch_id": "x"})


def test_bad_date_raises():
    with pytest.raises(ValueError):
        sanitize_and_enrich(_base(bank_post_date="03/10/2026"))


def test_residual_pii_guard_flags_unsanitized_payload():
    assert find_residual_pii({"bank_memo": "ACCT-88492011"}) != []
    assert find_residual_pii({"bank_memo": "ACCT-XXXX2011", "analyst_note": "Spoke to [REDACTED_NAME]"}) == []


def test_all_eval_cases_leave_zero_pii_in_llm_payload():
    spec = importlib.util.spec_from_file_location("generate_data", ROOT / "scripts" / "generate_data.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    seeds = [s for group in gen.PII_SEEDS.values() for s in group]
    cases = json.loads((ROOT / "data" / "eval_cases.json").read_text())
    pii_cases = 0
    for case in cases:
        res = sanitize_and_enrich(case)
        blob = json.dumps(res.payload)
        for seed in seeds:
            assert seed not in blob, f"{case['mismatch_id']} leaked {seed!r}"
        assert find_residual_pii(res.payload) == []
        pii_cases += bool(res.redactions_applied)
    assert pii_cases >= 6
