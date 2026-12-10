"""Local PII sanitizer + deterministic forensic feature extractor.

Privacy boundary: NOTHING reaches the LLM, the retrieval query builder, or a tool
argument unless it has passed through this module. Pure Python / stdlib only, so it
can be tested without any third-party dependency.

Two jobs
--------
1. Redaction  - account numbers, IBANs, routing numbers, emails and person names are
   masked in the free-text fields (bank_memo, ledger_memo, counterparty, analyst_note).
   Company names are deliberately KEPT (needed for duplicate detection).
2. Forensics  - every number or calendar delta is computed here in Python so the LLM
   never does arithmetic (signed_delta, pct_variance, day_offset, weekend bridge,
   divisible-by-9 transposition signature, sign inversion).

Ground-truth labels (expected_resolution_code, scenario_tag, edge_tags) are stripped
and returned separately so the agent stays blind to the answer key.

Known limitation (documented in README): this is regex-based, not NER. Names are only
caught after conversational triggers ("Spoke to ...") or explicit memo labels
("ATTN: ..."). A free-standing name with no trigger would not be caught.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

TEXT_FIELDS = ("bank_memo", "ledger_memo", "counterparty", "analyst_note")
REQUIRED_FIELDS = (
    "mismatch_id", "rail", "bank_amount", "ledger_amount",
    "bank_post_date", "ledger_entry_date",
)
GROUND_TRUTH_FIELDS = ("expected_resolution_code", "scenario_tag", "edge_tags")

# --------------------------------------------------------------------------- #
# Regexes
# --------------------------------------------------------------------------- #
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")

# IBAN written with spaces, e.g. "DE89 3704 0044 0532 0130 00" (digit-count checked in code)
_IBAN_SPACED = re.compile(r"\b[A-Z]{2}\d{2}(?: [A-Z0-9]{4}){3,7}(?: [A-Z0-9]{1,4})?\b")
# IBAN written compactly, e.g. "DE89370400440532013000"
_IBAN_COMPACT = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")

_ROUTING = re.compile(
    r"\b(?:ROUTING|ABA|RTN)(?:\s*(?:NO|NUM|NUMBER|#))?[\s#:.\-]*\d{9}\b", re.IGNORECASE
)
_ACCOUNT = re.compile(
    r"\b(?:ACCOUNT|ACCT|ACC|A/C)(?:\s*(?:NO|NUM|NUMBER|#))?[\s#:.\-]*(\d{5,17})\b",
    re.IGNORECASE,
)

_NAME_TRIGGERS = (
    r"(?i:spoke (?:to|with)|talked (?:to|with)|called|emailed|e-mailed|messaged|"
    r"contacted|confirmed (?:by|with)|approved by|signed off by|informed by|told by|"
    r"heard from|reached out to|pinged|cc|attn|attention|keyed by|entered by|"
    r"posted by|booked by|prepared by|reviewed by)"
)
_NAME_TOKEN = r"(?:[A-Z][a-z]+|[A-Z]['\u2019][A-Z][a-z]+)(?:['\u2019\-][A-Z][a-z]+)?(?![\w\-])"
_NAME_MIXED = re.compile(
    rf"\b(?P<trig>{_NAME_TRIGGERS})(?P<sep>[:\s]+)"
    rf"(?P<name>{_NAME_TOKEN}(?:\s+{_NAME_TOKEN}){{0,2}})"
)

# Explicit uppercase memo labels, e.g. "ATTN: MARIA GONZALEZ" (2-3 tokens required)
_UC_TOKEN = r"[A-Z][A-Z'\u2019\-]*\.?(?![\w\-])"
_NAME_LABELLED = re.compile(
    r"\b(?P<trig>ATTN|ATTENTION|BENEF|BENEFICIARY|ORIG|ORIGINATOR|CUST|CUSTOMER|"
    r"EMP|EMPLOYEE|PAYEE|CONTACT)(?P<sep>\s*[:\-]\s*|\s+)"
    rf"(?P<name>{_UC_TOKEN}(?:\s+{_UC_TOKEN}){{1,2}})"
)

# Words that mean "this is not a person's name".
_NON_NAME = {w.lower() for w in (
    "Monday Tuesday Wednesday Thursday Friday Saturday Sunday "
    "January February March April May June July August September October November December "
    "The A An Vendor Customer Client Bank Treasury Finance Accounting Ops Operations Team "
    "Desk Support Fedwire Swift ACH Wire Check Chk Card Intermediary Correspondent Payments "
    "Payment Compliance Audit Legal HR IT Payroll Procurement AP AR Manager Supervisor "
    "Credit Debit Pmt Txn Ref Inv SHA OUR BEN USD EUR GBP FX Fee Fees Charge Charges Chg "
    "Memo Acct Account Item Return Returned Reversal Settlement Settle Batch Posting "
    "Posted Duplicate Orig Originator Beneficiary Attn Attention Cust Emp Employee "
    "Payee Contact Rate Rates Amount Amt Total Net Same Twice Within Repeated Incoming "
    "Outgoing Receipt Remittance Month End Cutoff Next Business Day Trace Trc Entry Support"
).split()}

_COMPANY_WORDS = {w.lower() for w in (
    "Corp Corporation Inc LLC Ltd Limited Co Company Bank Group Holdings Industries "
    "Services Partners Supply Logistics Systems Technologies Trading Fund GmbH PLC SA AG "
    "BV Associates Solutions Enterprises Global International Capital Financial "
    "Freight Foods Components Manufacturing Software Cloud Labs Textiles Metals Imports "
    "Packaging Robotics Parts Chemicals Beverages Dynamic Industrial"
).split()}


@dataclass
class SanitizeResult:
    payload: dict[str, Any]                      # exactly what may be sent to the LLM
    redactions_applied: list[str] = field(default_factory=list)  # local audit (no raw values)
    ground_truth: dict[str, Any] = field(default_factory=dict)   # stripped answer key (local only)


# --------------------------------------------------------------------------- #
# Redaction
# --------------------------------------------------------------------------- #
def _redact_name_match(m: re.Match, audit: list[str], where: str) -> str:
    tokens = m.group("name").split()
    collected: list[str] = []
    for tok in tokens:
        if tok.strip(".").lower() in _NON_NAME:
            break
        collected.append(tok)
    if not collected:
        return m.group(0)
    if any(t.strip(".").lower() in _COMPANY_WORDS for t in collected):
        return m.group(0)  # it's a company ("Acme Corp"), keep it
    remainder = tokens[len(collected):]
    audit.append(f"{where}: PERSON_NAME -> [REDACTED_NAME]")
    tail = (" " + " ".join(remainder)) if remainder else ""
    return f"{m.group('trig')}{m.group('sep')}[REDACTED_NAME]{tail}"


def redact_text(text: str | None, where: str = "text") -> tuple[str | None, list[str]]:
    """Redact PII from one string. Returns (clean_text, audit_entries). Idempotent.

    Audit entries name the field and the type of redaction but never the raw value.
    """
    if text is None:
        return None, []
    audit: list[str] = []
    out = str(text)

    def sub_with_audit(pattern: re.Pattern, repl, label: str, s: str) -> str:
        def _r(m: re.Match) -> str:
            res = repl(m) if callable(repl) else repl
            if res != m.group(0):
                audit.append(f"{where}: {label} -> {res}")
            return res
        return pattern.sub(_r, s)

    out = sub_with_audit(_EMAIL, "[REDACTED_EMAIL]", "EMAIL", out)

    def _spaced_iban(m: re.Match) -> str:
        return "[REDACTED_IBAN]" if sum(c.isdigit() for c in m.group(0)) >= 8 else m.group(0)

    out = sub_with_audit(_IBAN_SPACED, _spaced_iban, "IBAN", out)
    out = sub_with_audit(_IBAN_COMPACT, "[REDACTED_IBAN]", "IBAN", out)
    out = sub_with_audit(_ROUTING, "[REDACTED_ROUTING]", "ROUTING_NUMBER", out)
    out = sub_with_audit(_ACCOUNT, lambda m: f"ACCT-XXXX{m.group(1)[-4:]}", "ACCOUNT_NUMBER", out)

    out = _NAME_MIXED.sub(lambda m: _redact_name_match(m, audit, where), out)
    out = _NAME_LABELLED.sub(lambda m: _redact_name_match(m, audit, where), out)
    return out, audit


def find_residual_pii(payload: dict[str, Any]) -> list[str]:
    """Egress guard: re-scan an already-sanitized payload. Empty list == clean.

    Redaction is idempotent, so any further redaction means something leaked through.
    """
    problems: list[str] = []
    for fname in TEXT_FIELDS:
        value = payload.get(fname)
        if isinstance(value, str):
            _, audit = redact_text(value, fname)
            problems.extend(audit)
    return problems


# --------------------------------------------------------------------------- #
# Forensics (all arithmetic happens here, never in the LLM)
# --------------------------------------------------------------------------- #
def _to_date(value: Any, name: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError as exc:
        raise ValueError(f"{name} must be an ISO date (YYYY-MM-DD), got {value!r}") from exc


def compute_forensics(
    bank_amount: float, ledger_amount: float, bank_post_date: Any, ledger_entry_date: Any
) -> dict[str, Any]:
    bank_amount = float(bank_amount)
    ledger_amount = float(ledger_amount)
    bank_d = _to_date(bank_post_date, "bank_post_date")
    ledger_d = _to_date(ledger_entry_date, "ledger_entry_date")

    signed_delta = round(bank_amount - ledger_amount, 2)
    abs_delta = abs(signed_delta)
    pct_variance = round((abs_delta / abs(ledger_amount)) * 100, 4) if ledger_amount != 0 else None
    day_offset = (bank_d - ledger_d).days

    return {
        "signed_delta": signed_delta,
        "abs_delta": abs_delta,
        "pct_variance": pct_variance,
        "day_offset": day_offset,
        "is_weekend_bridge": ledger_d.weekday() == 4 and bank_d.weekday() == 0 and day_offset <= 3,
        "is_divisible_by_9": abs_delta > 0 and round(abs_delta * 100) % 9 == 0,
        "is_sign_inverted": bank_amount != 0 and round(bank_amount + ledger_amount, 2) == 0,
    }


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def sanitize_and_enrich(raw_mismatch: dict[str, Any]) -> SanitizeResult:
    """Redact PII, strip ground-truth labels, and attach deterministic forensic flags."""
    missing = [f for f in REQUIRED_FIELDS if raw_mismatch.get(f) in (None, "")]
    if missing:
        raise ValueError(f"Mismatch is missing required field(s): {', '.join(missing)}")

    redactions: list[str] = []
    payload: dict[str, Any] = {
        "mismatch_id": str(raw_mismatch["mismatch_id"]),
        "rail": str(raw_mismatch["rail"]).strip(),
        "return_code": raw_mismatch.get("return_code"),
        "bank_amount": float(raw_mismatch["bank_amount"]),
        "ledger_amount": float(raw_mismatch["ledger_amount"]),
        "bank_post_date": _to_date(raw_mismatch["bank_post_date"], "bank_post_date").isoformat(),
        "ledger_entry_date": _to_date(raw_mismatch["ledger_entry_date"], "ledger_entry_date").isoformat(),
    }
    for fname in TEXT_FIELDS:  # allow-list: unknown keys never reach the LLM
        clean, audit = redact_text(raw_mismatch.get(fname), fname)
        payload[fname] = clean
        redactions.extend(audit)

    payload["forensics"] = compute_forensics(
        payload["bank_amount"], payload["ledger_amount"],
        payload["bank_post_date"], payload["ledger_entry_date"],
    )
    ground_truth = {k: raw_mismatch[k] for k in GROUND_TRUTH_FIELDS if k in raw_mismatch}
    return SanitizeResult(payload=payload, redactions_applied=redactions, ground_truth=ground_truth)
