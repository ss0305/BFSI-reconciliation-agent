#!/usr/bin/env python3
"""Generate the fully synthetic datasets used by the reconciliation agent.

    python scripts/generate_data.py

Writes (deterministically, fixed seed):
    data/historical_logs.json   35 resolved cases (the RAG knowledge base; PII-free)
    data/fee_schedule.json      rail fee tiers, cutoffs and return-code definitions
    data/eval_cases.json        25 unresolved mismatches with hidden ground-truth labels

All people, companies, accounts, IBANs and emails are invented. Historical cases contain
NO PII (they are retrieved and shown to the LLM). Eval cases contain deliberate PII so the
sanitizer can be proven to work.

Conventions
-----------
* Amounts are receipts (positive). signed_delta = bank_amount - ledger_amount.
* A duplicate posting is encoded as the *second* bank credit: it equals the single
  ledger entry (delta 0.00, day_offset 0/1) and the bank memo says it was posted twice.
* Non-transposition scenarios never accidentally satisfy abs_delta % 9 == 0, and
  non-timing scenarios avoid Friday ledger dates so is_weekend_bridge stays meaningful.
"""
from __future__ import annotations

import json
import random
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SEED = 20260602

COMPANIES = [
    "Acme Industrial Supply", "Globex Logistics", "Initech Systems", "Umbrella Components",
    "Stark Manufacturing", "Wayne Freight", "Hooli Cloud Services", "Pied Piper Software",
    "Wonka Foods", "Soylent Packaging", "Tyrell Robotics", "Cyberdyne Parts",
    "Oscorp Chemicals", "Vandelay Imports", "Massive Dynamic", "Gringotts Metals",
    "Duff Beverages", "Monarch Textiles", "Nakatomi Trading", "Aperture Labs",
]

# Seeds planted in eval cases; tests assert none survive sanitization.
PII_SEEDS = {
    "ibans": ["DE89370400440532013000", "GB29NWBK60161331926819"],
    "accounts": ["88492011", "55120934"],
    "emails": ["priya.raman@globexlogistics.com", "ap-team@initech.io", "m.gonzalez@wayne-freight.com"],
    "names": ["Priya Raman", "Daniel Okafor", "MARIA GONZALEZ"],
}

RAIL_LABEL = {
    "ACH_CCD": "ACH CCD", "ACH_PPD": "ACH PPD", "FEDWIRE": "FEDWIRE",
    "SWIFT_MT103": "SWIFT MT103", "CARD_SETTLEMENT": "CARD SETTLE", "CHECK": "CHECK",
}

# --------------------------------------------------------------------------- #
# Date / money helpers
# --------------------------------------------------------------------------- #
def money(rng: random.Random, lo: float, hi: float) -> float:
    return round(rng.uniform(lo, hi), 2)


def rand_bizday(rng: random.Random, avoid_friday: bool = False) -> date:
    start, end = date(2026, 1, 5), date(2026, 6, 19)
    span = (end - start).days
    while True:
        d = start + timedelta(days=rng.randint(0, span))
        if d.weekday() < 5 and not (avoid_friday and d.weekday() == 4):
            return d


def rand_friday(rng: random.Random) -> date:
    while True:
        d = rand_bizday(rng)
        if d.weekday() == 4:
            return d


def add_bizdays(d: date, n: int) -> date:
    while n > 0:
        d += timedelta(days=1)
        if d.weekday() < 5:
            n -= 1
    return d


def month_end_bizday(rng: random.Random) -> date:
    month = rng.randint(1, 5)
    d = date(2026, month + 1, 1) - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def md(d: date) -> str:
    return d.strftime("%m/%d")


def pick(rng: random.Random, templates: list[str], **kw) -> str:
    return rng.choice(templates).format(**kw)


# --------------------------------------------------------------------------- #
# Scenario builders. Each returns a flat dict; keys starting with "_" are the
# answer (code / GL action / root cause) and are routed differently for history vs eval.
# --------------------------------------------------------------------------- #
def _base(rng, ov, *, rail, bank, ledger, ledger_d, bank_d, bank_memo, ledger_memo, cp, code):
    return {
        "rail": rail,
        "return_code": code,
        "bank_amount": round(bank, 2),
        "ledger_amount": round(ledger, 2),
        "bank_post_date": bank_d.isoformat(),
        "ledger_entry_date": ledger_d.isoformat(),
        "bank_memo": ov.get("bank_memo") or bank_memo,
        "ledger_memo": ov.get("ledger_memo") or ledger_memo,
        "counterparty": cp,
    }


FEE_BANK = {
    "FEDWIRE": [
        "FEDWIRE CREDIT {imad} {CP} LESS INCOMING WIRE FEE {fee:.2f}",
        "FED WIRE IN {imad} BNF {CP} NET OF BANK CHARGE",
        "FEDWIRE RCVD {ref} INTERMEDIARY LIFTING FEE DEDUCTED",
    ],
    "SWIFT_MT103": [
        "SWIFT MT103 IN {ref} {CP} CHARGES SHA INTERMEDIARY FEE {fee:.2f}",
        "INCOMING INTL WIRE MT103 {ref} DETAILS OF CHARGES SHA LIFTING FEE",
        "MT103 CREDIT {CP} CORRESPONDENT BANK DEDUCT {fee:.2f} SHA",
    ],
}
FEE_LEDGER = [
    "Customer receipt {inv} {cp} booked at full invoice amount",
    "AR wire receipt {inv} - {cp}",
    "Wire in for {inv}, expected gross amount",
]


def sc_fee(rng, **ov):
    rail = ov.get("rail") or rng.choice(["FEDWIRE", "SWIFT_MT103"])
    fee = ov.get("fee") or rng.choice([15.00, 25.00])
    cp = ov.get("counterparty") or rng.choice(COMPANIES)
    kw = dict(CP=cp.upper(), cp=cp, fee=fee, inv=f"INV-{rng.randint(1000, 9999)}",
              ref=f"REF-{rng.randint(10000, 99999)}", imad=f"IMAD-{rng.randint(100000, 999999)}")
    ledger = ov.get("ledger") or money(rng, 2500, 95000)
    ledger_d = rand_bizday(rng, avoid_friday=True)
    bank_d = ledger_d if rng.random() < 0.6 else add_bizdays(ledger_d, 1)
    rec = _base(rng, ov, rail=rail, bank=ledger - fee, ledger=ledger, ledger_d=ledger_d, bank_d=bank_d,
                bank_memo=pick(rng, FEE_BANK[rail], **kw), ledger_memo=pick(rng, FEE_LEDGER, **kw),
                cp=cp, code=None)
    why = ("an intermediary/correspondent lifting fee under SHA charge instructions"
           if rail == "SWIFT_MT103" else "an incoming Fedwire fee")
    rec["_code"] = "AUTO_POST_BANK_FEE"
    rec["_gl"] = (f"Post Dr 6120 Bank Charges ${fee:.2f} / Cr 1010 Cash Clearing ${fee:.2f}; "
                  f"close the variance with no customer balance change.")
    rec["_root"] = (f"{rail} receipt arrived ${fee:.2f} short of the invoiced amount. The bank memo shows {why}. "
                    f"A known bank charge, not a customer short-pay.")
    return rec


ACH_REASON = {"R01": "INSUFFICIENT FUNDS", "R02": "ACCOUNT CLOSED", "R03": "NO ACCOUNT UNABLE TO LOCATE",
              "R07": "AUTHORIZATION REVOKED BY CUSTOMER"}
ACH_FOLLOWUP = {
    "R01": "customer had insufficient funds; reopen the invoice and re-present or collect another way",
    "R02": "customer's account is closed; obtain new bank details before any re-presentment",
    "R07": "customer revoked ACH authorization; obtain a new authorization or another payment method",
}


def sc_ach_return(rng, **ov):
    rail = ov.get("rail") or rng.choice(["ACH_PPD", "ACH_CCD"])
    code = ov["code"] if "code" in ov else rng.choice(["R01", "R02", "R07"])
    cp = ov.get("counterparty") or rng.choice(COMPANIES)
    while True:
        ledger = ov.get("ledger") or money(rng, 300, 40000)
        if round(abs(2 * ledger) * 100) % 9 != 0:
            break
    inv = f"INV-{rng.randint(1000, 9999)}"
    ledger_d = rand_bizday(rng)
    bank_d = add_bizdays(ledger_d, 2)
    reason = ACH_REASON.get(code or "R01", "RETURNED ITEM")
    bank_memo = f"ACH RETURN {code} {reason} ORIG TRACE TRC-{rng.randint(1000000, 9999999)} {cp.upper()}"
    rec = _base(rng, ov, rail=rail, bank=-ledger, ledger=ledger, ledger_d=ledger_d, bank_d=bank_d,
                bank_memo=bank_memo, ledger_memo=f"ACH receipt {inv} {cp}", cp=cp, code=code)
    rec["_code"] = "ACH_RETURN_REVERSAL"
    rec["_gl"] = (f"Reverse the original receipt: Dr Accounts Receivable / Cr Cash ${ledger:,.2f}; "
                  f"reopen {inv} and notify collections.")
    rec["_root"] = (f"Original {rail} receipt was returned by the customer's bank (return code {code}). The bank line is "
                    f"the exact negative of the ledger entry (sign inversion). "
                    f"Cause: {ACH_FOLLOWUP.get(code or 'R01', 'returned ACH item')}.")
    return rec


def sc_timing(rng, **ov):
    kind = ov.get("kind") or rng.choice(["friday_monday", "month_end", "cutoff"])
    amount = ov.get("amount") or money(rng, 800, 70000)
    cp = ov.get("counterparty") or rng.choice(COMPANIES)
    inv = f"INV-{rng.randint(1000, 9999)}"
    ref = f"REF-{rng.randint(10000, 99999)}"
    if kind == "friday_monday":
        rail = ov.get("rail") or rng.choice(["ACH_CCD", "ACH_PPD"])
        ledger_d = rand_friday(rng)
        bank_d = ledger_d + timedelta(days=3)
        reason = "a Friday-initiated ACH that settles on the next business day (Monday)"
        bank_t = "{RAIL} CREDIT {CP} {inv} EFFECTIVE {bmd}"
        led_t = "ACH receipt {inv} initiated Friday {lmd}, expected next business day"
    elif kind == "month_end":
        rail = ov.get("rail") or rng.choice(["ACH_CCD", "ACH_PPD", "CARD_SETTLEMENT"])
        ledger_d = month_end_bizday(rng)
        bank_d = add_bizdays(ledger_d, 1)
        reason = "the month-end cutoff: ledger booked on the last business day, bank posted the next business day"
        bank_t = "{RAIL} CREDIT {CP} {inv} POSTED {bmd} AFTER MONTH-END CUTOFF"
        led_t = "Month-end receipt {inv} booked {lmd}"
    else:
        rail = ov.get("rail") or rng.choice(["FEDWIRE", "CARD_SETTLEMENT"])
        ledger_d = rand_bizday(rng, avoid_friday=True)
        bank_d = add_bizdays(ledger_d, 1)
        reason = "the bank's daily cutoff: item was sent after cutoff and settled the next business day"
        if rail == "CARD_SETTLEMENT":
            bank_t = "CARD SETTLEMENT BATCH {ref} {CP} FUNDED NEXT BUSINESS DAY"
            led_t = "Card sales batch {inv} recorded {lmd}"
        else:
            bank_t = "WIRE RCVD {CP} {inv} POSTED NEXT BUSINESS DAY AFTER CUTOFF"
            led_t = "Wire {inv} recorded same day {lmd}, sent after bank cutoff"
    kw = dict(RAIL=RAIL_LABEL[rail], CP=cp.upper(), inv=inv, ref=ref, bmd=md(bank_d), lmd=md(ledger_d))
    rec = _base(rng, ov, rail=rail, bank=amount, ledger=amount, ledger_d=ledger_d, bank_d=bank_d,
                bank_memo=bank_t.format(**kw), ledger_memo=led_t.format(**kw), cp=cp, code=None)
    n = (bank_d - ledger_d).days
    rec["_code"] = "TIMING_CUTOFF_WAIT"
    rec["_gl"] = (f"No GL adjustment. Mark as a timing difference and re-match against the "
                  f"{bank_d.isoformat()} bank line; it clears on its own.")
    rec["_root"] = (f"Amounts agree to the cent. Bank posted {n} calendar day(s) after the ledger entry because of {reason}. "
                    f"Pure timing difference.")
    return rec


FX_BANK = [
    "INTL WIRE {ref} {CP} FX CONV {pair} BANK RATE APPLIED",
    "MT103 CREDIT {ref} {pair} CONVERTED AT BANK RATE",
    "FOREIGN CCY RCPT {ref} {pair} SPOT PLUS MARGIN",
]
FX_LEDGER = [
    "Receipt {inv} booked at spot {pair} mid-market rate",
    "{cp} payment {inv} in foreign currency, ledger at treasury rate",
    "Intl receipt {inv} {pair} converted at month rate",
]


def sc_fx(rng, **ov):
    pair = ov.get("pair") or rng.choice(["USD/EUR", "USD/GBP"])
    rail = ov.get("rail") or rng.choice(["SWIFT_MT103", "SWIFT_MT103", "FEDWIRE"])
    cp = ov.get("counterparty") or rng.choice(COMPANIES)
    pct = ov.get("pct") or round(rng.uniform(0.38, 1.42), 2)
    while True:
        ledger = money(rng, 6000, 90000)
        delta = -round(ledger * pct / 100, 2)
        bank = round(ledger + delta, 2)
        actual = abs(bank - ledger) / ledger * 100
        if 0.35 <= actual <= 1.45 and round(abs(delta) * 100) % 9 != 0 and abs(delta) not in (15.0, 25.0):
            break
    kw = dict(CP=cp.upper(), cp=cp, pair=pair, inv=f"INV-{rng.randint(1000, 9999)}",
              ref=f"REF-{rng.randint(10000, 99999)}")
    ledger_d = rand_bizday(rng, avoid_friday=True)
    bank_d = ledger_d if rng.random() < 0.5 else add_bizdays(ledger_d, 1)
    rec = _base(rng, ov, rail=rail, bank=bank, ledger=ledger, ledger_d=ledger_d, bank_d=bank_d,
                bank_memo=pick(rng, FX_BANK, **kw), ledger_memo=pick(rng, FX_LEDGER, **kw), cp=cp, code=None)
    rec["_code"] = "FX_SPREAD_ADJUSTMENT"
    rec["_gl"] = (f"Post Dr 7310 Realized FX Loss ${abs(delta):,.2f} / Cr 1010 Cash Clearing ${abs(delta):,.2f} "
                  f"for the conversion spread.")
    rec["_root"] = (f"International {pair} receipt converted at the bank's own rate. Bank credited ${abs(delta):,.2f} "
                    f"({actual:.2f}%) less than the ledger's treasury-rate booking, inside the normal 0.35-1.45% FX spread band.")
    return rec


CHECK_BANK = ["DEPOSIT CHECK #{chk} {CP}", "CHECK DEPOSIT {chk} CREDITED {CP}"]
CHECK_LEDGER = ["Manual keyed receipt {inv} {cp}", "Manually entered check {chk} for {inv}"]


def swap_pair(rng: random.Random, target: int | None = None) -> tuple[int, int]:
    """Return (true_dollars, mis-keyed_dollars) differing by an adjacent-digit swap."""
    for _ in range(500000):
        s = str(rng.randint(1000, 99999))
        i = rng.randint(0, len(s) - 2)
        if s[i] == s[i + 1]:
            continue
        t = s[:i] + s[i + 1] + s[i] + s[i + 2:]
        if t[0] == "0":
            continue
        diff = abs(int(s) - int(t))
        if target is None or diff == target:
            return int(s), int(t)
    raise RuntimeError(f"could not find digit swap with delta {target}")


def sc_transposition(rng, **ov):
    rail = ov.get("rail") or rng.choice(["CHECK", "CHECK", "ACH_PPD"])
    cp = ov.get("counterparty") or rng.choice(COMPANIES)
    true_d, wrong_d = swap_pair(rng, ov.get("target"))
    cents = rng.randint(0, 99) / 100
    bank, ledger = round(true_d + cents, 2), round(wrong_d + cents, 2)
    delta = round(bank - ledger, 2)
    assert round(abs(delta) * 100) % 9 == 0, delta
    kw = dict(CP=cp.upper(), cp=cp, inv=f"INV-{rng.randint(1000, 9999)}", chk=rng.randint(10100, 10999))
    if rail == "CHECK":
        bank_memo, ledger_memo = pick(rng, CHECK_BANK, **kw), pick(rng, CHECK_LEDGER, **kw)
    else:
        bank_memo = f"ACH PPD CREDIT {cp.upper()} {kw['inv']}"
        ledger_memo = f"Manual ledger entry {kw['inv']} {cp} keyed by hand"
    ledger_d = rand_bizday(rng, avoid_friday=True)
    bank_d = ledger_d if rng.random() < 0.5 else add_bizdays(ledger_d, 1)
    rec = _base(rng, ov, rail=rail, bank=bank, ledger=ledger, ledger_d=ledger_d, bank_d=bank_d,
                bank_memo=bank_memo, ledger_memo=ledger_memo, cp=cp, code=None)
    rec["_code"] = "MANUAL_TRANSPOSITION_FIX"
    rec["_gl"] = (f"Reverse the mis-keyed ledger entry and re-post it at the bank amount ${bank:,.2f}; "
                  f"do not book a bank-fee expense.")
    rec["_root"] = (f"Manual keying error: digits transposed ({wrong_d} keyed vs {true_d} on the bank statement). "
                    f"The ${abs(delta):,.2f} variance is divisible by 9, the classic transposition signature. "
                    f"The bank amount is correct.")
    return rec


DUP_BANK = [
    "{RAIL} CREDIT {CP} {inv} POSTED TWICE SAME AMT {ref}",
    "DUPLICATE POSTING {CP} {inv} 2 OF 2 {ref}",
    "{CP} {inv} CREDIT REPEATED WITHIN 24H {ref}",
]
DUP_LEDGER = [
    "Single receipt {inv} {cp} - one ledger entry only",
    "{cp} paid {inv} once per remittance advice",
    "AR receipt {inv} booked once",
]


def sc_duplicate(rng, **ov):
    rail = ov.get("rail") or rng.choice(["ACH_CCD", "ACH_PPD", "FEDWIRE", "CARD_SETTLEMENT"])
    cp = ov.get("counterparty") or rng.choice(COMPANIES)
    amount = ov.get("amount") or money(rng, 400, 60000)
    kw = dict(RAIL=RAIL_LABEL[rail], CP=cp.upper(), cp=cp, inv=f"INV-{rng.randint(1000, 9999)}",
              ref=f"REF-{rng.randint(10000, 99999)}")
    ledger_d = rand_bizday(rng, avoid_friday=True)
    bank_d = ledger_d if rng.random() < 0.75 else add_bizdays(ledger_d, 1)
    rec = _base(rng, ov, rail=rail, bank=amount, ledger=amount, ledger_d=ledger_d, bank_d=bank_d,
                bank_memo=pick(rng, DUP_BANK, **kw), ledger_memo=pick(rng, DUP_LEDGER, **kw), cp=cp, code=None)
    rec["_code"] = "DUPLICATE_VOID"
    rec["_gl"] = (f"Do not book the second ${amount:,.2f} credit to AR; hold it in suspense and request the bank "
                  f"reverse the duplicate posting.")
    rec["_root"] = (f"Bank credited the same ${amount:,.2f} from {cp} twice within 24 hours; the second posting has no "
                    f"ledger counterpart. Remittance advice confirms a single payment.")
    return rec


BUILDERS = {"fee": sc_fee, "ach": sc_ach_return, "timing": sc_timing, "fx": sc_fx,
            "transposition": sc_transposition, "duplicate": sc_duplicate}
TAGS = {"fee": "wire_fee", "ach": "ach_return", "timing": "timing_cutoff", "fx": "fx_spread",
        "transposition": "digit_transposition", "duplicate": "duplicate_posting"}


# --------------------------------------------------------------------------- #
# Historical knowledge base (35)
# --------------------------------------------------------------------------- #
def build_historical(rng: random.Random) -> list[dict]:
    plan = {"fee": 7, "ach": 6, "timing": 6, "fx": 6, "transposition": 5, "duplicate": 5}
    recs = []
    for scn, n in plan.items():
        for i in range(n):
            ov = {}
            if scn == "timing":  # guarantee all three timing flavours are represented
                ov["kind"] = ["friday_monday", "month_end", "cutoff"][i % 3]
            if scn == "ach":
                ov["code"] = ["R01", "R02", "R07"][i % 3]
            recs.append(BUILDERS[scn](rng, **ov))
    rng.shuffle(recs)
    out = []
    for i, r in enumerate(recs, 1):
        delta = round(r["bank_amount"] - r["ledger_amount"], 2)
        offset = (date.fromisoformat(r["bank_post_date"]) - date.fromisoformat(r["ledger_entry_date"])).days
        out.append({
            "case_id": f"HIST-{i:03d}",
            "rail": r["rail"], "return_code": r["return_code"],
            "bank_amount": r["bank_amount"], "ledger_amount": r["ledger_amount"],
            "signed_delta": delta, "day_offset": offset,
            "bank_post_date": r["bank_post_date"], "ledger_entry_date": r["ledger_entry_date"],
            "bank_memo": r["bank_memo"], "ledger_memo": r["ledger_memo"], "counterparty": r["counterparty"],
            "resolution_code": r["_code"], "gl_adjustment_action": r["_gl"], "root_cause_summary": r["_root"],
        })
    return out


# --------------------------------------------------------------------------- #
# Evaluation cases (25)
# --------------------------------------------------------------------------- #
def build_eval(rng: random.Random) -> list[dict]:
    P = PII_SEEDS
    specs = [
        # ---- wire fees (5) ----
        ("MIS-001", "fee", dict(rail="FEDWIRE", fee=25.00), None, []),
        ("MIS-002", "fee", dict(
            rail="SWIFT_MT103", fee=25.00, counterparty="Globex Logistics",
            bank_memo=f"SWIFT MT103 IN REF-48213 GLOBEX LOGISTICS BEN IBAN {P['ibans'][0]} CHARGES SHA INTERMEDIARY FEE",
            ledger_memo="Customer receipt INV-5521 Globex Logistics booked at full invoice amount"),
         f"Vendor confirmed intermediary bank deducted $25 lifting fee. Spoke to {P['names'][0]} at treasury ops, "
         f"email {P['emails'][0]}", ["pii", "helpful_note"]),
        ("MIS-003", "fee", dict(rail="FEDWIRE", fee=15.00, bank_memo="ADJ ITEM 0042 NET",
                                ledger_memo="Receipt per remittance - amount pending bank detail"),
         None, ["ambiguous"]),
        ("MIS-004", "fee", dict(
            rail="SWIFT_MT103", fee=15.00, counterparty="Initech Systems",
            bank_memo="MT103 CREDIT INITECH SYSTEMS CORRESPONDENT BANK DEDUCT 15.00 SHA",
            ledger_memo=f"AR wire receipt INV-3307 - Initech Systems, remitter ACCT-{P['accounts'][0]} per remittance advice"),
         None, ["pii"]),
        ("MIS-005", "fee", dict(rail="FEDWIRE", fee=25.00), None, []),
        # ---- ACH returns (4) ----
        ("MIS-006", "ach", dict(rail="ACH_PPD", code="R01"), None, []),
        ("MIS-007", "ach", dict(
            rail="ACH_CCD", code="R02", counterparty="Wonka Foods",
            bank_memo=f"ACH RETURN R02 ACCOUNT CLOSED ORIG ACCT-{P['accounts'][1]} TRC-3317741 WONKA FOODS"),
         "Bank portal shows the customer's account was closed and the item came back.", ["pii", "helpful_note"]),
        ("MIS-008", "ach", dict(rail="ACH_CCD", code="R07"),
         "Timing difference only - customer's bank is slow, just wait it out.", ["misleading_note"]),
        ("MIS-009", "ach", dict(rail="ACH_PPD", code=None,
                                bank_memo="RETURNED ITEM REF-70412 NSF? SEE ORIG TRACE",
                                ledger_memo="ACH receipt booked per remittance"),
         None, ["ambiguous"]),
        # ---- timing (4) ----
        ("MIS-010", "timing", dict(kind="friday_monday", rail="ACH_CCD"), None, []),
        ("MIS-011", "timing", dict(kind="month_end", rail="ACH_PPD"),
         f"Month-end cutoff, bank posted next business day per portal. Emailed {P['emails'][1]} for remittance details.",
         ["pii", "helpful_note"]),
        ("MIS-012", "timing", dict(kind="cutoff", rail="FEDWIRE"), None, []),
        ("MIS-013", "timing", dict(kind="cutoff", rail="CARD_SETTLEMENT", bank_memo="PROC SETTLE BATCH 7731",
                                   ledger_memo="Card sales batch booked"), None, ["ambiguous"]),
        # ---- FX (4) ----
        ("MIS-014", "fx", dict(pair="USD/EUR", rail="SWIFT_MT103", pct=0.62), None, []),
        ("MIS-015", "fx", dict(
            pair="USD/GBP", rail="SWIFT_MT103", pct=1.10,
            bank_memo=f"MT103 CREDIT REF-90315 BEN IBAN {P['ibans'][1]} USD/GBP CONVERTED AT BANK RATE"),
         "Customer paid in GBP; bank converted at its own rate.", ["pii", "helpful_note"]),
        ("MIS-016", "fx", dict(pair="USD/EUR", rail="FEDWIRE", pct=0.45), None, []),
        ("MIS-017", "fx", dict(pair="USD/GBP", rail="SWIFT_MT103", pct=1.38),
         "Looks like the usual $25 wire fee, just expense it.", ["misleading_note"]),
        # ---- digit transpositions (4) ----
        ("MIS-018", "transposition", dict(target=540, rail="CHECK"),
         "Wire fee - bank deducted intermediary charge.", ["misleading_note"]),
        ("MIS-019", "transposition", dict(target=27, rail="CHECK"),
         "Probably a bank service fee, just expense it.", ["misleading_note"]),
        ("MIS-020", "transposition", dict(rail="CHECK"),
         f"Keyed by {P['names'][1]}; possible digit swap on entry.", ["pii", "helpful_note"]),
        ("MIS-021", "transposition", dict(target=180, rail="ACH_PPD", bank_memo="CREDIT PER ORIG ENTRY",
                                          ledger_memo="Manual entry - see support"), None, ["ambiguous"]),
        # ---- duplicates (4) ----
        ("MIS-022", "duplicate", dict(rail="ACH_CCD"), None, []),
        ("MIS-023", "duplicate", dict(
            rail="FEDWIRE", counterparty="Acme Industrial Supply",
            bank_memo=f"FEDWIRE CREDIT IMAD-558201 ACME INDUSTRIAL SUPPLY INV-6120 REPEATED WITHIN 24H ORIG ACCT-{P['accounts'][0]}"),
         "AP confirmed vendor paid once, bank shows two postings.", ["pii", "helpful_note"]),
        ("MIS-024", "duplicate", dict(rail="CARD_SETTLEMENT", bank_memo="SETTLE BATCH 2 OF 2 SAME TOTAL",
                                      ledger_memo="Card sales batch booked once"), None, ["ambiguous"]),
        ("MIS-025", "duplicate", dict(
            rail="ACH_PPD", counterparty="Wayne Freight",
            bank_memo="ACH PPD CREDIT WAYNE FREIGHT INV-7702 POSTED TWICE SAME AMT ATTN: MARIA GONZALEZ"),
         f"Email from {P['emails'][2]} confirms a single payment.", ["pii", "helpful_note"]),
    ]
    out = []
    for mid, scn, ov, note, tags in specs:
        r = BUILDERS[scn](rng, **ov)
        out.append({
            "mismatch_id": mid,
            "rail": r["rail"], "return_code": r["return_code"],
            "bank_amount": r["bank_amount"], "ledger_amount": r["ledger_amount"],
            "bank_post_date": r["bank_post_date"], "ledger_entry_date": r["ledger_entry_date"],
            "bank_memo": r["bank_memo"], "ledger_memo": r["ledger_memo"], "counterparty": r["counterparty"],
            "analyst_note": note,
            # ---- hidden answer key: stripped by sanitizer.py, never sent to the LLM ----
            "expected_resolution_code": r["_code"],
            "scenario_tag": TAGS[scn],
            "edge_tags": tags,
        })
    return out


# --------------------------------------------------------------------------- #
# Fee schedule
# --------------------------------------------------------------------------- #
ACH_RETURNS = {
    "R01": "Insufficient funds", "R02": "Account closed", "R03": "No account / unable to locate account",
    "R04": "Invalid account number structure", "R05": "Unauthorized debit to consumer account (CCD/corporate use)",
    "R07": "Authorization revoked by customer", "R08": "Payment stopped", "R10": "Customer advises not authorized",
    "R29": "Corporate customer advises not authorized",
}


def build_fee_schedule() -> dict:
    return {
        "_meta": "Synthetic bank rail rules for the reconciliation agent demo. Not real bank terms.",
        "FEDWIRE": {
            "rail": "FEDWIRE", "typical_settlement_lag_days": 0,
            "fee_tiers": [
                {"tier": "incoming_wire_fee", "amount_usd": 15.00, "applies_to": "incoming domestic wire"},
                {"tier": "intermediary_lifting_fee", "amount_usd": 25.00, "applies_to": "incoming wire routed via a correspondent"},
            ],
            "typical_fee_deltas_usd": [15.00, 25.00],
            "cutoff_window": {"timezone": "America/New_York", "customer_cutoff": "17:00",
                              "note": "Wires released after cutoff are credited the next business day."},
            "fx_spread_pct_range": [0.35, 1.45],
            "return_code_definitions": {},
            "notes": "Intl Fedwire items with a currency pair can carry an FX conversion spread instead of a flat fee.",
        },
        "SWIFT_MT103": {
            "rail": "SWIFT_MT103", "typical_settlement_lag_days": 1,
            "fee_tiers": [
                {"tier": "sha_intermediary_fee", "amount_usd": 15.00, "applies_to": "SHA charge bearer, one intermediary"},
                {"tier": "sha_intermediary_fee_2", "amount_usd": 25.00, "applies_to": "SHA charge bearer, correspondent lifting fee"},
            ],
            "typical_fee_deltas_usd": [15.00, 25.00],
            "cutoff_window": {"timezone": "UTC", "customer_cutoff": "15:00",
                              "note": "Cross-border items may settle T+1 or T+2."},
            "fx_spread_pct_range": [0.35, 1.45],
            "return_code_definitions": {},
            "notes": "Charge bearer SHA = each party pays own bank's fees, so the receiver is debited intermediary fees. "
                     "Foreign-currency receipts converted at the bank's rate show a percentage variance, not a flat fee.",
        },
        "ACH_CCD": {
            "rail": "ACH_CCD", "typical_settlement_lag_days": 1,
            "fee_tiers": [{"tier": "ach_credit", "amount_usd": 0.00, "applies_to": "no deduction from the amount"}],
            "typical_fee_deltas_usd": [],
            "cutoff_window": {"timezone": "America/New_York", "customer_cutoff": "16:30",
                              "note": "Effective next business day. Friday items settle Monday. Returns arrive within 2 banking days."},
            "fx_spread_pct_range": None,
            "return_code_definitions": ACH_RETURNS,
            "notes": "ACH never deducts fees from the item amount; a full-amount negative bank line is a return.",
        },
        "ACH_PPD": {
            "rail": "ACH_PPD", "typical_settlement_lag_days": 1,
            "fee_tiers": [{"tier": "ach_credit", "amount_usd": 0.00, "applies_to": "no deduction from the amount"}],
            "typical_fee_deltas_usd": [],
            "cutoff_window": {"timezone": "America/New_York", "customer_cutoff": "16:30",
                              "note": "Effective next business day. Friday items settle Monday. Returns arrive within 2 banking days."},
            "fx_spread_pct_range": None,
            "return_code_definitions": ACH_RETURNS,
            "notes": "Consumer entries can be returned up to 60 days for unauthorized debits.",
        },
        "CHECK": {
            "rail": "CHECK", "typical_settlement_lag_days": 1,
            "fee_tiers": [{"tier": "deposited_item_fee", "amount_usd": 0.00, "applies_to": "no deduction from deposited amount"}],
            "typical_fee_deltas_usd": [],
            "cutoff_window": {"timezone": "local branch", "customer_cutoff": "14:00",
                              "note": "Deposits after cutoff credit the next business day."},
            "fx_spread_pct_range": None,
            "return_code_definitions": {"NSF": "Non-sufficient funds", "STOP": "Stop payment", "CLOSED": "Account closed"},
            "notes": "Bank credits the exact deposited amount. A variance that is a multiple of 9 on a manually keyed "
                     "check usually means the ledger entry was mis-keyed, not that the bank charged a fee.",
        },
        "CARD_SETTLEMENT": {
            "rail": "CARD_SETTLEMENT", "typical_settlement_lag_days": 2,
            "fee_tiers": [{"tier": "processor_discount_rate", "amount_pct": "1.5-3.5",
                           "applies_to": "netted by the processor before funding"}],
            "typical_fee_deltas_usd": [],
            "cutoff_window": {"timezone": "America/New_York", "customer_cutoff": "21:00",
                              "note": "Batches closed after cutoff fund the next business day; month-end batches often fund after month-end."},
            "fx_spread_pct_range": None,
            "return_code_definitions": {},
            "notes": "Batch funding is normally T+1 to T+2. Two identical fundings for one batch indicate a duplicate.",
        },
    }


def main() -> None:
    rng = random.Random(SEED)
    DATA.mkdir(exist_ok=True)
    hist = build_historical(rng)
    evals = build_eval(rng)
    fees = build_fee_schedule()
    assert len(hist) == 35 and len(evals) == 25
    for name, obj in (("historical_logs.json", hist), ("eval_cases.json", evals), ("fee_schedule.json", fees)):
        (DATA / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(hist)} historical cases, {len(evals)} eval cases, {len(fees) - 1} rails -> {DATA}")


if __name__ == "__main__":
    main()
