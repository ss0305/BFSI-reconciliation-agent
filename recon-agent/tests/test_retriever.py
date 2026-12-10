"""Retriever tests. RRF math is pure and always runs; BM25/FAISS tests skip if deps are missing."""
import asyncio

import pytest

from src.retriever import HybridRetriever, record_to_text, tokenize


# ------------------------------ pure logic ------------------------------ #
def test_tokenizer_keeps_banking_codes_and_decimals():
    toks = tokenize("ACH RETURN R01 via SWIFT_MT103, SHA fee -25.00")
    assert {"r01", "sha", "mt103", "swift", "25.00"} <= set(toks)


def test_record_to_text_contains_all_required_fields():
    rec = {"case_id": "HIST-001", "rail": "FEDWIRE", "return_code": None, "signed_delta": -25.0, "day_offset": 0,
           "bank_memo": "BM", "ledger_memo": "LM", "resolution_code": "AUTO_POST_BANK_FEE", "root_cause_summary": "RC"}
    text = record_to_text(rec)
    for needle in ("HIST-001", "FEDWIRE", "NONE", "-25.00", "day_offset: 0", "BM", "LM", "AUTO_POST_BANK_FEE", "RC"):
        assert needle in text


def test_rrf_formula_exact():
    fused = HybridRetriever.rrf_fuse(["A", "B", "C"], ["B", "A", "D"], top_k=4)
    by_id = {d["case_id"]: d for d in fused}
    assert by_id["A"]["rrf_score"] == pytest.approx(1 / 61 + 1 / 62)
    assert by_id["B"]["rrf_score"] == pytest.approx(1 / 62 + 1 / 61)
    assert by_id["C"]["rrf_score"] == pytest.approx(1 / 63)          # BM25 only
    assert by_id["D"]["rrf_score"] == pytest.approx(1 / 63)          # FAISS only
    assert by_id["C"]["faiss_rank"] is None and by_id["D"]["bm25_rank"] is None
    assert by_id["A"]["bm25_rank"] == 1 and by_id["A"]["faiss_rank"] == 2


def test_rrf_agreement_beats_single_list_leader():
    fused = HybridRetriever.rrf_fuse(["X", "A", "B"], ["Y", "A", "B"], top_k=3)
    assert fused[0]["case_id"] == "A"   # ranked 2nd in both beats 1st in only one


def test_rrf_top_k_ordering_and_deterministic_ties():
    fused = HybridRetriever.rrf_fuse(["B", "A"], [], top_k=1)
    assert [d["case_id"] for d in fused] == ["B"]
    tie = HybridRetriever.rrf_fuse(["B"], ["A"], top_k=2)                # equal scores -> case_id order
    assert [d["case_id"] for d in tie] == ["A", "B"]


def test_rrf_empty_inputs():
    assert HybridRetriever.rrf_fuse([], [], top_k=3) == []


# ----------------------- real BM25 (needs bm25s only) -------------------- #
def test_bm25_finds_exact_return_code():
    pytest.importorskip("bm25s")
    r = HybridRetriever(enable_dense=False)
    ids = r._search_bm25("ACH return R07 authorization revoked")
    top = {x["case_id"]: x for x in r.records}[ids[0]]
    assert top["return_code"] == "R07"


def test_bm25_unknown_tokens_return_empty():
    pytest.importorskip("bm25s")
    r = HybridRetriever(enable_dense=False)
    assert r._search_bm25("zzzzqqqq xxxxyyyy") == []


def test_search_degrades_gracefully_without_dense_index():
    pytest.importorskip("bm25s")
    r = HybridRetriever(enable_dense=False)
    out = asyncio.run(r.search("SWIFT MT103 SHA intermediary fee 25.00", top_k=3))
    assert 1 <= len(out) <= 3
    assert all(o["faiss_rank"] is None and o["bm25_rank"] is not None for o in out)
    assert out[0]["resolution_code"] == "AUTO_POST_BANK_FEE"


# ------------------ full hybrid (needs faiss + MiniLM download) ---------- #
def test_hybrid_search_returns_ranked_records_with_both_ranks():
    pytest.importorskip("bm25s")
    pytest.importorskip("faiss")
    pytest.importorskip("sentence_transformers")
    try:
        r = HybridRetriever()
    except Exception as exc:  # e.g. no network to download the embedding model
        pytest.skip(f"embedding model unavailable: {exc}")
    out = asyncio.run(r.search("customer account closed ACH item returned R02", top_k=3))
    assert len(out) == 3
    scores = [o["rrf_score"] for o in out]
    assert scores == sorted(scores, reverse=True)
    for o in out:
        assert {"case_id", "resolution_code", "root_cause_summary", "rrf_score", "bm25_rank", "faiss_rank"} <= set(o)
    assert out[0]["resolution_code"] == "ACH_RETURN_REVERSAL"
