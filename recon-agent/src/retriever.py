"""Async hybrid retriever: BM25 (exact codes/figures) + FAISS (semantic) fused with RRF.

Deliberately plain for Version 1: no weight tuning, no metadata pre-filters, no caching.
Heavy dependencies (bm25s, faiss, sentence-transformers) are imported lazily so the pure
rank-fusion logic can be unit-tested without them.
"""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

RRF_K = 60
CANDIDATES = 10
DEFAULT_LOGS_PATH = Path(__file__).resolve().parent.parent / "data" / "historical_logs.json"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(text: str) -> list[str]:
    """Lowercase tokens that keep banking codes (r01, sha, mt103) and decimals (25.00) intact."""
    return _TOKEN.findall(text.lower())


def record_to_text(rec: dict[str, Any]) -> str:
    """The single structured text document indexed for one historical case."""
    rc = rec.get("return_code") or "NONE"
    return (
        f"case_id: {rec['case_id']} | rail: {rec['rail']} | return_code: {rc} | "
        f"signed_delta: {float(rec['signed_delta']):.2f} | day_offset: {rec['day_offset']} | "
        f"bank_memo: {rec['bank_memo']} | ledger_memo: {rec['ledger_memo']} | "
        f"resolution_code: {rec['resolution_code']} | root_cause: {rec['root_cause_summary']}"
    )


class HybridRetriever:
    def __init__(
        self,
        logs_path: str | Path | None = None,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        enable_dense: bool = True,
    ) -> None:
        path = Path(logs_path) if logs_path else DEFAULT_LOGS_PATH
        self.records: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
        self.case_ids = [r["case_id"] for r in self.records]
        self.docs = [record_to_text(r) for r in self.records]
        self._by_id = {r["case_id"]: r for r in self.records}
        self._build_bm25()
        self._faiss = None
        if enable_dense:
            self._build_faiss(embedding_model)

    # ------------------------------------------------------------------ build
    def _build_bm25(self) -> None:
        import bm25s

        corpus_tokens = [tokenize(d) for d in self.docs]
        self._vocab = {t for toks in corpus_tokens for t in toks}
        self._bm25 = bm25s.BM25()
        self._bm25.index(corpus_tokens, show_progress=False)

    def _build_faiss(self, model_name: str) -> None:
        import faiss
        from sentence_transformers import SentenceTransformer

        self._embedder = SentenceTransformer(model_name, device="cpu")
        emb = self._embedder.encode(self.docs, normalize_embeddings=True, convert_to_numpy=True)
        emb = emb.astype("float32")
        self._faiss = faiss.IndexFlatIP(emb.shape[1])  # cosine similarity (vectors are normalized)
        self._faiss.add(emb)

    # ----------------------------------------------------------------- search
    def _search_bm25(self, query: str, k: int = CANDIDATES) -> list[str]:
        tokens = [t for t in tokenize(query) if t in self._vocab]
        if not tokens:
            return []
        k = min(k, len(self.docs))
        idx, scores = self._bm25.retrieve([tokens], k=k, show_progress=False)
        return [self.case_ids[int(i)] for i, s in zip(idx[0], scores[0]) if float(s) > 0.0]

    def _search_faiss(self, query: str, k: int = CANDIDATES) -> list[str]:
        if self._faiss is None:
            return []
        q = self._embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
        _, idx = self._faiss.search(q, min(k, len(self.docs)))
        return [self.case_ids[int(i)] for i in idx[0] if int(i) >= 0]

    @staticmethod
    def rrf_fuse(
        bm25_ids: list[str], faiss_ids: list[str], top_k: int = 3, k: int = RRF_K
    ) -> list[dict[str, Any]]:
        """RRF(d) = 1/(k+rank_bm25(d)) + 1/(k+rank_faiss(d)); ranks are 1-based, absent = 0 contribution."""
        bm25_rank = {cid: r for r, cid in enumerate(bm25_ids, 1)}
        faiss_rank = {cid: r for r, cid in enumerate(faiss_ids, 1)}
        fused = []
        for cid in set(bm25_rank) | set(faiss_rank):
            score = 0.0
            if cid in bm25_rank:
                score += 1.0 / (k + bm25_rank[cid])
            if cid in faiss_rank:
                score += 1.0 / (k + faiss_rank[cid])
            fused.append({"case_id": cid, "rrf_score": score,
                          "bm25_rank": bm25_rank.get(cid), "faiss_rank": faiss_rank.get(cid)})
        fused.sort(key=lambda d: (-d["rrf_score"], d["case_id"]))
        return fused[:top_k]

    async def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Run BM25 and FAISS concurrently, fuse with RRF, return full records + rank metadata."""
        bm25_ids, faiss_ids = await asyncio.gather(
            asyncio.to_thread(self._search_bm25, query, CANDIDATES),
            asyncio.to_thread(self._search_faiss, query, CANDIDATES),
        )
        out = []
        for hit in self.rrf_fuse(bm25_ids, faiss_ids, top_k=top_k):
            rec = dict(self._by_id[hit["case_id"]])
            rec["rrf_score"] = round(hit["rrf_score"], 6)
            rec["bm25_rank"] = hit["bm25_rank"]
            rec["faiss_rank"] = hit["faiss_rank"]
            out.append(rec)
        return out
