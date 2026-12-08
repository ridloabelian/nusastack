"""Unified NusaStack sovereign RAG orchestration pipeline."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .doc_client import DocConfig, NusaDocExtractor
from .guard import GuardConfig, NusaGuard
from .retriever import NusaRetriever, RetrieverConfig
from .verifier import NusaVerifier, VerifierConfig


class NusaStackPipeline:
    """End-to-end TamengNusa Guard -> NusaRAG Retrieve -> Answer -> NusaVerif Audit cascade."""

    def __init__(
        self,
        guard_dir: str | Path | None = None,
        embed_dir: str | Path | None = None,
        verif_dir: str | Path | None = None,
        doc_dir: str | Path | None = None,
        doc_endpoint_url: str | None = None,
        verify_hashes: bool = True,
        embed_dim: int = 384,
        verif_threshold: float = 0.4,
        lazy: bool = True,
    ) -> None:
        self._guard_cfg = GuardConfig(model_dir=guard_dir, verify_hashes=verify_hashes)
        self._embed_cfg = RetrieverConfig(model_dir=embed_dir, verify_hashes=verify_hashes, dim=embed_dim)
        self._verif_cfg = VerifierConfig(model_dir=verif_dir, verify_hashes=verify_hashes, threshold=verif_threshold)
        self._doc_cfg = DocConfig(model_dir=doc_dir, endpoint_url=doc_endpoint_url)

        self._guard: NusaGuard | None = None if lazy else NusaGuard(self._guard_cfg)
        self._retriever: NusaRetriever | None = None if lazy else NusaRetriever(self._embed_cfg)
        self._verifier: NusaVerifier | None = None if lazy else NusaVerifier(self._verif_cfg)
        self._doc: NusaDocExtractor | None = None

    @property
    def guard(self) -> NusaGuard:
        if self._guard is None:
            self._guard = NusaGuard(self._guard_cfg)
        return self._guard

    @property
    def retriever(self) -> NusaRetriever:
        if self._retriever is None:
            self._retriever = NusaRetriever(self._embed_cfg)
        return self._retriever

    @property
    def verifier(self) -> NusaVerifier:
        if self._verifier is None:
            self._verifier = NusaVerifier(self._verif_cfg)
        return self._verifier

    @property
    def doc(self) -> NusaDocExtractor:
        if self._doc is None:
            self._doc = NusaDocExtractor(self._doc_cfg)
        return self._doc

    def run(
        self,
        query: str,
        corpus: list[str | dict[str, Any]],
        answer: str | None = None,
        generator_fn: Callable[[str, list[dict[str, Any]]], str] | None = None,
        top_k: int = 3,
        embed_dim: int | None = None,
        verif_threshold: float | None = None,
        redact_pii: bool = True,
        verify_answer: bool = True,
    ) -> dict[str, Any]:
        """Run the full guardrail -> semantic retrieval -> hallucination audit cascade."""
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        guard_in = self.guard.inspect(query, redact=redact_pii)
        timings["guard_input_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        if guard_in["blocked"]:
            return {
                "status": "blocked",
                "blocked_at": "guard_input",
                "safe_query": None,
                "guard_input": guard_in,
                "retrieved": [],
                "context": "",
                "answer": None,
                "final_answer": None,
                "verification": None,
                "guard_output": None,
                "timings_ms": timings,
            }

        safe_query = guard_in["redacted_text"] if redact_pii else query

        t1 = time.perf_counter()
        retrieved = self.retriever.search(safe_query, corpus=corpus, top_k=top_k, dim=embed_dim)
        timings["retrieve_ms"] = round((time.perf_counter() - t1) * 1000.0, 2)

        context = "\n\n".join(hit["text"] for hit in retrieved if hit.get("text"))
        candidate_answer = answer
        if candidate_answer is None and generator_fn is not None:
            t_gen = time.perf_counter()
            candidate_answer = generator_fn(safe_query, retrieved)
            timings["generate_ms"] = round((time.perf_counter() - t_gen) * 1000.0, 2)

        verification: dict[str, Any] | None = None
        guard_out: dict[str, Any] | None = None
        final_answer = candidate_answer

        if candidate_answer is not None:
            if verify_answer:
                t2 = time.perf_counter()
                verification = self.verifier.verify(
                    context=context,
                    question=safe_query,
                    answer=candidate_answer,
                    threshold=verif_threshold,
                )
                timings["verify_ms"] = round((time.perf_counter() - t2) * 1000.0, 2)

            t3 = time.perf_counter()
            guard_out = self.guard.inspect(candidate_answer, redact=redact_pii)
            timings["guard_output_ms"] = round((time.perf_counter() - t3) * 1000.0, 2)
            final_answer = guard_out["redacted_text"] if redact_pii else candidate_answer

        timings["total_ms"] = round(sum(timings.values()), 2)

        if guard_out and guard_out["blocked"]:
            status = "blocked"
        elif verification is not None and not verification["is_faithful"]:
            status = "hallucination_flagged"
        else:
            status = "ok"

        return {
            "status": status,
            "blocked_at": "guard_output" if (guard_out and guard_out["blocked"]) else None,
            "safe_query": safe_query,
            "guard_input": guard_in,
            "retrieved": retrieved,
            "context": context,
            "answer": candidate_answer,
            "final_answer": final_answer,
            "verification": verification,
            "guard_output": guard_out,
            "timings_ms": timings,
        }
