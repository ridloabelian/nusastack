"""Unified NusaStack v2.0 sovereign AI orchestration pipeline."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .agent import AgentConfig, NusaAgentClient
from .doc_client import DocConfig, NusaDocExtractor
from .guard import GuardConfig, NusaGuard
from .retriever import NusaRetriever, RetrieverConfig
from .verifier import NusaVerifier, VerifierConfig
from .voice import NusaVoiceASR, VoiceConfig


class NusaStackPipeline:
    """End-to-end Stage 0 (Doc/Voice) -> TamengNusa Guard -> NusaRAG -> NusaAgent -> NusaVerif cascade."""

    def __init__(
        self,
        guard_dir: str | Path | None = None,
        embed_dir: str | Path | None = None,
        verif_dir: str | Path | None = None,
        doc_dir: str | Path | None = None,
        doc_endpoint_url: str | None = None,
        voice_dir: str | Path | None = None,
        agent_dir: str | Path | None = None,
        agent_endpoint_url: str | None = None,
        agent_mode: str = "auto",
        agent_model: str = "nusaagent",
        verify_hashes: bool = True,
        embed_dim: int = 384,
        verif_threshold: float = 0.4,
        lazy: bool = True,
    ) -> None:
        self._guard_cfg = GuardConfig(model_dir=guard_dir, verify_hashes=verify_hashes)
        self._embed_cfg = RetrieverConfig(model_dir=embed_dir, verify_hashes=verify_hashes, dim=embed_dim)
        self._verif_cfg = VerifierConfig(model_dir=verif_dir, verify_hashes=verify_hashes, threshold=verif_threshold)
        self._doc_cfg = DocConfig(model_dir=doc_dir, endpoint_url=doc_endpoint_url)
        self._voice_cfg = VoiceConfig(model_dir=voice_dir, verify_hashes=verify_hashes)
        self._agent_cfg = AgentConfig(
            model_dir=agent_dir,
            endpoint_url=agent_endpoint_url,
            mode=agent_mode,
            model=agent_model,
        )

        self._guard: NusaGuard | None = None if lazy else NusaGuard(self._guard_cfg)
        self._retriever: NusaRetriever | None = None if lazy else NusaRetriever(self._embed_cfg)
        self._verifier: NusaVerifier | None = None if lazy else NusaVerifier(self._verif_cfg)
        self._doc: NusaDocExtractor | None = None
        self._voice: NusaVoiceASR | None = None
        self._agent: NusaAgentClient | None = None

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

    @property
    def voice(self) -> NusaVoiceASR:
        if self._voice is None:
            self._voice = NusaVoiceASR(self._voice_cfg)
        return self._voice

    @property
    def agent(self) -> NusaAgentClient:
        if self._agent is None:
            self._agent = NusaAgentClient(self._agent_cfg)
        return self._agent

    @staticmethod
    def _doc_result_to_passage(doc_res: dict[str, Any]) -> str:
        structured = doc_res.get("structured")
        if isinstance(structured, dict):
            summary = structured.get("summary_markdown")
            if summary:
                return f"{summary}\n{json.dumps(structured, ensure_ascii=False)}"
            return json.dumps(structured, ensure_ascii=False)
        return str(doc_res.get("raw_text", "")).strip()

    def run(
        self,
        query: str | None = None,
        corpus: list[str | dict[str, Any]] | None = None,
        answer: str | None = None,
        generator_fn: Callable[[str, list[dict[str, Any]]], str] | None = None,
        audio: str | Path | bytes | None = None,
        image: str | Path | bytes | None = None,
        doc_type: str | None = None,
        use_agent: bool = False,
        tools: list[dict[str, Any]] | None = None,
        top_k: int = 3,
        embed_dim: int | None = None,
        verif_threshold: float | None = None,
        redact_pii: bool = True,
        verify_answer: bool = True,
    ) -> dict[str, Any]:
        """Run the unified multimodal Guard -> Retrieve -> Agent -> Verify cascade."""
        if query is None and audio is None:
            raise ValueError("Either `query` or `audio` must be provided")

        timings: dict[str, float] = {}
        voice_res: dict[str, Any] | None = None
        doc_res: dict[str, Any] | None = None

        effective_query = query or ""
        if audio is not None:
            t_v = time.perf_counter()
            voice_res = self.voice.transcribe(audio)
            timings["voice_ms"] = round((time.perf_counter() - t_v) * 1000.0, 2)
            if not effective_query.strip():
                effective_query = voice_res["text"]

        active_corpus: list[str | dict[str, Any]] = list(corpus) if corpus else []
        if image is not None:
            t_d = time.perf_counter()
            doc_res = self.doc.extract(image, doc_type=doc_type)
            timings["doc_ms"] = round((time.perf_counter() - t_d) * 1000.0, 2)
            passage = self._doc_result_to_passage(doc_res)
            if passage:
                active_corpus.insert(0, {"id": "nusadoc-stage0", "title": doc_type or "NusaDoc", "text": passage})

        t0 = time.perf_counter()
        guard_in = self.guard.inspect(effective_query, redact=redact_pii)
        timings["guard_input_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        if guard_in["blocked"]:
            timings["total_ms"] = round(sum(timings.values()), 2)
            return {
                "status": "blocked",
                "blocked_at": "guard_input",
                "safe_query": None,
                "voice": voice_res,
                "doc": doc_res,
                "guard_input": guard_in,
                "retrieved": [],
                "context": "",
                "agent": None,
                "answer": None,
                "final_answer": None,
                "verification": None,
                "guard_output": None,
                "timings_ms": timings,
            }

        safe_query = guard_in["redacted_text"] if redact_pii else effective_query

        retrieved: list[dict[str, Any]] = []
        if active_corpus:
            t1 = time.perf_counter()
            retrieved = self.retriever.search(safe_query, corpus=active_corpus, top_k=top_k, dim=embed_dim)
            timings["retrieve_ms"] = round((time.perf_counter() - t1) * 1000.0, 2)

        context = "\n\n".join(hit["text"] for hit in retrieved if hit.get("text"))
        candidate_answer = answer
        agent_res: dict[str, Any] | None = None

        if candidate_answer is None and generator_fn is not None:
            t_gen = time.perf_counter()
            candidate_answer = generator_fn(safe_query, retrieved)
            timings["generate_ms"] = round((time.perf_counter() - t_gen) * 1000.0, 2)
        elif candidate_answer is None and use_agent:
            t_ag = time.perf_counter()
            agent_res = self.agent.chat(
                [{"role": "user", "content": safe_query}],
                tools=tools,
                context=context,
            )
            timings["agent_ms"] = round((time.perf_counter() - t_ag) * 1000.0, 2)
            candidate_answer = agent_res.get("content") or None

        verification: dict[str, Any] | None = None
        guard_out: dict[str, Any] | None = None
        final_answer = candidate_answer

        if candidate_answer is not None:
            if verify_answer and context.strip():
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
            "voice": voice_res,
            "doc": doc_res,
            "guard_input": guard_in,
            "retrieved": retrieved,
            "context": context,
            "agent": agent_res,
            "answer": candidate_answer,
            "final_answer": final_answer,
            "verification": verification,
            "guard_output": guard_out,
            "timings_ms": timings,
        }
