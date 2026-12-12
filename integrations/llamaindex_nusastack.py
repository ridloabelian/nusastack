"""LlamaIndex retriever, query engine, and tool spec integration for NusaStack v2.4 (zero mandatory deps)."""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass, field
from typing import Any

try:
    from llama_index.core.schema import NodeWithScore as _LINodeWithScore, TextNode as _LITextNode  # type: ignore[import-not-found]
    from llama_index.core.tools import FunctionTool as _LIFunctionTool  # type: ignore[import-not-found]

    HAS_LLAMA_INDEX = True
except ImportError:  # pragma: no cover - standard zero-dep fallback
    _LINodeWithScore = None
    _LITextNode = None
    _LIFunctionTool = None
    HAS_LLAMA_INDEX = False


@dataclass
class NusaLlamaNode:
    """Lightweight duck-typed `llama_index.core.schema.TextNode` replacement."""

    text: str
    id_: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def get_content(self) -> str:
        return self.text


@dataclass
class NusaNodeWithScore:
    """Lightweight duck-typed `llama_index.core.schema.NodeWithScore` replacement."""

    node: NusaLlamaNode
    score: float

    def get_content(self) -> str:
        return self.node.get_content()


@dataclass
class NusaQueryResponse:
    """Structured query response matching LlamaIndex `Response` attributes."""

    response: str
    source_nodes: list[Any] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return self.response


def _make_node_with_score(text: str, score: float, doc_id: str, metadata: dict[str, Any]) -> Any:
    if _LITextNode is not None and _LINodeWithScore is not None:
        return _LINodeWithScore(node=_LITextNode(text=text, id_=doc_id, metadata=metadata), score=score)
    return NusaNodeWithScore(node=NusaLlamaNode(text=text, id_=doc_id, metadata=metadata), score=score)


class _LlamaNusaClient:
    def __init__(self, pipeline: Any | None = None, base_url: str | None = None, timeout: float = 30.0) -> None:
        self._pipeline = pipeline
        self.base_url = base_url.rstrip("/") if base_url else None
        self.timeout = timeout

    def get_pipeline(self) -> Any:
        if self._pipeline is None:
            from nusastack import NusaStackPipeline

            self._pipeline = NusaStackPipeline(
                agent_mode="fallback",
                dialect_mode="fallback",
                specialist_mode="fallback",
                verify_hashes=True,
                lazy=True,
            )
        return self._pipeline

    def post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.base_url is not None
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))


class NusaStackLlamaRetriever:
    """LlamaIndex-compatible retriever powered by NusaRAG Matryoshka embeddings."""

    def __init__(
        self,
        corpus: list[str | dict[str, Any]],
        *,
        pipeline: Any | None = None,
        base_url: str | None = None,
        top_k: int = 3,
        dim: int = 384,
    ) -> None:
        self.corpus = list(corpus)
        self.client = _LlamaNusaClient(pipeline=pipeline, base_url=base_url)
        self.top_k = top_k
        self.dim = dim

    def retrieve(self, query_or_bundle: Any) -> list[Any]:
        query = getattr(query_or_bundle, "query_str", query_or_bundle)
        query_str = str(query)
        if self.client.base_url:
            hits = self.client.post_json(
                "/v1/retrieve",
                {"query": query_str, "corpus": self.corpus, "top_k": self.top_k, "dim": self.dim},
            ).get("hits", [])
        else:
            hits = self.client.get_pipeline().retriever.search(
                query_str,
                corpus=self.corpus,
                top_k=self.top_k,
                dim=self.dim,
            )
        out = []
        for idx, hit in enumerate(hits):
            text = str(hit.get("text") or "")
            score = float(hit.get("score") or 0.0)
            doc_id = str(hit.get("id") or f"nusa-{idx}")
            meta = {k: v for k, v in hit.items() if k not in ("text", "score")}
            out.append(_make_node_with_score(text=text, score=score, doc_id=doc_id, metadata=meta))
        return out

    def as_query_engine(self, **kwargs: Any) -> "NusaStackLlamaQueryEngine":
        return NusaStackLlamaQueryEngine(
            retriever=self,
            pipeline=self.client._pipeline,
            base_url=self.client.base_url,
            **kwargs,
        )


class NusaStackLlamaQueryEngine:
    """End-to-end guarded RAG + NusaVerif query engine matching LlamaIndex `.query()` contract."""

    def __init__(
        self,
        retriever: NusaStackLlamaRetriever | None = None,
        *,
        corpus: list[str | dict[str, Any]] | None = None,
        pipeline: Any | None = None,
        base_url: str | None = None,
        use_agent: bool = True,
        verify: bool = True,
        redact_pii: bool = True,
        top_k: int = 3,
        dim: int = 384,
    ) -> None:
        if retriever is None:
            retriever = NusaStackLlamaRetriever(
                corpus=list(corpus or []),
                pipeline=pipeline,
                base_url=base_url,
                top_k=top_k,
                dim=dim,
            )
        self.retriever = retriever
        self.client = _LlamaNusaClient(pipeline=pipeline or retriever.client._pipeline, base_url=base_url or retriever.client.base_url)
        self.use_agent = use_agent
        self.verify = verify
        self.redact_pii = redact_pii
        self.top_k = top_k
        self.dim = dim

    def query(self, query_or_bundle: Any) -> NusaQueryResponse:
        query_str = str(getattr(query_or_bundle, "query_str", query_or_bundle))
        if self.client.base_url:
            res = self.client.post_json(
                "/v1/pipeline",
                {
                    "query": query_str,
                    "corpus": self.retriever.corpus,
                    "use_agent": self.use_agent,
                    "top_k": self.top_k,
                    "dim": self.dim,
                    "redact_pii": self.redact_pii,
                },
            )
        else:
            res = self.client.get_pipeline().run(
                query=query_str,
                corpus=self.retriever.corpus,
                use_agent=self.use_agent,
                top_k=self.top_k,
                embed_dim=self.dim,
                redact_pii=self.redact_pii,
                verify_answer=self.verify,
            )

        if res.get("status") == "blocked":
            answer = "Permintaan diblokir oleh TamengNusa Guard karena terindikasi ancaman keamanan."
        else:
            answer = str(res.get("final_answer") or res.get("answer") or "")

        source_nodes = [
            _make_node_with_score(
                text=str(h.get("text") or ""),
                score=float(h.get("score") or 0.0),
                doc_id=str(h.get("id") or f"nusa-{idx}"),
                metadata={k: v for k, v in h.items() if k not in ("text", "score")},
            )
            for idx, h in enumerate(res.get("retrieved") or [])
        ]
        return NusaQueryResponse(
            response=answer,
            source_nodes=source_nodes,
            metadata={
                "status": res.get("status"),
                "guard_input": res.get("guard_input"),
                "verification": res.get("verification"),
                "timings_ms": res.get("timings_ms"),
            },
        )


class NusaStackLlamaToolSpec:
    """LlamaIndex ToolSpec exposing NusaStack guard, retrieval, verification & specialist routing."""

    spec_functions = ["guard_text", "retrieve_context", "verify_answer", "route_domain", "consult_specialist"]

    def __init__(self, *, pipeline: Any | None = None, base_url: str | None = None) -> None:
        self.client = _LlamaNusaClient(pipeline=pipeline, base_url=base_url)

    def guard_text(self, text: str, redact: bool = True) -> dict[str, Any]:
        if self.client.base_url:
            return self.client.post_json("/v1/guard", {"text": text, "redact": redact})
        return self.client.get_pipeline().guard.inspect(text, redact=redact)

    def retrieve_context(self, query: str, corpus: list[str], top_k: int = 3, dim: int = 384) -> list[dict[str, Any]]:
        if self.client.base_url:
            return self.client.post_json("/v1/retrieve", {"query": query, "corpus": corpus, "top_k": top_k, "dim": dim}).get("hits", [])
        return self.client.get_pipeline().retriever.search(query, corpus=corpus, top_k=top_k, dim=dim)

    def verify_answer(self, context: str, answer: str, question: str = "") -> dict[str, Any]:
        if self.client.base_url:
            return self.client.post_json("/v1/verify", {"context": context, "question": question, "answer": answer})
        return self.client.get_pipeline().verifier.verify(context=context, question=question, answer=answer)

    def route_domain(self, query: str, prefer_8b: bool | None = None) -> dict[str, Any]:
        if self.client.base_url:
            payload: dict[str, Any] = {"query": query}
            if prefer_8b is not None:
                payload["prefer_8b"] = prefer_8b
            return self.client.post_json("/v1/specialists/route", payload)
        return self.client.get_pipeline().specialists.route(query, prefer_8b=prefer_8b)

    def consult_specialist(self, query: str, domain: str = "auto", model_tier: str = "auto") -> dict[str, Any]:
        if self.client.base_url:
            return self.client.post_json("/v1/specialists/consult", {"query": query, "domain": domain, "model_tier": model_tier})
        return self.client.get_pipeline().specialists.consult(query, domain=domain, model_tier=model_tier)

    def to_tool_list(self, as_native: bool = False) -> list[Any]:
        entries = []
        for fn_name in self.spec_functions:
            fn = getattr(self, fn_name)
            if as_native and _LIFunctionTool is not None:
                entries.append(_LIFunctionTool.from_defaults(fn=fn, name=f"nusastack_{fn_name}"))
            else:
                entries.append({"name": f"nusastack_{fn_name}", "fn": fn})
        return entries


__all__ = [
    "HAS_LLAMA_INDEX",
    "NusaLlamaNode",
    "NusaNodeWithScore",
    "NusaQueryResponse",
    "NusaStackLlamaRetriever",
    "NusaStackLlamaQueryEngine",
    "NusaStackLlamaToolSpec",
]
