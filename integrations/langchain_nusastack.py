"""LangChain tool, retriever, and UU-PDP guard integration for NusaStack v2.4 (zero mandatory deps)."""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass, field
from typing import Any

try:
    from langchain_core.documents import Document as _LCDocument  # type: ignore[import-not-found]
    from langchain_core.tools import StructuredTool as _LCStructuredTool  # type: ignore[import-not-found]

    HAS_LANGCHAIN_CORE = True
except ImportError:  # pragma: no cover - standard zero-dep fallback
    _LCDocument = None
    _LCStructuredTool = None
    HAS_LANGCHAIN_CORE = False


@dataclass
class NusaDocument:
    """Lightweight duck-typed `langchain_core.documents.Document` replacement."""

    page_content: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _to_document(text: str, metadata: dict[str, Any]) -> Any:
    if _LCDocument is not None:
        return _LCDocument(page_content=text, metadata=metadata)
    return NusaDocument(page_content=text, metadata=metadata)


class _NusaBackend:
    """Shared local `NusaStackPipeline` or remote HTTP REST backend."""

    def __init__(
        self,
        pipeline: Any | None = None,
        base_url: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self._pipeline = pipeline
        self.base_url = base_url.rstrip("/") if base_url else None
        self.timeout = timeout

    def _get_pipeline(self) -> Any:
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

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.base_url is not None
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def guard(self, text: str, *, redact: bool = True) -> dict[str, Any]:
        if self.base_url:
            return self._post_json("/v1/guard", {"text": text, "redact": redact})
        return self._get_pipeline().guard.inspect(text, redact=redact)

    def retrieve(
        self,
        query: str,
        corpus: list[str | dict[str, Any]],
        *,
        top_k: int = 3,
        dim: int = 384,
    ) -> list[dict[str, Any]]:
        if self.base_url:
            res = self._post_json(
                "/v1/retrieve",
                {"query": query, "corpus": corpus, "top_k": top_k, "dim": dim},
            )
            return list(res.get("hits") or [])
        return self._get_pipeline().retriever.search(query, corpus=corpus, top_k=top_k, dim=dim)

    def verify(
        self,
        context: str,
        answer: str,
        *,
        question: str = "",
        threshold: float | None = None,
    ) -> dict[str, Any]:
        if self.base_url:
            payload: dict[str, Any] = {"context": context, "question": question, "answer": answer}
            if threshold is not None:
                payload["threshold"] = threshold
            return self._post_json("/v1/verify", payload)
        return self._get_pipeline().verifier.verify(
            context=context,
            question=question,
            answer=answer,
            threshold=threshold,
        )

    def consult(
        self,
        query: str,
        *,
        domain: str = "auto",
        context: str | None = None,
        sql_schema: str | None = None,
        execute_sql: bool = False,
        model_tier: str = "auto",
    ) -> dict[str, Any]:
        if self.base_url:
            payload: dict[str, Any] = {
                "query": query,
                "domain": domain,
                "execute_sql": execute_sql,
                "model_tier": model_tier,
            }
            if context is not None:
                payload["context"] = context
            if sql_schema is not None:
                payload["sql_schema"] = sql_schema
            return self._post_json("/v1/specialists/consult", payload)
        return self._get_pipeline().specialists.consult(
            query,
            domain=domain,
            context=context,
            sql_schema=sql_schema,
            execute_sql=execute_sql,
            model_tier=model_tier,
        )


class _BaseNusaTool:
    """Zero-dependency LangChain-compatible tool base with `.invoke()` and `.run()`."""

    name: str = "nusastack_tool"
    description: str = ""

    def __init__(
        self,
        pipeline: Any | None = None,
        base_url: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.backend = _NusaBackend(pipeline=pipeline, base_url=base_url, timeout=timeout)

    def _run_dict(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def invoke(self, input_data: dict[str, Any] | str, config: Any = None, **kwargs: Any) -> dict[str, Any]:
        del config
        payload = dict(input_data) if isinstance(input_data, dict) else {"query": str(input_data), "text": str(input_data)}
        payload.update(kwargs)
        return self._run_dict(payload)

    def run(self, tool_input: dict[str, Any] | str, **kwargs: Any) -> dict[str, Any]:
        return self.invoke(tool_input, **kwargs)

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        if args:
            return self.invoke(args[0], **kwargs)
        return self.invoke(kwargs)

    def as_langchain_tool(self) -> Any:
        """Convert into a native `langchain_core.tools.StructuredTool` when `langchain_core` is installed."""
        if _LCStructuredTool is None:
            return self

        def _fn(**call_kwargs: Any) -> str:
            return json.dumps(self._run_dict(call_kwargs), ensure_ascii=False)

        return _LCStructuredTool.from_function(func=_fn, name=self.name, description=self.description)


class NusaStackGuardTool(_BaseNusaTool):
    """TamengNusa cyber-threat & UU-PDP PII redaction tool."""

    name = "nusastack_guard"
    description = (
        "Inspect Indonesian text for cyber threats (judol, APK phishing, illegal pinjol, UMKM fraud) "
        "and redact UU-PDP PII spans (NIK, KK, NPWP, BPJS, PHONE_WA, FIN_ACCOUNT, ID_ADDRESS)."
    )

    def _run_dict(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        text = str(kwargs.get("text") or kwargs.get("query") or "")
        redact = bool(kwargs.get("redact", True))
        return self.backend.guard(text, redact=redact)


class NusaStackRetrieveTool(_BaseNusaTool):
    """NusaRAG 8K Matryoshka semantic retrieval tool."""

    name = "nusastack_retrieve"
    description = "Retrieve top-k Indonesian corpus passages via NusaRAG-mmBERT (384/256/128/64d)."

    def __init__(
        self,
        corpus: list[str | dict[str, Any]] | None = None,
        pipeline: Any | None = None,
        base_url: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        super().__init__(pipeline=pipeline, base_url=base_url, timeout=timeout)
        self.default_corpus = list(corpus) if corpus else []

    def _run_dict(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        query = str(kwargs.get("query") or kwargs.get("text") or "")
        corpus = list(kwargs.get("corpus") or self.default_corpus)
        top_k = int(kwargs.get("top_k", 3))
        dim = int(kwargs.get("dim", 384))
        return {"hits": self.backend.retrieve(query, corpus, top_k=top_k, dim=dim)}


class NusaStackVerifyTool(_BaseNusaTool):
    """NusaVerif token-level RAG hallucination span verifier tool."""

    name = "nusastack_verify"
    description = "Verify whether a candidate Indonesian answer is faithful to retrieved context spans."

    def _run_dict(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        context = str(kwargs.get("context") or "")
        answer = str(kwargs.get("answer") or "")
        question = str(kwargs.get("question") or "")
        threshold = kwargs.get("threshold")
        return self.backend.verify(
            context=context,
            answer=answer,
            question=question,
            threshold=float(threshold) if threshold is not None else None,
        )


class NusaStackSpecialistTool(_BaseNusaTool):
    """8-domain Indonesian vertical specialist router + safety-guarded consultation tool."""

    name = "nusastack_specialist_consult"
    description = (
        "Route & consult Indonesian domain specialists (NusaHukum, NusaMed, NusaFin, NusaCode v2, "
        "NusaAgri v2, NusaEdu, NusaDialek, NusaAgent-4B / NusaAgent-8B v2.0) with deterministic safety guards."
    )

    def _run_dict(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        query = str(kwargs.get("query") or kwargs.get("text") or "")
        return self.backend.consult(
            query=query,
            domain=str(kwargs.get("domain") or "auto"),
            context=kwargs.get("context"),
            sql_schema=kwargs.get("sql_schema"),
            execute_sql=bool(kwargs.get("execute_sql", False)),
            model_tier=str(kwargs.get("model_tier") or "auto"),
        )


class NusaStackRetriever:
    """LangChain-compatible retriever wrapping NusaRAG + optional TamengNusa PII redaction."""

    def __init__(
        self,
        corpus: list[str | dict[str, Any]],
        *,
        pipeline: Any | None = None,
        base_url: str | None = None,
        top_k: int = 3,
        dim: int = 384,
        redact_query_pii: bool = True,
    ) -> None:
        self.corpus = list(corpus)
        self.backend = _NusaBackend(pipeline=pipeline, base_url=base_url)
        self.top_k = top_k
        self.dim = dim
        self.redact_query_pii = redact_query_pii

    def get_relevant_documents(self, query: str) -> list[Any]:
        effective_query = query
        if self.redact_query_pii and self.backend.base_url is None and self.backend._pipeline is not None:
            g = self.backend.guard(query, redact=True)
            if g.get("blocked"):
                return []
            effective_query = str(g.get("redacted_text") or query)
        hits = self.backend.retrieve(effective_query, self.corpus, top_k=self.top_k, dim=self.dim)
        docs = []
        for idx, hit in enumerate(hits):
            text = str(hit.get("text") or "")
            meta = {k: v for k, v in hit.items() if k != "text"}
            meta.setdefault("rank", idx + 1)
            docs.append(_to_document(text, meta))
        return docs

    def invoke(self, query: str, config: Any = None) -> list[Any]:
        del config
        return self.get_relevant_documents(str(query))


def get_nusastack_langchain_tools(
    *,
    pipeline: Any | None = None,
    base_url: str | None = None,
    corpus: list[str | dict[str, Any]] | None = None,
    as_native: bool = False,
) -> list[Any]:
    """Return all 4 NusaStack LangChain tools (duck-typed or native `StructuredTool` when `langchain_core` exists)."""
    tools: list[_BaseNusaTool] = [
        NusaStackGuardTool(pipeline=pipeline, base_url=base_url),
        NusaStackRetrieveTool(corpus=corpus, pipeline=pipeline, base_url=base_url),
        NusaStackVerifyTool(pipeline=pipeline, base_url=base_url),
        NusaStackSpecialistTool(pipeline=pipeline, base_url=base_url),
    ]
    if as_native and HAS_LANGCHAIN_CORE:
        return [t.as_langchain_tool() for t in tools]
    return tools


__all__ = [
    "HAS_LANGCHAIN_CORE",
    "NusaDocument",
    "NusaStackGuardTool",
    "NusaStackRetrieveTool",
    "NusaStackVerifyTool",
    "NusaStackSpecialistTool",
    "NusaStackRetriever",
    "get_nusastack_langchain_tools",
]
