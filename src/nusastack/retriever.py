"""Stage 2 Indonesian Semantic Retriever backed by NusaRAG-mmBERT-Embed ONNX QUInt8."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .bpe import MetaspaceBPE
from .registry import MODEL_SPECS, make_ort_session, resolve_model_dir

VALID_MATRYOSHKA_DIMS = (384, 256, 128, 64)


@dataclass
class RetrieverConfig:
    """Configuration for `NusaRetriever`."""

    model_dir: str | Path | None = None
    verify_hashes: bool = True
    max_length: int = 512
    dim: int = 384
    batch_size: int = 16
    cache_dir: str | Path | None = None


class NusaRetriever:
    """Matryoshka-enabled (384/256/128/64d) Indonesian bi-encoder ONNX retriever."""

    def __init__(self, config: RetrieverConfig | None = None, **kwargs: Any) -> None:
        self.config = config or RetrieverConfig(**kwargs)
        if self.config.dim not in VALID_MATRYOSHKA_DIMS:
            raise ValueError(f"dim must be one of {VALID_MATRYOSHKA_DIMS}, got {self.config.dim}")
        root = resolve_model_dir(
            "embed",
            local_dir=self.config.model_dir,
            verify_hashes=self.config.verify_hashes,
            cache_dir=self.config.cache_dir,
        )
        spec = MODEL_SPECS["embed"]
        self.model_dir = root
        self.tokenizer = MetaspaceBPE(root / spec["tokenizer_relpath"])
        self.session = make_ort_session(root / spec["onnx_relpath"])

    @staticmethod
    def _format_texts(texts: list[str], prefix: str) -> list[str]:
        formatted: list[str] = []
        for item in texts:
            stripped = item.lstrip()
            if stripped.startswith(("query:", "passage:")):
                formatted.append(item)
            else:
                formatted.append(f"{prefix}{item}")
        return formatted

    def embed(
        self,
        texts: list[str],
        prefix: str = "query: ",
        dim: int | None = None,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Compute L2-normalized Matryoshka embeddings for a list of strings."""
        target_dim = dim if dim is not None else self.config.dim
        if target_dim not in VALID_MATRYOSHKA_DIMS:
            raise ValueError(f"dim must be one of {VALID_MATRYOSHKA_DIMS}, got {target_dim}")
        if not texts:
            return np.zeros((0, target_dim), dtype=np.float32)

        bs = batch_size if batch_size is not None else self.config.batch_size
        prefixed = self._format_texts(texts, prefix=prefix)
        chunks: list[np.ndarray] = []
        for start in range(0, len(prefixed), bs):
            batch_texts = prefixed[start : start + bs]
            ids, mask = self.tokenizer.encode_batch(batch_texts, max_length=self.config.max_length)
            emb = self.session.run(
                ["sentence_embedding"],
                {"input_ids": ids, "attention_mask": mask},
            )[0][:, :target_dim].astype(np.float32)
            norms = np.linalg.norm(emb, axis=-1, keepdims=True)
            chunks.append(emb / np.maximum(norms, 1e-12))
        return np.vstack(chunks)

    def search(
        self,
        query: str,
        corpus: list[str | dict[str, Any]],
        top_k: int = 5,
        dim: int | None = None,
        doc_embeddings: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        """Rank `corpus` strings or `{id, text, ...}` dicts against `query`."""
        if not corpus:
            return []
        target_dim = dim if dim is not None else self.config.dim
        texts = [item if isinstance(item, str) else str(item.get("text", "")) for item in corpus]
        d_emb = (
            doc_embeddings[:, :target_dim]
            if doc_embeddings is not None
            else self.embed(texts, prefix="passage: ", dim=target_dim)
        )
        q_emb = self.embed([query], prefix="query: ", dim=target_dim)[0]
        scores = d_emb @ q_emb
        k = max(1, min(top_k, len(corpus)))
        order = np.argsort(-scores)[:k]

        results: list[dict[str, Any]] = []
        for idx in order:
            raw = corpus[int(idx)]
            entry: dict[str, Any] = {
                "index": int(idx),
                "score": round(float(scores[int(idx)]), 4),
                "text": texts[int(idx)],
            }
            if isinstance(raw, dict):
                if "id" in raw:
                    entry["id"] = raw["id"]
                if "title" in raw:
                    entry["title"] = raw["title"]
            results.append(entry)
        return results


class NusaCorpusIndex:
    """In-memory vector index caching passage embeddings for repeated RAG queries."""

    def __init__(self, retriever: NusaRetriever, dim: int | None = None) -> None:
        self.retriever = retriever
        self.dim = dim if dim is not None else retriever.config.dim
        self.docs: list[str | dict[str, Any]] = []
        self._embeddings: np.ndarray | None = None

    def add(self, docs: list[str | dict[str, Any]]) -> int:
        if not docs:
            return 0
        texts = [d if isinstance(d, str) else str(d.get("text", "")) for d in docs]
        new_emb = self.retriever.embed(texts, prefix="passage: ", dim=self.dim)
        self.docs.extend(docs)
        self._embeddings = new_emb if self._embeddings is None else np.vstack([self._embeddings, new_emb])
        return len(docs)

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if not self.docs or self._embeddings is None:
            return []
        return self.retriever.search(
            query=query,
            corpus=self.docs,
            top_k=top_k,
            dim=self.dim,
            doc_embeddings=self._embeddings,
        )
