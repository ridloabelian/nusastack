"""Stage 4 Token-Level RAG Hallucination Verifier backed by NusaVerif-mmBERT ONNX QUInt8."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .bpe import MetaspaceBPE
from .registry import MODEL_SPECS, make_ort_session, resolve_model_dir


@dataclass
class VerifierConfig:
    """Configuration for `NusaVerifier`."""

    model_dir: str | Path | None = None
    verify_hashes: bool = True
    threshold: float | None = None
    max_length: int | None = None
    cache_dir: str | Path | None = None


class NusaVerifier:
    """Bilingual (Indonesian/English) token-level RAG faithfulness verifier."""

    def __init__(self, config: VerifierConfig | None = None, **kwargs: Any) -> None:
        self.config = config or VerifierConfig(**kwargs)
        root = resolve_model_dir(
            "verif",
            local_dir=self.config.model_dir,
            verify_hashes=self.config.verify_hashes,
            cache_dir=self.config.cache_dir,
        )
        spec = MODEL_SPECS["verif"]
        self.model_dir = root
        cfg_path = root / spec["config_relpath"]
        self.verif_cfg: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.threshold: float = float(
            self.config.threshold
            if self.config.threshold is not None
            else self.verif_cfg.get("recommended_threshold", 0.4)
        )
        self.max_length: int = int(
            self.config.max_length
            if self.config.max_length is not None
            else self.verif_cfg.get("max_length", 2048)
        )
        self.halluc_idx: int = int(self.verif_cfg.get("hallucinated_label_id", 1))
        self.tokenizer = MetaspaceBPE(root / spec["tokenizer_relpath"], config=self.verif_cfg)
        self.session = make_ort_session(root / spec["onnx_relpath"])

    def verify(
        self,
        context: str,
        question: str,
        answer: str,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        """Score every answer token against `context` and merge hallucinated char spans."""
        thr = float(self.threshold if threshold is None else threshold)
        enc = self.tokenizer.encode_pair(context, question, answer, max_length=self.max_length)
        ids = np.array([enc["input_ids"]], dtype=np.int64)
        mask = np.array([enc["attention_mask"]], dtype=np.int64)

        logits = self.session.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0][0].astype(np.float32)
        logits -= np.max(logits, axis=-1, keepdims=True)
        exps = np.exp(logits)
        probs = exps / np.maximum(np.sum(exps, axis=-1, keepdims=True), 1e-12)
        hall_probs = probs[:, self.halluc_idx]

        raw_hits: list[tuple[int, int, float]] = []
        max_prob = 0.0
        for tok_i, (cs, ce) in zip(enc["b_indices"], enc["b_offsets"]):
            if ce <= cs:
                continue
            p = float(hall_probs[tok_i])
            if p > max_prob:
                max_prob = p
            if p >= thr:
                raw_hits.append((cs, ce, p))

        merged_spans: list[dict[str, Any]] = []
        for cs, ce, p in raw_hits:
            if not merged_spans:
                merged_spans.append({"start": cs, "end": ce, "max_prob": p, "probs": [p]})
                continue
            prev = merged_spans[-1]
            gap = answer[prev["end"] : cs]
            if cs <= prev["end"] or re.fullmatch(r"[\s,.:;-]{0,2}", gap):
                prev["end"] = max(prev["end"], ce)
                prev["max_prob"] = max(prev["max_prob"], p)
                prev["probs"].append(p)
            else:
                merged_spans.append({"start": cs, "end": ce, "max_prob": p, "probs": [p]})

        flagged_spans: list[dict[str, Any]] = []
        for sp in merged_spans:
            raw_slice = answer[sp["start"] : sp["end"]]
            if not raw_slice.strip():
                continue
            lead_ws = len(raw_slice) - len(raw_slice.lstrip())
            trail_ws = len(raw_slice) - len(raw_slice.rstrip())
            s_trim = sp["start"] + lead_ws
            e_trim = sp["end"] - trail_ws
            if e_trim <= s_trim:
                continue
            flagged_spans.append(
                {
                    "start": s_trim,
                    "end": e_trim,
                    "text": answer[s_trim:e_trim],
                    "confidence": round(float(np.mean(sp["probs"])), 4),
                    "peak_prob": round(float(sp["max_prob"]), 4),
                }
            )

        is_faithful = len(flagged_spans) == 0
        return {
            "verdict": "faithful" if is_faithful else "hallucinated",
            "is_faithful": is_faithful,
            "threshold": thr,
            "max_hallucination_prob": round(max_prob, 4),
            "flagged_spans": flagged_spans,
            "answer_token_count": len(enc["b_indices"]),
        }
