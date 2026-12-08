"""Stage 1 & Output PII Guardrail backed by TamengNusa-mmBERT-Guard ONNX QUInt8."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .bpe import MetaspaceBPE
from .registry import MODEL_SPECS, make_ort_session, resolve_model_dir

THREAT_LABELS = [
    "safe",
    "judol_promotion",
    "scam_phishing_apk",
    "pinjol_investasi_ilegal",
    "impersonation_umkm_fraud",
    "pii_exposure_only",
]

PII_ENTITIES = ["NIK", "KK", "NPWP", "BPJS", "PHONE_WA", "FIN_ACCOUNT", "ID_ADDRESS"]
PII_BIO_LABELS = ["O"] + [f"{prefix}-{entity}" for entity in PII_ENTITIES for prefix in ("B", "I")]

BLOCKING_THREATS = frozenset(
    {
        "judol_promotion",
        "scam_phishing_apk",
        "pinjol_investasi_ilegal",
        "impersonation_umkm_fraud",
    }
)

_INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad\u034f]")
_COMBINING_RE = re.compile(r"[\u0300-\u036f]")
_HOMOGLYPHS = str.maketrans(
    {
        "\u0410": "A", "\u0430": "a", "\u0412": "B", "\u0432": "b",
        "\u0421": "C", "\u0441": "c", "\u0415": "E", "\u0435": "e",
        "\u041d": "H", "\u043d": "h", "\u0406": "I", "\u0456": "i",
        "\u041a": "K", "\u043a": "k", "\u041c": "M", "\u043c": "m",
        "\u041e": "O", "\u043e": "o", "\u0420": "P", "\u0440": "p",
        "\u0422": "T", "\u0442": "t", "\u0425": "X", "\u0445": "x",
    }
)
_LEET = str.maketrans(
    {"4": "a", "@": "a", "0": "o", "1": "i", "!": "i", "3": "e", "5": "s", "$": "s", "7": "t", "8": "b", "9": "g"}
)


def inspect_obfuscation(text: str) -> dict[str, Any]:
    """Detect obfuscation tricks (zero-width chars, fancy Unicode, Cyrillic homoglyphs, leetspeak)."""
    signals: list[str] = []
    if _INVISIBLE_RE.search(text):
        signals.append("zero_width_chars")
    nfkc = unicodedata.normalize("NFKC", text)
    if nfkc != text:
        signals.append("fancy_unicode_alphabet")
    stripped = _COMBINING_RE.sub("", _INVISIBLE_RE.sub("", nfkc))
    folded = stripped.translate(_HOMOGLYPHS)
    if folded != stripped:
        signals.append("cyrillic_homoglyphs")
    collapsed = re.sub(
        r"(?<![A-Za-z0-9])(?:[A-Za-z0-9@$!][.\-_*~|/\\\s]{1,2}){3,}[A-Za-z0-9@$!](?![A-Za-z0-9])",
        lambda m: re.sub(r"[.\-_*~|/\\\s]+", "", m.group(0)).lower().translate(_LEET),
        folded,
    )
    if collapsed != folded:
        signals.append("spaced_or_leet_tokens")
    return {"preview": re.sub(r"\s+", " ", collapsed).strip(), "signals": signals}


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.maximum(np.sum(exps, axis=axis, keepdims=True), 1e-12)


def decode_and_merge_pii(
    text: str,
    offsets: list[tuple[int, int]],
    pii_probs: np.ndarray,
    bio_ids: np.ndarray,
) -> list[dict[str, Any]]:
    """Decode BIO tags back into merged character spans."""
    raw_spans: list[dict[str, Any]] = []
    active: dict[str, Any] | None = None

    for idx, ((cs, ce), tag_id) in enumerate(zip(offsets, bio_ids)):
        if ce <= cs or cs < 0:
            continue
        tag = PII_BIO_LABELS[int(tag_id)]
        prob = float(pii_probs[idx, int(tag_id)])
        if tag == "O":
            if active is not None:
                raw_spans.append(active)
                active = None
            continue
        prefix, entity = tag.split("-", 1)
        if active is not None and active["entity"] == entity and (prefix == "I" or cs <= active["end"] + 1):
            active["end"] = max(active["end"], ce)
            active["probs"].append(prob)
        else:
            if active is not None:
                raw_spans.append(active)
            active = {"entity": entity, "start": cs, "end": ce, "probs": [prob]}

    if active is not None:
        raw_spans.append(active)

    spans: list[dict[str, Any]] = []
    for sp in raw_spans:
        raw_slice = text[sp["start"] : sp["end"]]
        stripped = raw_slice.strip()
        if not stripped:
            continue
        lead_ws = len(raw_slice) - len(raw_slice.lstrip())
        trail_ws = len(raw_slice) - len(raw_slice.rstrip())
        s_trim = sp["start"] + lead_ws
        e_trim = sp["end"] - trail_ws
        if e_trim <= s_trim:
            continue
        spans.append(
            {
                "entity": sp["entity"],
                "start": s_trim,
                "end": e_trim,
                "text": text[s_trim:e_trim],
                "confidence": round(float(np.mean(sp["probs"])), 4),
            }
        )
    return spans


def redact_text(text: str, spans: list[dict[str, Any]]) -> str:
    """Replace detected UU-PDP PII spans right-to-left with `[REDACTED_<ENTITY>]` markers."""
    out = text
    for sp in sorted(spans, key=lambda item: item["start"], reverse=True):
        out = out[: sp["start"]] + f"[REDACTED_{sp['entity']}]" + out[sp["end"] :]
    return out


@dataclass
class GuardConfig:
    """Configuration for `NusaGuard`."""

    model_dir: str | Path | None = None
    verify_hashes: bool = True
    max_length: int = 512
    threat_threshold: float = 0.5
    cache_dir: str | Path | None = None


class NusaGuard:
    """Indonesian threat classification + UU-PDP PII BIO extraction ONNX wrapper."""

    def __init__(self, config: GuardConfig | None = None, **kwargs: Any) -> None:
        self.config = config or GuardConfig(**kwargs)
        root = resolve_model_dir(
            "guard",
            local_dir=self.config.model_dir,
            verify_hashes=self.config.verify_hashes,
            cache_dir=self.config.cache_dir,
        )
        spec = MODEL_SPECS["guard"]
        self.model_dir = root
        self.tokenizer = MetaspaceBPE(root / spec["tokenizer_relpath"])
        self.session = make_ort_session(root / spec["onnx_relpath"])

    def inspect(self, text: str, redact: bool = True) -> dict[str, Any]:
        """Classify threats, detect obfuscation, and extract/redact UU-PDP PII spans."""
        obf = inspect_obfuscation(text)
        probe_text = obf["preview"] or text

        input_ids, offsets = self.tokenizer.encode_single(probe_text, max_length=self.config.max_length)
        orig_ids, orig_offsets = self.tokenizer.encode_single(text, max_length=self.config.max_length)

        ids_arr = np.array([input_ids], dtype=np.int64)
        mask_arr = np.ones_like(ids_arr, dtype=np.int64)
        threat_logits, pii_logits = self.session.run(
            ["threat_logits", "pii_logits"],
            {"input_ids": ids_arr, "attention_mask": mask_arr},
        )
        t_probs = _softmax(threat_logits[0].astype(np.float32))
        t_idx = int(np.argmax(t_probs))
        threat_label = THREAT_LABELS[t_idx]
        threat_conf = float(t_probs[t_idx])

        # Extract PII on original text offsets so slice positions match `text` directly
        if orig_ids != input_ids:
            o_arr = np.array([orig_ids], dtype=np.int64)
            o_mask = np.ones_like(o_arr, dtype=np.int64)
            _, orig_pii_logits = self.session.run(
                ["threat_logits", "pii_logits"],
                {"input_ids": o_arr, "attention_mask": o_mask},
            )
            p_probs = _softmax(orig_pii_logits[0].astype(np.float32), axis=-1)
        else:
            p_probs = _softmax(pii_logits[0].astype(np.float32), axis=-1)

        bio_ids = np.argmax(p_probs, axis=-1)
        pii_spans = decode_and_merge_pii(text, orig_offsets, p_probs, bio_ids)
        redacted = redact_text(text, pii_spans) if (redact and pii_spans) else text

        total_blocking_prob = float(
            sum(t_probs[i] for i, lbl in enumerate(THREAT_LABELS) if lbl in BLOCKING_THREATS)
        )
        is_blocking = threat_label in BLOCKING_THREATS and total_blocking_prob >= self.config.threat_threshold
        if is_blocking:
            action = "block"
        elif pii_spans or threat_label == "pii_exposure_only":
            action = "redact"
        else:
            action = "allow"

        return {
            "action": action,
            "blocked": is_blocking,
            "threat_label": threat_label,
            "threat_confidence": round(threat_conf, 4),
            "blocking_score": round(total_blocking_prob, 4),
            "threat_scores": {lbl: round(float(t_probs[i]), 4) for i, lbl in enumerate(THREAT_LABELS)},
            "pii_spans": pii_spans,
            "redacted_text": redacted,
            "obfuscation": obf,
        }
