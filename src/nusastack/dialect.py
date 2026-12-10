"""Stage 1.5 Indonesian Regional Language, Register & Code-Switch Normalization adapter (NusaDialek-4B)."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

NUSADIALEK_VARIETIES: tuple[str, ...] = (
    "jawa",
    "sunda",
    "minang",
    "bali",
    "batak_toba",
    "bugis_makassar",
    "banjar",
    "betawi_cs",
)

_DIALECT_LEXICON: dict[str, dict[str, Any]] = {
    "jawa": {
        "cues": ("piro", "pira", "rego", "regane", "piye", "kepiye", "kowe", "sampeyan", "panjenengan", "kula", "dalem", "monggo", "matur nuwun", "iso", "ora", "arep", "tuku", "mundhut", "bayar", "neng", "ning"),
        "polite_markers": ("panjenengan", "kula", "dalem", "matur nuwun", "sugeng", "nyuwun", "mundhut", "paring"),
        "replacements": {
            "piro": "berapa", "pira": "berapa", "regane": "harganya", "rego": "harga",
            "piye": "bagaimana", "kepiye": "bagaimana", "kowe": "Anda", "sampeyan": "Anda",
            "kula": "saya", "aku": "saya", "arep": "ingin", "tuku": "membeli",
            "iso": "bisa", "ora": "tidak", "gawe": "membuat", "nganggo": "menggunakan",
            "bayar": "membayar", "ongkir": "ongkos kirim", "neng": "ke", "ning": "ke",
        },
    },
    "sunda": {
        "cues": ("punten", "sabaraha", "kumaha", "teu", "henteu", "abdi", "simkuring", "maneh", "salira", "hoyong", "meser", "ngagaleuh", "hatur nuhun", "tiasa", "atos", "parantos", "kang", "teh"),
        "polite_markers": ("punten", "abdi", "simkuring", "salira", "hatur nuhun", "tiasa", "ngagaleuh", "parantos"),
        "replacements": {
            "punten": "permisi", "sabaraha": "berapa", "kumaha": "bagaimana",
            "teu": "tidak", "henteu": "tidak", "abdi": "saya", "simkuring": "saya",
            "hoyong": "ingin", "meser": "membeli", "ngagaleuh": "membeli",
            "tiasa": "bisa", "atos": "sudah", "parantos": "sudah", "hatur nuhun": "terima kasih",
        },
    },
    "minang": {
        "cues": ("bara", "baa", "ambo", "sanak", "uda", "uni", "indak", "ndak", "lai", "bilo", "tarimo kasih", "bali", "mambali"),
        "polite_markers": ("sanak", "uda", "uni", "ambo", "tarimo kasih"),
        "replacements": {
            "bara": "berapa", "baa": "bagaimana", "ambo": "saya", "indak": "tidak",
            "ndak": "tidak", "lai": "bisa", "bilo": "kapan", "mambali": "membeli",
            "harago": "harga", "tarimo kasih": "terima kasih",
        },
    },
    "bali": {
        "cues": ("tiang", "niki", "kuda", "kenken", "matur suksma", "nunas", "ngajeng", "dumun", "sampun", "ten", "ring"),
        "polite_markers": ("tiang", "ratu", "ida", "nunas", "matur suksma", "sampun"),
        "replacements": {
            "tiang": "saya", "kuda": "berapa", "kenken": "bagaimana", "niki": "ini",
            "sampun": "sudah", "ten": "tidak", "ring": "di", "nunas": "mohon",
            "matur suksma": "terima kasih",
        },
    },
    "batak_toba": {
        "cues": ("sadia", "boha", "hamu", "au", "santabi", "mauliate", "dang", "ndang", "tuhor", "manuhor"),
        "polite_markers": ("hamu", "santabi", "amang", "inang", "mauliate"),
        "replacements": {
            "sadia": "berapa", "boha": "bagaimana", "hamu": "Anda", "au": "saya",
            "dang": "tidak", "ndang": "tidak", "manuhor": "membeli", "tuhor": "beli",
            "santabi": "permisi", "mauliate": "terima kasih",
        },
    },
    "bugis_makassar": {
        "cues": ("tabe'", "tabe", "iye'", "siye", "siaga", "pirang", "antekamma", "ri idi'", "daeng", "puang", "tarima kasi", "tena", "de'"),
        "polite_markers": ("tabe'", "tabe", "iye'", "daeng", "puang", "ri idi'"),
        "replacements": {
            "tabe'": "permisi", "tabe": "permisi", "iye'": "ya", "siaga": "berapa",
            "siye": "berapa", "antekamma": "bagaimana", "tena": "tidak", "de'": "tidak",
            "tarima kasi": "terima kasih",
        },
    },
    "banjar": {
        "cues": ("ulun", "pian", "sampiyan", "ikam", "barapa", "kayapa", "kada", "handak", "manukar", "larang"),
        "polite_markers": ("ulun", "pian", "sampiyan"),
        "replacements": {
            "ulun": "saya", "pian": "Anda", "sampiyan": "Anda", "ikam": "kamu",
            "barapa": "berapa", "kayapa": "bagaimana", "kada": "tidak",
            "handak": "ingin", "manukar": "membeli", "larang": "mahal",
        },
    },
    "betawi_cs": {
        "cues": ("gue", "gua", "elu", "lu", "kagak", "gak", "ga", "nggak", "bang", "abang", "mpok", "nanya", "berapaan", "gimana", "check", "order", "transfer", "ongkir", "qris", "kur"),
        "polite_markers": ("bapak", "ibu", "mohon", "terima kasih"),
        "replacements": {
            "gue": "saya", "gua": "saya", "elu": "Anda", "lu": "Anda",
            "kagak": "tidak", "gak": "tidak", "nggak": "tidak",
            "berapaan": "berapa", "gimana": "bagaimana", "nanya": "bertanya",
            "udah": "sudah", "belom": "belum", "ongkir": "ongkos kirim",
        },
    },
}

_INTENT_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("umkm_payment_confirmation", ("qris", "bayar", "transfer", "lunas", "struk", "bukti", "mdr", "rekening")),
    ("umkm_financing_kur", ("kur", "kredit", "pinjaman", "modal", "angsuran", "bunga")),
    ("public_service_licensing", ("nib", "npwp", "bpjs", "ktp", "nik", "skrd", "retribusi", "pajak", "ppn", "izin", "halal")),
    ("logistics_delivery_status", ("resi", "kirim", "pengiriman", "ongkir", "paket", "kurir", "jne", "cod")),
    ("citizen_complaint_feedback", ("rusak", "telat", "keluhan", "komplain", "kecewa", "salah", "batal")),
    ("umkm_order_pricing", ("harga", "piro", "sabaraha", "bara", "kuda", "sadia", "siaga", "barapa", "beli", "order", "stok", "diskon")),
)

_SYSTEM_PROMPT = (
    "Anda adalah NusaDialek-4B v1.0, model bahasa AI ahli linguistik Nusantara untuk "
    "8 varietas bahasa daerah Indonesia (Jawa, Sunda, Minangkabau, Bali, Batak Toba, "
    "Bugis/Makassar, Banjar, dan Betawi/Code-Switching). Keluarkan JSON valid sesuai skema "
    '{"normalized_id", "dialect", "register", "intent", "entities"}.'
)


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    text = (raw_text or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidate = fence.group(1) if fence else text
    if not candidate.startswith("{"):
        s, e = candidate.find("{"), candidate.rfind("}")
        if s != -1 and e > s:
            candidate = candidate[s : e + 1]
    try:
        parsed = json.loads(candidate)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def detect_dialect_and_register(text: str, dialect_hint: str | None = None) -> tuple[str, str]:
    """Detect regional variety (`NUSADIALEK_VARIETIES`) and sociolinguistic register."""
    lower = (text or "").lower()
    tokens = set(re.findall(r"[a-z0-9']+", lower))

    if dialect_hint and dialect_hint in NUSADIALEK_VARIETIES:
        dialect = dialect_hint
    else:
        best_var = "betawi_cs"
        best_score = 0
        for var, spec in _DIALECT_LEXICON.items():
            score = sum(1 for cue in spec["cues"] if (" " in cue and cue in lower) or cue in tokens)
            if score > best_score:
                best_score = score
                best_var = var
        dialect = best_var

    spec = _DIALECT_LEXICON[dialect]
    is_polite = any((" " in mk and mk in lower) or mk in tokens for mk in spec["polite_markers"])
    if dialect == "jawa":
        register = "krama_inggil" if is_polite else "ngoko"
    elif dialect == "sunda":
        register = "lemes" if is_polite else "loma"
    elif dialect == "betawi_cs":
        register = "polite" if is_polite else "code_switch"
    else:
        register = "polite" if is_polite else "casual"
    return dialect, register


def _infer_intent_and_entities(text: str) -> tuple[str, dict[str, Any]]:
    lower = (text or "").lower()
    intent = "umkm_order_pricing"
    for candidate_intent, keywords in _INTENT_RULES:
        if any(kw in lower for kw in keywords):
            intent = candidate_intent
            break

    entities: dict[str, Any] = {}
    amount_m = re.search(r"(?:rp\.?\s*)?(\d+(?:[.,]\d+)?\s*(?:rb|ribu|jt|juta|miliar|k)?)", lower)
    if amount_m and any(ch.isdigit() for ch in amount_m.group(1)):
        entities["amount"] = amount_m.group(1).strip()
    for pay in ("qris", "cod", "transfer", "bi-fast"):
        if pay in lower:
            entities["payment_method"] = pay.upper()
            break
    for svc in ("ppn", "pph", "npwp", "bpjs", "kur", "nib", "ongkir", "skrd"):
        if svc in lower:
            entities["service_or_doc"] = svc.upper()
            break
    return intent, entities


def _apply_lexicon_normalization(text: str, dialect: str) -> str:
    repls = _DIALECT_LEXICON.get(dialect, {}).get("replacements", {})
    words = text.split()
    out: list[str] = []
    for w in words:
        m = re.match(r"^([^A-Za-z0-9']*)([A-Za-z0-9']+)([^A-Za-z0-9']*)$", w)
        if not m:
            out.append(w)
            continue
        lead, core, trail = m.groups()
        mapped = repls.get(core.lower())
        if mapped is not None:
            if out and not lead and mapped in ("Saya", "saya") and out[-1].endswith((".", "?", "!")):
                mapped = mapped.capitalize()
            out.append(f"{lead}{mapped}{trail}")
        else:
            out.append(w)
    normalized = re.sub(r"\s+", " ", " ".join(out)).strip()
    if normalized:
        normalized = normalized[0].upper() + normalized[1:]
    return normalized


@dataclass
class DialectConfig:
    """Configuration for `NusaDialekAdapter`."""

    endpoint_url: str | None = None
    model: str = "hf.co/ridloabelian/nusadialek-qwen3-4b-gguf:Q4_K_M"
    adapter_repo: str = "ridloabelian/nusadialek-qwen3-4b-lora"
    base_model: str = "Qwen/Qwen3-4B-Instruct-2507"
    model_dir: str | Path | None = None
    mode: str = "auto"  # "auto" | "http" | "local" | "fallback"
    allow_fallback: bool = True
    timeout: float = 45.0
    max_new_tokens: int = 256
    temperature: float = 0.1
    api_key: str | None = None
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.endpoint_url is None:
            self.endpoint_url = os.environ.get(
                "NUSASTACK_DIALECT_URL",
                os.environ.get("NUSASTACK_AGENT_URL", "http://127.0.0.1:11434/v1/chat/completions"),
            )
        if self.api_key is None:
            self.api_key = os.environ.get("NUSASTACK_DIALECT_API_KEY")


class NusaDialekAdapter:
    """Regional Nusantara query normalizer -> structured JSON ready for NusaRAG."""

    def __init__(self, config: DialectConfig | None = None, **kwargs: Any) -> None:
        self.config = config or DialectConfig(**kwargs)
        self._model: Any = None
        self._tokenizer: Any = None

    def _ensure_local_model(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                'Local NusaDialek inference requires optional dependencies: pip install "nusastack[agent]" '
                "or point `endpoint_url` to an Ollama/vLLM endpoint running ridloabelian/nusadialek-qwen3-4b-gguf."
            ) from exc

        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        base = AutoModelForCausalLM.from_pretrained(
            self.config.base_model,
            torch_dtype=dtype if torch.cuda.is_available() else torch.float32,
            device_map=self.config.device if torch.cuda.is_available() else None,
        )
        adapter_source = str(self.config.model_dir) if self.config.model_dir else self.config.adapter_repo
        self._model = PeftModel.from_pretrained(base, adapter_source)
        self._model.eval()
        self._tokenizer = AutoTokenizer.from_pretrained(adapter_source)

    @staticmethod
    def _build_rag_query(payload: dict[str, Any]) -> str:
        terms = [str(payload.get("normalized_id") or "").strip()]
        entities = payload.get("entities") or {}
        if isinstance(entities, dict):
            for key in ("service_or_doc", "items", "location", "payment_method", "amount"):
                val = entities.get(key)
                if isinstance(val, list):
                    terms.extend(str(x) for x in val if x)
                elif val:
                    terms.append(str(val))
        return " ".join(t for t in terms if t).strip()

    def fallback_normalize(self, text: str, dialect: str | None = None) -> dict[str, Any]:
        """Deterministic linguistic lexicon normalization for offline/zero-LLM environments."""
        detected_dialect, register = detect_dialect_and_register(text, dialect_hint=dialect)
        normalized_id = _apply_lexicon_normalization(text, detected_dialect)
        intent, entities = _infer_intent_and_entities(text)
        out: dict[str, Any] = {
            "normalized_id": normalized_id,
            "dialect": detected_dialect,
            "register": register,
            "intent": intent,
            "entities": entities,
            "backend": "fallback",
            "model": f"{self.config.model}-fallback",
        }
        out["rag_query"] = self._build_rag_query(out)
        return out

    def _call_http(self, text: str, dialect: str | None = None) -> dict[str, Any]:
        hint = f" (dugaan varietas: {dialect})" if dialect else ""
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Normalisasikan pesan daerah/campur-kode berikut{hint} ke JSON terstruktur "
                    'berkunci {"normalized_id", "dialect", "register", "intent", "entities"}:\n'
                    f"{text}"
                ),
            },
        ]
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_new_tokens,
            "stream": False,
        }
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        req = urllib.request.Request(
            str(self.config.endpoint_url),
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.config.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        if isinstance(data.get("choices"), list) and data["choices"]:
            raw_content = str((data["choices"][0].get("message") or {}).get("content") or "")
        elif isinstance(data.get("message"), dict):
            raw_content = str(data["message"].get("content") or "")
        else:
            raise ValueError(f"Unsupported dialect endpoint response schema: {list(data.keys())}")

        parsed = _extract_json_object(raw_content)
        if not parsed or not parsed.get("normalized_id"):
            raise ValueError("Dialect HTTP response did not return valid normalized JSON")

        det_dialect, det_reg = detect_dialect_and_register(text, dialect_hint=dialect)
        out = {
            "normalized_id": str(parsed["normalized_id"]).strip(),
            "dialect": str(parsed.get("dialect") or det_dialect),
            "register": str(parsed.get("register") or det_reg),
            "intent": str(parsed.get("intent") or "umkm_order_pricing"),
            "entities": parsed.get("entities") if isinstance(parsed.get("entities"), dict) else {},
            "backend": "http",
            "model": str(data.get("model") or self.config.model),
        }
        out["rag_query"] = self._build_rag_query(out)
        return out

    def _call_local(self, text: str, dialect: str | None = None) -> dict[str, Any]:
        self._ensure_local_model()
        import torch

        hint = f" (dugaan varietas: {dialect})" if dialect else ""
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": f"Normalisasikan pesan berikut{hint} ke JSON:\n{text}"},
        ]
        inputs = self._tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(self._model.device)
        with torch.no_grad():
            out_ids = self._model.generate(**inputs, max_new_tokens=self.config.max_new_tokens, do_sample=False)
        trimmed = [out[len(inp) :] for inp, out in zip(inputs.input_ids, out_ids)]
        raw_content = self._tokenizer.batch_decode(trimmed, skip_special_tokens=True)[0]
        parsed = _extract_json_object(raw_content)
        if not parsed or not parsed.get("normalized_id"):
            fb = self.fallback_normalize(text, dialect=dialect)
            fb["backend"] = "local_fallback"
            return fb
        det_dialect, det_reg = detect_dialect_and_register(text, dialect_hint=dialect)
        out = {
            "normalized_id": str(parsed["normalized_id"]).strip(),
            "dialect": str(parsed.get("dialect") or det_dialect),
            "register": str(parsed.get("register") or det_reg),
            "intent": str(parsed.get("intent") or "umkm_order_pricing"),
            "entities": parsed.get("entities") if isinstance(parsed.get("entities"), dict) else {},
            "backend": "local",
            "model": self.config.adapter_repo,
        }
        out["rag_query"] = self._build_rag_query(out)
        return out

    def normalize_query(self, text: str, *, dialect: str | None = None) -> dict[str, Any]:
        """Normalize a regional/code-switched Indonesian query into structured JSON + RAG query."""
        if not text or not text.strip():
            raise ValueError("`text` must be a non-empty string")
        mode = self.config.mode.lower()
        if mode == "fallback":
            return self.fallback_normalize(text, dialect=dialect)
        if mode == "local":
            return self._call_local(text, dialect=dialect)
        if mode in ("http", "auto"):
            try:
                return self._call_http(text, dialect=dialect)
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError) as exc:
                if self.config.allow_fallback and mode == "auto":
                    res = self.fallback_normalize(text, dialect=dialect)
                    res["fallback_reason"] = str(exc)
                    return res
                raise
        raise ValueError(f"Unknown dialect mode {self.config.mode!r}; expected 'auto', 'http', 'local', or 'fallback'")
