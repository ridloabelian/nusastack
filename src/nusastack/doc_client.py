"""Stage 0 Document OCR & Structured Extractor client backed by NusaDoc v3.0 (Qwen3-VL-8B LoRA)."""

from __future__ import annotations

import base64
import io
import json
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SUPPORTED_DOC_GENRES: tuple[str, ...] = (
    "faktur_pajak_ppn",
    "invoice_b2b_kwitansi",
    "struk_pos_umkm",
    "slip_gaji_pph21",
    "nota_retribusi_pemda",
    "surat_resmi_sk_disposisi",
    "rekening_koran_mutasi",
    "surat_jalan_logistik",
    "formulir_layanan_bpjs_publik",
    "formulir_tulisan_tangan",
    "hasil_lab_medis",
    "grafik_infografis_bps",
)

DEFAULT_DOC_PROMPT = (
    "Ekstrak seluruh data terstruktur dari dokumen Indonesia ini ke JSON yang valid. "
    "Sertakan doc_type (dari 12 genre dokumen Indonesia: faktur_pajak_ppn, invoice_b2b_kwitansi, "
    "struk_pos_umkm, slip_gaji_pph21, nota_retribusi_pemda, surat_resmi_sk_disposisi, "
    "rekening_koran_mutasi, surat_jalan_logistik, formulir_layanan_bpjs_publik, "
    "formulir_tulisan_tangan, hasil_lab_medis, atau grafik_infografis_bps), issuer, doc_number, date, "
    "line_items (bila ada), totals/amounts, dan summary_markdown."
)


@dataclass
class DocConfig:
    """Configuration for `NusaDocExtractor`."""

    model_dir: str | Path | None = None
    base_model: str = "Qwen/Qwen3-VL-8B-Instruct"
    adapter_repo: str = "ridloabelian/nusadoc-v3-qwen3-vl-8b-lora"
    endpoint_url: str | None = None
    max_new_tokens: int = 1024
    device: str = "auto"
    supported_genres: tuple[str, ...] = SUPPORTED_DOC_GENRES


def _parse_json_payload(raw_text: str) -> dict[str, Any] | None:
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    candidate = fence.group(1) if fence else text
    if not candidate.startswith("{"):
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            candidate = candidate[start : end + 1]
    try:
        parsed = json.loads(candidate)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


class NusaDocExtractor:
    """Lazy-loading client for local `NusaDoc` QLoRA inference or HTTP extraction endpoints."""

    def __init__(self, config: DocConfig | None = None, **kwargs: Any) -> None:
        self.config = config or DocConfig(**kwargs)
        self._model: Any = None
        self._processor: Any = None

    def _ensure_local_model(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        try:
            import torch
            from peft import PeftModel
            from PIL import Image  # noqa: F401
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        except ImportError as exc:
            raise ImportError(
                'Local NusaDoc extraction requires optional dependencies: pip install "nusastack[doc]" '
                "or pass `endpoint_url` to delegate to a remote inference endpoint."
            ) from exc

        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        base = Qwen3VLForConditionalGeneration.from_pretrained(
            self.config.base_model,
            torch_dtype=dtype if torch.cuda.is_available() else torch.float32,
            device_map=self.config.device if torch.cuda.is_available() else None,
        )
        adapter_source = str(self.config.model_dir) if self.config.model_dir else self.config.adapter_repo
        self._model = PeftModel.from_pretrained(base, adapter_source)
        self._model.eval()
        self._processor = AutoProcessor.from_pretrained(adapter_source)

    def extract(
        self,
        image: str | Path | bytes,
        prompt: str | None = None,
        doc_type: str | None = None,
    ) -> dict[str, Any]:
        """Extract structured JSON and Markdown from a document image path or raw bytes."""
        instruction = prompt or DEFAULT_DOC_PROMPT
        if doc_type:
            instruction = f"[Jenis Dokumen: {doc_type}] {instruction}"

        if self.config.endpoint_url:
            raw_bytes = Path(image).read_bytes() if isinstance(image, (str, Path)) else image
            payload = json.dumps(
                {
                    "image_base64": base64.b64encode(raw_bytes).decode("ascii"),
                    "prompt": instruction,
                    "max_new_tokens": self.config.max_new_tokens,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                self.config.endpoint_url,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read().decode("utf-8"))

        self._ensure_local_model()
        from PIL import Image

        pil_img = (
            Image.open(io.BytesIO(image)).convert("RGB")
            if isinstance(image, (bytes, bytearray))
            else Image.open(image).convert("RGB")
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": instruction},
                ],
            }
        ]
        inputs = self._processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self._model.device)
        out_ids = self._model.generate(**inputs, max_new_tokens=self.config.max_new_tokens, do_sample=False)
        trimmed = [out[len(inp) :] for inp, out in zip(inputs.input_ids, out_ids)]
        decoded = self._processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        parsed = _parse_json_payload(decoded)
        return {
            "raw_text": decoded,
            "structured": parsed,
            "json_valid": parsed is not None,
        }
