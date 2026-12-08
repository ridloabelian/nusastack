# NusaStack v1.0 — Indonesian Sovereign AI Orchestration SDK, REST/MCP Server & Unified WASM

[![NusaStack Playground](https://img.shields.io/badge/HF%20Space-nusastack--playground-blue)](https://huggingface.co/spaces/ridloabelian/nusastack-playground)
[![NusaDoc](https://img.shields.io/badge/Stage%200-NusaDoc%20Qwen3--VL-indigo)](https://huggingface.co/ridloabelian/nusadoc-qwen3-vl-4b-lora)
[![TamengNusa](https://img.shields.io/badge/Stage%201-TamengNusa%20ONNX-emerald)](https://huggingface.co/ridloabelian/tamengnusa-mmbert-guard-onnx)
[![NusaRAG](https://img.shields.io/badge/Stage%202-NusaRAG%20ONNX-cyan)](https://huggingface.co/ridloabelian/nusarag-mmbert-embed-onnx)
[![NusaVerif](https://img.shields.io/badge/Stage%203-NusaVerif%20ONNX-teal)](https://huggingface.co/ridloabelian/nusaverif-mmbert-onnx)
[![Ecosystem Hub](https://img.shields.io/badge/Hub-ecosystem--hub-orange)](https://huggingface.co/spaces/ridloabelian/ecosystem-hub)
[![License](https://img.shields.io/badge/License-Apache--2.0-lightgrey)](./LICENSE)

**NusaStack v1.0** menyatukan seluruh kuartet AI berdaulat bahasa Indonesia menjadi satu SDK Python zero-PyTorch (pure `onnxruntime` + `numpy` + Pure-Python Metaspace BPE), server **HTTP REST API + MCP JSON-RPC 2.0** berbasis Python stdlib (`ThreadingHTTPServer`), serta playground WebAssembly browser 100% lokal dengan verifikasi **SHA-256**.

---

## Arsitektur Kuartet NusaStack (Stage 0 → Stage 3)

| Tahap | Proyek | Model & Format | Tugas Utama | Metrik Terverifikasi |
| --- | --- | --- | --- | --- |
| **Stage 0** | [**NusaDoc**](https://huggingface.co/ridloabelian/nusadoc-qwen3-vl-4b-lora) | `Qwen/Qwen3-VL-4B-Instruct` LoRA (`bfloat16`) | Ekstraksi OCR pindaian dokumen Indonesia → JSON & Markdown | **`75.00%`** exact record (+15.83 pp vs Base), **`99.72%`** tax IDR exact (`n=360`) |
| **Stage 1** | [**TamengNusa**](https://huggingface.co/ridloabelian/tamengnusa-mmbert-guard-onnx) | `mmBERT` Multi-Task ONNX QUInt8 (`136 MB`) | Blokir ancaman siber (judol, APK phishing, pinjol ilegal) & reduksi PII UU-PDP | **`100%`** zero-PyTorch edge inference + deteksi obfuskasi homoglyph/leetspeak |
| **Stage 2** | [**NusaRAG**](https://huggingface.co/ridloabelian/nusarag-mmbert-embed-onnx) | `mmBERT` Matryoshka ONNX QUInt8 (`163 MB`) | Retrieval asimetris `query:`/`passage:` dimensi fleksibel (`384/256/128/64d`) | Normalisasi L2 langsung di ONNX untuk RAG korpus regulasi & finansial ID |
| **Stage 3** | [**NusaVerif**](https://huggingface.co/ridloabelian/nusaverif-mmbert-onnx) | `mmBERT` Token Classifier ONNX QUInt8 (`256 MB`) | Auditor halusinasi tingkat-token & penyorot span karakter palsu (`max_len=2048`) | Verifikasi span deterministik ambang default `0.40` |

---

## Instalasi & Pemakaian Python SDK

Pipeline inti berjalan tanpa PyTorch maupun FastAPI (cocok di kontainer minimal/Alpine Linux):

```bash
pip install -e .
# Opsional bila ingin menjalankan NusaDoc Qwen3-VL secara lokal (bukan endpoint HTTP):
pip install -e ".[doc]"
```

```python
from nusastack import NusaStackPipeline

pipeline = NusaStackPipeline()  # mengunduh & memverifikasi SHA-256 otomatis dari HF Hub

res = pipeline.run(
    query="Berapa tarif PPN barang non-mewah tahun 2025 untuk NIK 3273011508920004?",
    corpus=[
        "PMK 131/2024 menetapkan tarif PPN efektif barang non-mewah tetap 11% via nilai lain 11/12 mulai 1 Januari 2025.",
        "MDR QRIS usaha mikro hingga Rp500.000 sebesar 0%.",
    ],
    answer="Tarif efektif PPN untuk barang non-mewah tetap sebesar 11 persen mulai 1 Januari 2025.",
)
print(res["status"], res["safe_query"], res["verification"]["is_faithful"])
```

---

## CLI, HTTP REST API & MCP Server (Stdlib Zero-Dependency)

Jalankan server REST + **Model Context Protocol (MCP JSON-RPC 2.0)** lokal:

```bash
nusastack serve --host 127.0.0.1 --port 8765
```

### Endpoint REST
- `GET /health`
- `POST /v1/guard` — Inspeksi ancaman + reduksi PII UU-PDP
- `POST /v1/embed` — Vektorisasi Matryoshka (`384/256/128/64`)
- `POST /v1/retrieve` — Peringkat top-k korpus RAG
- `POST /v1/verify` — Verifikasi halusinasi jawaban token-demi-token
- `POST /v1/pipeline` — Cascade penuh Guard → Retrieve → Verify
- `POST /mcp` — JSON-RPC 2.0 (`initialize`, `tools/list`, `tools/call`) untuk 5 tool (`nusastack_guard`, `nusastack_retrieve`, `nusastack_verify`, `nusastack_pipeline`, `nusastack_doc_extract`)

---

## Verifikasi Integritas SHA-256 (`src/nusastack/registry.py`)

Setiap berkas ONNX & tokenizer diverifikasi otomatis terhadap pin kriptografis:
- `guard` ONNX: `1c8fa8454f003bf3e9ba699b6a44e39e08bb3dd30ed7cffe70f9eab07152732e`
- `guard` `tokenizer.json`: `f1d63190fe930b3ae2b8f041ad4fc1681b92d05c63e26429d543fccd1e1b66e5`
- `embed` ONNX: `681eb2d7a62e499dd471d0c6f8794d29b948f2f6c2f5564ffb504a2a17ff1d32`
- `embed` `tokenizer.json`: `6f714ec2039a33e3139628a12a155780499a1d5f86797d7c972fe411426e270d`
- `verif` ONNX: `6e10df71d1981154c8c681235535e9d547b067b392bc327c96c3f5137cadeb3f`
- `verif` `tokenizer.json`: `2f6c25b9da6381f2be0f596708366a2c2d5f85210032f69cbf3a921c48648c7c`
- `verif` `verif_config.json`: `79fa7a2236289048b3ec83a5e8fe372fedd8e12c1e3b5612434615004b94873a`
