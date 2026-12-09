# NusaStack v2.0 — Indonesian Sovereign AI Orchestration SDK, OpenAI/MCP Server & Unified WASM

[![CI](https://github.com/ridloabelian/nusastack/actions/workflows/publish-pypi.yml/badge.svg)](https://github.com/ridloabelian/nusastack/actions/workflows/publish-pypi.yml)
[![PyPI](https://img.shields.io/pypi/v/nusastack)](https://pypi.org/project/nusastack/)
[![NusaStack Playground](https://img.shields.io/badge/HF%20Space-nusastack--playground-blue)](https://huggingface.co/spaces/ridloabelian/nusastack-playground)
[![NusaDoc v2](https://img.shields.io/badge/Stage%200a-NusaDoc%20v2%20Qwen3--VL-indigo)](https://huggingface.co/ridloabelian/nusadoc-v2-qwen3-vl-4b-lora)
[![NusaVoice](https://img.shields.io/badge/Stage%200b-NusaVoice%20Whisper%20ONNX-purple)](https://huggingface.co/ridloabelian/nusavoice-whisper-small-onnx)
[![TamengNusa](https://img.shields.io/badge/Stage%201-TamengNusa%20ONNX-emerald)](https://huggingface.co/ridloabelian/tamengnusa-mmbert-guard-onnx)
[![NusaRAG](https://img.shields.io/badge/Stage%202-NusaRAG%20ONNX-cyan)](https://huggingface.co/ridloabelian/nusarag-mmbert-embed-onnx)
[![NusaAgent](https://img.shields.io/badge/Stage%202.5-NusaAgent%20Qwen3--4B-amber)](https://huggingface.co/ridloabelian/nusaagent-qwen3-4b-lora)
[![NusaVerif](https://img.shields.io/badge/Stage%203-NusaVerif%20ONNX-teal)](https://huggingface.co/ridloabelian/nusaverif-mmbert-onnx)
[![License](https://img.shields.io/badge/License-Apache--2.0-lightgrey)](./LICENSE)

**NusaStack v2.0** menyatukan enam tahap ekosistem AI berdaulat bahasa Indonesia menjadi satu SDK Python zero-PyTorch (`numpy` + `onnxruntime` + `huggingface-hub`), server **OpenAI-compatible REST API + MCP JSON-RPC 2.0 (7 tool)** berbasis Python stdlib (kompatibel penuh dengan Python 3.14+), stack Docker Compose (`nusastack` + `ollama` + `open-webui`), integrasi n8n / Dify / WhatsApp, dan playground browser WebAssembly.

---

## Arsitektur 6 Tahap NusaStack v2.0

| Tahap | Proyek | Model & Format | Tugas Utama |
| --- | --- | --- | --- |
| **Stage 0a** | [**NusaDoc v2**](https://huggingface.co/ridloabelian/nusadoc-v2-qwen3-vl-4b-lora) | `Qwen/Qwen3-VL-4B-Instruct` LoRA | Ekstraksi OCR pindaian 9 genre dokumen Indonesia → JSON & Markdown |
| **Stage 0b** | [**NusaVoice**](https://huggingface.co/ridloabelian/nusavoice-whisper-small-onnx) | `whisper-small` ONNX Quantized | ASR suara Indonesia pure-NumPy log-mel STFT + greedy ONNX decoder |
| **Stage 1** | [**TamengNusa**](https://huggingface.co/ridloabelian/tamengnusa-mmbert-guard-onnx) | `mmBERT` Multi-Task ONNX QUInt8 (`136 MB`) | Blokir ancaman siber (judol, APK phishing, pinjol ilegal) & reduksi PII UU-PDP |
| **Stage 2** | [**NusaRAG**](https://huggingface.co/ridloabelian/nusarag-mmbert-embed-onnx) | `mmBERT` Matryoshka ONNX QUInt8 (`163 MB`) | Retrieval asimetris `query:`/`passage:` dimensi fleksibel (`384/256/128/64d`) |
| **Stage 2.5** | [**NusaAgent**](https://huggingface.co/ridloabelian/nusaagent-qwen3-4b-lora) | `Qwen/Qwen3-4B-Instruct-2507` LoRA / GGUF | Sintesis RAG & `<tool_call>` JSON via Ollama/OpenAI HTTP, HF lokal, atau fallback luring |
| **Stage 3** | [**NusaVerif**](https://huggingface.co/ridloabelian/nusaverif-mmbert-onnx) | `mmBERT` Token Classifier ONNX QUInt8 (`256 MB`) | Auditor halusinasi tingkat-token & penyorot span karakter palsu (`max_len=2048`) |

---

## Ringkasan Benchmark Terukur Ekosistem

| Proyek | Model & Evaluasi Unseen | Hasil Base | Hasil Fine-Tuned / ONNX | Peningkatan Kunci |
| --- | --- | --- | --- | --- |
| **NusaDoc v2.0** | `Qwen3-VL-4B` LoRA (`n = 324` docs × `9` genre + 3D kamera) | `73.46%` exact / `96.64%` field | **`80.86%`** exact / **`97.81%`** field | New 3 genre `+19.44 pp` (`79.63%`), Kamera 3D **`+18.51 pp`** (`78.70%`) |
| **NusaVoice v1.0** | `whisper-small` `QUInt8` ONNX (`n = 560` klip + `200` FLEURS `id_id`) | `53.98%` WER / `7.54%` ITN | **`17.41%`** WER / **`91.65%`** ITN | Telepon UMKM **`99.24%`** entity ITN recall (`93.5 MB` + `300.23 MB`) |
| **TamengNusa v1.0** | `mmBERT` Guard ONNX (`135.11 MB`) + Qwen3-4B Judge | — / `0.2467` | **`0.9756`** Macro-F1 (`0.9967` LLM) | `1.000` Judol F1 held-out + `0.9187` PII Micro-F1 adversarial |
| **NusaRAG v1.0** | `mmBERT` Matryoshka ONNX (`162.85 MB`) + 0.6B Reranker | `0.2947` nDCG | **`0.8368`** nDCG (`0.8190` ONNX) | Context `8K` (`0.7163` ONNX `256d` di dokumen jebakan `>=660w`) |
| **NusaAgent-4B v1.0** | `Qwen3-4B-Instruct-2507` LoRA / GGUF (`n = 420` trajektori) | `49.52%` overall | **`99.76%`** overall (`val 0.0035`) | Abstention `1.43% -> 100.0%` (`+98.57 pp`), Prompt-Injection **`100.0%`** |
| **NusaVerif v1.0** | `mmBERT` Span Detector `C5` ONNX (`255.71 MB`) | `0.1616` Span-F1 | **`0.9824`** Span-F1 (`0.0000` drop) | Konteks `<=2048` tok; `97.75%–98.24%` Span-F1 (`543.99 ms` CPU) |

---

## Instalasi & Pemakaian Python SDK

```bash
# Instalasi langsung dari PyPI (direkomendasikan):
pip install nusastack

# Atau instalasi prebuilt wheel dari GitHub Release v2.0.0:
pip install https://github.com/ridloabelian/nusastack/releases/download/v2.0.0/nusastack-2.0.0-py3-none-any.whl

# Atau instalasi editable dari repositori lokal:
pip install -e .
# Opsional bila ingin inference lokal HF PeftModel:
pip install -e ".[doc]"
pip install -e ".[agent]"
```

```python
from nusastack import NusaStackPipeline

pipeline = NusaStackPipeline()
res = pipeline.run(
    query="Berapa tarif PPN barang non-mewah tahun 2025 untuk NIK 3273011508920004?",
    corpus=[
        "PMK 131/2024 menetapkan tarif PPN efektif barang non-mewah tetap 11% via nilai lain 11/12 mulai 1 Januari 2025.",
        "MDR QRIS usaha mikro hingga Rp500.000 sebesar 0%.",
    ],
    use_agent=True,
)
print(res["status"], res["safe_query"], res["final_answer"])
```

---

## CLI, OpenAI HTTP API & MCP Server (Stdlib)

```bash
nusastack serve --host 127.0.0.1 --port 8765
nusastack transcribe --audio sample.wav --guard
nusastack chat --query "Berapa tarif PPN 2025?" --doc "PMK 131/2024..." --mode fallback
```

### Endpoint REST & OpenAI-Compatible
- `GET /health`
- `GET /v1/models` — daftar `nusastack-rag`, `nusaagent-4b`, `nusavoice-small-id`
- `POST /v1/chat/completions` — Chat Completions OpenAI (`messages`, `tools`, `corpus`, `verify`) + `nusastack_audit`
- `POST /v1/audio/transcriptions` — Whisper API (`multipart/form-data` atau JSON `audio_base64`) dengan guardrail TamengNusa
- `POST /v1/guard`, `POST /v1/embed`, `POST /v1/retrieve`, `POST /v1/verify`, `POST /v1/pipeline`
- `POST /mcp` — JSON-RPC 2.0 (7 tool: `nusastack_guard`, `nusastack_retrieve`, `nusastack_verify`, `nusastack_pipeline`, `nusastack_doc_extract`, `nusastack_transcribe`, `nusastack_agent_chat`)

---

## Docker & Integrasi Ekosistem

- `docker compose up -d` — menjalankan `nusastack` (`:8765`), `ollama` (`:11434`, lihat `deploy/Modelfile.nusaagent`), dan `open-webui` (`:3000`)
- `integrations/openwebui_pipeline.py` — OpenWebUI Pipe dengan badge audit `TamengNusa` & `NusaVerif`
- `integrations/n8n_nusastack_workflow.json` — alur n8n Webhook → `/v1/pipeline` → Switch status
- `integrations/dify_openapi_tool.json` — skema OpenAPI 3.1.0 untuk Dify Custom Tools
- `integrations/whatsapp_webhook_bridge.py` — bridge webhook WhatsApp (Fonnte & Meta Cloud API)
