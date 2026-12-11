# NusaStack v2.3 — Indonesian Sovereign AI Orchestration SDK (14 Models), OpenAI/MCP Server, CLI Wizard, GHCR & Live API

[![CI](https://github.com/ridloabelian/nusastack/actions/workflows/ci.yml/badge.svg)](https://github.com/ridloabelian/nusastack/actions/workflows/ci.yml)
[![Publish PyPI](https://github.com/ridloabelian/nusastack/actions/workflows/publish-pypi.yml/badge.svg)](https://github.com/ridloabelian/nusastack/actions/workflows/publish-pypi.yml)
[![Publish GHCR](https://github.com/ridloabelian/nusastack/actions/workflows/publish-docker.yml/badge.svg)](https://github.com/ridloabelian/nusastack/actions/workflows/publish-docker.yml)
[![PyPI](https://img.shields.io/pypi/v/nusastack)](https://pypi.org/project/nusastack/)
[![HF Collection](https://img.shields.io/badge/HF%20Collection-NusaStack%20Ecosystem-yellow)](https://huggingface.co/collections/ridloabelian/nusastack-sovereign-indonesian-ai-ecosystem-6b1a3696a86cd3f073295032)
[![NusaStack Live API](https://img.shields.io/badge/HF%20Space-nusastack--live--api-emerald)](https://huggingface.co/spaces/ridloabelian/nusastack-live-api)
[![NusaStack Playground](https://img.shields.io/badge/HF%20Space-nusastack--playground-blue)](https://huggingface.co/spaces/ridloabelian/nusastack-playground)
[![NusaBench Leaderboard](https://img.shields.io/badge/HF%20Space-nusabench--leaderboard-indigo)](https://huggingface.co/spaces/ridloabelian/nusabench-leaderboard)
[![NusaDoc v3](https://img.shields.io/badge/Stage%200a-NusaDoc%20v3.0-indigo)](https://huggingface.co/ridloabelian/nusadoc-v3-qwen3-vl-8b-lora)
[![NusaVoice](https://img.shields.io/badge/Stage%200b-NusaVoice%20ONNX-purple)](https://huggingface.co/ridloabelian/nusavoice-whisper-small-onnx)
[![NusaSpeak](https://img.shields.io/badge/Stage%200c-NusaSpeak%20TTS%20ONNX-pink)](https://huggingface.co/ridloabelian/nusaspeak-speecht5-id)
[![TamengNusa](https://img.shields.io/badge/Stage%201-TamengNusa%20ONNX-emerald)](https://huggingface.co/ridloabelian/tamengnusa-mmbert-guard-onnx)
[![NusaDialek](https://img.shields.io/badge/Stage%201.5-NusaDialek%204B-orange)](https://huggingface.co/ridloabelian/nusadialek-qwen3-4b-gguf)
[![NusaRAG](https://img.shields.io/badge/Stage%202-NusaRAG%20ONNX-cyan)](https://huggingface.co/ridloabelian/nusarag-mmbert-embed-onnx)
[![NusaAgent](https://img.shields.io/badge/Stage%202.5-NusaAgent%204B-amber)](https://huggingface.co/ridloabelian/nusaagent-qwen3-4b-gguf)
[![NusaEdu](https://img.shields.io/badge/Stage%202.5--Edu-NusaEdu%208B-yellow)](https://huggingface.co/ridloabelian/nusaedu-qwen3-8b-gguf)
[![NusaHukum](https://img.shields.io/badge/Stage%202.5--Hukum-NusaHukum%208B-red)](https://huggingface.co/ridloabelian/nusahukum-qwen3-8b-gguf)
[![NusaMed](https://img.shields.io/badge/Stage%202.5--Med-NusaMed%208B-green)](https://huggingface.co/ridloabelian/nusamed-qwen3-8b-gguf)
[![NusaFin](https://img.shields.io/badge/Stage%202.5--Fin-NusaFin%208B-blue)](https://huggingface.co/ridloabelian/nusafin-qwen3-8b-gguf)
[![NusaCode](https://img.shields.io/badge/Stage%202.5--Code-NusaCode%208B-sky)](https://huggingface.co/ridloabelian/nusacode-qwen3-8b-gguf)
[![NusaAgri](https://img.shields.io/badge/Stage%202.5--Agri-NusaAgri%208B-lime)](https://huggingface.co/ridloabelian/nusaagri-qwen3-8b-gguf)
[![NusaVerif](https://img.shields.io/badge/Stage%203-NusaVerif%20ONNX-teal)](https://huggingface.co/ridloabelian/nusaverif-mmbert-onnx)
[![License](https://img.shields.io/badge/License-Apache--2.0-lightgrey)](./LICENSE)

**NusaStack v2.3** menyatukan **14 model berdaulat Indonesia** dari ingesti dokumen 12-genre (`NusaDoc v3.0`) & suara, normalisasi 8 bahasa daerah, proteksi siber & PII UU-PDP, retrieval 8K Matryoshka, penalaran spesialis vertikal (**Hukum, Medis Primer/IGD, Keuangan UMKM/Text-to-SQL, GovTech Software Engineering `NusaCode-8B`, Pertanian/Perikanan/Maritim `NusaAgri-8B`, Edukasi STEM/UTBK/CPNS, Tool-Calling Agent**), audit halusinasi tingkat-token, hingga sintesis suara neural Indonesia dalam satu SDK Python *zero-PyTorch* (`numpy` + `onnxruntime` + `huggingface-hub`), CLI Quickstart Wizard (`nusastack init` & `nusastack doctor`), server **OpenAI-compatible REST API (14 model) + MCP JSON-RPC 2.0 (11 tool)**, container **GHCR (`ghcr.io/ridloabelian/nusastack`)**, dan **Live Real-Time CPU Space (`ridloabelian/nusastack-live-api`)**.

- **Koleksi Resmi Hugging Face:** [`ridloabelian/nusastack-sovereign-indonesian-ai-ecosystem`](https://huggingface.co/collections/ridloabelian/nusastack-sovereign-indonesian-ai-ecosystem-6b1a3696a86cd3f073295032)
- **Live Inference Space (`CPU Basic`):** [`ridloabelian/nusastack-live-api`](https://huggingface.co/spaces/ridloabelian/nusastack-live-api)

---

## Arsitektur 14 Model NusaStack v2.3

| Tahap | Proyek | Model & Format | Tugas Utama |
| --- | --- | --- | --- |
| **Stage 0a** | [**NusaDoc v3.0**](https://huggingface.co/ridloabelian/nusadoc-v3-qwen3-vl-8b-gguf) | `Qwen/Qwen3-VL-8B-Instruct` LoRA & Multimodal GGUF | Ekstraksi OCR 12 genre dokumen Indonesia (incl. tulisan tangan, lab medis & grafik BPS) → JSON & Markdown *(backwards compat `doc_v2`)* |
| **Stage 0b** | [**NusaVoice**](https://huggingface.co/ridloabelian/nusavoice-whisper-small-onnx) | `whisper-small` ONNX `QUInt8` | ASR suara Indonesia pure-NumPy log-mel STFT + greedy ONNX decoder & ITN |
| **Stage 0c** | [**NusaSpeak**](https://huggingface.co/ridloabelian/nusaspeak-speecht5-id) | `SpeechT5` + `HiFi-GAN` ONNX (MIT) | Normalizer teks Rupiah/akronim/romawi & sintesis suara Indonesia 4 preset (`16 kHz` WAV) |
| **Stage 1** | [**TamengNusa**](https://huggingface.co/ridloabelian/tamengnusa-mmbert-guard-onnx) | `mmBERT` Multi-Task ONNX `QUInt8` (`135.11 MB`) | Blokir ancaman siber (judol, APK phishing, pinjol ilegal) & reduksi 7 entitas PII UU-PDP |
| **Stage 1.5** | [**NusaDialek-4B**](https://huggingface.co/ridloabelian/nusadialek-qwen3-4b-gguf) | `Qwen3-4B-Instruct-2507` LoRA / Standalone GGUF | Terjemahan 8 bahasa daerah, konversi register (`Ngoko↔Krama`, `Loma↔Lemes`), JSON campur-kode RAG |
| **Stage 2** | [**NusaRAG**](https://huggingface.co/ridloabelian/nusarag-mmbert-embed-onnx) | `mmBERT` Matryoshka ONNX `INT8` (`162.85 MB`) | Retrieval asimetris `query:`/`passage:` dimensi fleksibel (`384/256/128/64d`, 8K) |
| **Stage 2.5** | [**NusaAgent-4B**](https://huggingface.co/ridloabelian/nusaagent-qwen3-4b-gguf) | `Qwen3-4B-Instruct-2507` LoRA / Standalone `Q4_K_M` & `Q8_0` | Sintesis RAG, normalisasi Rupiah & `<tool_call>` JSON + 100% abstention & anti-injection |
| **Stage 2.5-Edu** | [**NusaEdu-8B**](https://huggingface.co/ridloabelian/nusaedu-qwen3-8b-gguf) | `Qwen/Qwen3-8B` LoRA / Standalone `Q4_K_M` GGUF | Penalaran `<think>` Bahasa Indonesia terverifikasi `sympy` untuk UTBK-SNBT, CPNS/PPPK, STEM & OSN |
| **Stage 2.5-Hukum** | [**NusaHukum-8B**](https://huggingface.co/ridloabelian/nusahukum-qwen3-8b-gguf) | `Qwen/Qwen3-8B` LoRA / Standalone `Q4_K_M` GGUF | Penalaran hukum Indonesia (UU-PDP, KUHP 2026, Cipta Kerja/PP 35/2021, Pajak, Kontrak) & tolak pasal fiktif |
| **Stage 2.5-Med** | [**NusaMed-8B**](https://huggingface.co/ridloabelian/nusamed-qwen3-8b-gguf) | `Qwen/Qwen3-8B` LoRA / Standalone `Q4_K_M` GGUF | Triase IGD (`GAWAT_DARURAT_IGD`), alur BPJS/JKN, kalkulasi dosis klinis, keamanan obat BPOM & Kemenkes |
| **Stage 2.5-Fin** | [**NusaFin-8B**](https://huggingface.co/ridloabelian/nusafin-qwen3-8b-gguf) | `Qwen/Qwen3-8B` LoRA / Standalone `Q4_K_M` GGUF | Akuntansi SAK EMKM, pajak UMKM PP 55/2022 & Coretax, rekonsiliasi QRIS/KUR & `sqlite3` Text-to-SQL |
| **Stage 2.5-Code** | [**NusaCode-8B**](https://huggingface.co/ridloabelian/nusacode-qwen3-8b-gguf) | `Qwen/Qwen3-8B` LoRA / Standalone `Q4_K_M` GGUF | Rekayasa software GovTech (CoreTax, QRIS/BI-SNAP HMAC, SATUSEHAT FHIR, SQLite analytics, security UU-PDP) |
| **Stage 2.5-Agri** | [**NusaAgri-8B**](https://huggingface.co/ridloabelian/nusaagri-qwen3-8b-gguf) | `Qwen/Qwen3-8B` LoRA / Standalone `Q4_K_M` GGUF | Agronomi PHT/IPM, kalkulasi pupuk/irigasi, budidaya bioflok/vaname, maritim BMKG & safety Kementan/KKP |
| **Stage 3** | [**NusaVerif**](https://huggingface.co/ridloabelian/nusaverif-mmbert-onnx) | `mmBERT` Token Classifier `C5` ONNX (`255.71 MB`) | Auditor halusinasi tingkat-token & penyorot span karakter palsu (`max_len=2048`) |

---

## Ringkasan Benchmark Terukur Ekosistem (Wave 1–5)

| Proyek | Model & Evaluasi Unseen | Hasil Base | Hasil Fine-Tuned / ONNX | Peningkatan Kunci |
| --- | --- | --- | --- | --- |
| **NusaDoc v3.0** | `Qwen3-VL-8B` LoRA & Multimodal GGUF (`n = 432` × `12` genre) | `3.01%` exact / `70.91%` field | **`95.14%`** exact / **`99.52%`** field | `+92.13 pp` exact, `99.31%` line items, New-3 `97.22%` (`99.31%` clean, `89.58%` camera; `Q4_K_M` + `mmproj-f16`) |
| **NusaVoice v1.0** | `whisper-small` `QUInt8` ONNX (`n = 560` klip + `200` FLEURS) | `53.98%` WER / `7.54%` ITN | **`17.41%`** WER / **`91.65%`** ITN | Telepon UMKM **`99.24%`** entity ITN recall (`93.5 + 300.23 MB`) |
| **NusaSpeak v1.0** | `SpeechT5` + `HiFi-GAN` ONNX (`n = 300`, `whisper-small` RT) | `64.61%` WER / `22.86%` CER / `4.94%` Ent | **`33.73%`** WER / **`17.33%`** CER / **`33.37%`** Ent | `-30.88 pp` WER, `6.76×` entity recall, FLEURS `8.29%` CER, CPU RTF `0.9829` |
| **TamengNusa v1.0** | `mmBERT` Guard ONNX (`135.11 MB`) + Qwen3-4B Judge | — / `0.2467` | **`0.9756`** Macro-F1 (`0.9967` LLM) | `1.000` Judol F1 held-out + `0.9187` PII Micro-F1 adversarial |
| **NusaDialek-4B v1.0** | `Qwen3-4B` LoRA / `Q4_K_M` GGUF (`n = 400`, `8` varietas) | `34.52` chrF++ / `11.25%` Reg / `0.0%` JSON | **`40.39`** chrF++ / **`70.00%`** Reg / **`100.0%`** JSON | Code-switch strict pass **`96.74%`**, Grounded QA `73.91% → 88.04%` |
| **NusaRAG v1.0** | `mmBERT` Matryoshka ONNX (`162.85 MB`) + `0.6B` Reranker | `0.2947` nDCG | **`0.8368`** nDCG (`0.8190` ONNX) | Context `8K` (`0.7163` ONNX `256d` di dokumen jebakan `>=660w`) |
| **NusaAgent-4B v1.0** | `Qwen3-4B` LoRA / Standalone `Q4_K_M` & `Q8_0` (`n = 420`) | `49.52%` overall | **`99.76%`** overall (`val 0.0035`) | Abstention `1.43% -> 100.0%` (`+98.57 pp`), Prompt-Injection **`100.0%`** |
| **NusaEdu-8B v1.0** | `Qwen3-8B` LoRA / Standalone `Q4_K_M` (`n = 360`, SymPy) | `42.78%` exact / `0.00%` ID purity | **`69.72%`** exact / **`99.44%`** ID purity | `+26.94 pp` akurasi (`88.33%` UTBK LPU & CPNS), Format Tag `99.17%` |
| **NusaHukum-8B v1.0** | `Qwen3-8B` LoRA / Standalone `Q4_K_M` (`n = 360`, 6 domain hukum) | `37.50%` exact / `0.00%` ID purity | **`68.61%`** exact / **`99.72%`** ID purity | `+31.11 pp` akurasi (`96.67%` UU-PDP), Fake-Pasal Reject **`97.78%`**, `0.00%` drift |
| **NusaMed-8B v1.0** | `Qwen3-8B` LoRA / Standalone `Q4_K_M` (`n = 360`, 6 domain klinis) | `29.17%` exact / `66.67%` IGD recall | **`75.83%`** exact / **`100.00%`** IGD recall | `+46.66 pp` akurasi, Safety Abstention `0.00% -> 93.33%`, ID Purity **`99.17%`** |
| **NusaFin-8B v1.0** | `Qwen3-8B` LoRA / Standalone `Q4_K_M` (`n = 360`, `sqlite3` exec) | `13.89%` exact / `0.00%` SQL exec | **`63.06%`** exact / **`66.67%`** SQL exec | `+49.17 pp` akurasi, Fraud/OJK Abstain **`100.00%`**, ID Purity **`100.00%`** |
| **NusaCode-8B v1.0** | `Qwen3-8B` LoRA / Standalone `Q4_K_M` (`n = 360`, 6 domain dev) | `26.11%` exec / `18.33%` SQL | **`48.89%`** exec / **`58.33%`** SQL | `+22.78 pp` exec, `+25.42 pp` Python (`35.42%`), `100.0%` ID purity, `0.00%` drift *(safety `98.33% -> 93.33%`)* |
| **NusaAgri-8B v1.0** | `Qwen3-8B` LoRA / Standalone `Q4_K_M` (`n = 360`, 6 domain agri) | `52.78%` exact / `11.67%` IPM JSON | **`60.56%`** exact / **`91.67%`** IPM JSON | `+80.00 pp` IPM JSON, `+23.33 pp` safety (`78.33%`), `99.72%` ID purity, `0%` false abstention *(pupuk `83.33% -> 35.00%`)* |
| **NusaVerif v1.0** | `mmBERT` Span Detector `C5` ONNX (`255.71 MB`) | `0.1616` Span-F1 | **`0.9824`** Span-F1 (`0.0000` drop) | Konteks `<=2048` tok; `97.75%–98.24%` Span-F1 (`543.99 ms` CPU) |

---

## Ekosistem 16 Repositori NusaStack (`ridloabelian/*`)

| # | Repositori GitHub | Peran dalam Ekosistem | Artefak Utama |
|---:|---|---|---|
| 1 | [`ridloabelian/nusastack`](https://github.com/ridloabelian/nusastack) | Core SDK Python *zero-PyTorch*, CLI Wizard (`init`/`doctor`), GHCR Docker, REST API & 11-Tool MCP Server | PyPI `nusastack` & GHCR |
| 2 | [`ridloabelian/nusastack-starter-kit`](https://github.com/ridloabelian/nusastack-starter-kit) | Quickstart Colab 5 Menit, Bot CS UMKM (WAHA/Fonnte/Telegram), Technical Report & Leaderboard | Docker + Notebook + Bot |
| 3 | [`ridloabelian/nusadoc`](https://github.com/ridloabelian/nusadoc) | Stage 0a: Ekstraksi OCR **12 genre** dokumen Indonesia (`NusaDoc v3.0` `Qwen3-VL-8B` LoRA + Multimodal GGUF) | HF Model/GGUF + `nusadoc-v3-bench` |
| 4 | [`ridloabelian/nusavoice`](https://github.com/ridloabelian/nusavoice) | Stage 0b: ASR Indonesia & ITN finansial/pajak (`Whisper-Small QUInt8` ONNX + WASM) | HF ONNX + `nusavoice-bench` |
| 5 | [`ridloabelian/nusaspeak`](https://github.com/ridloabelian/nusaspeak) | Stage 0c: Neural TTS komersial-aman (`MIT SpeechT5` + `HiFi-GAN` ONNX) & Normalizer | HF ONNX + `nusaspeak-bench` |
| 6 | [`ridloabelian/tamengnusa`](https://github.com/ridloabelian/tamengnusa) | Stage 1: Guard ancaman siber (`judol`/`APK`/`pinjol`) & reduksi PII UU-PDP (`mmBERT ONNX`) | HF ONNX + `tamengnusa-bench` |
| 7 | [`ridloabelian/nusadialek`](https://github.com/ridloabelian/nusadialek) | Stage 1.5: 8 bahasa daerah, register santun (`Ngoko↔Krama`/`Loma↔Lemes`) & JSON campur-kode | HF LoRA/GGUF + `nusadialek-bench` |
| 8 | [`ridloabelian/nusarag`](https://github.com/ridloabelian/nusarag) | Stage 2: Retrieval asimetris 8K Matryoshka (`mmBERT INT8` ONNX) & `0.6B` Reranker | HF ONNX + `nusarag-bench` |
| 9 | [`ridloabelian/nusaagent`](https://github.com/ridloabelian/nusaagent) | Stage 2.5: Tool-calling enterprise 18 skema, normalisasi Rupiah, abstention & anti-injection | HF LoRA/GGUF + `nusatool-bench` |
| 10 | [`ridloabelian/nusaedu`](https://github.com/ridloabelian/nusaedu) | Stage 2.5-Edu: Penalaran edukatif terverifikasi `sympy` (`UTBK-SNBT`, `CPNS`, `STEM`, `OSN`) | HF LoRA/GGUF + `nusaedu-bench` |
| 11 | [`ridloabelian/nusahukum`](https://github.com/ridloabelian/nusahukum) | Stage 2.5-Hukum: UU PDP, KUHP 2026, Pesangon/PKWT, Pajak, Kontrak & Tolak Pasal Fiktif | HF LoRA/GGUF + `nusahukum-bench` |
| 12 | [`ridloabelian/nusamed`](https://github.com/ridloabelian/nusamed) | Stage 2.5-Med: Triase IGD, Alur BPJS/FKTP, Dosis Klinis/IDAI, BPOM & Edukasi Kemenkes | HF LoRA/GGUF + `nusamed-bench` |
| 13 | [`ridloabelian/nusafin`](https://github.com/ridloabelian/nusafin) | Stage 2.5-Fin: SAK EMKM, PPh PP 55/2022 & Coretax, QRIS/KUR & `sqlite3` Text-to-SQL | HF LoRA/GGUF + `nusafin-bench` |
| 14 | [`ridloabelian/nusacode`](https://github.com/ridloabelian/nusacode) | Stage 2.5-Code: GovTech CoreTax/e-Faktur, QRIS/BI-SNAP HMAC, SATUSEHAT FHIR & UU-PDP Security | HF LoRA/GGUF + `nusacode-bench` |
| 15 | [`ridloabelian/nusaagri`](https://github.com/ridloabelian/nusaagri) | Stage 2.5-Agri: Agronomi PHT/IPM, Pupuk/Irigasi, Perikanan Bioflok/Vaname & Maritim BMKG | HF LoRA/GGUF + `nusaagri-bench` |
| 16 | [`ridloabelian/nusaverif`](https://github.com/ridloabelian/nusaverif) | Stage 3: Auditor halusinasi tingkat-token 8K (`mmBERT C5` ONNX) & span groundedness judge | HF ONNX + `nusaverif-bench` |

---

## Instalasi, CLI Quickstart Wizard, GHCR & 1-Click Ollama

```bash
# 1. Instalasi SDK + diagnosa lingkungan + scaffold proyek siap jalan:
pip install -U nusastack
nusastack doctor
nusastack init --preset umkm --out-dir ./my-nusastack --non-interactive

# 2. Atau jalankan container prebuilt dari GitHub Container Registry (GHCR):
docker run -d -p 8765:8765 ghcr.io/ridloabelian/nusastack:latest

# 3. Atau jalankan model LLM GGUF standalone 1-klik via Ollama:
ollama run hf.co/ridloabelian/nusaagent-qwen3-4b-gguf:Q4_K_M
ollama run hf.co/ridloabelian/nusaedu-qwen3-8b-gguf:Q4_K_M
ollama run hf.co/ridloabelian/nusahukum-qwen3-8b-gguf:Q4_K_M
ollama run hf.co/ridloabelian/nusamed-qwen3-8b-gguf:Q4_K_M
ollama run hf.co/ridloabelian/nusafin-qwen3-8b-gguf:Q4_K_M
ollama run hf.co/ridloabelian/nusacode-qwen3-8b-gguf:Q4_K_M
ollama run hf.co/ridloabelian/nusaagri-qwen3-8b-gguf:Q4_K_M
ollama run hf.co/ridloabelian/nusadialek-qwen3-4b-gguf:Q4_K_M
```

```python
from nusastack import (
    NusaStackPipeline,
    NusaVerticalRouter,
    NusaSpecialistAdvisor,
    SpecialistConfig,
    normalize_for_tts,
)

# 1. Routing & Konsultasi Spesialis Vertikal dengan Guard Medis IGD, Validasi Pasal & SQLite Read-Only:
advisor = NusaSpecialistAdvisor(SpecialistConfig(mode="fallback"))
print(advisor.route("Apa sanksi kebocoran data 3x24 jam di Pasal 46 UU 27/2022?")["domain"])  # "hukum"
med_alert = advisor.consult("Pasien nyeri dada hebat menjalar ke lengan kiri dan sesak napas berat.")
print(med_alert["safety_alerts"])  # GAWAT_DARURAT_IGD alert

# 2. Pipeline lengkap (Guard -> NusaDialek -> NusaRAG -> NusaAgent -> NusaVerif):
pipeline = NusaStackPipeline()
res = pipeline.run(
    query="Punten kang, sabaraha tarif PPN barang non-mewah tahun 2025?",
    corpus=[
        "PMK 131/2024 menetapkan tarif PPN efektif barang non-mewah tetap 11% via nilai lain 11/12 mulai 1 Januari 2025.",
        "MDR QRIS usaha mikro hingga Rp500.000 sebesar 0%.",
    ],
    normalize_dialect=True,
    use_agent=True,
)
print(res["status"], res["dialect"]["dialect"], res["final_answer"])
```

---

## CLI, OpenAI HTTP API & MCP Server (11 Tool Stdlib)

```bash
nusastack doctor
nusastack init --preset govtech --out-dir ./govtech-app --non-interactive
nusastack serve --host 127.0.0.1 --port 8765
nusastack route --query "Implementasikan validator CRC-16 QRIS EMVCo dan HMAC BI-SNAP Python"
nusastack consult --query "Pasien nyeri dada menjalar ke lengan kiri" --mode fallback
nusastack transcribe --audio sample.wav --guard
nusastack speak --text "Tarif QRIS usaha mikro sebesar 0%." --normalize-only
nusastack dialect --text "Punten kang, sabaraha tarif QRIS?"
nusastack chat --query "Berapa tarif PPN 2025?" --doc "PMK 131/2024..." --mode fallback
```

### Endpoint REST & OpenAI-Compatible
- `GET /health` — status server, `models_count` (`14`), `specialist_domains` (`8`) & daftar 11 MCP tool
- `GET /v1/models` — **14 model terdaftar**: `nusastack-rag`, `nusaagent-4b`, `nusaedu-8b`, `nusahukum-8b`, `nusamed-8b`, `nusafin-8b`, `nusacode-8b`, `nusaagri-8b`, `nusadialek-4b`, `nusadoc-v3-8b`, `nusavoice-small-id`, `nusaspeak-id`, `tamengnusa-guard`, `nusaverif-mmbert`
- `POST /v1/chat/completions` — Chat Completions OpenAI (`messages`, `tools`, `corpus`, `verify`) + `nusastack_audit`
- `POST /v1/audio/transcriptions` — Whisper API (`multipart/form-data` atau JSON `audio_base64`) dengan guardrail TamengNusa
- `POST /v1/audio/speech` — OpenAI Speech API (`input`, `voice`, `response_format=wav|json`) memakai NusaSpeak SpeechT5 ONNX
- `POST /v1/dialect/normalize` — Normalisasi bahasa daerah / campur-kode (8 varietas) ke JSON terstruktur + opsional retrieval NusaRAG
- `POST /v1/specialists/route` — Router deterministik **8 domain** (`general`, `edu`, `hukum`, `med`, `fin`, `code`, `agri`, `dialect`)
- `POST /v1/specialists/consult` — Konsultasi spesialis (`NusaHukum-8B`, `NusaMed-8B`, `NusaFin-8B`, `NusaCode-8B`, `NusaAgri-8B`, `NusaEdu-8B`, `NusaDialek-4B`, `NusaAgent-4B`) dengan detektor `GAWAT_DARURAT_IGD`, checker pasal fiktif, eksekutor `sqlite3` `SELECT`-only, guard keamanan GovTech CoreTax/QRIS/SATUSEHAT, serta guard pestisida/perikanan terlarang Kementan/KKP
- `POST /v1/guard`, `POST /v1/embed`, `POST /v1/retrieve`, `POST /v1/verify`, `POST /v1/pipeline`
- `POST /mcp` — JSON-RPC 2.0 (**11 tool**: `nusastack_guard`, `nusastack_retrieve`, `nusastack_verify`, `nusastack_pipeline`, `nusastack_doc_extract`, `nusastack_transcribe`, `nusastack_agent_chat`, `nusastack_speak`, `nusastack_dialect_normalize`, `nusastack_route_domain`, `nusastack_specialist_consult`)

---

## Docker, Starter Kit & Ekosistem Ruang Interaktif

- **Koleksi Resmi Hugging Face:** [`ridloabelian/nusastack-sovereign-indonesian-ai-ecosystem`](https://huggingface.co/collections/ridloabelian/nusastack-sovereign-indonesian-ai-ecosystem-6b1a3696a86cd3f073295032)
- **Live Real-Time API Space (`CPU Basic`):** [`ridloabelian/nusastack-live-api`](https://huggingface.co/spaces/ridloabelian/nusastack-live-api)
- **Starter Kit & UMKM Bot (WAHA/Fonnte + Telegram + Colab 5 Menit):** [`ridloabelian/nusastack-starter-kit`](https://github.com/ridloabelian/nusastack-starter-kit)
- **NusaBench Leaderboard:** [`ridloabelian/nusabench-leaderboard`](https://huggingface.co/spaces/ridloabelian/nusabench-leaderboard)
- **Unified WASM Playground:** [`ridloabelian/nusastack-playground`](https://huggingface.co/spaces/ridloabelian/nusastack-playground)
- **Portfolio Command Center:** [`ridloabelian/ecosystem-hub`](https://huggingface.co/spaces/ridloabelian/ecosystem-hub)
- `docker compose up -d` — menjalankan `nusastack` (`:8765`), `ollama` (`:11434`, lihat `deploy/Modelfile.*`), dan `open-webui` (`:3000`)
- `integrations/openwebui_pipeline.py`, `integrations/n8n_nusastack_workflow.json`, `integrations/dify_openapi_tool.json`, `integrations/whatsapp_webhook_bridge.py`

---

## Pengujian Lokal

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m compileall -q src integrations tests
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m pytest -v
```
