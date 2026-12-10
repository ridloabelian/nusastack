---
title: NusaStack Live API & 14-Model Inference
emoji: 🚀
colorFrom: emerald
colorTo: blue
sdk: docker
app_port: 7860
pinned: true
license: apache-2.0
short_description: Real-time 14-model Indonesian Sovereign AI REST & MCP API
---

# NusaStack v2.3 — Live Real-Time Inference & MCP Server (`CPU Basic`)

Live CPU Docker Space running the zero-PyTorch `nusastack` OpenAI-compatible HTTP REST + MCP JSON-RPC 2.0 server (`port 7860`, non-root UID `1000`) with lazy-loaded SHA-256-verified ONNX models (`TamengNusa Guard`, `NusaRAG`, `NusaVerif`, `NusaSpeak SpeechT5 TTS`, `NusaVoice Whisper ASR`), 8-domain vertical routing (`NusaVerticalRouter`), and domain safety guards (`med`, `hukum`, `fin`, `code`, `agri`).

- **Interactive Web UI:** `GET /`
- **Health Check:** `GET /health`
- **14 OpenAI Models:** `GET /v1/models`
- **ONNX Endpoints:** `POST /v1/guard`, `POST /v1/retrieve`, `POST /v1/verify`, `POST /v1/audio/speech`, `POST /v1/audio/transcriptions`
- **Specialists & Dialects:** `POST /v1/specialists/route`, `POST /v1/specialists/consult`, `POST /v1/dialect/normalize`
- **MCP JSON-RPC 2.0 (11 Tools):** `POST /mcp`
- **Official HF Collection:** [`NusaStack — Sovereign Indonesian AI Ecosystem`](https://huggingface.co/collections/ridloabelian/nusastack-sovereign-indonesian-ai-ecosystem-6b1a3696a86cd3f073295032)
