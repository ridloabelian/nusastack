---
title: NusaStack Live API & 14-Model Inference
emoji: 🚀
colorFrom: green
colorTo: blue
sdk: static
app_file: index.html
pinned: true
license: apache-2.0
short_description: Live 14-Model Indonesian Sovereign AI Edge API & Docker UI
---

# NusaStack v2.3 — Live API Explorer (`Cloudflare Workers Edge` + `GHCR Python ONNX`)

Interactive Live API Explorer for **NusaStack v2.3 (14-Model Indonesian Sovereign AI Ecosystem)** wired directly to our live global Edge API (`https://nusastack-edge-api.ridloabelian.workers.dev`), alongside 100% browser WebAssembly ONNX inference ([`nusastack-playground`](https://huggingface.co/spaces/ridloabelian/nusastack-playground)) and our self-hosted Python ONNX + MCP server on GHCR:

```bash
docker run -d -p 8765:8765 ghcr.io/ridloabelian/nusastack:2.3.0
```

- **Live Edge API Endpoint:** `https://nusastack-edge-api.ridloabelian.workers.dev` (`/health`, `/v1/models`, `/v1/guard`, `/v1/specialists/route`, `/v1/specialists/consult`, `/v1/audio/speech/normalize`, `/mcp`)
- **In-Browser ONNX WASM Playground:** [`ridloabelian/nusastack-playground`](https://huggingface.co/spaces/ridloabelian/nusastack-playground)
- **Official HF Collection:** [`NusaStack — Sovereign Indonesian AI Ecosystem`](https://huggingface.co/collections/ridloabelian/nusastack-sovereign-indonesian-ai-ecosystem-6b1a3696a86cd3f073295032)
