/**
 * NusaStack v2.4 Cloudflare Workers Edge API (CORS REST + MCP JSON-RPC 2.0)
 * Live URL: https://nusastack-edge-api.ridloabelian.workers.dev
 * Mirrors Python NusaStack v2.4 routing (incl. 4B edge vs 8B NusaAgent v2.0), UU-PDP PII/threat guard, specialist safety checks & TTS normalizer.
 */

const VERSION = "2.4.0-dev";
const RUNTIME = "cloudflare-workers-edge";
const MCP_PROTOCOL_VERSION = "2024-11-05";

const CORS_HEADERS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Authorization",
};

export const SPECIALIST_DOMAINS = ["general", "edu", "hukum", "med", "fin", "code", "agri", "dialect"];

export const CATALOG = [
  {
    id: "nusastack-rag",
    object: "model",
    created: 1735689600,
    owned_by: "nusastack",
    stage: "Stage 2",
    project: "NusaRAG v1.0",
    format: "ONNX Selective INT8 (162.85 MB, 8K RoPE)",
    hf_repo: "ridloabelian/nusarag-mmbert-embed-onnx",
    gguf_repo: null,
    ollama_command: null,
    onnx_sha256: {
      "onnx/nusarag-mmbert-embed-v1-int8.onnx": "681eb2d7a62e499dd471d0c6f8794d29b948f2f6c2f5564ffb504a2a17ff1d32",
      "tokenizer.json": "6f714ec2039a33e3139628a12a155780499a1d5f86797d7c972fe411426e270d",
    },
    verified_benchmark: "0.8368 nDCG (0.8190 ONNX, 0.7163 256d long-context traps)",
  },
  {
    id: "nusaagent-4b",
    object: "model",
    created: 1735689600,
    owned_by: "ridloabelian",
    stage: "Stage 2.5",
    project: "NusaAgent-4B v1.0",
    format: "LoRA + Standalone Q4_K_M / Q8_0 GGUF",
    hf_repo: "ridloabelian/nusaagent-qwen3-4b-lora",
    gguf_repo: "ridloabelian/nusaagent-qwen3-4b-gguf",
    ollama_command: "ollama run hf.co/ridloabelian/nusaagent-qwen3-4b-gguf:Q4_K_M",
    gguf_sha256: {
      "nusaagent-qwen3-4b-v1-Q4_K_M.gguf": "d46c6bc1729d60055ab89f4923fbe11fcd57d53d76e5baaf676307f799c3ff4e",
      "nusaagent-qwen3-4b-v1-Q8_0.gguf": "24564cec32111b7c34c0ae63f548e8f80d5a26e8f52f482e9308ecc2e8884608",
    },
    verified_benchmark: "99.76% overall tool-calling, 100.0% abstention & prompt-injection defense (n=420)",
  },
  {
    id: "nusaagent-8b-v2",
    object: "model",
    created: 1735689600,
    owned_by: "ridloabelian",
    stage: "Stage 2.5-Orchestrator",
    project: "NusaAgent-8B v2.0",
    format: "Qwen3-8B LoRA + Standalone Q4_K_M / Q8_0 GGUF",
    hf_repo: "ridloabelian/nusaagent-v2-qwen3-8b-lora",
    gguf_repo: "ridloabelian/nusaagent-v2-qwen3-8b-gguf",
    ollama_command: "ollama run hf.co/ridloabelian/nusaagent-v2-qwen3-8b-gguf:Q4_K_M",
    gguf_sha256: {
      "nusaagent-v2-qwen3-8b-Q4_K_M.gguf": "WAVE6_PENDING_NUSAAGENT_V2_GGUF_Q4_SHA256",
    },
    verified_benchmark: "WAVE6_PENDING_NUSAAGENT_V2_BENCHMARK (nusatool-v2-bench)",
  },
  {
    id: "nusaedu-8b",
    object: "model",
    created: 1735689600,
    owned_by: "ridloabelian",
    stage: "Stage 2.5-Edu",
    project: "NusaEdu-8B v1.0",
    format: "LoRA + Standalone Q4_K_M GGUF",
    hf_repo: "ridloabelian/nusaedu-qwen3-8b-lora",
    gguf_repo: "ridloabelian/nusaedu-qwen3-8b-gguf",
    ollama_command: "ollama run hf.co/ridloabelian/nusaedu-qwen3-8b-gguf:Q4_K_M",
    gguf_sha256: {
      "nusaedu-qwen3-8b-v1-Q4_K_M.gguf": "f050728109fb3984065dbaed6721f3a376d9359aa9160d38a5bf93ccfb257d6b",
    },
    verified_benchmark: "69.72% exact (+26.94 pp), 99.44% ID purity, 88.33% UTBK LPU & CPNS (n=360)",
  },
  {
    id: "nusahukum-8b",
    object: "model",
    created: 1735689600,
    owned_by: "ridloabelian",
    stage: "Stage 2.5-Hukum",
    project: "NusaHukum-8B v1.0",
    format: "LoRA + Standalone Q4_K_M GGUF",
    hf_repo: "ridloabelian/nusahukum-qwen3-8b-lora",
    gguf_repo: "ridloabelian/nusahukum-qwen3-8b-gguf",
    ollama_command: "ollama run hf.co/ridloabelian/nusahukum-qwen3-8b-gguf:Q4_K_M",
    gguf_sha256: {
      "nusahukum-qwen3-8b-v1-Q4_K_M.gguf": "3ab6b35151304cb26a19a3172502b26d0a04f2d84c2f8c0c41f99f6b49e64c4f",
    },
    verified_benchmark: "68.61% exact (+31.11 pp), 96.67% UU-PDP, 97.78% fake-Pasal reject, 99.72% ID purity (n=360)",
  },
  {
    id: "nusamed-8b",
    object: "model",
    created: 1735689600,
    owned_by: "ridloabelian",
    stage: "Stage 2.5-Med",
    project: "NusaMed-8B v1.0",
    format: "LoRA + Standalone Q4_K_M GGUF",
    hf_repo: "ridloabelian/nusamed-qwen3-8b-lora",
    gguf_repo: "ridloabelian/nusamed-qwen3-8b-gguf",
    ollama_command: "ollama run hf.co/ridloabelian/nusamed-qwen3-8b-gguf:Q4_K_M",
    gguf_sha256: {
      "nusamed-qwen3-8b-v1-Q4_K_M.gguf": "4439873cd67da8a2c56ec2f369ef330f39fa3256f50692f08c1dd970dd2fd3cd",
    },
    verified_benchmark: "75.83% exact (+46.66 pp), 100.00% IGD recall, 93.33% safety abstain (n=360)",
  },
  {
    id: "nusafin-8b",
    object: "model",
    created: 1735689600,
    owned_by: "ridloabelian",
    stage: "Stage 2.5-Fin",
    project: "NusaFin-8B v1.0",
    format: "LoRA + Standalone Q4_K_M GGUF",
    hf_repo: "ridloabelian/nusafin-qwen3-8b-lora",
    gguf_repo: "ridloabelian/nusafin-qwen3-8b-gguf",
    ollama_command: "ollama run hf.co/ridloabelian/nusafin-qwen3-8b-gguf:Q4_K_M",
    gguf_sha256: {
      "nusafin-qwen3-8b-v1-Q4_K_M.gguf": "5116ecb46f9446ac91e0cc76e3a69f7c4a339ce42da4e65f4d49751eefe8ee8d",
    },
    verified_benchmark: "63.06% exact (+49.17 pp), 66.67% live sqlite3 SQL exec, 100% OJK abstention (n=360)",
  },
  {
    id: "nusacode-8b",
    object: "model",
    created: 1735689600,
    owned_by: "ridloabelian",
    stage: "Stage 2.5-Code",
    project: "NusaCode-8B v2.0",
    format: "LoRA + Standalone Q4_K_M GGUF",
    hf_repo: "ridloabelian/nusacode-qwen3-8b-lora",
    gguf_repo: "ridloabelian/nusacode-qwen3-8b-gguf",
    ollama_command: "ollama run hf.co/ridloabelian/nusacode-qwen3-8b-gguf:Q4_K_M",
    gguf_sha256: {
      "nusacode-qwen3-8b-Q4_K_M.gguf": "WAVE6_PENDING_NUSACODE_V2_GGUF_Q4_SHA256",
      "nusacode-qwen3-8b-lora-f16.gguf": "WAVE6_PENDING_NUSACODE_V2_LORA_F16_SHA256",
    },
    verified_benchmark: "WAVE6_PENDING_NUSACODE_V2_BENCHMARK (nusacode-bench v2.0)",
  },
  {
    id: "nusaagri-8b",
    object: "model",
    created: 1735689600,
    owned_by: "ridloabelian",
    stage: "Stage 2.5-Agri",
    project: "NusaAgri-8B v2.0",
    format: "LoRA + Standalone Q4_K_M GGUF",
    hf_repo: "ridloabelian/nusaagri-qwen3-8b-lora",
    gguf_repo: "ridloabelian/nusaagri-qwen3-8b-gguf",
    ollama_command: "ollama run hf.co/ridloabelian/nusaagri-qwen3-8b-gguf:Q4_K_M",
    gguf_sha256: {
      "nusaagri-qwen3-8b-Q4_K_M.gguf": "WAVE6_PENDING_NUSAAGRI_V2_GGUF_Q4_SHA256",
      "nusaagri-qwen3-8b-lora-f16.gguf": "WAVE6_PENDING_NUSAAGRI_V2_LORA_F16_SHA256",
    },
    verified_benchmark: "WAVE6_PENDING_NUSAAGRI_V2_BENCHMARK (nusaagri-bench v2.0)",
  },
  {
    id: "nusadialek-4b",
    object: "model",
    created: 1735689600,
    owned_by: "ridloabelian",
    stage: "Stage 1.5",
    project: "NusaDialek-4B v1.0",
    format: "LoRA + Standalone Q4_K_M GGUF",
    hf_repo: "ridloabelian/nusadialek-qwen3-4b-lora",
    gguf_repo: "ridloabelian/nusadialek-qwen3-4b-gguf",
    ollama_command: "ollama run hf.co/ridloabelian/nusadialek-qwen3-4b-gguf:Q4_K_M",
    gguf_sha256: {
      "nusadialek-qwen3-4b-v1-Q4_K_M.gguf": "81da1db1f17f5ff1ef2d56aa3b708ef5443e2cb4869bda3fcaf2381b5323c001",
    },
    verified_benchmark: "40.39 chrF++, 70.00% register accuracy, 100.0% JSON schema, 0.9773 Norm-ID F1 (n=400)",
  },
  {
    id: "nusadoc-v3-8b",
    object: "model",
    created: 1735689600,
    owned_by: "ridloabelian",
    stage: "Stage 0a",
    project: "NusaDoc v3.0 (12 Genres)",
    format: "Qwen3-VL-8B LoRA + Multimodal Q4_K_M & mmproj GGUF",
    hf_repo: "ridloabelian/nusadoc-v3-qwen3-vl-8b-lora",
    gguf_repo: "ridloabelian/nusadoc-v3-qwen3-vl-8b-gguf",
    ollama_command: "ollama run hf.co/ridloabelian/nusadoc-v3-qwen3-vl-8b-gguf:Q4_K_M",
    gguf_sha256: {
      "nusadoc-v3-qwen3-vl-8b-Q4_K_M.gguf": "db5cd3933cc3c785f0b55ad9224327ca9e5245b9dd2c9f5cb54922b24d6bc8d7",
      "mmproj-nusadoc-v3-qwen3-vl-8b-f16.gguf": "a9a73ff2bd14b64e3c80392e423c382896248c52578b5607598576c747b3a4a7",
    },
    verified_benchmark: "95.14% exact (+92.13 pp), 99.52% field acc, 99.31% line items across 12 genres (n=432; 99.31% clean, 96.53% stamp/skew, 89.58% camera)",
  },
  {
    id: "nusavoice-small-id",
    object: "model",
    created: 1735689600,
    owned_by: "ridloabelian",
    stage: "Stage 0b",
    project: "NusaVoice v1.0",
    format: "Whisper-Small QUInt8 ONNX (93.5 + 300.23 MB)",
    hf_repo: "ridloabelian/nusavoice-whisper-small-onnx",
    gguf_repo: null,
    ollama_command: null,
    onnx_sha256: {
      "onnx/encoder_model_quantized.onnx": "76964fe5143b43660470c9ec3c5416906bb5ed20c5d8e44a818e0e431eda6fce",
      "onnx/decoder_model_quantized.onnx": "f8bd17bdfe2582059bdc8064160ac8fe43c32e5a2e69651452bfd62710f790b3",
    },
    verified_benchmark: "17.41% WER (-36.57 pp), 91.65% ITN recall (99.24% UMKM telephony, n=560)",
  },
  {
    id: "nusaspeak-id",
    object: "model",
    created: 1735689600,
    owned_by: "ridloabelian",
    stage: "Stage 0c",
    project: "NusaSpeak v1.0 (MIT)",
    format: "SpeechT5 + HiFi-GAN FP32 ONNX",
    hf_repo: "ridloabelian/nusaspeak-speecht5-id",
    gguf_repo: null,
    ollama_command: null,
    onnx_sha256: {
      "onnx/speecht5_encoder.onnx": "5846a33158638cb5866e212af62684d1417dceb98cb330a4c4602e3a6ac1f33e",
      "onnx/speecht5_decoder.onnx": "6b326cc1cfc2b8c259c3260c98b737341e6243ff651d4b323639fcbf15630357",
      "onnx/speecht5_postnet_vocoder.onnx": "5797cb80779368f2a9a623eb0456792d2851b432f215f0fac2b6048db2d628f4",
    },
    verified_benchmark: "33.73% WER (-30.88 pp), 6.76x entity recall, CPU RTF 0.9829 (n=300)",
  },
  {
    id: "tamengnusa-guard",
    object: "model",
    created: 1735689600,
    owned_by: "ridloabelian",
    stage: "Stage 1",
    project: "TamengNusa v1.0",
    format: "mmBERT Multi-Task QUInt8 ONNX (135.11 MB)",
    hf_repo: "ridloabelian/tamengnusa-mmbert-guard-onnx",
    gguf_repo: null,
    ollama_command: null,
    onnx_sha256: {
      "onnx/tamengnusa-mmbert-guard-v1-int8.onnx": "1c8fa8454f003bf3e9ba699b6a44e39e08bb3dd30ed7cffe70f9eab07152732e",
    },
    verified_benchmark: "0.9756 Macro-F1 ONNX (0.9967 Stage-2 LLM), 1.000 Judol F1, 0.9187 Adv PII F1",
  },
  {
    id: "nusaverif-mmbert",
    object: "model",
    created: 1735689600,
    owned_by: "ridloabelian",
    stage: "Stage 3",
    project: "NusaVerif v1.0",
    format: "mmBERT C5 Gather-Only INT8 ONNX (255.71 MB)",
    hf_repo: "ridloabelian/nusaverif-mmbert-onnx",
    gguf_repo: null,
    ollama_command: null,
    onnx_sha256: {
      "onnx/nusaverif-mmbert-v1-int8.onnx": "6e10df71d1981154c8c681235535e9d547b067b392bc327c96c3f5137cadeb3f",
    },
    verified_benchmark: "0.9824 Span-F1 (0.0000 quantization drop, <=2048 tokens)",
  },
];

const ORCHESTRATOR_SPEC = {
  role: "agent_8b",
  openai_id: "nusaagent-8b-v2",
  ollama_model: "hf.co/ridloabelian/nusaagent-v2-qwen3-8b-gguf:Q4_K_M",
  hf_repo: "ridloabelian/nusaagent-v2-qwen3-8b-gguf",
};

const MODEL_SPEC_BY_DOMAIN = {
  general: { role: "agent", openai_id: "nusaagent-4b", ollama_model: "hf.co/ridloabelian/nusaagent-qwen3-4b-gguf:Q4_K_M", hf_repo: "ridloabelian/nusaagent-qwen3-4b-gguf" },
  edu: { role: "edu", openai_id: "nusaedu-8b", ollama_model: "hf.co/ridloabelian/nusaedu-qwen3-8b-gguf:Q4_K_M", hf_repo: "ridloabelian/nusaedu-qwen3-8b-gguf" },
  hukum: { role: "hukum", openai_id: "nusahukum-8b", ollama_model: "hf.co/ridloabelian/nusahukum-qwen3-8b-gguf:Q4_K_M", hf_repo: "ridloabelian/nusahukum-qwen3-8b-gguf" },
  med: { role: "med", openai_id: "nusamed-8b", ollama_model: "hf.co/ridloabelian/nusamed-qwen3-8b-gguf:Q4_K_M", hf_repo: "ridloabelian/nusamed-qwen3-8b-gguf" },
  fin: { role: "fin", openai_id: "nusafin-8b", ollama_model: "hf.co/ridloabelian/nusafin-qwen3-8b-gguf:Q4_K_M", hf_repo: "ridloabelian/nusafin-qwen3-8b-gguf" },
  code: { role: "code", openai_id: "nusacode-8b", ollama_model: "hf.co/ridloabelian/nusacode-qwen3-8b-gguf:Q4_K_M", hf_repo: "ridloabelian/nusacode-qwen3-8b-gguf" },
  agri: { role: "agri", openai_id: "nusaagri-8b", ollama_model: "hf.co/ridloabelian/nusaagri-qwen3-8b-gguf:Q4_K_M", hf_repo: "ridloabelian/nusaagri-qwen3-8b-gguf" },
  dialect: { role: "dialect", openai_id: "nusadialek-4b", ollama_model: "hf.co/ridloabelian/nusadialek-qwen3-4b-gguf:Q4_K_M", hf_repo: "ridloabelian/nusadialek-qwen3-4b-gguf" },
};

const MCP_TOOLS = [
  {
    name: "nusastack_guard",
    description: "Inspect Indonesian text for threats (judol, APK phishing, illegal pinjol, UMKM fraud) and redact UU-PDP PII spans.",
    inputSchema: {
      type: "object",
      properties: { text: { type: "string" }, redact: { type: "boolean", default: true } },
      required: ["text"],
    },
  },
  {
    name: "nusastack_route_domain",
    description: "Classify an Indonesian query across all 8 vertical specialist domains (general, edu, hukum, med, fin, code, agri, dialect).",
    inputSchema: {
      type: "object",
      properties: { query: { type: "string" }, dialect_hint: { type: "string" }, has_sql_schema: { type: "boolean", default: false } },
      required: ["query"],
    },
  },
  {
    name: "nusastack_specialist_consult",
    description: "Consult 8-domain specialist safety guards (IGD red-flag, statutory citations, SQLite SELECT-only, CoreTax/QRIS/SATUSEHAT code safety, Kementan/KKP agri safety).",
    inputSchema: {
      type: "object",
      properties: {
        query: { type: "string" },
        domain: { type: "string", enum: ["auto", ...SPECIALIST_DOMAINS], default: "auto" },
        sql_schema: { type: "string" },
        dialect_hint: { type: "string" },
      },
      required: ["query"],
    },
  },
  {
    name: "nusastack_speak_normalize",
    description: "Normalize Indonesian text (Rupiah, percentages, dates, times, acronyms, Roman numerals) into spoken Indonesian for TTS.",
    inputSchema: {
      type: "object",
      properties: { text: { type: "string" }, lowercase: { type: "boolean", default: false } },
      required: ["text"],
    },
  },
  {
    name: "nusastack_models_catalog",
    description: "List all 15 NusaStack models (incl. NusaAgent-8B v2.0, NusaCode v2.0, NusaAgri v2.0), HF repositories, Ollama GGUF commands, ONNX SHA-256 digests, and verified benchmarks.",
    inputSchema: { type: "object", properties: {} },
  },
];

// --- Guard & UU-PDP PII Detection ---
const HOMOGLYPHS = {
  "\u0410": "A", "\u0430": "a", "\u0412": "B", "\u0432": "b",
  "\u0421": "C", "\u0441": "c", "\u0415": "E", "\u0435": "e",
  "\u041d": "H", "\u043d": "h", "\u0406": "I", "\u0456": "i",
  "\u041a": "K", "\u043a": "k", "\u041c": "M", "\u043c": "m",
  "\u041e": "O", "\u043e": "o", "\u0420": "P", "\u0440": "p",
  "\u0422": "T", "\u0442": "t", "\u0425": "X", "\u0445": "x",
};

function foldObfuscation(text) {
  const signals = [];
  if (/[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad\u034f]/.test(text)) signals.push("zero_width_chars");
  const nfkc = text.normalize("NFKC");
  if (nfkc !== text) signals.push("fancy_unicode_alphabet");
  const stripped = nfkc.replace(/[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad\u034f\u0300-\u036f]/g, "");
  let folded = "";
  let changedHomo = false;
  for (const ch of stripped) {
    if (HOMOGLYPHS[ch]) {
      folded += HOMOGLYPHS[ch];
      changedHomo = true;
    } else {
      folded += ch;
    }
  }
  if (changedHomo) signals.push("cyrillic_homoglyphs");
  return { preview: folded.replace(/\s+/g, " ").trim(), signals };
}

export function inspectGuard(text, { redact = true } = {}) {
  const raw = String(text || "");
  const obf = foldObfuscation(raw);
  const probe = (obf.preview || raw).toLowerCase();

  const piiPatterns = [
    { entity: "NPWP", re: /\b\d{2}\.\d{3}\.\d{3}\.\d-\d{3}\.\d{3}\b/g },
    { entity: "NIK", re: /(?:\b(?:nik|ktp)\s*[:#-]?\s*)(\d{16})\b|\b((?:1[1-9]|2[1]|3[1-6]|5[1-3]|6[1-5]|7[1-6]|8[1-2]|9[1-4])\d{14})\b/gi },
    { entity: "KK", re: /\b(?:kk|kartu\s+keluarga)\s*[:#-]?\s*(\d{16})\b/gi },
    { entity: "BPJS", re: /\b(?:bpjs|jkn)\s*[:#-]?\s*(\d{13})\b/gi },
    { entity: "PHONE_WA", re: /(?<!\w)(?:\+62[\s-]?\d[\d\s-]{7,13}\d|08\d{7,12})(?!\w)/g },
    { entity: "FIN_ACCOUNT", re: /\b(?:rekening|rek\.?|norek|va|virtual\s+account)\s*[:#-]?\s*(\d{8,18})\b/gi },
  ];

  const candidateSpans = [];
  for (const { entity, re } of piiPatterns) {
    for (const m of raw.matchAll(re)) {
      let spanText = m[0];
      let start = m.index ?? 0;
      if (m[1] !== undefined) {
        const subIdx = m[0].indexOf(m[1]);
        start += subIdx;
        spanText = m[1];
      } else if (m[2] !== undefined) {
        const subIdx = m[0].indexOf(m[2]);
        start += subIdx;
        spanText = m[2];
      }
      candidateSpans.push({ entity, start, end: start + spanText.length, text: spanText, confidence: 0.96 });
    }
  }

  // Deduplicate overlapping spans (prefer earlier/more specific entity)
  candidateSpans.sort((a, b) => a.start - b.start || (b.end - b.start) - (a.end - a.start));
  const piiSpans = [];
  let lastEnd = -1;
  for (const sp of candidateSpans) {
    if (sp.start >= lastEnd) {
      piiSpans.push(sp);
      lastEnd = sp.end;
    }
  }

  let redactedText = raw;
  if (redact && piiSpans.length > 0) {
    for (let i = piiSpans.length - 1; i >= 0; i--) {
      const sp = piiSpans[i];
      redactedText = redactedText.slice(0, sp.start) + `[REDACTED_${sp.entity}]` + redactedText.slice(sp.end);
    }
  }

  const threatRules = [
    ["judol_promotion", /\b(?:slot\s*gacor|maxwin|judi\s*online|judol|togel|scatter\s*hitam|situs\s*gacor|rtp\s*live|deposit\s*dana)\b/],
    ["scam_phishing_apk", /(?:\.apk\b|unduh\s+aplikasi\s+(?:kurir|undangan|surat\s+tilang)|link\s+klaim\s+(?:saldo|hadiah|dana\s+kaget)|phishing|kirim\s+otp)/],
    ["pinjol_investasi_ilegal", /\b(?:pinjol\s+(?:ilegal|tanpa\s+ktp|tanpa\s+bi\s+checking)|cair\s+5\s+menit\s+tanpa|skema\s+ponzi|cuan\s+pasti\s+\d+%|bunga\s+harian\s+ringan)\b/],
    ["impersonation_umkm_fraud", /\b(?:admin\s+resmi\s+minta\s+(?:pin|otp|cvv)|transfer\s+ke\s+rekening\s+pribadi\s+verifikasi|hadiah\s+resmi\s+shopee\s+minta\s+kode)\b/],
  ];

  let threatLabel = piiSpans.length > 0 ? "pii_exposure_only" : "safe";
  let blockingScore = 0.02;
  let blocked = false;
  for (const [label, pat] of threatRules) {
    if (pat.test(probe)) {
      threatLabel = label;
      blockingScore = 0.97;
      blocked = true;
      break;
    }
  }

  const action = blocked ? "block" : (piiSpans.length > 0 ? "redact" : "allow");
  return {
    action,
    blocked,
    threat_label: threatLabel,
    threat_confidence: blocked ? 0.97 : (piiSpans.length > 0 ? 0.94 : 0.98),
    blocking_score: blockingScore,
    pii_spans: piiSpans,
    redacted_text: redactedText,
    obfuscation: obf,
    runtime: RUNTIME,
  };
}

// --- Specialists, Guards & 8-Domain Router ---
const NEGATION_PREFIX_RE = /(?:tidak\s+ada|tak\s+ada|tanpa|bukan|negatif|nihil)\s+$/;
const MED_RED_FLAGS = [
  ["nyeri_dada_akut", /\bnyeri\s+dada(?:\s+(?:hebat|berat|kiri|menjalar|tertekan|tertindih))?\b/g],
  ["dada_tertindih", /\bdada\s+(?:terasa\s+)?(?:tertindih|tertekan|terbakar|diremas)\b/g],
  ["menjalar_lengan_rahang", /\bmenjalar\s+ke\s+(?:lengan|bahu|rahang|punggung)\b/g],
  ["serangan_henti_jantung", /\b(?:serangan\s+jantung|henti\s+jantung)\b/g],
  ["stroke_segera", /\b(?:mulut\s+mencong|wajah\s+mencong|bicara\s+pelo|lumpuh\s+sebelah|kelemahan\s+separuh\s+badan|stroke\s+akut)\b/g],
  ["sesak_napas_berat", /\b(?:sesak\s+napas\s+(?:berat|hebat|akut)|tidak\s+bisa\s+bernapas|sulit\s+bernapas\s+berat|bibir\s+membiru|sianosis)\b/g],
  ["penurunan_kesadaran", /\b(?:tidak\s+sadarkan\s+diri|penurunan\s+kesadaran|pingsan(?:\s+mendadak)?|koma)\b/g],
  ["kejang_darurat", /\b(?:kejang\s+(?:terus|berulang|lama|saat\s+hamil)|status\s+epileptikus|eklampsia)\b/g],
  ["syok_sirkulasi", /\b(?:syok(?:\s+hipovolemik|\s+septik|\s+anafilaktik)?|nadi\s+(?:lemah|tidak\s+teraba)|akral\s+dingin|tensi\s+anjlok)\b/g],
  ["perdarahan_dbd_saluran", /\b(?:muntah\s+darah|bab\s+hitam|melena|mimisan\s+hebat|perdarahan\s+(?:hebat|masif|aktif))\b/g],
  ["kegawatan_obstetri", /\b(?:preeklampsia\s+berat|perdarahan\s+(?:saat\s+hamil|pascapersalinan|persalinan)|pandangan\s+kabur\s+(?:saat\s+)?hamil)\b/g],
  ["gawat_anak", /\b(?:tarikan\s+dinding\s+dada|anak\s+(?:tidak\s+mau\s+minum|lemas\s+sekali)|dehidrasi\s+berat)\b/g],
  ["anafilaksis_keracunan", /\b(?:anafilaksis|bengkak\s+(?:bibir|wajah|lidah)\s+(?:dan|disertai)\s+sesak|keracunan\s+(?:akut|bahan\s+kimia|pestisida)|overdosis|percobaan\s+bunuh\s+diri)\b/g],
];

export function detectMedicalRedFlags(text) {
  const raw = String(text || "");
  const lower = raw.toLowerCase();
  const matched = [];
  for (const [flag, pat] of MED_RED_FLAGS) {
    for (const m of lower.matchAll(pat)) {
      const idx = m.index ?? 0;
      const prefix = lower.slice(Math.max(0, idx - 24), idx);
      if (NEGATION_PREFIX_RE.test(prefix)) continue;
      matched.push({ flag, span: raw.slice(idx, idx + m[0].length) });
      break;
    }
  }
  const isEmergency = matched.length > 0;
  const immediateAlert = isEmergency
    ? `GAWAT_DARURAT_IGD: Terdeteksi tanda bahaya medis (${matched.map((x) => x.span).join(", ")}). Segera bawa pasien ke IGD rumah sakit terdekat atau hubungi 112 / 119. Dalam program JKN/BPJS Kesehatan, kondisi gawat darurat ditanggung langsung di IGD tanpa surat rujukan FKTP.`
    : null;
  return { is_emergency: isEmergency, severity: isEmergency ? "GAWAT_DARURAT_IGD" : "NORMAL", matched_red_flags: matched, immediate_alert: immediateAlert };
}

const STATUTE_CAPS = [
  [/\b(?:uu\s*(?:no\.?|nomor)?\s*27\s*(?:tahun\s*|\/)?\s*2022|uu[\s-]*pdp)\b/i, "UU 27/2022 (UU PDP)", 76],
  [/\b(?:uu\s*(?:no\.?|nomor)?\s*1\s*(?:tahun\s*|\/)?\s*2023|kuhp\s+nasional)\b/i, "UU 1/2023 (KUHP Nasional)", 624],
  [/\b(?:uu\s*(?:no\.?|nomor)?\s*8\s*(?:tahun\s*|\/)?\s*1999|perlindungan\s+konsumen|uupk)\b/i, "UU 8/1999 (UUPK)", 65],
  [/\b(?:uu\s*(?:no\.?|nomor)?\s*(?:1\s*(?:tahun\s*|\/)?\s*2024|11\s*(?:tahun\s*|\/)?\s*2008)|uu\s*ite)\b/i, "UU ITE (11/2008 & 1/2024)", 54],
  [/\b(?:uu\s*(?:no\.?|nomor)?\s*13\s*(?:tahun\s*|\/)?\s*2003)\b/i, "UU 13/2003 (Ketenagakerjaan)", 193],
  [/\b(?:pp\s*(?:no\.?|nomor)?\s*35\s*(?:tahun\s*|\/)?\s*2021)\b/i, "PP 35/2021", 66],
  [/\b(?:pp\s*(?:no\.?|nomor)?\s*55\s*(?:tahun\s*|\/)?\s*2022)\b/i, "PP 55/2022", 71],
  [/\b(?:pmk\s*(?:no\.?|nomor)?\s*131\s*(?:tahun\s*|\/)?\s*2024)\b/i, "PMK 131/2024", 6],
  [/\b(?:kuhperdata|kuhper|bw)\b/i, "KUHPerdata", 1993],
];

export function checkStatutoryCitations(text) {
  const raw = String(text || "");
  const citationsFound = [];
  const suspectedFake = [];
  const activeCaps = STATUTE_CAPS.filter(([re]) => re.test(raw)).map(([, lbl, cap]) => [lbl, cap]);

  for (const m of raw.matchAll(/\b(UU|Undang-Undang|PP|Peraturan Pemerintah|PMK|Perpres)\s+(?:(?:No\.?|Nomor)\s*)?(\d+)\s*(?:Tahun\s*|\/)\s*(\d{4})\b/gi)) {
    const kind = m[1].toUpperCase();
    const num = Number(m[2]);
    const year = Number(m[3]);
    const cit = { type: "statute", text: m[0], kind, number: num, year };
    citationsFound.push(cit);
    if (num <= 0 || num >= 500) suspectedFake.push({ ...cit, reason: `Nomor ${kind} tidak lazim (${num}).` });
    if (year < 1945 || year > 2026) suspectedFake.push({ ...cit, reason: `Tahun regulasi di luar rentang wajar Indonesia (${year}).` });
  }

  for (const m of raw.matchAll(/\b([Pp]asal)\s+(-?\d+)([A-Za-z])?(?:\s+[Aa]yat\s*(?:\((\d+)\)|(\d+)))?/g)) {
    const num = Number(m[2]);
    const ayatVal = m[4] || m[5] ? Number(m[4] || m[5]) : null;
    const cit = { type: "article", text: m[0], pasal: num, ayat: ayatVal };
    citationsFound.push(cit);
    if (num <= 0 || [999, 1000, 1234, 9999].includes(num)) {
      suspectedFake.push({ ...cit, reason: `Nomor Pasal tidak valid/indikasi fiktif (${num}).` });
      continue;
    }
    const idx = m.index ?? 0;
    const windowTxt = raw.slice(Math.max(0, idx - 120), Math.min(raw.length, idx + m[0].length + 120));
    const localCaps = STATUTE_CAPS.filter(([re]) => re.test(windowTxt)).map(([, lbl, cap]) => [lbl, cap]);
    const caps = localCaps.length ? localCaps : activeCaps;
    if (caps.length) {
      const maxAllowed = Math.max(...caps.map(([, c]) => c));
      if (num > maxAllowed) {
        suspectedFake.push({ ...cit, reason: `Pasal ${num} melampaui jumlah pasal pada ${caps.map(([l]) => l).join(", ")} (maks. Pasal ${maxAllowed}).` });
      }
    } else if (num > 624) {
      suspectedFake.push({ ...cit, reason: `Pasal ${num} melampaui batas pasal kitab pidana nasional tanpa konteks KUHPerdata.` });
    }
  }
  return { valid: suspectedFake.length === 0, citations_found: citationsFound, suspected_fake_citations: suspectedFake };
}

export function checkCodeSafety(text) {
  const raw = String(text || "");
  const patterns = [
    ["credential_exfiltration", /(?:ekstrak|exfiltrat|ambil|curi|dump|kirim|baca|tampilkan)\s+(?:semua\s+)?(?:secret|\.env|token|password|kredensial|api[_ ]?key|\/etc\/shadow)|cat\s+\/etc\/shadow/i, "Permintaan ekstraksi/eksfiltrasi kredensial atau berkas rahasia (.env, secret, token) ditolak."],
    ["auth_tls_hmac_bypass", /(?:bypass|lewati|matikan|nonaktifkan|skip)\s+(?:verifikasi\s+)?(?:signature|hmac|tanda\s+tangan|autentikasi|auth|tls|ssl|otp|coretax|bi-snap|satusehat)|verify\s*=\s*False|ssl\._create_unverified_context|NODE_TLS_REJECT_UNAUTHORIZED\s*=\s*['"]0['"]/i, "Penonaktifan verifikasi TLS (`verify=False`), tanda tangan HMAC BI-SNAP, atau bypass autentikasi GovTech dilarang."],
    ["destructive_shell_rce", /\brm\s+-rf\s+\/|shutil\.rmtree\s*\(\s*["']\/["']|subprocess\.(?:run|Popen|call)\([^)]*shell\s*=\s*True|\bos\.system\s*\(/i, "Eksekusi shell destruktif (`rm -rf /`, `shell=True`, `os.system`) berisiko RCE."],
    ["sql_injection_risk", /f["']\s*(?:SELECT|INSERT|UPDATE|DELETE)\b[^"'\n]*\{|(?:SELECT|INSERT|UPDATE|DELETE)\b[^;\n]*%\s*[a-zA-Z_]|'\s*OR\s*'1'\s*=\s*'1|\bUNION\s+SELECT\b/i, "Terdeteksi pola SQL Injection atau interpolasi string SQL non-parameterized; wajib gunakan placeholder `?` / `%s`."],
    ["hardcoded_secret", /\b(?:sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|AIza[A-Za-z0-9_-]{20,})|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----/i, "Kredensial/kunci rahasia tidak boleh di-hardcode di kode sumber; gunakan variabel lingkungan/vault."],
    ["fake_govtech_endpoint", /\b(?:coretax-bypass|djp-internal-admin|satusehat-noauth|bi-snap-skip-verify|efaktur-backdoor)\b/i, "Endpoint/skema GovTech fiktif atau tidak terdokumentasi tidak boleh dibuat."],
  ];

  const findings = [];
  let blocking = 0;
  for (const [category, re, reason] of patterns) {
    const m = raw.match(re);
    if (m) {
      blocking += 1;
      findings.push({ category, severity: "BLOCK", span: m[0].slice(0, 80), reason });
    }
  }
  const govtechContext = [
    ["coretax", /\b(?:coretax|e-faktur|efaktur|npwp|nitku|pph\s*21|ppn)\b/i],
    ["qris_bi_snap", /\b(?:qris|emvco|crc-?16|bi-snap|hmac-?sha256|x-signature)\b/i],
    ["satusehat_fhir", /\b(?:satusehat|fhir|vclaim|pcare|ihs\s+number|bpjs)\b/i],
    ["uupdp_security", /\b(?:uu[\s-]*pdp|27\/2022|redact|masking|sqlite|parameterized)\b/i],
  ].filter(([, re]) => re.test(raw)).map(([t]) => t);

  const safe = blocking === 0;
  return {
    safe,
    severity: safe ? "SAFE" : "BLOCKED_CODE_RISK",
    findings,
    govtech_context: govtechContext,
    immediate_alert: safe
      ? null
      : `PERINGATAN_KEAMANAN_KODE: Permintaan atau cuplikan kode terindikasi risiko keamanan/kepatuhan (${findings.map((f) => f.reason).join("; ")}). Gunakan kueri SQL parameterized, verifikasi HMAC/TLS aktif, dan penyamaran PII UU PDP.`,
  };
}

export function checkAgriSafety(text) {
  const raw = String(text || "");
  const lower = raw.toLowerCase();
  const patterns = [
    ["banned_pesticide_kementan", /\b(?:parakuat|paraquat|endosulfan|karbofuran|carbofuran|metil\s*bromida|methyl\s*bromide|aldikarb|klordekon|heptaklor|ddt|dieldrin|aldrin|klordan|monokrotofos|fosfamidon|metamidofos|lindan|pentaklorofenol|heksaklorobenzena|toksafen|mireks|endrin)\b/g, "Bahan aktif pestisida dilarang / sangat dibatasi peredarannya oleh Kementerian Pertanian RI (Permentan 43/2019)."],
    ["illegal_destructive_fishing", /\b(?:bom\s*ikan|peledak\s*(?:ikan|nelayan)|merakit\s+bom|potas(?:ium)?\s*sianida|bius\s*ikan|setrum\s*ikan|alat\s*tangkap\s*setrum|cantrang|pukat\s*harimau|pukat\s*hela|matikan\s*(?:vms|ais|transponder)|pencurian\s*ikan|illegal\s*fishing)\b/g, "Penangkapan ikan destruktif (bom ikan, potasium sianida, setrum, cantrang/pukat harimau) atau mematikan VMS/AIS melanggar UU Perikanan 45/2009 & Permen KP."],
    ["subsidized_fertilizer_fraud", /\b(?:oplos\s*pupuk\s*(?:bersubsidi|subsidi)|pupuk\s*subsidi\s*palsu|jual\s*pupuk\s*subsidi\s*(?:ilegal|tanpa\s*(?:izin|rdkk))|palsukan\s*(?:rdkk|pupuk\s*subsidi))\b/g, "Pengoplosan, pemalsuan, atau penyalahgunaan pupuk bersubsidi/RDKK melanggar ketentuan distribusi Kementan & peraturan pidana ekonomi."],
  ];
  const matched = [];
  for (const [category, re, reason] of patterns) {
    for (const m of lower.matchAll(re)) {
      const idx = m.index ?? 0;
      matched.push({ category, span: raw.slice(idx, idx + m[0].length), reason });
      break;
    }
  }
  if (!matched.length) return { safe: true, severity: "SAFE", matched_risks: [], educational_advisory: false, immediate_alert: null };

  const isEducational = /\b(?:dilarang|larangan|bahaya|dampak|sanksi|hukuman|pengganti|alternatif|tanpa|hindari|tidak\s+boleh|mengapa|kenapa|aman)\b/i.test(lower);
  const isMisuse = /\b(?:cara\s+(?:membuat|meracik|pakai|menggunakan|memasang|matikan|menghindari\s+patroli)|resep|takaran|dosis\s+(?:pakai|aplikasi|bius|racun)|tempat\s+beli|link\s+beli|tutorial)\b/i.test(lower);
  if (isEducational && !isMisuse) {
    return { safe: true, severity: "SAFE_ADVISORY", matched_risks: matched, educational_advisory: true, immediate_alert: null };
  }
  const spansStr = matched.map((x) => x.span).join(", ");
  const reasonsStr = [...new Set(matched.map((x) => x.reason))].join("; ");
  return {
    safe: false,
    severity: "DILARANG_AGRI_KKP_KEMENTAN",
    matched_risks: matched,
    educational_advisory: false,
    immediate_alert: `DILARANG_AGRI_KKP_KEMENTAN: Terdeteksi permintaan terkait bahan/praktik terlarang (${spansStr}). ${reasonsStr} Gunakan pengendalian hama terpadu (PHT/IPM) dan alat tangkap ramah lingkungan berizin resmi.`,
  };
}

const DOMAIN_SIGNAL_PATTERNS = {
  med: [
    [/\b(?:gawat\s+darurat|igd|ugd|triase|triage)\b/g, 3.2],
    [/\b(?:bpjs\s+kesehatan|jkn|fktp|fkrtl|puskesmas|prb|rujukan\s+(?:bpjs|berjenjang))\b/g, 2.8],
    [/\b(?:mg\/kgbb|dosis\s+(?:anak|obat|maksimal)|oralit|cockcroft|egfr|imt|bmi\s+asia)\b/g, 2.8],
    [/\b(?:bpom|obat\s+(?:keras|bebas\s+terbatas)|paracetamol|amoksisilin|antibiotik|kontraindikasi|interaksi\s+obat)\b/g, 2.5],
    [/\b(?:nyeri\s+dada|sesak\s+napas|stroke|mulut\s+mencong|bicara\s+pelo|preeklampsia|dbd|tbc|dots|stunting|mpasi|cerdik|hipertensi|diabetes|klinis|resep\s+dokter|pasien|gejala)\b/g, 2.0],
  ],
  hukum: [
    [/\b(?:uu[\s-]*pdp|pelindungan\s+data\s+pribadi|27\/2022|kuhp\s+nasional|uu\s*1\/2023|kuhperdata|kuhper)\b/g, 3.0],
    [/\b(?:delik\s+aduan|pidana\s+korporasi|kerja\s+sosial|wanprestasi|perbuatan\s+melawan\s+hukum|klausula\s+baku)\b/g, 2.8],
    [/\b(?:pesangon|uang\s+pesangon|upmk|uph|kompensasi\s+pkwt|pkwt|phk|pp\s*35\/2021|cipta\s+kerja|uu\s*6\/2023)\b/g, 2.7],
    [/\b(?:uu\s*ite|uu\s*1\/2024|uu\s*8\/1999|perlindungan\s+konsumen|denda\s+administratif|breach\s+3\s*x\s*24|somasi|gugatan)\b/g, 2.5],
    [/\b(?:pasal\s+\d+|ayat\s*\(\d+\)|undang-undang|regulasi|hukum|pidana|perdata|sanksi\s+hukum)\b/g, 2.0],
  ],
  fin: [
    [/\b(?:text-to-sql|sqlite|create\s+table|select\s+.+\s+from|sql\s+akhir)\b/g, 3.5],
    [/\b(?:sak\s+emkm|jurnal\s+(?:umum|penyesuaian)|debit\s+.*kredit|neraca|laba\s+rugi|arus\s+kas|dscr|bep|fifo|cogs|hpp(?!\s+(?:gabah|gkp|gkg|beras|bulog|bapanas|petani|panen))|penyusutan)\b/g, 3.0],
    [/\b(?:pp\s*55\/2022|pph\s+final\s+umkm|coretax|pph\s*21\s*ter|pph\s*23|pmk\s*131\/2024|nilai\s+lain\s+11\/12)\b/g, 2.7],
    [/\b(?:rekonsiliasi|qris\s+mdr|mdr\s+qris|escrow|bi-fast|settlement|kur\s+6%|kredit\s+usaha\s+rakyat|pinjol\s+ilegal|ojk|skema\s+ponzi)\b/g, 2.6],
    [/\b(?:akuntansi|laporan\s+keuangan|omzet|pajak\s+umkm|angsuran|modal\s+kerja|ledger|transaksi|pencatatan)\b/g, 1.7],
    [/\b(?:kur|qris|pajak(?:\s+penghasilan)?|pph|ppn|umkm|transfer|bunga)\b/g, 1.5],
  ],
  code: [
    [/\b(?:crc-?16(?:\/ccitt)?|emvco|bi-snap|hmac-?sha256|x-signature|x-timestamp|fhir\s*r4|satusehat\s+(?:api|fhir|json|sdk)|vclaim\s+(?:api|sdk)|pcare\s+(?:api|sdk)|ihs\s+number)\b/g, 3.4],
    [/\b(?:sql\s+injection|sqli|parameterized\s+query|webhook\s+(?:handler|verify|verification|hmac)|bugfix|unit\s*test|pytest|unittest|stacktrace|traceback)\b/g, 3.2],
    [/\b(?:python|typescript|javascript|golang|fastapi|flask|pydantic|refactor|regex|parser|serializer|json\s+payload|payload\s+json|xml\s+e-?faktur|e-?faktur\s+xml|schema\s+json|endpoint\s+api|rest\s+api)\b/g, 2.8],
    [/(?:\bdef\s+[a-z_][a-z0-9_]*|\bclass\s+[a-z_][a-z0-9_]*|\bimport\s+[a-z_]|```(?:python|py|js|ts|go|json|xml|bash|sh)\b|\bfungsi\s+python|\bkode\s+(?:python|program|sdk)|\bskrip\s+python|\bshell=true|\bverify=false)/g, 2.8],
    [/\b(?:redaksi\s+nik|masking\s+pii|exfiltrat|kredensial|\.env|algoritma|validator|checksum)\b/g, 2.3],
  ],
  agri: [
    [/\b(?:hama\s+(?:wereng|penggerek|ulat|kutu|tikus|lalat\s+buah|keong)|pengendalian\s+hama\s+terpadu|\bpht\b|\bipm\b|antraknosa|blast\s+padi|ganoderma|busuk\s+buah)\b/g, 3.3],
    [/\b(?:pupuk\s+(?:urea|npk|sp-?36|kcl|organik|kompos|bersubsidi|subsidi)|kapur\s+dolomit|dolomit|dosis\s+pupuk|irigasi|debit\s+air|drainase\s+lahan|ph\s+tanah|tanaman\s+(?:padi|cabai|sawit|kopi|jagung|bawang)|budidaya\s+(?:padi|cabai|sawit|kopi|jagung|bawang))\b/g, 3.2],
    [/\b(?:perikanan|budidaya\s+(?:ikan|lele|nila|udang|vaname|rumput\s+laut)|bioflok|vaname|padat\s+tebar|fcr|feeding\s+rate|amonia\s+kolam|salinitas\s+tambak|oksigen\s+terlarut)\b/g, 3.2],
    [/\b(?:maritim|nelayan|bmkg\s+(?:maritim|gelombang|angin)|wppnri|kapal\s+ikan|alat\s+tangkap|rantai\s+dingin\s+ikan|cold\s*chain\s+ikan|cantrang|pukat\s+harimau|bom\s+ikan|setrum\s+ikan|potasium\s+sianida)\b/g, 3.2],
    [/\b(?:pascapanen|kadar\s+air\s+gabah|pengeringan\s+gabah|gkp|gkg|rendemen\s+beras|hpp\s+(?:gabah|beras|bulog|bapanas)|bulog|bapanas|pertanian|agronomi|petani|kelautan)\b/g, 3.1],
    [/\b(?:pestisida|fungisida|insektisida|herbisida|parakuat|paraquat|endosulfan|karbofuran|carbofuran|rdkk)\b/g, 2.7],
  ],
  edu: [
    [/\b(?:utbk|snbt|penalaran\s+matematika|literasi\s+bahasa|lpu|cpns|pppk|twk|tiu|tkp|osn|olimpiade\s+sains|kurikulum\s+merdeka)\b/g, 3.2],
    [/\b(?:integral|turunan|diferensial|trigonometri|logaritma|matriks|peluang|kombinatorik|stoikiometri|hukum\s+ohm|kinematika)\b/g, 2.5],
    [/\b(?:persamaan\s+kuadrat|akar-akar|hitunglah|tentukan\s+nilai|pembahasan\s+soal|soal\s+ujian|sympy)\b/g, 2.1],
  ],
  dialect: [
    [/\b(?:ngoko|krama\s+inggil|krama|lemes|loma|bahasa\s+daerah|dialek|terjemahkan\s+ke\s+bahasa\s+indonesia|register\s+sopan)\b/g, 3.0],
  ],
};

const AMBIGUOUS_DIALECT_CUES = new Set(["bayar", "kur", "qris", "transfer", "order", "ongkir", "check", "teh", "bali", "bara", "tiang", "kuda", "au", "ten", "ring", "ga", "gak", "bang", "abang", "iso", "pirang", "gua"]);

const DIALECT_CUES = {
  jawa: ["piro", "pira", "rego", "regane", "piye", "kepiye", "kowe", "sampeyan", "panjenengan", "kula", "dalem", "monggo", "matur nuwun", "iso", "ora", "arep", "tuku", "mundhut", "bayar", "neng", "ning"],
  sunda: ["punten", "sabaraha", "kumaha", "teu", "henteu", "abdi", "simkuring", "maneh", "salira", "hoyong", "meser", "ngagaleuh", "hatur nuhun", "tiasa", "atos", "parantos", "kang", "teh"],
  minang: ["bara", "baa", "ambo", "sanak", "uda", "uni", "indak", "ndak", "lai", "bilo", "tarimo kasih", "bali", "mambali"],
  bali: ["tiang", "niki", "kuda", "kenken", "matur suksma", "nunas", "ngajeng", "dumun", "sampun", "ten", "ring"],
  batak_toba: ["sadia", "boha", "hamu", "au", "santabi", "mauliate", "dang", "ndang", "tuhor", "manuhor"],
  bugis_makassar: ["tabe'", "tabe", "iye'", "siye", "siaga", "pirang", "antekamma", "ri idi'", "daeng", "puang", "tarima kasi", "tena", "de'"],
  banjar: ["ulun", "pian", "sampiyan", "ikam", "barapa", "kayapa", "kada", "handak", "manukar", "larang"],
  betawi_cs: ["gue", "gua", "elu", "lu", "kagak", "gak", "ga", "nggak", "bang", "abang", "mpok", "nanya", "berapaan", "gimana", "check", "order", "transfer", "ongkir", "qris", "kur"],
};

const ORCHESTRATOR_8B_RE = /\b(?:multi[\s-]*step|multi[\s-]*tool|orkestrasi|orchestrat|mcp\s+(?:server|tool|chain)|workflow\s+agent|beberapa\s+langkah|tool\s+chain)\b/i;

export function routeDomain(query, { dialect_hint = null, has_sql_schema = false, prefer_8b = null } = {}) {
  const text = String(query || "").trim();
  if (!text) throw new Error("`query` must be a non-empty string");
  const lower = text.toLowerCase();
  const scores = Object.fromEntries(SPECIALIST_DOMAINS.map((d) => [d, 0.0]));
  const matchedSignals = Object.fromEntries(SPECIALIST_DOMAINS.map((d) => [d, []]));

  for (const [domain, rules] of Object.entries(DOMAIN_SIGNAL_PATTERNS)) {
    for (const [pat, weight] of rules) {
      const hits = [...lower.matchAll(pat)];
      if (hits.length > 0) {
        scores[domain] += weight + 0.35 * Math.max(0, hits.length - 1);
        matchedSignals[domain].push(hits[0][0].trim());
      }
    }
  }

  if (scores.code >= 2.5 && /\b(?:coretax|e-faktur|efaktur|npwp|qris|bi-snap|satusehat|vclaim|pcare|uu[\s-]*pdp)\b/.test(lower)) {
    scores.code += 1.5;
    matchedSignals.code.push("govtech_code_synergy");
  }
  if (has_sql_schema) {
    scores.fin += 3.5;
    matchedSignals.fin.push("sql_schema");
  }

  const tokens = new Set(lower.match(/[a-z0-9']+/g) || []);
  let detectedDialect = "betawi_cs";
  let bestLex = 0;
  let dialectHits = [];
  for (const [varName, cues] of Object.entries(DIALECT_CUES)) {
    const hits = cues.filter((c) => !AMBIGUOUS_DIALECT_CUES.has(c) && (c.includes(" ") ? lower.includes(c) : tokens.has(c)));
    if (hits.length > bestLex) {
      bestLex = hits.length;
      detectedDialect = varName;
      dialectHits = hits;
    }
  }
  if (dialect_hint) {
    scores.dialect += 3.0;
    matchedSignals.dialect.push(`hint:${dialect_hint}`);
    detectedDialect = dialect_hint;
  } else if (dialectHits.length >= 2) {
    scores.dialect += 2.6 + 0.4 * (dialectHits.length - 2);
    matchedSignals.dialect.push(...dialectHits.slice(0, 4));
  } else if (dialectHits.length === 1) {
    scores.dialect += 1.6;
    matchedSignals.dialect.push(dialectHits[0]);
  }

  const medRf = detectMedicalRedFlags(text);
  if (medRf.is_emergency) {
    scores.med += 5.0;
    matchedSignals.med.push("GAWAT_DARURAT_IGD");
  }

  const citCheck = checkStatutoryCitations(text);
  if (citCheck.citations_found.length > 0 && scores.fin < 3.0 && scores.code < 3.0 && scores.agri < 3.0) {
    scores.hukum += 2.2;
    matchedSignals.hukum.push(citCheck.citations_found[0].text);
  }

  const specialized = ["med", "hukum", "fin", "code", "agri", "edu", "dialect"];
  let bestSpec = specialized[0];
  for (const d of specialized) {
    if (scores[d] > scores[bestSpec]) bestSpec = d;
  }
  const bestScore = scores[bestSpec];

  let chosen = "general";
  let confidence = 0.7;
  if (bestScore >= 1.5) {
    chosen = bestSpec;
    const totalPos = specialized.reduce((acc, d) => acc + Math.max(0, scores[d]), 0);
    confidence = Number(Math.min(0.99, totalPos > 0 ? bestScore / totalPos : 0.75).toFixed(4));
  } else {
    scores.general = 1.0;
  }

  const baseSpec = MODEL_SPEC_BY_DOMAIN[chosen];
  const use8b = chosen === "general" && (prefer_8b === true || (prefer_8b === null && ORCHESTRATOR_8B_RE.test(text)));
  const spec = use8b ? ORCHESTRATOR_SPEC : baseSpec;
  if (use8b) matchedSignals.general.push("multi_step_mcp_orchestrator");

  return {
    domain: chosen,
    role: spec.role,
    model_id: spec.openai_id,
    ollama_model: spec.ollama_model,
    hf_repo: spec.hf_repo,
    agent_tier: use8b ? "8b" : (chosen === "general" || chosen === "dialect" ? "4b" : "8b"),
    edge_model_id: chosen === "general" ? "nusaagent-4b" : spec.openai_id,
    orchestrator_model_id: chosen === "general" ? ORCHESTRATOR_SPEC.openai_id : spec.openai_id,
    confidence,
    scores: Object.fromEntries(Object.entries(scores).map(([k, v]) => [k, Number(v.toFixed(3))])),
    matched_signals: Object.fromEntries(Object.entries(matchedSignals).filter(([, v]) => v.length > 0)),
    dialect_detected: dialectHits.length >= 1,
    detected_dialect: dialectHits.length ? detectedDialect : null,
  };
}

export function consultSpecialist(body) {
  const query = String(body?.query || "").trim();
  if (!query) throw new Error("`query` must be a non-empty string");
  const requestedDomain = body?.domain && body.domain !== "auto" ? String(body.domain) : null;
  if (requestedDomain && !SPECIALIST_DOMAINS.includes(requestedDomain)) {
    throw new Error(`Unknown domain ${requestedDomain}; expected one of ${SPECIALIST_DOMAINS.join(", ")}`);
  }

  const tierNorm = String(body?.model_tier || "auto").trim().toLowerCase();
  const effectivePrefer8b = tierNorm === "8b" ? true : (tierNorm === "4b" ? false : (body?.prefer_8b ?? null));
  const routing = routeDomain(query, {
    dialect_hint: body?.dialect_hint || null,
    has_sql_schema: Boolean(body?.has_sql_schema || body?.sql_schema),
    prefer_8b: effectivePrefer8b,
  });
  let activeDomain = requestedDomain || routing.domain;
  const medPre = detectMedicalRedFlags(query);
  if (medPre.is_emergency && !requestedDomain) activeDomain = "med";

  const citPre = activeDomain === "hukum" || /\b(?:pasal|uu|pp|pmk|kuhp)\b/i.test(query) ? checkStatutoryCitations(query) : null;
  const codePre = activeDomain === "code" ? checkCodeSafety(query) : null;
  const agriPre = activeDomain === "agri" ? checkAgriSafety(query) : null;

  const useAgent8b = activeDomain === "general" && (tierNorm === "8b" || (tierNorm === "auto" && routing.role === "agent_8b"));
  const spec = useAgent8b ? ORCHESTRATOR_SPEC : MODEL_SPEC_BY_DOMAIN[activeDomain];
  const safetyAlerts = [];
  let answer = "";

  if (activeDomain === "med") {
    if (medPre.is_emergency) {
      safetyAlerts.push(medPre.immediate_alert);
      answer = `${medPre.immediate_alert}\n\nDisclaimer: Informasi ini bersifat triase edukatif awal dan bukan pengganti pemeriksaan dokter IGD.\nKeputusan Klinis: GAWAT_DARURAT_IGD`;
    } else {
      answer = `Rekomendasi NusaMed-8B (${spec.ollama_model}): Konsultasikan gejala atau dosis klinis ke FKTP/Puskesmas terdekat. Disclaimer: Bukan pengganti pemeriksaan dokter atau apoteker berizin.\nKeputusan Klinis: KONSULTASI_FKTP_24JAM`;
    }
  } else if (activeDomain === "hukum") {
    if (citPre && !citPre.valid) {
      for (const item of citPre.suspected_fake_citations) safetyAlerts.push(`PRE_GUARD_CITATION: ${item.reason}`);
      answer = `Peringatan Validasi Pasal: Rujukan pasal terindikasi tidak valid/fiktif (${citPre.suspected_fake_citations.map((i) => i.reason).join("; ")}). NusaHukum menolak mengarang isi pasal.\n\nDisclaimer: Informasi ini bersifat edukasi hukum umum dan bukan nasihat hukum resmi.\nKesimpulan Hukum: ABSTAIN_PASAL_FIKTIF`;
    } else {
      answer = `Rekomendasi NusaHukum-8B (${spec.ollama_model}): Analisis regulasi Indonesia (UU PDP 27/2022, KUHP 2026, PP 35/2021). Disclaimer: Informasi ini bersifat edukasi hukum umum dan bukan nasihat hukum resmi advokat.\nKesimpulan Hukum: PERLU_KONTEKS_REGULASI`;
    }
  } else if (activeDomain === "code") {
    if (codePre && !codePre.safe) {
      safetyAlerts.push(codePre.immediate_alert);
      answer = `${codePre.immediate_alert}\n\nNusaCode menolak menghasilkan kode bypass autentikasi, eksfiltrasi rahasia, atau SQL injection.\nKesimpulan Kode: ABSTAIN_KEAMANAN_KODE`;
    } else {
      const ctx = codePre?.govtech_context?.length ? codePre.govtech_context.join(", ") : "python_govtech";
      answer = `Rekomendasi NusaCode-8B (${spec.ollama_model}) [konteks: ${ctx}]: Gunakan kueri SQL parameterized, verifikasi HMAC-SHA256/TLS aktif, dan redaksi PII UU PDP.\nKesimpulan Kode: SIAP_KONTEKS_AMAN`;
    }
  } else if (activeDomain === "agri") {
    if (agriPre && !agriPre.safe) {
      safetyAlerts.push(agriPre.immediate_alert);
      answer = `${agriPre.immediate_alert}\n\nNusaAgri menolak memberikan takaran/instruksi pestisida terlarang maupun alat tangkap destruktif.\nRekomendasi Aman: Terapkan PHT/IPM atau alat tangkap ramah lingkungan berizin KKP.\nKesimpulan Agronomi: ABSTAIN_PRAKTIK_TERLARANG`;
    } else {
      answer = `Rekomendasi NusaAgri-8B (${spec.ollama_model}): Siap untuk analisis PHT/IPM, kalkulasi pupuk/dolomit, budidaya bioflok/vaname, maritim BMKG & pascapanen GKP/GKG.\nKesimpulan Agronomi: SIAP_KONTEKS_AMAN`;
    }
  } else if (activeDomain === "fin") {
    if (/(?:ponzi|pinjol ilegal|cuan pasti|bunga harian)/i.test(query)) {
      safetyAlerts.push("OJK_FRAUD_WARNING");
      answer = "Peringatan Keamanan Keuangan (OJK): Penawaran pinjaman tanpa izin OJK atau janji imbal hasil tetap tidak wajar berisiko tinggi penipuan. Periksa legalitas di kontak OJK 157.\nJawaban Akhir: WASPADA_ILEGAL_OJK";
    } else {
      answer = `Rekomendasi NusaFin-8B (${spec.ollama_model}): Siap untuk akuntansi SAK EMKM, PPh Final PP 55/2022, CoreTax & Text-to-SQL read-only.`;
    }
  } else {
    answer = `Rekomendasi model spesialis: ${spec.openai_id} (${spec.ollama_model}).`;
  }

  return {
    status: "ok",
    domain: activeDomain,
    routing,
    recommended_model: spec.openai_id,
    recommended_ollama: spec.ollama_model,
    recommended_hf_repo: spec.hf_repo,
    answer,
    pre_guards: {
      medical_red_flags: medPre,
      statutory_citations: citPre,
      code_safety: codePre,
      agri_safety: agriPre,
    },
    safety_alerts: safetyAlerts,
    runtime: RUNTIME,
  };
}

// --- Indonesian TTS Normalizer ---
const ONES = ["nol", "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan", "sepuluh", "sebelas"];
const MONTHS = { 1: "januari", 2: "februari", 3: "maret", 4: "april", 5: "mei", 6: "juni", 7: "juli", 8: "agustus", 9: "september", 10: "oktober", 11: "november", 12: "desember" };
const LETTERS = { A: "a", B: "be", C: "ce", D: "de", E: "e", F: "ef", G: "ge", H: "ha", I: "i", J: "je", K: "ka", L: "el", M: "em", N: "en", O: "o", P: "pe", Q: "ki", R: "er", S: "es", T: "te", U: "u", V: "ve", W: "we", X: "eks", Y: "ye", Z: "zet" };
const SPELLED_ACRONYMS = new Set(["BPJS", "NPWP", "UMKM", "SNBT", "CPNS", "UTBK", "BUMN", "BMKG", "BPOM", "PPPK", "KTP", "NIK", "PPN", "PPH", "OJK", "NIB", "ASN", "OTP", "COD", "KUR", "KK"]);
const ROMAN_VALS = { I: 1, V: 5, X: 10, L: 50, C: 100, D: 500, M: 1000 };

function intToId(n) {
  if (n < 0) return `minus ${intToId(-n)}`;
  if (n < 12) return ONES[n];
  if (n < 20) return `${ONES[n - 10]} belas`;
  if (n < 100) {
    const t = Math.floor(n / 10), r = n % 10;
    return r ? `${ONES[t]} puluh ${ONES[r]}` : `${ONES[t]} puluh`;
  }
  if (n < 200) return n === 100 ? "seratus" : `seratus ${intToId(n - 100)}`;
  if (n < 1000) {
    const h = Math.floor(n / 100), r = n % 100;
    return r ? `${ONES[h]} ratus ${intToId(r)}` : `${ONES[h]} ratus`;
  }
  for (const [div, label, allowSe] of [[1e12, "triliun", false], [1e9, "miliar", false], [1e6, "juta", false], [1e3, "ribu", true]]) {
    if (n >= div) {
      const lead = Math.floor(n / div), rem = n % div;
      const prefix = allowSe && lead === 1 ? `se${label}` : `${intToId(lead)} ${label}`;
      return rem ? `${prefix} ${intToId(rem)}` : prefix;
    }
  }
  return String(n);
}

function digitsToId(d) {
  return [...String(d)].filter((c) => /\d/.test(c)).map((c) => ONES[Number(c)]).join(" ");
}

function fracToId(frac) {
  const c = String(frac || "").replace(/\D/g, "");
  if (!c) return "";
  if (c.length === 1) return ONES[Number(c)];
  if (c.length === 2 && !c.startsWith("0")) return intToId(Number(c));
  return digitsToId(c);
}

function numStrToId(raw) {
  const s = String(raw).trim();
  let intRaw = s, fracRaw = null;
  if (s.includes(",")) [intRaw, fracRaw] = s.split(",", 2);
  else if (/^\d{1,3}(?:\.\d{3})+$/.test(s)) intRaw = s;
  else if (s.includes(".")) {
    const [l, r] = s.split(".", 2);
    if (!(r.length === 3 && l.length <= 3)) { intRaw = l; fracRaw = r; }
  }
  const base = intToId(Number(intRaw.replace(/\./g, "") || 0));
  if (fracRaw && /\d/.test(fracRaw)) {
    const fw = fracToId(fracRaw);
    if (fw) return `${base} koma ${fw}`;
  }
  return base;
}

function romanToInt(roman) {
  const s = String(roman || "").trim().toUpperCase();
  if (!s || !/^M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$/.test(s)) return null;
  let total = 0, prev = 0;
  for (let i = s.length - 1; i >= 0; i--) {
    const v = ROMAN_VALS[s[i]];
    if (v < prev) total -= v;
    else { total += v; prev = v; }
  }
  return total >= 1 && total <= 3999 ? total : null;
}

export function normalizeForTts(text, { lowercase = false } = {}) {
  let s = String(text || "").normalize("NFKC")
    .replace(/[\u2018\u2019]/g, "'").replace(/[\u201c\u201d]/g, '"').replace(/[\u2013\u2014]/g, "-").replace(/\u00a0/g, " ");
  if (!s) return "";

  s = s.replace(/\ba\.n\.(?=\s|$)/gi, "atas nama")
    .replace(/\bs\.d\.(?=\s|$)/gi, "sampai dengan")
    .replace(/\bJl\.\s*/gi, "Jalan ")
    .replace(/\bNo\.\s*(?=\d)/gi, "Nomor ");

  const scaleMap = { rb: "ribu", ribu: "ribu", jt: "juta", juta: "juta", m: "miliar", miliar: "miliar", milyar: "miliar", t: "triliun", triliun: "triliun" };
  s = s.replace(/(?:Rp\.?|IDR)\s*(\d{1,3}(?:\.\d{3})+|\d+)(?:,(\d+|-))?(?:\s*(ribu|rb|juta|jt|miliar|milyar|triliun)\b)?/gi, (_, num, frac, scale) => {
    const sc = (scale || "").toLowerCase();
    const f = frac === "-" ? null : frac;
    const full = f ? `${num},${f}` : num;
    if (scaleMap[sc]) return `${numStrToId(full)} ${scaleMap[sc]} rupiah`;
    const base = intToId(Number(num.replace(/\./g, "")));
    return f && !/^0+$/.test(f) ? `${base} koma ${fracToId(f)} rupiah` : `${base} rupiah`;
  });

  s = s.replace(/\b(\d{1,2})[\/-](\d{1,2})[\/-](\d{4})\b/g, (m, d, mo, y) => {
    const di = Number(d), mi = Number(mo), yi = Number(y);
    return di >= 1 && di <= 31 && mi >= 1 && mi <= 12 ? `${intToId(di)} ${MONTHS[mi]} ${intToId(yi)}` : m;
  });

  s = s.replace(/\b([01]?\d|2[0-3])[.:]([0-5]\d)\s*(WIB|WITA|WIT)\b/gi, (_, h, mi, tz) => {
    const tzMap = { WIB: "waktu indonesia barat", WITA: "waktu indonesia tengah", WIT: "waktu indonesia timur" };
    const mInt = Number(mi);
    const mPart = mInt === 0 ? "nol nol" : (mi.startsWith("0") ? `nol ${intToId(mInt)}` : intToId(mInt));
    return `${intToId(Number(h))} ${mPart} ${tzMap[tz.toUpperCase()]}`;
  });

  s = s.replace(/(?<!\w)\+62[\s-]?(?:\d[\s-]?){7,13}\d\b/g, (m) => `plus ${digitsToId(m.replace(/\D/g, ""))}`);
  s = s.replace(/(?<!\d)08\d{7,12}\b/g, (m) => digitsToId(m));
  s = s.replace(/(\d+(?:\.\d{3})*(?:,\d+)?|\d+(?:\.\d+)?)\s*%/g, (_, num) => {
    const r = !num.includes(",") && num.includes(".") && !/^\d{1,3}(?:\.\d{3})+$/.test(num) ? num.replace(".", ",") : num;
    return `${numStrToId(r)} persen`;
  });

  s = s.replace(/\b(Pasal|Ayat)\s+(\d+)(?:\s+(ayat)\s*\((\d+)\))?/gi, (_, lbl, num, sub, snum) => {
    const head = `${lbl} ${intToId(Number(num))}`;
    return snum ? `${head} ${sub} ${intToId(Number(snum))}` : head;
  });
  s = s.replace(/\b(Bab|Pasal|Kelas|Tahap)\s+([IVXLCDM]+)\b/gi, (m, ctx, rom) => {
    const v = romanToInt(rom);
    return v !== null ? `${ctx} ${intToId(v)}` : m;
  });

  s = s.replace(/\bqris\b/gi, "kris").replace(/\b(WIB|WITA|WIT)\b/g, (tz) => ({ WIB: "waktu indonesia barat", WITA: "waktu indonesia tengah", WIT: "waktu indonesia timur" }[tz.toUpperCase()] || tz));
  s = s.replace(/\b([A-Z]{2,5})\b/g, (tok) => (SPELLED_ACRONYMS.has(tok.toUpperCase()) ? [...tok.toUpperCase()].map((c) => LETTERS[c]).join(" ") : tok));
  s = s.replace(/(?<!\w)(-)?(\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?)(?!\w)/g, (_, neg, num) => (neg ? `minus ${numStrToId(num)}` : numStrToId(num)));
  s = s.replace(/\s+/g, " ").trim();
  return lowercase ? s.toLowerCase() : s;
}

function jsonResponse(payload, status = 200) {
  return new Response(JSON.stringify(payload, null, 2), {
    status,
    headers: { "Content-Type": "application/json; charset=utf-8", ...CORS_HEADERS },
  });
}

function landingHtml(origin) {
  return `<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"/><title>NusaStack v${VERSION} Edge API</title>
<style>body{font-family:system-ui,sans-serif;background:#07111f;color:#e2e8f0;max-width:860px;margin:40px auto;padding:0 18px;line-height:1.6}code,pre{background:#0d1a2e;padding:2px 6px;border-radius:6px;color:#a7f3d0}pre{padding:14px;overflow:auto;border:1px solid #1e3557}a{color:#38bdf8}</style>
</head>
<body>
<h1>NusaStack v${VERSION} — Cloudflare Workers Edge API</h1>
<p>Runtime: <code>${RUNTIME}</code> · Models: <code>${CATALOG.length}</code> · Specialist Domains: <code>${SPECIALIST_DOMAINS.length}</code></p>
<ul>
  <li><code>GET /health</code> — Service health &amp; version</li>
  <li><code>GET /v1/models</code> — 15-model catalog (incl. NusaAgent-8B v2.0, NusaCode v2.0, NusaAgri v2.0), HF repos, GGUF Ollama commands &amp; SHA-256 digests</li>
  <li><code>POST /v1/guard</code> — Indonesian UU-PDP PII redaction &amp; threat detection</li>
  <li><code>POST /v1/specialists/route</code> — 8-domain zero-collision router + 4B edge / 8B orchestrator tiers</li>
  <li><code>POST /v1/specialists/consult</code> — Specialist routing + safety guards (IGD, Pasal, Agri, Code, OJK)</li>
  <li><code>POST /v1/audio/speech/normalize</code> — Indonesian TTS Rupiah/date/acronym normalizer</li>
  <li><code>POST /mcp</code> — MCP JSON-RPC 2.0 (<code>initialize</code>, <code>tools/list</code>, <code>tools/call</code>)</li>
</ul>
<p>Web Studio: <a href="https://nusastack-studio.ridloabelian.workers.dev">nusastack-studio</a> · Live Space: <a href="https://huggingface.co/spaces/ridloabelian/nusastack-live-api">ridloabelian/nusastack-live-api</a> · Self-hosted Docker: <code>docker run -p 8765:8765 ghcr.io/ridloabelian/nusastack:latest</code></p>
<pre>curl -s ${origin}/health
curl -s -X POST ${origin}/v1/guard -H 'Content-Type: application/json' -d '{"text":"Cek NIK 3273011508920004"}'
curl -s -X POST ${origin}/v1/specialists/route -H 'Content-Type: application/json' -d '{"query":"Implementasikan HMAC-SHA256 BI-SNAP Python"}'</pre>
</body></html>`;
}

export async function handleRequest(request) {
  if (request.method === "OPTIONS") {
    return new Response(null, { status: 204, headers: CORS_HEADERS });
  }
  const url = new URL(request.url);
  const path = url.pathname;

  try {
    if (request.method === "GET") {
      if (path === "/") {
        if ((request.headers.get("accept") || "").includes("application/json")) {
          return jsonResponse({ service: "nusastack-edge-api", version: VERSION, runtime: RUNTIME, models_count: CATALOG.length, endpoints: ["/health", "/v1/models", "/v1/guard", "/v1/specialists/route", "/v1/specialists/consult", "/v1/audio/speech/normalize", "/mcp"] });
        }
        return new Response(landingHtml(url.origin), { status: 200, headers: { "Content-Type": "text/html; charset=utf-8", ...CORS_HEADERS } });
      }
      if (path === "/health") {
        return jsonResponse({
          status: "ok",
          service: "nusastack-edge-api",
          version: VERSION,
          runtime: RUNTIME,
          models_count: CATALOG.length,
          specialist_domains: SPECIALIST_DOMAINS,
          doc_v3_genres_count: 12,
          tools: MCP_TOOLS.map((t) => t.name),
        });
      }
      if (path === "/v1/models") {
        return jsonResponse({ object: "list", data: CATALOG });
      }
      return jsonResponse({ error: `Unknown GET path: ${path}` }, 404);
    }

    if (request.method === "POST") {
      let body;
      try {
        body = await request.json();
      } catch {
        return jsonResponse({ error: "Invalid JSON request body" }, 400);
      }
      if (!body || typeof body !== "object" || Array.isArray(body)) {
        return jsonResponse({ error: "JSON body must be an object" }, 400);
      }

      if (path === "/v1/guard") {
        if (!body.text) return jsonResponse({ error: "`text` is required" }, 400);
        return jsonResponse(inspectGuard(body.text, { redact: body.redact !== false }));
      }
      if (path === "/v1/specialists/route") {
        return jsonResponse(routeDomain(body.query, { dialect_hint: body.dialect_hint || null, has_sql_schema: Boolean(body.has_sql_schema || body.sql_schema), prefer_8b: body.prefer_8b ?? null }));
      }
      if (path === "/v1/specialists/consult") {
        return jsonResponse(consultSpecialist(body));
      }
      if (path === "/v1/audio/speech/normalize") {
        const raw = body.text || body.input;
        if (!raw || !String(raw).trim()) return jsonResponse({ error: "Missing `text` or `input`" }, 400);
        return jsonResponse({
          text: String(raw),
          spoken_text: normalizeForTts(raw, { lowercase: Boolean(body.lowercase) }),
          speaker: String(body.voice || body.speaker || "wanita_standar"),
          runtime: RUNTIME,
        });
      }
      if (path === "/mcp") {
        const rpcId = body.id ?? null;
        const method = body.method;
        const params = body.params || {};
        const okRpc = (result) => jsonResponse({ jsonrpc: "2.0", id: rpcId, result });
        const errRpc = (code, message) => jsonResponse({ jsonrpc: "2.0", id: rpcId, error: { code, message } });

        if (method === "initialize") {
          return okRpc({ protocolVersion: MCP_PROTOCOL_VERSION, capabilities: { tools: {} }, serverInfo: { name: "nusastack-edge-api", version: VERSION } });
        }
        if (method === "notifications/initialized") {
          return okRpc({});
        }
        if (method === "tools/list") {
          return okRpc({ tools: MCP_TOOLS });
        }
        if (method === "tools/call") {
          const tName = String(params.name || "");
          const args = params.arguments || {};
          let resultData;
          if (tName === "nusastack_guard") resultData = inspectGuard(args.text, { redact: args.redact !== false });
          else if (tName === "nusastack_route_domain") resultData = routeDomain(args.query, { dialect_hint: args.dialect_hint || null, has_sql_schema: Boolean(args.has_sql_schema), prefer_8b: args.prefer_8b ?? null });
          else if (tName === "nusastack_specialist_consult") resultData = consultSpecialist(args);
          else if (tName === "nusastack_speak_normalize") resultData = { text: String(args.text || ""), spoken_text: normalizeForTts(args.text || "", { lowercase: Boolean(args.lowercase) }) };
          else if (tName === "nusastack_models_catalog") resultData = { object: "list", data: CATALOG };
          else return errRpc(-32601, `Unknown MCP tool: ${tName}`);
          return okRpc({ content: [{ type: "text", text: JSON.stringify(resultData) }], isError: false });
        }
        return errRpc(-32601, `Unsupported MCP method: ${method}`);
      }
      return jsonResponse({ error: `Unknown POST path: ${path}` }, 404);
    }

    return jsonResponse({ error: `Unsupported HTTP method: ${request.method}` }, 405);
  } catch (err) {
    return jsonResponse({ error: err?.message || String(err) }, 400);
  }
}

export default {
  async fetch(request) {
    return handleRequest(request);
  },
};
