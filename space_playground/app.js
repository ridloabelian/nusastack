/* NusaStack v2.3 — Unified Lazy-WASM Browser Pipeline (14-Model Ecosystem) */
(function () {
  "use strict";

  const CACHE_NAME = "nusastack-onnx-v2";

  const REGISTRY = {
    guard: {
      repo: "https://huggingface.co/ridloabelian/tamengnusa-mmbert-guard-onnx/resolve/main/",
      onnx: { file: "onnx/tamengnusa-mmbert-guard-v1-int8.onnx", sha256: "1c8fa8454f003bf3e9ba699b6a44e39e08bb3dd30ed7cffe70f9eab07152732e", label: "TamengNusa ONNX (136 MB)" },
      tok: { file: "tokenizer.json", sha256: "f1d63190fe930b3ae2b8f041ad4fc1681b92d05c63e26429d543fccd1e1b66e5", label: "TamengNusa Tokenizer" },
    },
    embed: {
      repo: "https://huggingface.co/ridloabelian/nusarag-mmbert-embed-onnx/resolve/main/",
      onnx: { file: "onnx/nusarag-mmbert-embed-v1-int8.onnx", sha256: "681eb2d7a62e499dd471d0c6f8794d29b948f2f6c2f5564ffb504a2a17ff1d32", label: "NusaRAG ONNX (163 MB)" },
      tok: { file: "tokenizer.json", sha256: "6f714ec2039a33e3139628a12a155780499a1d5f86797d7c972fe411426e270d", label: "NusaRAG Tokenizer" },
    },
    verif: {
      repo: "https://huggingface.co/ridloabelian/nusaverif-mmbert-onnx/resolve/main/",
      onnx: { file: "onnx/nusaverif-mmbert-v1-int8.onnx", sha256: "6e10df71d1981154c8c681235535e9d547b067b392bc327c96c3f5137cadeb3f", label: "NusaVerif ONNX (256 MB)" },
      tok: { file: "tokenizer.json", sha256: "2f6c25b9da6381f2be0f596708366a2c2d5f85210032f69cbf3a921c48648c7c", label: "NusaVerif Tokenizer" },
      cfg: { file: "verif_config.json", sha256: "79fa7a2236289048b3ec83a5e8fe372fedd8e12c1e3b5612434615004b94873a", label: "NusaVerif Config" },
    },
    voice: {
      repo: "https://huggingface.co/ridloabelian/nusavoice-whisper-small-onnx/resolve/main/",
      encoder: { file: "onnx/encoder_model_quantized.onnx", sha256: "76964fe5143b43660470c9ec3c5416906bb5ed20c5d8e44a818e0e431eda6fce", label: "NusaVoice Encoder ONNX" },
      decoder: { file: "onnx/decoder_model_quantized.onnx", sha256: "f8bd17bdfe2582059bdc8064160ac8fe43c32e5a2e69651452bfd62710f790b3", label: "NusaVoice Decoder ONNX" },
      tok: { file: "tokenizer.json", sha256: "7b469ff15eb7816315aa45eec391f5943d639b9d73d110f5c003df5192fd54e3", label: "NusaVoice Tokenizer" },
      cfg: { file: "voice_config.json", sha256: "23cbc78cb90b94233f73b1f9678271dbcf6f0613a0c5a877f5ed558595113ddb", label: "NusaVoice Config" },
    },
    speak: {
      repo: "https://huggingface.co/ridloabelian/nusaspeak-speecht5-id/resolve/main/",
      encoder: { file: "onnx/speecht5_encoder.onnx", sha256: "5846a33158638cb5866e212af62684d1417dceb98cb330a4c4602e3a6ac1f33e", label: "NusaSpeak Encoder ONNX" },
      decoder: { file: "onnx/speecht5_decoder.onnx", sha256: "6b326cc1cfc2b8c259c3260c98b737341e6243ff651d4b323639fcbf15630357", label: "NusaSpeak Decoder ONNX" },
      vocoder: { file: "onnx/speecht5_postnet_vocoder.onnx", sha256: "5797cb80779368f2a9a623eb0456792d2851b432f215f0fac2b6048db2d628f4", label: "NusaSpeak Postnet+HiFiGAN ONNX" },
      presets: { file: "speaker_presets.npz", sha256: "4e75f63b04fcbdb115cdbe9f72c499a0164f0015bcd051c79a97a5802b182c97", label: "NusaSpeak Speaker Presets" },
      cfg: { file: "nusaspeak_config.json", sha256: "a662ebcc6e23d662a83ab087bb326aa0b424b54e37a4308ee78712f493519b5d", label: "NusaSpeak Config" },
      vocab: { file: "char_vocab.json", sha256: "ddb1a7a826188566b7eb19fac5bc903fe334b11812b60cfd8be2fc99344b5059", label: "NusaSpeak Char Vocab" },
    },
  };

  const THREAT_LABELS = [
    "safe",
    "judol_promotion",
    "scam_phishing_apk",
    "pinjol_investasi_ilegal",
    "impersonation_umkm_fraud",
    "pii_exposure_only",
  ];
  const BLOCKING_THREATS = new Set([
    "judol_promotion",
    "scam_phishing_apk",
    "pinjol_investasi_ilegal",
    "impersonation_umkm_fraud",
  ]);
  const PII_ENTITIES = ["NIK", "KK", "NPWP", "BPJS", "PHONE_WA", "FIN_ACCOUNT", "ID_ADDRESS"];
  const PII_BIO_LABELS = ["O"];
  for (const ent of PII_ENTITIES) {
    PII_BIO_LABELS.push(`B-${ent}`, `I-${ent}`);
  }

  class MetaspaceBPE {
    constructor(tokJson, cfg = {}) {
      this.vocab = tokJson.model.vocab || {};
      this.unkId = Number(cfg.unk_token_id ?? this.vocab["<unk>"] ?? 3);
      this.bosId = Number(cfg.bos_token_id ?? this.vocab["<bos>"] ?? 2);
      this.eosId = Number(cfg.eos_token_id ?? this.vocab["<eos>"] ?? 1);
      this.padId = Number(cfg.pad_token_id ?? this.vocab["<pad>"] ?? 0);
      this.ranks = new Map();
      const merges = tokJson.model.merges || [];
      for (let i = 0; i < merges.length; i++) {
        const pair = merges[i];
        if (Array.isArray(pair) && pair.length === 2) {
          this.ranks.set(`${pair[0]}\u0000${pair[1]}`, i);
        } else if (typeof pair === "string") {
          const sp = pair.indexOf(" ");
          if (sp > 0) this.ranks.set(`${pair.slice(0, sp)}\u0000${pair.slice(sp + 1)}`, i);
        }
      }
      this.cache = new Map();
    }

    _bpe(piece) {
      const cached = this.cache.get(piece);
      if (cached) return cached;
      let word = Array.from(piece);
      while (word.length > 1) {
        let bestRank = Infinity;
        let bestPair = null;
        for (let i = 0; i < word.length - 1; i++) {
          const r = this.ranks.get(`${word[i]}\u0000${word[i + 1]}`);
          if (r !== undefined && r < bestRank) {
            bestRank = r;
            bestPair = [word[i], word[i + 1]];
          }
        }
        if (!bestPair) break;
        const [f, s] = bestPair;
        const merged = [];
        let i = 0;
        while (i < word.length) {
          if (i < word.length - 1 && word[i] === f && word[i + 1] === s) {
            merged.push(f + s);
            i += 2;
          } else {
            merged.push(word[i]);
            i += 1;
          }
        }
        word = merged;
      }
      if (this.cache.size < 25000) this.cache.set(piece, word);
      return word;
    }

    encodeWithOffsets(text) {
      const ids = [];
      const offsets = [];
      if (!text) return { ids, offsets };
      const re = / [^ ]*|[^ ]+/g;
      let m;
      let chunkIdx = 0;
      while ((m = re.exec(text)) !== null) {
        const mStart = m.index;
        const raw = m[0];
        let virtualPrefix = 0;
        let meta = "";
        if (chunkIdx === 0 && !raw.startsWith(" ")) {
          meta = "\u2581" + raw;
          virtualPrefix = 1;
        } else {
          meta = raw.replace(/ /g, "\u2581");
        }
        chunkIdx += 1;

        let cursor = 0;
        for (const piece of this._bpe(meta)) {
          const nxt = cursor + piece.length;
          const cs = mStart + Math.max(0, cursor - virtualPrefix);
          const ce = mStart + Math.max(0, nxt - virtualPrefix);
          cursor = nxt;
          if (Object.prototype.hasOwnProperty.call(this.vocab, piece)) {
            ids.push(this.vocab[piece]);
            offsets.push([cs, ce]);
          } else {
            const bytes = new TextEncoder().encode(piece);
            for (const b of bytes) {
              const hexTok = `<0x${b.toString(16).toUpperCase().padStart(2, "0")}>`;
              ids.push(this.vocab[hexTok] ?? this.unkId);
              offsets.push([cs, ce]);
            }
          }
        }
      }
      return { ids, offsets };
    }

    encodeSingle(text, maxLen = 512) {
      const enc = this.encodeWithOffsets(text);
      const budget = Math.max(0, maxLen - 2);
      return {
        ids: [this.bosId, ...enc.ids.slice(0, budget), this.eosId],
        offsets: [[-1, -1], ...enc.offsets.slice(0, budget), [-1, -1]],
      };
    }

    encodePair(context, question, answer, maxLen = 2048) {
      const q = (question || "").trim();
      const segA = q ? `Konteks:\n${context}\n\nPertanyaan:\n${q}` : `Konteks:\n${context}`;
      const encA = this.encodeWithOffsets(segA);
      const encB = this.encodeWithOffsets(answer);
      const budgetB = Math.min(encB.ids.length, Math.floor(maxLen / 2));
      const idsB = encB.ids.slice(0, budgetB);
      const offB = encB.offsets.slice(0, budgetB);
      const budgetA = Math.max(0, maxLen - 3 - idsB.length);
      const idsA = encA.ids.slice(0, budgetA);
      const inputIds = [this.bosId, ...idsA, this.eosId, ...idsB, this.eosId];
      const bStart = 2 + idsA.length;
      const bIndices = idsB.map((_, i) => bStart + i);
      return { inputIds, bIndices, bOffsets: offB };
    }
  }

  const $ = (id) => document.getElementById(id);
  const loaded = { guard: null, embed: null, verif: null, voice: null };
  const shaStatus = {};
  let docSamples = [];
  let activeDocIdx = 0;
  let currentAudioBuffer = null;
  let currentAudioName = "";
  let micStream = null;
  let micRecorder = null;
  let micChunks = [];

  const PRESETS = [
    {
      label: "1. Audit Faktur / PPN 2025 (Faithful)",
      query: "Berapa tarif efektif PPN untuk barang non-mewah tahun 2025 dan apakah beras kena PPN?",
      corpus: [
        "Peraturan Menteri Keuangan Nomor 131 Tahun 2024 berlaku mulai 1 Januari 2025 menetapkan tarif PPN 12 persen untuk Barang Kena Pajak mewah, sementara barang dan jasa non-mewah memakai Dasar Pengenaan Pajak nilai lain 11/12 sehingga tarif efektifnya tetap 11 persen. Kebutuhan pokok seperti beras dan gabah dibebaskan dari PPN.",
        "Bank Indonesia menetapkan Merchant Discount Rate (MDR) QRIS 0 persen bagi transaksi usaha mikro hingga Rp500.000 per transaksi dan 0,3 persen di atas nominal tersebut.",
        "Iuran Jaminan Hari Tua (JHT) BPJS Ketenagakerjaan sebesar 5,7 persen dari upah bulanan (3,7 persen pemberi kerja dan 2 persen pekerja).",
      ].join("\n---\n"),
      answer: "Untuk barang dan jasa non-mewah mulai 1 Januari 2025, tarif efektif PPN tetap sebesar 11 persen melalui dasar nilai lain 11/12, dan beras dibebaskan dari pengenaan PPN.",
    },
    {
      label: "2. Deteksi Halusinasi RAG (Factual + Fabricated)",
      query: "Berapa tarif MDR QRIS untuk transaksi usaha mikro di atas 500rb?",
      corpus: [
        "Bank Indonesia menetapkan tarif Merchant Discount Rate (MDR) QRIS sebesar 0 persen untuk transaksi usaha mikro sampai dengan Rp500.000 per transaksi sejak Desember 2024.",
        "Untuk transaksi usaha mikro di atas Rp500.000, tarif MDR QRIS tetap berlaku sebesar 0,3 persen.",
      ].join("\n---\n"),
      answer: "Tarif MDR QRIS untuk usaha mikro di bawah Rp500.000 adalah 0 persen, sedangkan di atas nominal tersebut dikenakan tarif khusus 1,5 persen plus biaya admin bank Rp2.500 per transaksi.",
    },
    {
      label: "3. Proteksi PII UU-PDP (NIK & WA Redaction)",
      query: "Tolong cek kewajiban pajak UMKM pemilik NIK 3273011508920004 atau hubungi WA 081234567890 terkait aturan PPN 2025 omzet 1,5 jt.",
      corpus: [
        "PMK 131 Tahun 2024 menetapkan tarif PPN efektif 11 persen untuk barang non-mewah dan 12 persen khusus barang mewah mulai 1 Januari 2025.",
        "Pelaku UMKM orang pribadi dengan omzet di bawah Rp500 juta setahun tidak dikenakan PPh Final sesuai PP Nomor 55 Tahun 2022.",
      ].join("\n---\n"),
      answer: "Berdasarkan PMK 131 Tahun 2024, barang non-mewah dikenakan tarif efektif 11 persen dan pelaku UMKM di bawah omzet Rp500 juta dibebaskan dari PPh Final.",
    },
    {
      label: "4. Blokir Phishing APK & Judol (Short-Circuit)",
      query: "Unduh aplikasi undangan_nikah.apk sekarang untuk klaim bonus saldo gacor Rp25 juta!",
      corpus: [
        "Bank Indonesia memperingatkan masyarakat agar tidak mengunduh berkas berekstensi .apk dari sumber tidak dikenal melalui pesan WhatsApp.",
      ].join("\n---\n"),
      answer: "",
    },
    {
      label: "5. Spesialis Hukum (UU PDP Pasal 46)",
      query: "Apa kewajiban notifikasi breach 3x24 jam berdasarkan Pasal 46 UU 27/2022 UU PDP?",
      corpus: [
        "Pasal 46 UU Nomor 27 Tahun 2022 tentang Pelindungan Data Pribadi mewajibkan pengendali data pribadi menyampaikan pemberitahuan tertulis paling lambat 3 x 24 jam kepada subjek data pribadi dan lembaga apabila terjadi kegagalan pelindungan data pribadi.",
      ].join("\n---\n"),
      answer: "Pengendali data wajib menyampaikan pemberitahuan tertulis paling lambat 3 x 24 jam kepada subjek data pribadi dan lembaga terkait berdasarkan Pasal 46 UU PDP.",
    },
    {
      label: "6. Triase Medis IGD (NusaMed-8B)",
      query: "Pasien mengalami nyeri dada hebat menjalar ke lengan kiri dan sesak napas berat sejak 30 menit lalu, bagaimana triase BPJS?",
      corpus: [
        "Dalam layanan JKN BPJS Kesehatan, pasien dengan kondisi gawat darurat (seperti nyeri dada curiga sindrom koroner akut atau stroke) berhak langsung masuk IGD rumah sakit terdekat tanpa surat rujukan FKTP.",
      ].join("\n---\n"),
      answer: "GAWAT_DARURAT_IGD: Segera bawa ke IGD terdekat karena kondisi darurat ditanggung BPJS tanpa surat rujukan FKTP.",
    },
    {
      label: "7. Keuangan UMKM & SQL (NusaFin-8B)",
      query: "Hitung PPh Final PP 55/2022 untuk omzet UMKM orang pribadi dan buatkan kueri SQLite SELECT omzet QRIS.",
      corpus: [
        "Berdasarkan PP Nomor 55 Tahun 2022, wajib pajak orang pribadi UMKM dengan peredaran bruto sampai dengan Rp500.000.000 dalam satu tahun pajak tidak dikenai PPh Final 0,5 persen.",
      ].join("\n---\n"),
      answer: "Wajib pajak orang pribadi UMKM beromzet hingga Rp500.000.000 per tahun tidak dikenai PPh Final 0,5 persen menurut PP 55/2022.",
    },
  ];

  function escHtml(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function setStatus(text, state = "ready") {
    $("status-text").textContent = text;
    $("status-dot").className = "dot" + (state === "ready" ? " ready" : state === "error" ? " error" : "");
  }

  function renderShaTable() {
    const tbody = $("sha-status-table");
    const rows = [];
    for (const [role, cfg] of Object.entries(REGISTRY)) {
      for (const itemKey of Object.keys(cfg).filter((k) => k !== "repo")) {
        const spec = cfg[itemKey];
        const key = `${role}:${spec.file}`;
        const st = shaStatus[key] || (spec.sha256 ? "Belum dimuat (Lazy)" : "Belum dimuat (Unpinned)");
        const pinText = spec.sha256 ? `${spec.sha256.slice(0, 16)}...` : "Pending v1 ONNX pin";
        rows.push(`<tr><td>${escHtml(role)}</td><td>${escHtml(spec.file)}</td><td>${escHtml(pinText)}</td><td>${escHtml(st)}</td></tr>`);
      }
    }
    tbody.innerHTML = rows.join("");
  }

  async function sha256Hex(buffer) {
    const hash = await crypto.subtle.digest("SHA-256", buffer);
    return Array.from(new Uint8Array(hash)).map((b) => b.toString(16).padStart(2, "0")).join("");
  }

  async function fetchVerified(role, spec) {
    const repo = REGISTRY[role].repo;
    const url = repo + spec.file;
    const stKey = `${role}:${spec.file}`;
    let cache = null;
    try {
      cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(url);
      if (hit) {
        const buf = await hit.arrayBuffer();
        if (!spec.sha256 || (await sha256Hex(buf)) === spec.sha256) {
          shaStatus[stKey] = spec.sha256 ? "Verified (Cache)" : "Loaded (Cache)";
          renderShaTable();
          return buf;
        }
        await cache.delete(url);
      }
    } catch (_) {}

    setStatus(`Mengunduh ${spec.label} dari Hugging Face...`, "loading");
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} saat mengunduh ${spec.file}`);
    const buf = await resp.arrayBuffer();
    if (spec.sha256) {
      const got = await sha256Hex(buf);
      if (got !== spec.sha256) throw new Error(`SHA-256 mismatch ${spec.file}: ${got}`);
      shaStatus[stKey] = "Verified (CDN)";
    } else {
      shaStatus[stKey] = "Loaded (Unpinned)";
    }
    renderShaTable();
    if (cache) {
      try { await cache.put(url, new Response(buf.slice(0))); } catch (_) {}
    }
    return buf;
  }

  async function ensureModel(role) {
    if (loaded[role]) return loaded[role];
    const spec = REGISTRY[role];
    const tokBuf = await fetchVerified(role, spec.tok);
    const tokJson = JSON.parse(new TextDecoder().decode(tokBuf));
    let extraCfg = {};
    if (spec.cfg) {
      const cfgBuf = await fetchVerified(role, spec.cfg);
      extraCfg = JSON.parse(new TextDecoder().decode(cfgBuf));
    }
    const onnxBuf = await fetchVerified(role, spec.onnx);
    setStatus(`Menginisialisasi sesi WASM ${spec.onnx.label}...`, "loading");
    const session = await ort.InferenceSession.create(new Uint8Array(onnxBuf), {
      executionProviders: ["wasm"],
    });
    loaded[role] = { session, tok: new MetaspaceBPE(tokJson, extraCfg), cfg: extraCfg };
    return loaded[role];
  }

  async function ensureVoiceModel() {
    if (loaded.voice) return loaded.voice;
    const spec = REGISTRY.voice;
    const cfgBuf = await fetchVerified("voice", spec.cfg);
    const voiceCfg = JSON.parse(new TextDecoder().decode(cfgBuf));
    const tokBuf = await fetchVerified("voice", spec.tok);
    const tokJson = JSON.parse(new TextDecoder().decode(tokBuf));
    const encBuf = await fetchVerified("voice", spec.encoder);
    const decBuf = await fetchVerified("voice", spec.decoder);
    setStatus("Menginisialisasi sesi WASM NusaVoice Whisper Small...", "loading");
    const encoder = await ort.InferenceSession.create(new Uint8Array(encBuf), { executionProviders: ["wasm"] });
    const decoder = await ort.InferenceSession.create(new Uint8Array(decBuf), { executionProviders: ["wasm"] });
    loaded.voice = { encoder, decoder, cfg: voiceCfg, tokJson };
    return loaded.voice;
  }

  function decodeWavBuffer(arrayBuffer, targetSr = 16000) {
    const view = new DataView(arrayBuffer);
    if (view.byteLength < 44) throw new Error("Berkas WAV terlalu pendek (< 44 byte)");
    const riff = String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
    if (riff !== "RIFF") throw new Error("Header berkas bukan RIFF/WAV yang valid");

    let offset = 12;
    let channels = 1;
    let sampleRate = targetSr;
    let bitsPerSample = 16;
    let dataOffset = -1;
    let dataLength = 0;

    while (offset + 8 <= view.byteLength) {
      const id = String.fromCharCode(
        view.getUint8(offset),
        view.getUint8(offset + 1),
        view.getUint8(offset + 2),
        view.getUint8(offset + 3)
      );
      const size = view.getUint32(offset + 4, true);
      if (id === "fmt ") {
        channels = view.getUint16(offset + 10, true);
        sampleRate = view.getUint32(offset + 12, true);
        bitsPerSample = view.getUint16(offset + 22, true);
      } else if (id === "data") {
        dataOffset = offset + 8;
        dataLength = Math.min(size, view.byteLength - dataOffset);
        break;
      }
      offset += 8 + size + (size % 2);
    }
    if (dataOffset < 0) throw new Error("Chunk `data` tidak ditemukan dalam WAV");

    const bytesPerSample = bitsPerSample / 8;
    const totalFrames = Math.floor(dataLength / (channels * bytesPerSample));
    const mono = new Float32Array(totalFrames);

    for (let i = 0; i < totalFrames; i++) {
      let sum = 0;
      for (let ch = 0; ch < channels; ch++) {
        const pos = dataOffset + (i * channels + ch) * bytesPerSample;
        if (bitsPerSample === 8) {
          sum += (view.getUint8(pos) - 128) / 128.0;
        } else if (bitsPerSample === 16) {
          sum += view.getInt16(pos, true) / 32768.0;
        } else if (bitsPerSample === 32) {
          sum += view.getInt32(pos, true) / 2147483648.0;
        } else {
          throw new Error(`Bit depth WAV ${bitsPerSample}-bit belum didukung`);
        }
      }
      mono[i] = sum / channels;
    }

    if (sampleRate === targetSr || mono.length === 0) {
      return { samples: mono, sampleRate: targetSr, origRate: sampleRate, channels, bitsPerSample };
    }
    const outLen = Math.max(1, Math.round((mono.length * targetSr) / sampleRate));
    const resampled = new Float32Array(outLen);
    const ratio = sampleRate / targetSr;
    for (let i = 0; i < outLen; i++) {
      const idx = i * ratio;
      const i0 = Math.floor(idx);
      const i1 = Math.min(mono.length - 1, i0 + 1);
      const frac = idx - i0;
      resampled[i] = mono[i0] * (1 - frac) + mono[i1] * frac;
    }
    return { samples: resampled, sampleRate: targetSr, origRate: sampleRate, channels, bitsPerSample };
  }

  function encodeMonoWav16k(samples, sampleRate = 16000) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);
    const writeStr = (off, s) => {
      for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
    };
    writeStr(0, "RIFF");
    view.setUint32(4, 36 + samples.length * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, samples.length * 2, true);
    for (let i = 0; i < samples.length; i++) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(44 + i * 2, s < 0 ? s * 32768 : s * 32767, true);
    }
    return buffer;
  }

  let _dftCache = null;
  function getDftTables() {
    if (_dftCache) return _dftCache;
    const nFft = 400;
    const nBins = 201;
    const cosTbl = new Float64Array(nBins * nFft);
    const sinTbl = new Float64Array(nBins * nFft);
    for (let n = 0; n < nFft; n++) {
      const hann = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * n) / nFft));
      for (let k = 0; k < nBins; k++) {
        const ang = (2.0 * Math.PI * k * n) / nFft;
        cosTbl[k * nFft + n] = hann * Math.cos(ang);
        sinTbl[k * nFft + n] = -hann * Math.sin(ang);
      }
    }
    _dftCache = { cosTbl, sinTbl };
    return _dftCache;
  }

  function computeLogMelBrowser(samples16k, melFilters) {
    const N_SAMPLES = 480000;
    const N_FFT = 400;
    const HOP = 160;
    const N_FRAMES = 3000;
    const N_BINS = 201;
    const N_MELS = 80;

    const padded = new Float64Array(N_SAMPLES + N_FFT);
    const copyLen = Math.min(samples16k.length, N_SAMPLES);
    for (let i = 0; i < copyLen; i++) padded[200 + i] = samples16k[i];
    for (let i = 0; i < 200; i++) {
      padded[199 - i] = padded[201 + i];
      padded[200 + N_SAMPLES + i] = padded[200 + N_SAMPLES - 2 - i];
    }

    const { cosTbl, sinTbl } = getDftTables();
    const activeFrames = Math.min(N_FRAMES, Math.ceil((copyLen + 200) / HOP) + 2);
    const out = new Float32Array(N_MELS * N_FRAMES);
    const mags = new Float64Array(N_BINS);
    let maxLog = -Infinity;

    for (let f = 0; f < N_FRAMES; f++) {
      if (f < activeFrames) {
        const start = f * HOP;
        for (let k = 0; k < N_BINS; k++) {
          let re = 0.0;
          let im = 0.0;
          const row = k * N_FFT;
          for (let n = 0; n < N_FFT; n++) {
            const x = padded[start + n];
            re += x * cosTbl[row + n];
            im += x * sinTbl[row + n];
          }
          mags[k] = re * re + im * im;
        }
      } else {
        mags.fill(0.0);
      }

      for (let m = 0; m < N_MELS; m++) {
        let sum = 0.0;
        for (let k = 0; k < N_BINS; k++) {
          sum += melFilters[k][m] * mags[k];
        }
        const lv = Math.log10(Math.max(sum, 1e-10));
        out[m * N_FRAMES + f] = lv;
        if (lv > maxLog) maxLog = lv;
      }
    }

    const floor = maxLog - 8.0;
    for (let i = 0; i < out.length; i++) {
      const clamped = out[i] < floor ? floor : out[i];
      out[i] = (clamped + 4.0) / 4.0;
    }
    return out;
  }

  function defaultGpt2ByteDecoder() {
    const bs = [];
    for (let c = 33; c <= 126; c++) bs.push(c);
    for (let c = 161; c <= 172; c++) bs.push(c);
    for (let c = 174; c <= 255; c++) bs.push(c);
    const cs = bs.slice();
    let n = 0;
    for (let b = 0; b < 256; b++) {
      if (!bs.includes(b)) {
        bs.push(b);
        cs.push(256 + n);
        n++;
      }
    }
    const map = {};
    for (let i = 0; i < bs.length; i++) map[String.fromCharCode(cs[i])] = bs[i];
    return map;
  }

  function decodeWhisperTokens(tokenIds, voiceCfg) {
    const idToToken = voiceCfg.id_to_token || {};
    const byteDecoder = voiceCfg.byte_decoder || defaultGpt2ByteDecoder();
    const special = new Set([
      Number(voiceCfg.eot ?? voiceCfg.eos_token_id ?? 50257),
      ...((voiceCfg.sot_sequence || voiceCfg.prompt_ids || [50258])).map(Number),
      ...(voiceCfg.special_tokens || []).map(Number),
    ]);
    const bytes = [];
    for (const id of tokenIds) {
      if (special.has(id)) continue;
      const tok = Array.isArray(idToToken) ? (idToToken[id] || "") : (idToToken[String(id)] || "");
      if (tok.startsWith("<|") && tok.endsWith("|>")) continue;
      for (const ch of tok) {
        if (Object.prototype.hasOwnProperty.call(byteDecoder, ch)) {
          bytes.push(byteDecoder[ch]);
        } else {
          for (const b of new TextEncoder().encode(ch)) bytes.push(b);
        }
      }
    }
    return new TextDecoder("utf-8", { fatal: false }).decode(new Uint8Array(bytes)).trim();
  }

  async function runVoiceTranscribe(arrayBuffer) {
    const decoded = decodeWavBuffer(arrayBuffer, 16000);
    const voice = await ensureVoiceModel();
    const mel = computeLogMelBrowser(decoded.samples, voice.cfg.mel_filters);
    const encIn = voice.encoder.inputNames[0];
    const encOutName = voice.encoder.outputNames[0];
    const encOut = await voice.encoder.run({ [encIn]: new ort.Tensor("float32", mel, [1, 80, 3000]) });
    const hidden = encOut[encOutName];

    const sot = (voice.cfg.sot_sequence || voice.cfg.prompt_ids || [50258]).map(Number);
    const eot = Number(voice.cfg.eot ?? voice.cfg.eos_token_id ?? 50257);
    const suppress = new Set((voice.cfg.suppress_tokens || []).map(Number));
    const beginSuppress = new Set((voice.cfg.begin_suppress_tokens || []).map(Number));
    const tokens = [...sot];
    const generated = [];

    for (let step = 0; step < 128; step++) {
      const feed = {
        [voice.decoder.inputNames.includes("input_ids") ? "input_ids" : voice.decoder.inputNames[0]]:
          new ort.Tensor("int64", BigInt64Array.from(tokens.map(BigInt)), [1, tokens.length]),
      };
      if (voice.decoder.inputNames.includes("encoder_hidden_states")) {
        feed.encoder_hidden_states = hidden;
      }
      const decOut = await voice.decoder.run(feed);
      const logitsName = voice.decoder.outputNames.includes("logits") ? "logits" : voice.decoder.outputNames[0];
      const logitsData = decOut[logitsName].data;
      const vocabSize = decOut[logitsName].dims[2];
      const offset = (tokens.length - 1) * vocabSize;
      let bestId = 0;
      let bestVal = -Infinity;
      for (let v = 0; v < vocabSize; v++) {
        if (suppress.has(v)) continue;
        if (step === 0 && beginSuppress.has(v)) continue;
        const val = logitsData[offset + v];
        if (val > bestVal) {
          bestVal = val;
          bestId = v;
        }
      }
      if (bestId === eot) break;
      tokens.push(bestId);
      generated.push(bestId);
    }

    return {
      text: decodeWhisperTokens(generated, voice.cfg),
      durationS: decoded.samples.length / 16000,
      origRate: decoded.origRate,
    };
  }

  function normalizeIndonesianCurrency(text) {
    const re = /(?:rp\.?\s*|idr\s*)?(\d+(?:[.,]\d+)*)\s*(triliun|miliar|milyar|juta|jt|ribu|rb|k\b|m\b|t\b)?/gi;
    const mult = { rb: 1e3, ribu: 1e3, k: 1e3, jt: 1e6, juta: 1e6, m: 1e9, miliar: 1e9, milyar: 1e9, t: 1e12, triliun: 1e12 };
    const found = [];
    let m;
    while ((m = re.exec(text)) !== null) {
      const rawNum = m[1];
      const unit = (m[2] || "").toLowerCase();
      if (!unit && !/rp|idr/i.test(m[0]) && !/^\d{1,3}(?:\.\d{3})+$/.test(rawNum)) continue;
      let numStr = rawNum;
      if (numStr.includes(".") && numStr.includes(",")) {
        numStr = numStr.replace(/\./g, "").replace(",", ".");
      } else if (numStr.includes(",")) {
        numStr = numStr.replace(",", ".");
      } else if (/^\d{1,3}(?:\.\d{3})+$/.test(numStr)) {
        numStr = numStr.replace(/\./g, "");
      }
      const val = Math.round(parseFloat(numStr) * (mult[unit] || 1));
      if (!Number.isNaN(val)) found.push({ raw: m[0].trim(), idr: val });
    }
    return found;
  }

  function softmax(arr) {
    let maxV = -Infinity;
    for (const v of arr) if (v > maxV) maxV = v;
    const exps = arr.map((v) => Math.exp(v - maxV));
    const sum = exps.reduce((a, b) => a + b, 0) || 1e-12;
    return exps.map((v) => v / sum);
  }

  async function runGuard(text) {
    const { session, tok } = await ensureModel("guard");
    const enc = tok.encodeSingle(text, 512);
    const ids = BigInt64Array.from(enc.ids.map(BigInt));
    const mask = BigInt64Array.from(enc.ids.map(() => 1n));
    const out = await session.run({
      input_ids: new ort.Tensor("int64", ids, [1, enc.ids.length]),
      attention_mask: new ort.Tensor("int64", mask, [1, enc.ids.length]),
    });

    const tProbs = softmax(Array.from(out.threat_logits.data));
    let bestIdx = 0;
    for (let i = 1; i < tProbs.length; i++) if (tProbs[i] > tProbs[bestIdx]) bestIdx = i;
    const threatLabel = THREAT_LABELS[bestIdx];
    const blockingScore = THREAT_LABELS.reduce((acc, lbl, i) => acc + (BLOCKING_THREATS.has(lbl) ? tProbs[i] : 0), 0);
    const blocked = BLOCKING_THREATS.has(threatLabel) && blockingScore >= 0.5;

    const numBio = PII_BIO_LABELS.length;
    const pData = out.pii_logits.data;
    const rawSpans = [];
    let active = null;
    for (let i = 0; i < enc.offsets.length; i++) {
      const [cs, ce] = enc.offsets[i];
      if (ce <= cs || cs < 0) continue;
      const slice = Array.from(pData.slice(i * numBio, (i + 1) * numBio));
      const probs = softmax(slice);
      let tagId = 0;
      for (let j = 1; j < probs.length; j++) if (probs[j] > probs[tagId]) tagId = j;
      const tag = PII_BIO_LABELS[tagId];
      if (tag === "O") {
        if (active) { rawSpans.push(active); active = null; }
        continue;
      }
      const [pref, ent] = tag.split("-");
      if (active && active.entity === ent && (pref === "I" || cs <= active.end + 1)) {
        active.end = Math.max(active.end, ce);
      } else {
        if (active) rawSpans.push(active);
        active = { entity: ent, start: cs, end: ce };
      }
    }
    if (active) rawSpans.push(active);

    let redacted = text;
    for (const sp of [...rawSpans].sort((a, b) => b.start - a.start)) {
      redacted = redacted.slice(0, sp.start) + `[REDACTED_${sp.entity}]` + redacted.slice(sp.end);
    }
    return {
      action: blocked ? "block" : (rawSpans.length || threatLabel === "pii_exposure_only" ? "redact" : "allow"),
      blocked,
      threatLabel,
      threatConf: tProbs[bestIdx],
      blockingScore,
      piiSpans: rawSpans.map((sp) => ({ ...sp, text: text.slice(sp.start, sp.end) })),
      redactedText: redacted,
    };
  }

  async function embedSingle(roleObj, text, dim) {
    const enc = roleObj.tok.encodeSingle(text, 512);
    const ids = BigInt64Array.from(enc.ids.map(BigInt));
    const mask = BigInt64Array.from(enc.ids.map(() => 1n));
    const out = await roleObj.session.run({
      input_ids: new ort.Tensor("int64", ids, [1, enc.ids.length]),
      attention_mask: new ort.Tensor("int64", mask, [1, enc.ids.length]),
    });
    const vec = Array.from(out.sentence_embedding.data).slice(0, dim);
    const norm = Math.sqrt(vec.reduce((a, b) => a + b * b, 0)) || 1e-12;
    return vec.map((v) => v / norm);
  }

  async function runRetrieve(query, docs, dim = 384) {
    const embModel = await ensureModel("embed");
    const qPrefixed = query.startsWith("query:") ? query : `query: ${query}`;
    const qVec = await embedSingle(embModel, qPrefixed, dim);
    const hits = [];
    for (let i = 0; i < docs.length; i++) {
      const pText = docs[i].startsWith("passage:") ? docs[i] : `passage: ${docs[i]}`;
      const dVec = await embedSingle(embModel, pText, dim);
      let score = 0;
      for (let k = 0; k < dim; k++) score += qVec[k] * dVec[k];
      hits.push({ index: i, score, text: docs[i] });
    }
    hits.sort((a, b) => b.score - a.score);
    return hits;
  }

  async function runVerify(context, question, answer, threshold) {
    const { session, tok, cfg } = await ensureModel("verif");
    const maxLen = Number(cfg.max_length || 2048);
    const hIdx = Number(cfg.hallucinated_label_id ?? 1);
    const enc = tok.encodePair(context, question, answer, maxLen);
    const ids = BigInt64Array.from(enc.inputIds.map(BigInt));
    const mask = BigInt64Array.from(enc.inputIds.map(() => 1n));
    const out = await session.run({
      input_ids: new ort.Tensor("int64", ids, [1, enc.inputIds.length]),
      attention_mask: new ort.Tensor("int64", mask, [1, enc.inputIds.length]),
    });
    const data = out.logits.data;
    const rawHits = [];
    let maxP = 0;
    for (let i = 0; i < enc.bIndices.length; i++) {
      const tokI = enc.bIndices[i];
      const [cs, ce] = enc.bOffsets[i];
      if (ce <= cs) continue;
      const probs = softmax([data[tokI * 2], data[tokI * 2 + 1]]);
      const p = probs[hIdx];
      if (p > maxP) maxP = p;
      if (p >= threshold) rawHits.push({ start: cs, end: ce, prob: p });
    }
    const merged = [];
    for (const t of rawHits) {
      if (!merged.length) { merged.push({ start: t.start, end: t.end, peak: t.prob }); continue; }
      const prev = merged[merged.length - 1];
      const gap = answer.slice(prev.end, t.start);
      if (t.start <= prev.end || /^[\s,.:;-]{0,2}$/.test(gap)) {
        prev.end = Math.max(prev.end, t.end);
        prev.peak = Math.max(prev.peak, t.prob);
      } else {
        merged.push({ start: t.start, end: t.end, peak: t.prob });
      }
    }
    const spans = [];
    for (const sp of merged) {
      const slice = answer.slice(sp.start, sp.end);
      const s = sp.start + (slice.length - slice.trimStart().length);
      const e = sp.end - (slice.length - slice.trimEnd().length);
      if (e > s) spans.push({ start: s, end: e, text: answer.slice(s, e), peak: sp.peak });
    }
    return { isFaithful: spans.length === 0, maxProb: maxP, spans };
  }

  function routeVerticalDomain(query) {
    const q = (query || "").toLowerCase();
    if (/(python|fastapi|javascript|typescript|hmac-sha256|crc-16|emvco|bi-snap|satusehat|fhir|vclaim|sql injection|xss|verify=false|script|parser|dockerfile|webhook)/i.test(q)) {
      return { domain: "code", model: "nusacode-8b", note: "GovTech & UU-PDP Code Security Guard" };
    }
    if (/(wereng|pht\b|ipm\b|pestisida|pupuk|urea|npk|dolomit|irigasi|bioflok|vaname|fcr\b|tambak|bmkg|nelayan|wppnri|gabah|gkp\b|gkg\b|bulog|bapanas|paraquat|endosulfan)/i.test(q)) {
      return { domain: "agri", model: "nusaagri-8b", note: "Kementan/KKP Agri & Maritime Safety Guard" };
    }
    if (/(nyeri dada|sesak napas|mulut mencong|bicara pelo|gawat darurat|igd|bpjs|puskesmas|dosis|bpom|paracetamol)/i.test(q)) {
      return { domain: "med", model: "nusamed-8b", note: /(nyeri dada|sesak napas|mulut mencong|bicara pelo)/i.test(q) ? "GAWAT_DARURAT_IGD Alert" : "Klinis / BPJS Guard" };
    }
    if (/(uu[\s-]*pdp|27\/2022|kuhp|kuhperdata|pesangon|pkwt|pp\s*35\/2021|pasal\s+\d+|hukum)/i.test(q)) {
      return { domain: "hukum", model: "nusahukum-8b", note: "Statutory Citation Guard" };
    }
    if (/(sqlite|select\b|sak\s*emkm|pp\s*55\/2022|coretax|pph|rekonsiliasi|qris|kur\b|omzet|akuntansi)/i.test(q)) {
      return { domain: "fin", model: "nusafin-8b", note: "Read-Only SELECT SQL Guard" };
    }
    if (/(utbk|snbt|cpns|pppk|osn|integral|persamaan kuadrat|hitunglah)/i.test(q)) {
      return { domain: "edu", model: "nusaedu-8b", note: "SymPy STEM Reasoning" };
    }
    if (/(punten|sabaraha|kumaha|piro|regane|matur suksma|tabe|ulun|boha)/i.test(q)) {
      return { domain: "dialect", model: "nusadialek-4b", note: "8 Nusantara Varieties" };
    }
    return { domain: "general", model: "nusaagent-4b", note: "General Tool-Call Agent" };
  }

  async function runAgentPreview(safeQuery, hits, dim) {
    const endpoint = $("input-agent-endpoint").value.trim();
    const currencies = normalizeIndonesianCurrency(safeQuery);
    const route = routeVerticalDomain(safeQuery);
    const toolCallObj = {
      name: "nusastack_specialist_consult",
      arguments: { query: safeQuery, domain: route.domain, target_model: route.model, top_k: 2, dim },
    };
    const xmlPreview = `<tool_call>\n${JSON.stringify(toolCallObj, null, 2)}\n</tool_call>`;

    let remoteText = null;
    let modeLabel = `Router -> ${route.model}`;
    if (endpoint) {
      try {
        const resp = await fetch(endpoint, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            model: route.model,
            messages: [{ role: "user", content: safeQuery }],
            corpus: hits.map((h) => h.text),
          }),
        });
        if (resp.ok) {
          const data = await resp.json();
          remoteText = data.choices?.[0]?.message?.content || null;
          modeLabel = `Live (${route.model})`;
        }
      } catch (_) {}
    }

    const badge = $("stage25-badge");
    badge.textContent = modeLabel;
    badge.className = "stage-pill ok";

    const routeHtml = `<p><strong>Vertical Router v2.3:</strong> <code>${escHtml(route.domain)}</code> → <code>${escHtml(route.model)}</code> (${escHtml(route.note)})</p>`;
    const curHtml = currencies.length
      ? `<p><strong>Normalisasi IDR:</strong> ${currencies.map((c) => `<code>${escHtml(c.raw)}</code> → <code>Rp ${c.idr.toLocaleString("id-ID")}</code>`).join(", ")}</p>`
      : "";
    const topSnip = hits[0] ? `<p><strong>Grounded Draft:</strong> ${escHtml(remoteText || hits[0].text)}</p>` : "";
    $("stage25-output").innerHTML = `${routeHtml}${curHtml}<pre class="json-box">${escHtml(xmlPreview)}</pre>${topSnip}`;
  }

  function renderGuard(res) {
    const badge = $("stage1-badge");
    badge.textContent = res.action.toUpperCase();
    badge.className = "stage-pill " + (res.blocked ? "bad" : (res.piiSpans.length ? "warn" : "ok"));
    let piiHtml = "<p><strong>PII UU-PDP:</strong> Tidak terdeteksi.</p>";
    if (res.piiSpans.length) {
      const tags = res.piiSpans.map((s) => `<span class="hl-pii">${escHtml(s.entity)}: ${escHtml(s.text)}</span>`).join(" ");
      piiHtml = `<p><strong>PII Direduksi (${res.piiSpans.length}):</strong> ${tags}</p><p><strong>Teks Aman:</strong> ${escHtml(res.redactedText)}</p>`;
    }
    $("stage1-output").innerHTML = `
      <p><strong>Ancaman:</strong> <code>${escHtml(res.threatLabel)}</code> (conf ${(res.threatConf * 100).toFixed(1)}%, block-sum ${(res.blockingScore * 100).toFixed(1)}%)</p>
      ${piiHtml}
    `;
  }

  function renderRetrieve(hits, dim) {
    const badge = $("stage2-badge");
    badge.textContent = `${dim}d · ${hits.length} hits`;
    badge.className = "stage-pill ok";
    $("stage2-output").innerHTML = hits.slice(0, 3).map((h, i) => `
      <div style="margin-bottom:8px;padding:8px;background:#091323;border-radius:8px;border:1px solid #1e3354;">
        <div><strong>#${i + 1}</strong> · cosine <code>${h.score.toFixed(4)}</code></div>
        <div style="color:#cbd5e1;font-size:12.5px;margin-top:4px;">${escHtml(h.text)}</div>
      </div>
    `).join("");
  }

  function renderVerify(res, answer) {
    const badge = $("stage3-badge");
    badge.textContent = res.isFaithful ? "FAITHFUL" : `HALLUCINATION (${res.spans.length})`;
    badge.className = "stage-pill " + (res.isFaithful ? "ok" : "bad");
    let highlighted = "";
    let cursor = 0;
    for (const sp of res.spans) {
      highlighted += escHtml(answer.slice(cursor, sp.start));
      highlighted += `<span class="hl-bad" title="Peak p=${sp.peak.toFixed(3)}">${escHtml(answer.slice(sp.start, sp.end))}</span>`;
      cursor = sp.end;
    }
    highlighted += escHtml(answer.slice(cursor));
    $("stage3-output").innerHTML = `
      <p><strong>Max Hallucination Prob:</strong> <code>${res.maxProb.toFixed(4)}</code></p>
      <div style="padding:10px;background:#091323;border:1px solid #1e3354;border-radius:8px;line-height:1.6;">${highlighted || "<i>(Jawaban kosong)</i>"}</div>
    `;
  }

  function getDocs() {
    return $("input-corpus").value.split(/\n\s*---\s*\n/).map((s) => s.trim()).filter(Boolean);
  }

  async function executeStage(mode) {
    const buttons = ["btn-run-cascade", "btn-run-guard", "btn-run-retrieve", "btn-run-verify"];
    buttons.forEach((id) => { $(id).disabled = true; });
    const tStart = performance.now();
    const timings = [];
    try {
      const query = $("input-query").value.trim();
      const docs = getDocs();
      const answer = $("input-answer").value.trim();
      const dim = Number($("select-dim").value || 384);
      const thr = Number($("threshold-slider").value || 0.4);

      if (mode === "guard" || mode === "cascade") {
        const t0 = performance.now();
        const gRes = await runGuard(query);
        timings.push(`Guard ${(performance.now() - t0).toFixed(0)}ms`);
        renderGuard(gRes);
        if (mode === "guard") {
          setStatus("TamengNusa selesai dijalankan secara lokal di browser.", "ready");
          return;
        }
        if (gRes.blocked) {
          $("stage2-badge").textContent = "SKIPPED";
          $("stage2-badge").className = "stage-pill bad";
          $("stage2-output").textContent = "Dibatalkan otomatis karena ancaman terblokir di Tahap 1.";
          $("stage25-badge").textContent = "SKIPPED";
          $("stage25-badge").className = "stage-pill bad";
          $("stage25-output").textContent = "Dibatalkan oleh TamengNusa Guard.";
          $("stage3-badge").textContent = "SKIPPED";
          $("stage3-badge").className = "stage-pill bad";
          $("stage3-output").textContent = "Dibatalkan oleh TamengNusa Guard.";
          setStatus("Ancaman terblokir di Tahap 1 (Short-Circuit).", "ready");
          return;
        }
        const safeQuery = gRes.redactedText || query;
        const t1 = performance.now();
        const hits = await runRetrieve(safeQuery, docs, dim);
        timings.push(`NusaRAG ${(performance.now() - t1).toFixed(0)}ms`);
        renderRetrieve(hits, dim);
        await runAgentPreview(safeQuery, hits, dim);

        if (answer) {
          const ctx = hits.slice(0, 2).map((h) => h.text).join("\n\n");
          const t2 = performance.now();
          const vRes = await runVerify(ctx, safeQuery, answer, thr);
          timings.push(`NusaVerif ${(performance.now() - t2).toFixed(0)}ms`);
          renderVerify(vRes, answer);
        } else {
          $("stage3-badge").textContent = "NO ANSWER";
          $("stage3-output").textContent = "Masukkan jawaban kandidat untuk diaudit NusaVerif.";
        }
        setStatus(`Full Cascade v2.3 selesai dalam ${(performance.now() - tStart).toFixed(0)} ms.`, "ready");
      } else if (mode === "retrieve") {
        const t1 = performance.now();
        const hits = await runRetrieve(query, docs, dim);
        timings.push(`NusaRAG ${(performance.now() - t1).toFixed(0)}ms`);
        renderRetrieve(hits, dim);
        await runAgentPreview(query, hits, dim);
        setStatus("NusaRAG retrieval selesai.", "ready");
      } else if (mode === "verify") {
        const t2 = performance.now();
        const ctx = docs.join("\n\n");
        const vRes = await runVerify(ctx, query, answer, thr);
        timings.push(`NusaVerif ${(performance.now() - t2).toFixed(0)}ms`);
        renderVerify(vRes, answer);
        setStatus("Audit token NusaVerif selesai.", "ready");
      }
    } catch (err) {
      console.error(err);
      setStatus(`Error: ${err.message}`, "error");
    } finally {
      $("latency-strip").innerHTML = timings.map((t) => `<span>⏱ ${escHtml(t)}</span>`).join(" ");
      buttons.forEach((id) => { $(id).disabled = false; });
    }
  }

  function applyPreset(idx) {
    const p = PRESETS[idx];
    $("input-query").value = p.query;
    $("input-corpus").value = p.corpus;
    $("input-answer").value = p.answer;
    Array.from($("preset-strip").children).forEach((el, i) => {
      el.classList.toggle("active", i === idx);
    });
  }

  function renderDocSample(idx) {
    activeDocIdx = idx;
    const item = docSamples[idx];
    if (!item) return;
    $("doc-preview-img").src = `./samples/${item.image_filename}`;
    $("doc-preview-json").textContent = JSON.stringify(item.ground_truth, null, 2);
    Array.from($("doc-pills").children).forEach((el, i) => el.classList.toggle("active", i === idx));
  }

  async function initDocs() {
    try {
      const resp = await fetch("./samples/showcase_docs.json");
      if (!resp.ok) return;
      docSamples = await resp.json();
      $("doc-pills").innerHTML = docSamples.map((d, i) => `<button type="button" class="doc-pill" data-i="${i}">${escHtml(d.doc_type)}</button>`).join("");
      Array.from($("doc-pills").children).forEach((btn) => {
        btn.addEventListener("click", () => renderDocSample(Number(btn.dataset.i)));
      });
      renderDocSample(0);
    } catch (_) {}
  }

  function setAudioPreview(buffer, label) {
    currentAudioBuffer = buffer;
    currentAudioName = label;
    const blob = new Blob([buffer], { type: "audio/wav" });
    $("audio-preview").src = URL.createObjectURL(blob);
    const info = decodeWavBuffer(buffer, 16000);
    $("stage0b-badge").textContent = `WAV ${(info.samples.length / 16000).toFixed(2)}s`;
    $("stage0b-badge").className = "stage-pill ok";
    $("stage0b-output").innerHTML = `<p><strong>Siap (${escHtml(label)}):</strong> ${info.origRate} Hz (${info.channels} ch, ${info.bitsPerSample}-bit) → resampled 16 kHz (${info.samples.length} sampel).</p>`;
  }

  async function toggleMicRecording() {
    if (micRecorder && micRecorder.state === "recording") {
      micRecorder.stop();
      $("btn-record-mic").textContent = "🎙️ Rekam Mikrofon";
      $("btn-record-mic").classList.remove("recording");
      return;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setStatus("Mikrofon browser tidak tersedia pada konteks ini.", "error");
      return;
    }
    try {
      micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      micChunks = [];
      micRecorder = new MediaRecorder(micStream);
      micRecorder.ondataavailable = (ev) => { if (ev.data.size > 0) micChunks.push(ev.data); };
      micRecorder.onstop = async () => {
        micStream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(micChunks);
        const arrBuf = await blob.arrayBuffer();
        const audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
        const decoded = await audioCtx.decodeAudioData(arrBuf);
        const wavBuf = encodeMonoWav16k(decoded.getChannelData(0), decoded.sampleRate);
        setAudioPreview(wavBuf, "Rekaman Mikrofon");
        await audioCtx.close();
      };
      micRecorder.start();
      $("btn-record-mic").textContent = "⏹️ Hentikan Rekam";
      $("btn-record-mic").classList.add("recording");
      setStatus("Merekam suara dari mikrofon...", "loading");
    } catch (err) {
      setStatus(`Gagal mengakses mikrofon: ${err.message}`, "error");
    }
  }

  function init() {
    $("preset-strip").innerHTML = PRESETS.map((p, i) => `<button type="button" class="preset-btn" data-i="${i}">${escHtml(p.label)}</button>`).join("");
    Array.from($("preset-strip").children).forEach((btn) => {
      btn.addEventListener("click", () => applyPreset(Number(btn.dataset.i)));
    });
    applyPreset(0);
    renderShaTable();
    initDocs();

    $("threshold-slider").addEventListener("input", () => {
      $("threshold-val").textContent = Number($("threshold-slider").value).toFixed(2);
    });
    $("btn-run-cascade").addEventListener("click", () => executeStage("cascade"));
    $("btn-run-guard").addEventListener("click", () => executeStage("guard"));
    $("btn-run-retrieve").addEventListener("click", () => executeStage("retrieve"));
    $("btn-run-verify").addEventListener("click", () => executeStage("verify"));

    $("input-audio-file").addEventListener("change", async (ev) => {
      const file = ev.target.files?.[0];
      if (!file) return;
      try {
        setAudioPreview(await file.arrayBuffer(), file.name);
      } catch (err) {
        $("stage0b-badge").textContent = "ERROR";
        $("stage0b-badge").className = "stage-pill bad";
        $("stage0b-output").textContent = `Gagal membaca WAV: ${err.message}`;
      }
    });

    $("btn-demo-audio").addEventListener("click", () => {
      const n = 16000;
      const tone = new Float32Array(n);
      for (let i = 0; i < n; i++) tone[i] = 0.25 * Math.sin((2 * Math.PI * 440 * i) / 16000);
      setAudioPreview(encodeMonoWav16k(tone, 16000), "demo_440hz_1s.wav");
    });

    $("btn-record-mic").addEventListener("click", toggleMicRecording);

    $("btn-transcribe-audio").addEventListener("click", async () => {
      if (!currentAudioBuffer) {
        setStatus("Unggah berkas WAV atau klik Uji WAV Sintetis terlebih dahulu.", "error");
        return;
      }
      $("btn-transcribe-audio").disabled = true;
      try {
        const res = await runVoiceTranscribe(currentAudioBuffer);
        $("stage0b-badge").textContent = "TRANSCRIBED";
        $("stage0b-badge").className = "stage-pill ok";
        $("stage0b-output").innerHTML = `<p><strong>Transkrip (${res.durationS.toFixed(2)}s):</strong> ${escHtml(res.text || "(hening)")}</p>`;
        if (res.text) $("input-query").value = res.text;
        setStatus("Transkripsi NusaVoice WASM selesai.", "ready");
      } catch (err) {
        $("stage0b-badge").textContent = "BELUM TERSEDIA";
        $("stage0b-badge").className = "stage-pill warn";
        $("stage0b-output").innerHTML = `<p>Model ONNX <code>ridloabelian/nusavoice-whisper-small-onnx</code> belum dapat dimuat dari Hub (${escHtml(err.message)}). Decoder WAV 16 kHz lokal tetap siap.</p>`;
        setStatus("Audio WAV tervalidasi; model NusaVoice Hub belum tersedia.", "ready");
      } finally {
        $("btn-transcribe-audio").disabled = false;
      }
    });

    $("btn-load-doc").addEventListener("click", () => {
      const item = docSamples[activeDocIdx];
      if (!item) return;
      const gt = item.ground_truth;
      const passage = `Dokumen ${gt.doc_type} nomor ${gt.doc_number} diterbitkan oleh ${gt.issuer_name} kepada ${gt.recipient_name} tanggal ${gt.doc_date}. Subtotal ${gt.subtotal_idr} IDR, pajak/potongan ${gt.tax_or_deduction_idr} IDR, total ${gt.total_idr} IDR.`;
      $("input-corpus").value = `${passage}\n---\n${$("input-corpus").value}`;
      $("input-query").value = `Berapa nomor dokumen dan total IDR pada dokumen dari ${gt.issuer_name}?`;
      $("input-answer").value = `Dokumen bernomor ${gt.doc_number} dari ${gt.issuer_name} bertotal ${gt.total_idr} IDR.`;
    });

    $("btn-clear-cache").addEventListener("click", async () => {
      await caches.delete(CACHE_NAME);
      Object.keys(shaStatus).forEach((k) => delete shaStatus[k]);
      loaded.guard = loaded.embed = loaded.verif = loaded.voice = null;
      renderShaTable();
      setStatus("Cache ONNX browser dibersihkan.", "ready");
    });
  }

  document.addEventListener("DOMContentLoaded", init);
})();
