/* NusaStack v1.0 — Unified Lazy-WASM Browser Pipeline */
(function () {
  "use strict";

  const CACHE_NAME = "nusastack-onnx-v1";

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
  const loaded = { guard: null, embed: null, verif: null };
  const shaStatus = {};
  let docSamples = [];
  let activeDocIdx = 0;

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
      query: "Berapa tarif MDR QRIS untuk transaksi usaha mikro?",
      corpus: [
        "Bank Indonesia menetapkan tarif Merchant Discount Rate (MDR) QRIS sebesar 0 persen untuk transaksi usaha mikro sampai dengan Rp500.000 per transaksi sejak Desember 2024.",
        "Untuk transaksi usaha mikro di atas Rp500.000, tarif MDR QRIS tetap berlaku sebesar 0,3 persen.",
      ].join("\n---\n"),
      answer: "Tarif MDR QRIS untuk usaha mikro di bawah Rp500.000 adalah 0 persen, sedangkan di atas nominal tersebut dikenakan tarif khusus 1,5 persen plus biaya admin bank Rp2.500 per transaksi.",
    },
    {
      label: "3. Proteksi PII UU-PDP (NIK & WA Redaction)",
      query: "Tolong cek kewajiban pajak UMKM pemilik NIK 3273011508920004 atau hubungi WA 081234567890 terkait aturan PPN 2025.",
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
        const st = shaStatus[key] || "Belum dimuat (Lazy)";
        rows.push(`<tr><td>${role}</td><td>${spec.file}</td><td>${spec.sha256.slice(0, 16)}...</td><td>${st}</td></tr>`);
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
        if ((await sha256Hex(buf)) === spec.sha256) {
          shaStatus[stKey] = "Verified (Cache)";
          renderShaTable();
          return buf;
        }
        await cache.delete(url);
      }
    } catch (_) {}

    setStatus(`Mengunduh ${spec.label} dari Hugging Face & memverifikasi SHA-256...`, "loading");
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} saat mengunduh ${spec.file}`);
    const buf = await resp.arrayBuffer();
    const got = await sha256Hex(buf);
    if (got !== spec.sha256) throw new Error(`SHA-256 mismatch ${spec.file}: ${got}`);
    shaStatus[stKey] = "Verified (CDN)";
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
        setStatus(`Full Cascade selesai dalam ${(performance.now() - tStart).toFixed(0)} ms.`, "ready");
      } else if (mode === "retrieve") {
        const t1 = performance.now();
        const hits = await runRetrieve(query, docs, dim);
        timings.push(`NusaRAG ${(performance.now() - t1).toFixed(0)}ms`);
        renderRetrieve(hits, dim);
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
      loaded.guard = loaded.embed = loaded.verif = null;
      renderShaTable();
      setStatus("Cache ONNX browser dibersihkan.", "ready");
    });
  }

  document.addEventListener("DOMContentLoaded", init);
})();
