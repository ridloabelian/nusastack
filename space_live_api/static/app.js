(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  let lang = "id";

  const I18N = {
    id: {
      hero_title: "NusaStack v2.3 — API Inferensi Langsung 14 Model Berdaulat Indonesia",
      hero_sub: "Uji langsung inferensi ONNX CPU nyata (TamengNusa Guard UU-PDP, NusaRAG 8K Matryoshka, NusaVerif Auditor, NusaSpeak Neural TTS), normalisasi 8 dialek, router vertikal 8 domain (termasuk NusaCode & NusaAgri), serta JSON-RPC 2.0 MCP.",
      t1_title: "TamengNusa Guard & Redaksi PII UU-PDP (ONNX Nyata)",
      t2_title: "NusaRAG Matryoshka Retrieval & NusaVerif Span Audit (ONNX Nyata)",
      t3_title: "NusaSpeak SpeechT5 Neural TTS ONNX (16 kHz WAV)",
      t4_title: "Router Vertikal 8 Domain & Safety Guard (NusaCode & NusaAgri v2.3)",
      t5_title: "Normalisasi 8 Bahasa Daerah Nusantara (NusaDialek)",
      t6_title: "14 Model Terdaftar & MCP JSON-RPC 2.0 (11 Tool)",
      lbl_input_text: "Teks Input",
      lbl_redact: "Redaksi PII UU-PDP",
      lbl_query: "Pertanyaan",
      lbl_corpus: "Korpus (pisahkan dengan ---)",
      lbl_answer: "Jawaban Kandidat (Diaudit NusaVerif)",
      lbl_tts_text: "Teks Bahasa Indonesia",
      btn_run: "Jalankan Inferensi",
      btn_synth: "Sintesis Suara ONNX",
    },
    en: {
      hero_title: "NusaStack v2.3 — Live 14-Model Indonesian Sovereign AI Inference API",
      hero_sub: "Test real CPU ONNX inference (TamengNusa UU-PDP Guard, NusaRAG 8K Matryoshka, NusaVerif Auditor, NusaSpeak Neural TTS), 8-dialect normalization, 8-domain vertical routing (including NusaCode & NusaAgri), and MCP JSON-RPC 2.0 live.",
      t1_title: "TamengNusa Guard & UU-PDP PII Redaction (Real ONNX)",
      t2_title: "NusaRAG Matryoshka Retrieval & NusaVerif Span Audit (Real ONNX)",
      t3_title: "NusaSpeak SpeechT5 Neural TTS ONNX (16 kHz WAV)",
      t4_title: "8-Domain Vertical Router & Safety Guards (NusaCode & NusaAgri v2.3)",
      t5_title: "8-Variety Nusantara Dialect Normalization (NusaDialek)",
      t6_title: "14 Registered Models & MCP JSON-RPC 2.0 (11 Tools)",
      lbl_input_text: "Input Text",
      lbl_redact: "Redact UU-PDP PII",
      lbl_query: "Query",
      lbl_corpus: "Corpus (separate documents with ---)",
      lbl_answer: "Candidate Answer (Audited by NusaVerif)",
      lbl_tts_text: "Indonesian Text",
      btn_run: "Run Inference",
      btn_synth: "Synthesize ONNX Audio",
    },
  };

  function applyLang(next) {
    lang = next;
    document.querySelectorAll(".lang-btn").forEach((b) => b.classList.toggle("active", b.dataset.lang === lang));
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const k = el.dataset.i18n;
      if (I18N[lang][k]) el.textContent = I18N[lang][k];
    });
  }

  async function apiJson(path, body = null) {
    const t0 = performance.now();
    const opts = body === null
      ? { method: "GET" }
      : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
    const resp = await fetch(path, opts);
    const data = await resp.json();
    const ms = (performance.now() - t0).toFixed(1);
    $("latency-badge").textContent = `${opts.method} ${path} -> HTTP ${resp.status} (${ms} ms)`;
    return data;
  }

  async function refreshHealth() {
    try {
      const h = await apiJson("./health");
      $("health-status").textContent = `ONLINE · ${h.service} v${h.version} · ${h.models_count} models · ${h.tools.length} MCP tools`;
    } catch (err) {
      $("health-status").textContent = `Offline / Error: ${err.message}`;
    }
  }

  function setupTabs() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
        document.querySelectorAll("[data-panel]").forEach((p) => p.classList.toggle("hidden", p.dataset.panel !== target));
      });
    });

    document.querySelectorAll(".lang-btn").forEach((btn) => {
      btn.addEventListener("click", () => applyLang(btn.dataset.lang));
    });

    document.querySelectorAll("[data-target]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $(btn.dataset.target).value = btn.dataset.val;
      });
    });

    document.querySelectorAll("[data-spec]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("spec-query").value = btn.dataset.spec;
        $("spec-domain").value = "auto";
      });
    });
  }

  function initActions() {
    $("btn-guard").addEventListener("click", async () => {
      $("btn-guard").disabled = true;
      try {
        const res = await apiJson("./v1/guard", {
          text: $("guard-text").value,
          redact: $("guard-redact").checked,
        });
        $("out-guard").textContent = JSON.stringify(res, null, 2);
      } catch (err) {
        $("out-guard").textContent = `Error: ${err.message}`;
      } finally {
        $("btn-guard").disabled = false;
      }
    });

    const getCorpus = () => $("rag-corpus").value.split(/\n\s*---\s*\n/).map((s) => s.trim()).filter(Boolean);

    $("btn-retrieve").addEventListener("click", async () => {
      $("btn-retrieve").disabled = true;
      try {
        const res = await apiJson("./v1/retrieve", {
          query: $("rag-query").value,
          corpus: getCorpus(),
          top_k: 2,
          dim: Number($("rag-dim").value),
        });
        $("out-rag").textContent = JSON.stringify(res, null, 2);
      } catch (err) {
        $("out-rag").textContent = `Error: ${err.message}`;
      } finally {
        $("btn-retrieve").disabled = false;
      }
    });

    $("btn-verify").addEventListener("click", async () => {
      $("btn-verify").disabled = true;
      try {
        const res = await apiJson("./v1/verify", {
          context: getCorpus().join("\n\n"),
          question: $("rag-query").value,
          answer: $("verif-answer").value,
        });
        $("out-rag").textContent = JSON.stringify(res, null, 2);
      } catch (err) {
        $("out-rag").textContent = `Error: ${err.message}`;
      } finally {
        $("btn-verify").disabled = false;
      }
    });

    $("btn-speak").addEventListener("click", async () => {
      $("btn-speak").disabled = true;
      try {
        const res = await apiJson("./v1/audio/speech", {
          model: "nusaspeak-id",
          input: $("speak-text").value,
          voice: $("speak-voice").value,
          response_format: "json",
        });
        if (res.audio_base64) {
          $("speak-audio").src = "data:audio/wav;base64," + res.audio_base64;
        }
        $("out-speak").textContent = JSON.stringify(
          {
            speaker: res.speaker,
            spoken_text: res.spoken_text,
            sample_rate: res.sample_rate,
            duration_s: res.duration_s,
            audio_base64_chars: res.audio_base64 ? res.audio_base64.length : 0,
          },
          null,
          2
        );
      } catch (err) {
        $("out-speak").textContent = `Error: ${err.message}`;
      } finally {
        $("btn-speak").disabled = false;
      }
    });

    $("btn-route").addEventListener("click", async () => {
      $("btn-route").disabled = true;
      try {
        const schema = $("spec-sql-schema").value.trim();
        const res = await apiJson("./v1/specialists/route", {
          query: $("spec-query").value,
          has_sql_schema: Boolean(schema),
        });
        $("out-spec").textContent = JSON.stringify(res, null, 2);
      } catch (err) {
        $("out-spec").textContent = `Error: ${err.message}`;
      } finally {
        $("btn-route").disabled = false;
      }
    });

    $("btn-consult").addEventListener("click", async () => {
      $("btn-consult").disabled = true;
      try {
        const schema = $("spec-sql-schema").value.trim();
        const res = await apiJson("./v1/specialists/consult", {
          query: $("spec-query").value,
          domain: $("spec-domain").value,
          sql_schema: schema || null,
          execute_sql: Boolean(schema),
        });
        $("out-spec").textContent = JSON.stringify(res, null, 2);
      } catch (err) {
        $("out-spec").textContent = `Error: ${err.message}`;
      } finally {
        $("btn-consult").disabled = false;
      }
    });

    $("btn-dialect").addEventListener("click", async () => {
      $("btn-dialect").disabled = true;
      try {
        const res = await apiJson("./v1/dialect/normalize", { text: $("dialect-text").value });
        $("out-dialect").textContent = JSON.stringify(res, null, 2);
      } catch (err) {
        $("out-dialect").textContent = `Error: ${err.message}`;
      } finally {
        $("btn-dialect").disabled = false;
      }
    });

    $("btn-models").addEventListener("click", async () => {
      const res = await apiJson("./v1/models");
      $("models-grid").innerHTML = (res.data || []).map((m) => `<div class="model-chip">${m.id}</div>`).join("");
      $("out-mcp").textContent = JSON.stringify(res, null, 2);
    });

    $("btn-mcp-list").addEventListener("click", async () => {
      const res = await apiJson("./mcp", { jsonrpc: "2.0", id: 1, method: "tools/list", params: {} });
      $("out-mcp").textContent = JSON.stringify(res, null, 2);
    });

    $("btn-mcp-route").addEventListener("click", async () => {
      const res = await apiJson("./mcp", {
        jsonrpc: "2.0",
        id: 2,
        method: "tools/call",
        params: {
          name: "nusastack_route_domain",
          arguments: { query: "Hitung dosis pupuk Urea dan PHT hama wereng tanaman padi sawah." },
        },
      });
      $("out-mcp").textContent = JSON.stringify(res, null, 2);
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    const base = window.location.origin;
    $("curl-box").textContent = [
      `curl -s ${base}/health`,
      `curl -s ${base}/v1/models`,
      `curl -s -X POST ${base}/v1/guard -H 'Content-Type: application/json' -d '{"text":"NIK 3273011508920004"}'`,
      `curl -s -X POST ${base}/v1/specialists/route -H 'Content-Type: application/json' -d '{"query":"Implementasikan HMAC BI-SNAP Python"}'`,
    ].join("\n");
    setupTabs();
    initActions();
    refreshHealth();
  });
})();
