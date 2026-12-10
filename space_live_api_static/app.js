(function () {
  "use strict";

  const EDGE_API = "https://nusastack-edge-api.ridloabelian.workers.dev";
  const $ = (id) => document.getElementById(id);
  let lang = "id";

  const I18N = {
    id: {
      hero_title: "NusaStack v2.3 — Eksplorasi API Live 14 Model Berdaulat Indonesia",
      hero_sub: "Uji langsung endpoint REST & MCP via Cloudflare Workers Edge API (nusastack-edge-api.ridloabelian.workers.dev), jalankan ONNX Runtime WebAssembly 100% di browser lewat NusaStack Playground, atau deploy penuh Python ONNX server via 1 baris Docker GHCR.",
      docker_title: "Self-Hosted Full Python ONNX + Web UI + 11 MCP Tools (GHCR):",
      t1_title: "TamengNusa Guard & Redaksi PII UU-PDP",
      t2_title: "Router Vertikal 8 Domain & Safety Guards (NusaCode & NusaAgri v2.3)",
      t3_title: "NusaSpeak Normalizer Teks Bahasa Indonesia (Rupiah, Tanggal, Akronim, Romawi)",
      t4_title: "Katalog 14 Model & MCP JSON-RPC 2.0",
      lbl_input_text: "Teks Input",
      lbl_redact: "Redaksi PII UU-PDP",
      lbl_query: "Pertanyaan Spesialis",
      lbl_tts_text: "Teks Bahasa Indonesia",
      btn_run: "Jalankan Live API",
      btn_norm: "Normalisasi Live API",
    },
    en: {
      hero_title: "NusaStack v2.3 — Live 14-Model Indonesian Sovereign AI Edge API",
      hero_sub: "Test live REST & MCP endpoints on Cloudflare Workers Edge (nusastack-edge-api.ridloabelian.workers.dev), run 100% browser WebAssembly ONNX in NusaStack Playground, or self-host the full Python ONNX + 11-Tool MCP server via GHCR Docker.",
      docker_title: "Self-Hosted Full Python ONNX + Web UI + 11 MCP Tools (GHCR):",
      t1_title: "TamengNusa Guard & UU-PDP PII Redaction",
      t2_title: "8-Domain Vertical Router & Safety Guards (NusaCode & NusaAgri v2.3)",
      t3_title: "NusaSpeak Indonesian Text Normalizer (Rupiah, Dates, Acronyms, Roman)",
      t4_title: "14-Model Catalog & MCP JSON-RPC 2.0",
      lbl_input_text: "Input Text",
      lbl_redact: "Redact UU-PDP PII",
      lbl_query: "Specialist Query",
      lbl_tts_text: "Indonesian Text",
      btn_run: "Run Live API",
      btn_norm: "Normalize via Live API",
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
    const resp = await fetch(`${EDGE_API}${path}`, opts);
    const data = await resp.json();
    const ms = (performance.now() - t0).toFixed(1);
    $("latency-badge").textContent = `${opts.method} ${path} -> HTTP ${resp.status} (${ms} ms)`;
    return data;
  }

  async function refreshHealth() {
    try {
      const h = await apiJson("/health");
      $("health-status").textContent = `ONLINE · ${h.service} v${h.version} (${h.runtime}) · ${h.models_count} models · ${h.specialist_domains.length} domains`;
    } catch (err) {
      $("health-status").textContent = `Edge API check error: ${err.message}`;
    }
  }

  function setupUi() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
        document.querySelectorAll("[data-panel]").forEach((p) => p.classList.toggle("hidden", p.dataset.panel !== target));
      });
    });

    document.querySelectorAll(".lang-btn").forEach((btn) => btn.addEventListener("click", () => applyLang(btn.dataset.lang)));
    document.querySelectorAll("[data-target]").forEach((btn) => btn.addEventListener("click", () => { $(btn.dataset.target).value = btn.dataset.val; }));
    document.querySelectorAll("[data-spec]").forEach((btn) => btn.addEventListener("click", () => { $("spec-query").value = btn.dataset.spec; $("spec-domain").value = "auto"; }));

    $("btn-copy-docker").addEventListener("click", async () => {
      const cmd = $("docker-cmd").textContent;
      try {
        await navigator.clipboard.writeText(cmd);
        $("btn-copy-docker").textContent = "Copied ✓";
        setTimeout(() => { $("btn-copy-docker").textContent = "Copy Docker Run"; }, 1800);
      } catch (_) {}
    });

    $("btn-guard").addEventListener("click", async () => {
      $("btn-guard").disabled = true;
      try {
        const res = await apiJson("/v1/guard", { text: $("guard-text").value, redact: $("guard-redact").checked });
        $("out-guard").textContent = JSON.stringify(res, null, 2);
      } catch (err) {
        $("out-guard").textContent = `Error: ${err.message}`;
      } finally {
        $("btn-guard").disabled = false;
      }
    });

    $("btn-route").addEventListener("click", async () => {
      $("btn-route").disabled = true;
      try {
        const schema = $("spec-sql-schema").value.trim();
        const res = await apiJson("/v1/specialists/route", { query: $("spec-query").value, has_sql_schema: Boolean(schema) });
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
        const res = await apiJson("/v1/specialists/consult", {
          query: $("spec-query").value,
          domain: $("spec-domain").value,
          sql_schema: schema || null,
        });
        $("out-spec").textContent = JSON.stringify(res, null, 2);
      } catch (err) {
        $("out-spec").textContent = `Error: ${err.message}`;
      } finally {
        $("btn-consult").disabled = false;
      }
    });

    $("btn-speak").addEventListener("click", async () => {
      $("btn-speak").disabled = true;
      try {
        const res = await apiJson("/v1/audio/speech/normalize", { text: $("speak-text").value, lowercase: $("speak-lower").checked });
        $("out-speak").textContent = JSON.stringify(res, null, 2);
      } catch (err) {
        $("out-speak").textContent = `Error: ${err.message}`;
      } finally {
        $("btn-speak").disabled = false;
      }
    });

    $("btn-models").addEventListener("click", async () => {
      const res = await apiJson("/v1/models");
      $("models-grid").innerHTML = (res.data || []).map((m) =>
        `<div class="model-chip"><code>${m.id}</code><div>${m.stage} · ${m.project}</div><div style="color:#94a3b8;margin-top:3px;">${m.verified_benchmark}</div></div>`
      ).join("");
      $("out-mcp").textContent = JSON.stringify(res, null, 2);
    });

    $("btn-mcp-list").addEventListener("click", async () => {
      const res = await apiJson("/mcp", { jsonrpc: "2.0", id: 1, method: "tools/list", params: {} });
      $("out-mcp").textContent = JSON.stringify(res, null, 2);
    });

    $("btn-mcp-route").addEventListener("click", async () => {
      const res = await apiJson("/mcp", {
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
    $("curl-box").textContent = [
      `curl -s ${EDGE_API}/health`,
      `curl -s ${EDGE_API}/v1/models`,
      `curl -s -X POST ${EDGE_API}/v1/guard -H 'Content-Type: application/json' -d '{"text":"Cek NIK 3273011508920004"}'`,
      `curl -s -X POST ${EDGE_API}/v1/specialists/route -H 'Content-Type: application/json' -d '{"query":"Implementasikan HMAC-SHA256 BI-SNAP Python"}'`,
      `curl -s -X POST ${EDGE_API}/v1/audio/speech/normalize -H 'Content-Type: application/json' -d '{"text":"Tagihan QRIS Rp1.250.000 PPN 11%"}'`,
    ].join("\n");
    setupUi();
    refreshHealth();
  });
})();
