import assert from "node:assert/strict";
import test from "node:test";
import studioWorker, {
  EDGE_API_URL,
  STUDIO_MODELS,
  STUDIO_TABS,
  STUDIO_VERSION,
  renderStudioHtml,
  renderStudioScript,
} from "./studio_worker.js";

async function req(path, { method = "GET" } = {}) {
  return studioWorker.fetch(new Request(`https://nusastack-studio.ridloabelian.workers.dev${path}`, { method }));
}

test("Studio GET /health, GET /models.json, OPTIONS CORS, and 15-model parity", async () => {
  const opt = await req("/", { method: "OPTIONS" });
  assert.equal(opt.status, 204);
  assert.equal(opt.headers.get("Access-Control-Allow-Origin"), "*");

  const hResp = await req("/health");
  assert.equal(hResp.status, 200);
  const health = await hResp.json();
  assert.equal(health.status, "ok");
  assert.equal(health.service, "nusastack-studio");
  assert.equal(health.version, STUDIO_VERSION);
  assert.equal(health.edge_api, EDGE_API_URL);
  assert.equal(health.models_count, 15);
  assert.deepEqual(health.tabs, ["playground", "navigator", "wasm_arxiv", "mcp_ide"]);

  const mResp = await req("/models.json");
  assert.equal(mResp.status, 200);
  const models = await mResp.json();
  assert.equal(models.count, 15);
  assert.equal(STUDIO_MODELS.length, 15);
  assert.ok(models.data.some((m) => m.id === "nusaagent-4b"));
  assert.ok(models.data.some((m) => m.id === "nusaagent-8b-v2"));
  assert.ok(models.data.some((m) => m.id === "nusacode-8b"));
  assert.ok(models.data.some((m) => m.id === "nusaagri-8b"));
});

test("Studio GET / renders multi-tab HTML UI with valid inline JS and Edge API wiring", async () => {
  const resp = await req("/");
  assert.equal(resp.status, 200);
  assert.match(resp.headers.get("Content-Type") || "", /text\/html/);
  const html = await resp.text();
  assert.equal(html, renderStudioHtml());

  // Multi-tab, Edge API endpoints, 15-model navigator, WASM/ArXiv/NusaBench, ID/EN toggle
  assert.match(html, /NusaStack v2\.4/);
  assert.match(html, /https:\/\/nusastack-edge-api\.ridloabelian\.workers\.dev/);
  assert.match(html, /\/v1\/guard/);
  assert.match(html, /\/v1\/specialists\/route/);
  assert.match(html, /\/v1\/specialists\/consult/);
  assert.match(html, /\/v1\/audio\/speech\/normalize/);
  assert.match(html, /\/mcp/);
  assert.match(html, /nusastack-playground/);
  assert.match(html, /nusabench/);
  assert.match(html, /data-lang="id"/);
  assert.match(html, /data-lang="en"/);
  for (const tab of STUDIO_TABS) {
    assert.ok(html.includes(`data-panel="${tab.id}"`), `Missing tab panel ${tab.id}`);
  }

  // Ensure generated client-side JavaScript parses cleanly with zero syntax errors
  const scriptSrc = renderStudioScript();
  assert.doesNotThrow(() => new Function(scriptSrc));
});

test("Studio rejects non-GET methods with 405 and unknown GET paths with 404", async () => {
  const postResp = await req("/health", { method: "POST" });
  assert.equal(postResp.status, 405);

  const missingResp = await req("/does-not-exist");
  assert.equal(missingResp.status, 404);
});
