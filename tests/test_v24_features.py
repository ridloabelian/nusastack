"""Unit and integration tests for NusaStack v2.4 features: 15-model NusaAgent-8B v2.0 schema, LangChain/LlamaIndex/MCP integrations, cross-platform `nusastack bundle`, and Web Studio."""

from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

ROOT_PKG = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_PKG / "src"
INTEGRATIONS_DIR = ROOT_PKG / "integrations"
for p in (str(SRC_DIR), str(ROOT_PKG)):
    if p not in sys.path:
        sys.path.insert(0, p)

from integrations.langchain_nusastack import (  # noqa: E402
    NusaDocument,
    NusaStackGuardTool,
    NusaStackRetriever,
    NusaStackRetrieveTool,
    NusaStackSpecialistTool,
    NusaStackVerifyTool,
    get_nusastack_langchain_tools,
)
from integrations.llamaindex_nusastack import (  # noqa: E402
    NusaNodeWithScore,
    NusaQueryResponse,
    NusaStackLlamaQueryEngine,
    NusaStackLlamaRetriever,
    NusaStackLlamaToolSpec,
)
from nusastack import (  # noqa: E402
    AGENT_8B_SPEC,
    AGENT_TIER_SPECS,
    MODEL_SPECS,
    AgentConfig,
    NusaSpecialistAdvisor,
    NusaStackPipeline,
    NusaVerticalRouter,
    SpecialistConfig,
    __version__,
)
from nusastack.cli import main as cli_main  # noqa: E402
from nusastack.server import OPENAI_MODELS, start_server  # noqa: E402
from nusastack.wizard import BUNDLE_OS_TARGETS, BUNDLE_PROFILES  # noqa: E402


class _StubGuard:
    def inspect(self, text: str, redact: bool = True) -> dict[str, Any]:
        blocked = ".apk" in text.lower() or "slot gacor" in text.lower()
        redacted = text.replace("3273011508920004", "[REDACTED_NIK]") if redact else text
        spans = [{"entity": "NIK", "text": "3273011508920004"}] if "3273011508920004" in text else []
        return {
            "action": "block" if blocked else ("redact" if spans and redact else "allow"),
            "blocked": blocked,
            "threat_label": "scam_phishing_apk" if blocked else "safe",
            "pii_spans": spans,
            "redacted_text": redacted,
        }


class _StubRetriever:
    def search(
        self,
        query: str,
        corpus: list[str | dict[str, Any]],
        top_k: int = 3,
        dim: int | None = 384,
    ) -> list[dict[str, Any]]:
        q_words = set(query.lower().split())
        scored = []
        for idx, item in enumerate(corpus):
            txt = item["text"] if isinstance(item, dict) else str(item)
            doc_id = item.get("id", f"doc-{idx}") if isinstance(item, dict) else f"doc-{idx}"
            overlap = len(q_words & set(txt.lower().split()))
            scored.append((overlap, -idx, {"id": doc_id, "score": round(0.75 + 0.05 * overlap, 4), "text": txt, "dim": dim}))
        scored.sort(reverse=True)
        return [entry for _, _, entry in scored[:top_k]]


class _StubVerifier:
    def verify(
        self,
        context: str,
        question: str = "",
        answer: str = "",
        threshold: float | None = None,
    ) -> dict[str, Any]:
        del question, threshold
        faithful = "15 persen" not in answer.lower() and bool(context.strip())
        return {
            "is_faithful": faithful,
            "flagged_spans": [] if faithful else [{"text": "15 persen"}],
            "faithfulness_score": 0.99 if faithful else 0.12,
        }


def _make_stubbed_pipeline() -> NusaStackPipeline:
    pipe = NusaStackPipeline(
        agent_mode="fallback",
        dialect_mode="fallback",
        specialist_mode="fallback",
        verify_hashes=False,
        lazy=True,
    )
    pipe._guard = _StubGuard()  # type: ignore[assignment]
    pipe._retriever = _StubRetriever()  # type: ignore[assignment]
    pipe._verifier = _StubVerifier()  # type: ignore[assignment]
    return pipe


class TestNusaStackV24Features(unittest.TestCase):
    def test_01_15_models_and_nusaagent_8b_v2_schema(self) -> None:
        self.assertTrue(__version__.startswith("2.4.0"), __version__)
        self.assertEqual(len(OPENAI_MODELS), 15)
        ids = [m["id"] for m in OPENAI_MODELS]
        self.assertIn("nusaagent-4b", ids)
        self.assertIn("nusaagent-8b-v2", ids)
        self.assertIn("agent_8b", MODEL_SPECS)
        self.assertEqual(MODEL_SPECS["agent_8b"]["repo_id"], "ridloabelian/nusaagent-v2-qwen3-8b-lora")
        self.assertEqual(MODEL_SPECS["agent_8b"]["gguf_repo_id"], "ridloabelian/nusaagent-v2-qwen3-8b-gguf")
        self.assertEqual(AGENT_8B_SPEC["openai_id"], "nusaagent-8b-v2")
        self.assertEqual(AGENT_TIER_SPECS["4b"]["openai_id"], "nusaagent-4b")
        self.assertEqual(AGENT_TIER_SPECS["8b"]["openai_id"], "nusaagent-8b-v2")

        cfg_4b = AgentConfig()
        self.assertEqual(cfg_4b.tier, "4b")
        self.assertEqual(cfg_4b.adapter_repo, "ridloabelian/nusaagent-qwen3-4b-lora")
        cfg_8b = AgentConfig(model="nusaagent-8b-v2")
        self.assertEqual(cfg_8b.tier, "8b")
        self.assertEqual(cfg_8b.adapter_repo, "ridloabelian/nusaagent-v2-qwen3-8b-lora")
        self.assertEqual(cfg_8b.base_model, "Qwen/Qwen3-8B")

        router = NusaVerticalRouter()
        edge_route = router.route("Bagaimana cara mereset jam tangan digital di rumah?")
        self.assertEqual(edge_route["domain"], "general")
        self.assertEqual(edge_route["model_id"], "nusaagent-4b")
        self.assertEqual(edge_route["agent_tier"], "4b")

        orch_route = router.route("Orkestrasi multi-step MCP workflow agent untuk ringkasan toko")
        self.assertEqual(orch_route["domain"], "general")
        self.assertEqual(orch_route["model_id"], "nusaagent-8b-v2")
        self.assertEqual(orch_route["agent_tier"], "8b")

        forced_8b = router.route("Bagaimana cara mereset jam tangan digital di rumah?", prefer_8b=True)
        self.assertEqual(forced_8b["model_id"], "nusaagent-8b-v2")

        advisor = NusaSpecialistAdvisor(SpecialistConfig(mode="fallback"))
        c4 = advisor.consult("Bagaimana cara mereset jam tangan digital?", model_tier="4b")
        c8 = advisor.consult("Bagaimana cara mereset jam tangan digital?", model_tier="8b")
        self.assertTrue(c4["model"].startswith("nusaagent-4b"))
        self.assertTrue(c8["model"].startswith("nusaagent-8b-v2"))

    def test_02_langchain_integration_local_and_http(self) -> None:
        pipe = _make_stubbed_pipeline()
        corpus = [
            {"id": "ppn", "text": "PMK 131/2024 menetapkan tarif efektif PPN non-mewah tetap 11 persen."},
            {"id": "qris", "text": "MDR QRIS usaha mikro hingga Rp500.000 sebesar 0 persen."},
        ]

        guard_tool = NusaStackGuardTool(pipeline=pipe)
        g_res = guard_tool.invoke({"text": "Cek NIK 3273011508920004"})
        self.assertEqual(g_res["action"], "redact")
        self.assertIn("[REDACTED_NIK]", g_res["redacted_text"])

        ret_tool = NusaStackRetrieveTool(corpus=corpus, pipeline=pipe)
        r_res = ret_tool.invoke({"query": "tarif PPN non-mewah", "top_k": 1, "dim": 256})
        self.assertEqual(r_res["hits"][0]["id"], "ppn")

        ver_tool = NusaStackVerifyTool(pipeline=pipe)
        v_ok = ver_tool.invoke({"context": corpus[0]["text"], "answer": "Tarif PPN efektif 11 persen."})
        self.assertTrue(v_ok["is_faithful"])

        spec_tool = NusaStackSpecialistTool(pipeline=pipe)
        s_res = spec_tool.invoke({"query": "Pasien nyeri dada hebat menjalar ke lengan kiri."})
        self.assertEqual(s_res["domain"], "med")
        self.assertIn("GAWAT_DARURAT_IGD", s_res["answer"])

        retriever = NusaStackRetriever(corpus=corpus, pipeline=pipe, top_k=1, dim=256)
        docs = retriever.invoke("NIK 3273011508920004 tarif PPN")
        self.assertEqual(len(docs), 1)
        self.assertTrue(hasattr(docs[0], "page_content"))
        self.assertIsInstance(docs[0], NusaDocument) or self.assertTrue(docs[0].metadata["id"] == "ppn")
        self.assertEqual(retriever.invoke("unduh hadiah.apk slot gacor"), [])

        tools = get_nusastack_langchain_tools(pipeline=pipe, corpus=corpus)
        self.assertEqual([t.name for t in tools], ["nusastack_guard", "nusastack_retrieve", "nusastack_verify", "nusastack_specialist_consult"])

        # Remote HTTP mode over local server
        server, _ = start_server(pipe, host="127.0.0.1", port=0, background=True)
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            http_tools = get_nusastack_langchain_tools(base_url=base, corpus=corpus)
            http_guard = http_tools[0].invoke({"text": "NIK 3273011508920004"})
            self.assertIn("[REDACTED_NIK]", http_guard["redacted_text"])
            http_spec = http_tools[3].invoke({"query": "Orkestrasi multi-step MCP agent", "model_tier": "8b"})
            self.assertEqual(http_spec["domain"], "general")
            self.assertTrue(http_spec["model"].startswith("nusaagent-8b-v2"))
        finally:
            server.shutdown()
            server.server_close()

    def test_03_llamaindex_integration_local_and_http(self) -> None:
        pipe = _make_stubbed_pipeline()
        corpus = [
            {"id": "ppn", "text": "Tarif PPN barang non-mewah tetap 11 persen menurut PMK 131/2024."},
            {"id": "qris", "text": "Tarif MDR QRIS usaha mikro sebesar 0 persen untuk transaksi di bawah Rp500.000."},
        ]

        retriever = NusaStackLlamaRetriever(corpus=corpus, pipeline=pipe, top_k=1, dim=256)
        nodes = retriever.retrieve("tarif MDR QRIS mikro")
        self.assertEqual(len(nodes), 1)
        self.assertIsInstance(nodes[0], NusaNodeWithScore)
        self.assertIn("QRIS", nodes[0].get_content())

        engine = retriever.as_query_engine(use_agent=True, verify=True, redact_pii=True)
        resp = engine.query("Berapa tarif MDR QRIS untuk NIK 3273011508920004?")
        self.assertIsInstance(resp, NusaQueryResponse)
        self.assertIn("QRIS", str(resp))
        self.assertEqual(resp.metadata["status"], "ok")

        blocked_resp = engine.query("Unduh hadiah.apk slot gacor maxwin!")
        self.assertIn("diblokir", str(blocked_resp).lower())

        spec = NusaStackLlamaToolSpec(pipeline=pipe)
        tool_list = spec.to_tool_list()
        self.assertEqual(len(tool_list), 5)
        self.assertEqual(spec.route_domain("Orkestrasi multi-step MCP agent")["model_id"], "nusaagent-8b-v2")

        server, _ = start_server(pipe, host="127.0.0.1", port=0, background=True)
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            http_engine = NusaStackLlamaQueryEngine(corpus=corpus, base_url=base, use_agent=True, top_k=1)
            http_resp = http_engine.query("Berapa tarif PPN non-mewah?")
            self.assertIn("11 persen", str(http_resp))
        finally:
            server.shutdown()
            server.server_close()

    def test_04_mcp_clients_bundle_and_cloudflare_studio_assets(self) -> None:
        mcp_bundle = json.loads((INTEGRATIONS_DIR / "mcp_clients_bundle.json").read_text(encoding="utf-8"))
        self.assertEqual(mcp_bundle["schema_version"], "2.4.0")
        for client_name in ("claude_desktop", "cursor", "vscode_mcp", "antigravity_cli"):
            self.assertIn(client_name, mcp_bundle["clients"])
        self.assertEqual(len(mcp_bundle["tools_inventory"]["local_server_11_tools"]), 11)
        self.assertEqual(len(mcp_bundle["tools_inventory"]["edge_worker_5_tools"]), 5)

        studio_js = ROOT_PKG / "deploy" / "cloudflare_studio" / "studio_worker.js"
        studio_test = ROOT_PKG / "deploy" / "cloudflare_studio" / "studio_worker.test.mjs"
        self.assertTrue(studio_js.is_file())
        self.assertTrue(studio_test.is_file())
        txt = studio_js.read_text(encoding="utf-8")
        self.assertIn("https://nusastack-edge-api.ridloabelian.workers.dev", txt)
        self.assertIn("nusaagent-8b-v2", txt)

    def test_05_cli_bundle_all_profiles_and_cross_platform_scripts(self) -> None:
        self.assertEqual(BUNDLE_PROFILES, ("edge", "umkm", "govtech", "agri", "developer", "full"))
        self.assertEqual(BUNDLE_OS_TARGETS, ("linux", "macos", "windows", "all"))

        with tempfile.TemporaryDirectory() as tmp:
            for profile in BUNDLE_PROFILES:
                out_dir = Path(tmp) / f"bundle_{profile}"
                buf = io.StringIO()
                with patch("sys.stdout", buf):
                    rc = cli_main(
                        [
                            "bundle",
                            "--profile",
                            profile,
                            "--os",
                            "all",
                            "--out-dir",
                            str(out_dir),
                            "--non-interactive",
                            "--json",
                        ]
                    )
                self.assertEqual(rc, 0)
                parsed = json.loads(buf.getvalue())
                self.assertTrue(parsed["ok"])
                self.assertEqual(parsed["profile"], profile)

                for fn in (
                    "docker-compose.yml",
                    ".env.example",
                    "demo_app.py",
                    "mcp_clients_bundle.json",
                    "install.sh",
                    "install.ps1",
                    "README.md",
                ):
                    self.assertTrue((out_dir / fn).is_file(), f"Missing {fn} for profile {profile}")

                sh_path = out_dir / "install.sh"
                self.assertTrue(bool(sh_path.stat().st_mode & stat.S_IXUSR))
                syntax_check = subprocess.run(["bash", "-n", str(sh_path)], capture_output=True, text=True, check=False)
                self.assertEqual(syntax_check.returncode, 0, syntax_check.stderr)

                dry_run = subprocess.run(
                    ["bash", str(sh_path), "--dry-run", "--skip-docker"],
                    capture_output=True,
                    text=True,
                    check=False,
                    env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                )
                self.assertEqual(dry_run.returncode, 0, dry_run.stderr)
                self.assertIn("[dry-run]", dry_run.stdout)

                ps1_text = (out_dir / "install.ps1").read_text(encoding="utf-8")
                self.assertIn("[switch]$DryRun", ps1_text)
                self.assertIn("ollama pull", ps1_text)

                mcp_cfg = json.loads((out_dir / "mcp_clients_bundle.json").read_text(encoding="utf-8"))
                self.assertEqual(mcp_cfg["profile"], profile)
                compile((out_dir / "demo_app.py").read_text(encoding="utf-8"), str(out_dir / "demo_app.py"), "exec")

            # OS-specific generation checks (linux-only omits install.ps1; windows-only omits install.sh)
            win_dir = Path(tmp) / "bundle_win"
            buf_w = io.StringIO()
            with patch("sys.stdout", buf_w):
                rc_w = cli_main(["bundle", "--profile", "edge", "--os", "windows", "--out-dir", str(win_dir), "--json"])
            self.assertEqual(rc_w, 0)
            self.assertTrue((win_dir / "install.ps1").is_file())
            self.assertFalse((win_dir / "install.sh").exists())

            mac_dir = Path(tmp) / "bundle_mac"
            buf_m = io.StringIO()
            with patch("sys.stdout", buf_m):
                rc_m = cli_main(["bundle", "--profile", "developer", "--os", "macos", "--out-dir", str(mac_dir), "--json"])
            self.assertEqual(rc_m, 0)
            self.assertTrue((mac_dir / "install.sh").is_file())
            self.assertFalse((mac_dir / "install.ps1").exists())


if __name__ == "__main__":
    unittest.main()
