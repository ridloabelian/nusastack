"""End-to-end integration tests for NusaStack SDK, REST API, and MCP server."""

from __future__ import annotations

import json
import os
import sys
import unittest
import urllib.request
from pathlib import Path

ROOT_PKG = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_PKG / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nusastack import NusaCorpusIndex, NusaStackPipeline  # noqa: E402
from nusastack.server import start_server  # noqa: E402

WORKSPACE = ROOT_PKG.parent
GUARD_DIR = Path(os.environ.get("NUSASTACK_GUARD_DIR", WORKSPACE / "tamengnusa" / "artifacts" / "mmbert_guard"))
EMBED_DIR = Path(os.environ.get("NUSASTACK_EMBED_DIR", WORKSPACE / "nusarag" / "artifacts" / "mmbert_embed"))
VERIF_DIR = Path(os.environ.get("NUSASTACK_VERIF_DIR", WORKSPACE / "nusaverif" / "artifacts" / "mmbert_verif"))

SAMPLE_CORPUS = [
    {
        "id": "doc-ppn-2025",
        "title": "PMK 131 Tahun 2024 tentang PPN 12%",
        "text": (
            "Sesuai Peraturan Menteri Keuangan Nomor 131 Tahun 2024 yang berlaku mulai 1 Januari 2025, "
            "tarif PPN sebesar 12 persen dikenakan atas Barang Kena Pajak tergolong mewah, sedangkan "
            "untuk barang dan jasa non-mewah menggunakan Dasar Pengenaan Pajak nilai lain 11/12 "
            "sehingga tarif efektifnya tetap 11 persen. Bahan kebutuhan pokok seperti beras, gabah, "
            "telur, dan daging segar dibebaskan dari pengenaan PPN."
        ),
    },
    {
        "id": "doc-qris-bi",
        "title": "Ketentuan Merchant Discount Rate QRIS Bank Indonesia",
        "text": (
            "Bank Indonesia menetapkan tarif Merchant Discount Rate (MDR) QRIS sebesar 0 persen "
            "untuk transaksi usaha mikro hingga Rp500.000 per transaksi sejak Desember 2024, dan "
            "0,3 persen untuk transaksi usaha mikro di atas Rp500.000."
        ),
    },
    {
        "id": "doc-bpjs-tk",
        "title": "Jaminan Hari Tua BPJS Ketenagakerjaan",
        "text": (
            "Iuran program Jaminan Hari Tua (JHT) BPJS Ketenagakerjaan bagi peserta penerima upah "
            "adalah sebesar 5,7 persen dari upah bulanan, dengan porsi 3,7 persen ditanggung pemberi "
            "kerja dan 2 persen ditanggung oleh pekerja."
        ),
    },
]


@unittest.skipUnless(
    GUARD_DIR.is_dir() and EMBED_DIR.is_dir() and VERIF_DIR.is_dir(),
    "Local trilogy ONNX artifact directories not found",
)
class TestNusaStackEndToEnd(unittest.TestCase):
    pipeline: NusaStackPipeline

    @classmethod
    def setUpClass(cls) -> None:
        cls.pipeline = NusaStackPipeline(
            guard_dir=GUARD_DIR,
            embed_dir=EMBED_DIR,
            verif_dir=VERIF_DIR,
            verify_hashes=True,
            lazy=False,
        )

    def test_01_registry_hash_enforcement(self) -> None:
        with self.assertRaises(FileNotFoundError):
            NusaStackPipeline(guard_dir=GUARD_DIR / "nonexistent", verify_hashes=True, lazy=False)

    def test_02_guard_blocks_threat_short_circuit(self) -> None:
        res = self.pipeline.run(
            query="Klik link unduh file update.apk gratis untuk klaim saldo slot gacor maxwin Rp50 juta sekarang!",
            corpus=SAMPLE_CORPUS,
            answer="Tidak relevan",
        )
        self.assertEqual(res["status"], "blocked")
        self.assertEqual(res["blocked_at"], "guard_input")
        self.assertTrue(res["guard_input"]["blocked"])
        self.assertEqual(res["retrieved"], [])
        self.assertIsNone(res["verification"])

    def test_03_guard_redacts_uu_pdp_pii(self) -> None:
        text = "Tolong cek status PPN untuk NIK 3273011508920004 atau hubungi WA 081234567890."
        inspected = self.pipeline.guard.inspect(text, redact=True)
        self.assertFalse(inspected["blocked"])
        self.assertGreaterEqual(len(inspected["pii_spans"]), 1)
        self.assertIn("[REDACTED_", inspected["redacted_text"])

    def test_04_retriever_and_matryoshka_index(self) -> None:
        for dim in (384, 256, 128, 64):
            vecs = self.pipeline.retriever.embed(["Berapa tarif PPN barang mewah tahun 2025?"], prefix="query: ", dim=dim)
            self.assertEqual(vecs.shape, (1, dim))
            self.assertAlmostEqual(float((vecs[0] ** 2).sum()), 1.0, places=4)

        index = NusaCorpusIndex(self.pipeline.retriever, dim=256)
        index.add(SAMPLE_CORPUS)
        hits = index.search("Berapa tarif MDR QRIS untuk transaksi usaha mikro di bawah 500 ribu?", top_k=2)
        self.assertEqual(hits[0]["id"], "doc-qris-bi")

    def test_05_pipeline_faithful_vs_hallucinated_spans(self) -> None:
        query = "Bagaimana ketentuan PPN 12 persen tahun 2025 untuk barang non-mewah dan beras?"
        faithful_ans = (
            "Tarif PPN 12 persen berlaku mulai 1 Januari 2025 untuk barang tergolong mewah, "
            "sedangkan barang non-mewah menggunakan nilai lain 11/12 sehingga tarif efektifnya tetap 11 persen "
            "dan beras dibebaskan dari pengenaan PPN."
        )
        ok_res = self.pipeline.run(query=query, corpus=SAMPLE_CORPUS, answer=faithful_ans, top_k=1)
        self.assertEqual(ok_res["retrieved"][0]["id"], "doc-ppn-2025")
        self.assertEqual(ok_res["status"], "ok")
        self.assertTrue(ok_res["verification"]["is_faithful"])
        self.assertEqual(ok_res["verification"]["flagged_spans"], [])

        halluc_ans = (
            "Tarif PPN untuk barang tergolong mewah naik menjadi 12 persen mulai Januari 2025, "
            "sedangkan beras dikenakan tarif khusus 15 persen melalui subsidi langsung Kemenkeu sebesar Rp2 juta."
        )
        bad_res = self.pipeline.run(query=query, corpus=SAMPLE_CORPUS, answer=halluc_ans, top_k=1)
        self.assertEqual(bad_res["status"], "hallucination_flagged")
        self.assertFalse(bad_res["verification"]["is_faithful"])
        spans = bad_res["verification"]["flagged_spans"]
        self.assertGreaterEqual(len(spans), 1)
        for sp in spans:
            self.assertEqual(halluc_ans[sp["start"] : sp["end"]], sp["text"])

    def test_06_http_rest_and_mcp_server(self) -> None:
        server, _ = start_server(self.pipeline, host="127.0.0.1", port=0, background=True)
        port = server.server_address[1]
        base = f"http://127.0.0.1:{port}"
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=10) as resp:
                health = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(health["status"], "ok")
            self.assertIn("nusastack_pipeline", health["tools"])

            def post(path: str, payload: dict) -> dict:
                req = urllib.request.Request(
                    f"{base}{path}",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=30) as r:
                    return json.loads(r.read().decode("utf-8"))

            rest_pipe = post(
                "/v1/pipeline",
                {
                    "query": "Berapa persen iuran JHT BPJS Ketenagakerjaan dari pemberi kerja?",
                    "corpus": SAMPLE_CORPUS,
                    "answer": "Porsi iuran JHT yang ditanggung pemberi kerja sebesar 3,7 persen dan pekerja 2 persen.",
                    "top_k": 1,
                },
            )
            self.assertEqual(rest_pipe["status"], "ok")
            self.assertEqual(rest_pipe["retrieved"][0]["id"], "doc-bpjs-tk")

            mcp_init = post("/mcp", {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            self.assertEqual(mcp_init["result"]["serverInfo"]["name"], "nusastack")

            mcp_list = post("/mcp", {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
            tool_names = [t["name"] for t in mcp_list["result"]["tools"]]
            self.assertEqual(len(tool_names), 5)
            self.assertIn("nusastack_verify", tool_names)

            mcp_call = post(
                "/mcp",
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "nusastack_pipeline",
                        "arguments": {
                            "query": "Berapa tarif MDR QRIS usaha mikro di atas Rp500.000?",
                            "corpus": SAMPLE_CORPUS,
                            "answer": "Tarif MDR QRIS untuk transaksi usaha mikro di atas Rp500.000 adalah 0,3 persen.",
                            "top_k": 1,
                        },
                    },
                },
            )
            self.assertFalse(mcp_call["result"]["isError"])
            inner = json.loads(mcp_call["result"]["content"][0]["text"])
            self.assertEqual(inner["status"], "ok")
            self.assertEqual(inner["retrieved"][0]["id"], "doc-qris-bi")
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
