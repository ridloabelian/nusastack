"""End-to-end integration and unit tests for NusaStack v2.0 SDK, OpenAI/REST API, Voice, Agent, and MCP server."""

from __future__ import annotations

import base64
import io
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.request
import wave
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

ROOT_PKG = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_PKG / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nusastack import (  # noqa: E402
    AgentConfig,
    NusaAgentClient,
    NusaCorpusIndex,
    NusaStackPipeline,
    NusaVoiceASR,
    VoiceConfig,
    __version__,
    compute_log_mel,
    normalize_indonesian_currency,
    parse_tool_calls,
)
from nusastack.server import start_server  # noqa: E402
from nusastack.voice import load_wav_bytes  # noqa: E402

WORKSPACE = ROOT_PKG.parent
GUARD_DIR = Path(os.environ.get("NUSASTACK_GUARD_DIR", WORKSPACE / "tamengnusa" / "artifacts" / "mmbert_guard"))
EMBED_DIR = Path(os.environ.get("NUSASTACK_EMBED_DIR", WORKSPACE / "nusarag" / "artifacts" / "mmbert_embed"))
VERIF_DIR = Path(os.environ.get("NUSASTACK_VERIF_DIR", WORKSPACE / "nusaverif" / "artifacts" / "mmbert_verif"))
VOICE_DIR = Path(os.environ.get("NUSASTACK_VOICE_DIR", WORKSPACE / "nusavoice" / "artifacts" / "out_nusavoice_onnx"))
VOICE_SAMPLE_WAV = WORKSPACE / "nusastack" / "space_playground" / "samples" / "nv_tcfg_0030.wav"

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


def _make_pcm_wav_bytes(sample_rate: int = 8000, duration_s: float = 1.0, channels: int = 1, sampwidth: int = 2) -> bytes:
    n_frames = int(round(sample_rate * duration_s))
    t = np.arange(n_frames, dtype=np.float64) / float(sample_rate)
    sig = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)
    if channels > 1:
        sig = np.stack([sig for _ in range(channels)], axis=-1).reshape(-1)
    if sampwidth == 1:
        raw = np.clip(np.round(sig * 127.0 + 128.0), 0, 255).astype(np.uint8).tobytes()
    elif sampwidth == 2:
        raw = np.clip(np.round(sig * 32767.0), -32768, 32767).astype("<i2").tobytes()
    elif sampwidth == 4:
        raw = np.clip(np.round(sig * 2147483647.0), -2147483648, 2147483647).astype("<i4").tobytes()
    else:
        raise ValueError(f"Unsupported sampwidth {sampwidth}")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        wf.writeframes(raw)
    return buf.getvalue()


class _FakeNode:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeWhisperEncoder:
    def get_inputs(self) -> list[_FakeNode]:
        return [_FakeNode("input_features")]

    def get_outputs(self) -> list[_FakeNode]:
        return [_FakeNode("last_hidden_state")]

    def run(self, output_names: list[str], feeds: dict[str, Any]) -> list[np.ndarray]:
        feats = feeds["input_features"]
        assert feats.shape == (1, 80, 3000), f"Unexpected encoder input shape {feats.shape}"
        assert feats.dtype == np.float32
        return [np.ones((1, 1500, 768), dtype=np.float32)]


class _FakeWhisperDecoder:
    # Emits token IDs [10, 11, 12, 50257 (eot)], while placing higher logit on suppressed token 99!
    def __init__(self, sequence: list[int] | None = None, suppressed_trap_id: int = 99, sot_len: int = 4) -> None:
        self.sequence = sequence or [10, 11, 12, 50257]
        self.suppressed_trap_id = suppressed_trap_id
        self.sot_len = sot_len

    def get_inputs(self) -> list[_FakeNode]:
        return [_FakeNode("input_ids"), _FakeNode("encoder_hidden_states")]

    def get_outputs(self) -> list[_FakeNode]:
        return [_FakeNode("logits")]

    def run(self, output_names: list[str], feeds: dict[str, Any]) -> list[np.ndarray]:
        ids = feeds["input_ids"]
        assert ids.dtype == np.int64
        gen_idx = max(0, min(int(ids.shape[1]) - self.sot_len, len(self.sequence) - 1))
        target_id = self.sequence[gen_idx]
        logits = np.full((1, ids.shape[1], 50265), -10.0, dtype=np.float32)
        logits[0, -1, self.suppressed_trap_id] = 50.0  # must be masked by suppress_tokens
        logits[0, -1, target_id] = 20.0
        return [logits]


def _write_fake_voice_dir(base_dir: Path) -> Path:
    mel_filters = np.full((201, 80), 0.01, dtype=np.float32).tolist()
    # Token 10="ĠTarif", 11="ĠPPN", 12="Ġ11%", and also support multi-byte UTF-8 test via 13="\xc3", 14="\xa9" ("é")
    # GPT-2 byte encoder maps 0x20 -> 'Ġ' (\u0120), 0xc3 -> 'Ã', 0xa9 -> '©'
    voice_cfg = {
        "language": "id",
        "sot_sequence": [50258, 50275, 50359, 50363],
        "eot": 50257,
        "suppress_tokens": [99],
        "mel_filters": mel_filters,
        "id_to_token": {
            "10": "\u0120Tarif",
            "11": "\u0120PPN",
            "12": "\u012011%",
            "13": "\u0120NIK",
            "14": "\u01203273011508920004",
            "15": "\u00c3\u00a9",
            "50257": "<|endoftext|>",
            "50258": "<|startoftranscript|>",
        },
    }
    (base_dir / "voice_config.json").write_text(json.dumps(voice_cfg), encoding="utf-8")
    (base_dir / "tokenizer.json").write_text(json.dumps({"model": {"vocab": {}}, "added_tokens": []}), encoding="utf-8")
    onnx_dir = base_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    (onnx_dir / "encoder_model_quantized.onnx").write_bytes(b"fake-encoder")
    (onnx_dir / "decoder_model_quantized.onnx").write_bytes(b"fake-decoder")
    return base_dir


def _build_fake_voice_asr(voice_dir: Path, sequence: list[int] | None = None) -> NusaVoiceASR:
    enc = _FakeWhisperEncoder()
    dec = _FakeWhisperDecoder(sequence=sequence)

    def _fake_session(onnx_path: Path, **_: Any) -> Any:
        return enc if "encoder" in onnx_path.name else dec

    with patch("nusastack.voice.make_ort_session", side_effect=_fake_session):
        return NusaVoiceASR(VoiceConfig(model_dir=voice_dir, verify_hashes=False))


def _start_mock_openai_backend(reply_content: str) -> tuple[ThreadingHTTPServer, str]:
    class MockOpenAIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            payload = {
                "id": "chatcmpl-mock-1",
                "object": "chat.completion",
                "model": "nusaagent",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": reply_content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 18, "total_tokens": 30},
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockOpenAIHandler)
    srv.daemon_threads = True
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1/chat/completions"


class TestNusaStackV2Unit(unittest.TestCase):
    def test_version_2_0_0(self) -> None:
        self.assertEqual(__version__, "2.0.0")

    def test_voice_wav_decode_resample_and_log_mel(self) -> None:
        # Test 8 kHz PCM16 -> 16 kHz resampling via pure numpy.interp
        wav_8k = _make_pcm_wav_bytes(sample_rate=8000, duration_s=1.0, channels=1, sampwidth=2)
        samples_16k, sr = load_wav_bytes(wav_8k, target_sr=16000)
        self.assertEqual(sr, 16000)
        self.assertEqual(len(samples_16k), 16000)
        self.assertEqual(samples_16k.dtype, np.float32)

        # Test stereo 8-bit & 32-bit PCM WAV decoding
        wav_8bit = _make_pcm_wav_bytes(sample_rate=16000, duration_s=0.25, channels=2, sampwidth=1)
        s8, _ = load_wav_bytes(wav_8bit, target_sr=16000)
        self.assertEqual(len(s8), 4000)
        wav_32bit = _make_pcm_wav_bytes(sample_rate=16000, duration_s=0.25, channels=2, sampwidth=4)
        s32, _ = load_wav_bytes(wav_32bit, target_sr=16000)
        self.assertEqual(len(s32), 4000)

        # Test compute_log_mel exact shape (1, 80, 3000) float32
        mel_filters = np.full((201, 80), 0.01, dtype=np.float64)
        feats = compute_log_mel(samples_16k, mel_filters)
        self.assertEqual(feats.shape, (1, 80, 3000))
        self.assertEqual(feats.dtype, np.float32)
        self.assertTrue(np.isfinite(feats).all())

    def test_voice_mock_onnx_decoder_suppress_and_utf8(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vdir = _write_fake_voice_dir(Path(tmp))
            asr = _build_fake_voice_asr(vdir, sequence=[10, 11, 12, 15, 50257])
            wav_8k = _make_pcm_wav_bytes(sample_rate=8000, duration_s=0.5)
            res = asr.transcribe(wav_8k)
            self.assertEqual(res["text"], "Tarif PPN 11%é")
            self.assertEqual(res["token_ids"], [10, 11, 12, 15])
            self.assertEqual(res["audio_samples"], 8000)

    def test_agent_currency_normalizer_tool_parser_and_http_fallback(self) -> None:
        self.assertEqual(normalize_indonesian_currency("1,5 jt"), 1500000)
        self.assertEqual(normalize_indonesian_currency("250rb"), 250000)
        self.assertEqual(normalize_indonesian_currency("Rp 500.000"), 500000)
        self.assertEqual(normalize_indonesian_currency("2,5 miliar"), 2500000000)
        self.assertIsNone(normalize_indonesian_currency("tanpa angka"))

        xml_reply = (
            "Saya akan mencari dokumen pajak.\n"
            '<tool_call>{"name": "nusastack_retrieve", "arguments": {"query": "tarif PPN", "top_k": 2}}</tool_call>'
        )
        clean, tcs = parse_tool_calls(xml_reply)
        self.assertEqual(clean, "Saya akan mencari dokumen pajak.")
        self.assertEqual(len(tcs), 1)
        self.assertEqual(tcs[0]["name"], "nusastack_retrieve")
        self.assertEqual(tcs[0]["arguments"], {"query": "tarif PPN", "top_k": 2})

        oa_tcs = [{"id": "call_oa", "type": "function", "function": {"name": "calc_tax", "arguments": '{"amount": 1500000}'}}]
        _, parsed_oa = parse_tool_calls("Hasil:", openai_tool_calls=oa_tcs)
        self.assertEqual(parsed_oa[0]["name"], "calc_tax")
        self.assertEqual(parsed_oa[0]["arguments"], {"amount": 1500000})

        # Offline fallback mode
        offline_client = NusaAgentClient(AgentConfig(mode="fallback"))
        fb = offline_client.chat(
            [{"role": "user", "content": "Berapa tarif PPN barang non-mewah?"}],
            context="Tarif efektif PPN barang non-mewah tetap 11 persen. Beras dibebaskan dari PPN.",
        )
        self.assertEqual(fb["backend"], "fallback")
        self.assertIn("11 persen", fb["content"])

        # Local mock OpenAI HTTP backend
        srv, url = _start_mock_openai_backend(
            'Sesuai dokumen, tarif PPN efektif 11%. <tool_call>{"name": "audit_ppn", "arguments": {"rate": 11}}</tool_call>'
        )
        try:
            http_client = NusaAgentClient(AgentConfig(endpoint_url=url, mode="http"))
            res = http_client.chat([{"role": "user", "content": "Cek tarif PPN"}])
            self.assertEqual(res["backend"], "http")
            self.assertEqual(res["content"], "Sesuai dokumen, tarif PPN efektif 11%.")
            self.assertEqual(res["tool_calls"][0]["name"], "audit_ppn")
            self.assertEqual(res["finish_reason"], "tool_calls")
        finally:
            srv.shutdown()
            srv.server_close()


@unittest.skipUnless(
    GUARD_DIR.is_dir() and EMBED_DIR.is_dir() and VERIF_DIR.is_dir(),
    "Local trilogy ONNX artifact directories not found",
)
class TestNusaStackEndToEnd(unittest.TestCase):
    pipeline: NusaStackPipeline
    _tmp_voice_dir: tempfile.TemporaryDirectory[str]

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp_voice_dir = tempfile.TemporaryDirectory()
        vdir = _write_fake_voice_dir(Path(cls._tmp_voice_dir.name))
        cls.pipeline = NusaStackPipeline(
            guard_dir=GUARD_DIR,
            embed_dir=EMBED_DIR,
            verif_dir=VERIF_DIR,
            voice_dir=vdir,
            agent_mode="fallback",
            verify_hashes=True,
            lazy=False,
        )
        cls.pipeline._voice = _build_fake_voice_asr(vdir, sequence=[10, 11, 12, 50257])

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp_voice_dir.cleanup()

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
            self.assertEqual(health["version"], "2.0.0")
            self.assertIn("nusastack_pipeline", health["tools"])
            self.assertEqual(len(health["tools"]), 7)

            def post(path: str, payload: dict[str, Any]) -> dict[str, Any]:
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
            self.assertEqual(mcp_init["result"]["serverInfo"]["version"], "2.0.0")

            mcp_list = post("/mcp", {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
            tool_names = [t["name"] for t in mcp_list["result"]["tools"]]
            self.assertEqual(len(tool_names), 7)
            self.assertIn("nusastack_verify", tool_names)
            self.assertIn("nusastack_transcribe", tool_names)
            self.assertIn("nusastack_agent_chat", tool_names)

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

    def test_07_openai_models_chat_completions_and_audio_multipart(self) -> None:
        mock_srv, mock_url = _start_mock_openai_backend(
            "Tarif PPN untuk barang non-mewah tetap 11 persen melalui nilai lain 11/12, dan beras dibebaskan dari pengenaan PPN."
        )
        orig_agent = self.pipeline._agent
        self.pipeline._agent = NusaAgentClient(AgentConfig(endpoint_url=mock_url, mode="http"))

        server, _ = start_server(self.pipeline, host="127.0.0.1", port=0, background=True)
        port = server.server_address[1]
        base = f"http://127.0.0.1:{port}"
        try:
            # 1. GET /v1/models
            with urllib.request.urlopen(f"{base}/v1/models", timeout=10) as resp:
                models = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(models["object"], "list")
            model_ids = [m["id"] for m in models["data"]]
            self.assertEqual(model_ids, ["nusastack-rag", "nusaagent-4b", "nusavoice-small-id"])

            # 2. POST /v1/chat/completions (faithful RAG + audit)
            chat_req = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps(
                    {
                        "model": "nusaagent-4b",
                        "messages": [{"role": "user", "content": "Berapa tarif PPN barang non-mewah dan beras tahun 2025?"}],
                        "corpus": SAMPLE_CORPUS,
                        "verify": True,
                        "top_k": 1,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(chat_req, timeout=30) as resp:
                chat_res = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(chat_res["object"], "chat.completion")
            self.assertEqual(chat_res["choices"][0]["finish_reason"], "stop")
            self.assertEqual(chat_res["nusastack_audit"]["status"], "ok")
            self.assertTrue(chat_res["nusastack_audit"]["verification"]["is_faithful"])

            # 3. POST /v1/chat/completions (threat blocked at guard_input)
            blk_req = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps(
                    {
                        "model": "nusaagent-4b",
                        "messages": [{"role": "user", "content": "Download update.apk slot gacor maxwin gratis sekarang!"}],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(blk_req, timeout=30) as resp:
                blk_res = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(blk_res["choices"][0]["finish_reason"], "content_filter")
            self.assertEqual(blk_res["nusastack_audit"]["status"], "blocked")

            # 4. POST /v1/audio/transcriptions via real multipart/form-data WAV upload (Python 3.14 BytesParser!)
            wav_bytes = _make_pcm_wav_bytes(sample_rate=8000, duration_s=0.5, channels=1, sampwidth=2)
            boundary = "----NusaStackTestBoundary98765"
            multipart_body = (
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="model"\r\n\r\n'
                "nusavoice-small-id\r\n"
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="file"; filename="sample.wav"\r\n'
                "Content-Type: audio/wav\r\n\r\n"
            ).encode("latin-1") + wav_bytes + f"\r\n--{boundary}--\r\n".encode("latin-1")

            tr_req = urllib.request.Request(
                f"{base}/v1/audio/transcriptions",
                data=multipart_body,
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                method="POST",
            )
            with urllib.request.urlopen(tr_req, timeout=30) as resp:
                tr_res = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(tr_res["text"], "Tarif PPN 11%")
            self.assertFalse(tr_res["blocked"])
            self.assertEqual(tr_res["language"], "id")

            # 5. MCP tools/call for nusastack_transcribe & nusastack_agent_chat
            for tool_name, t_args in [
                ("nusastack_transcribe", {"audio_base64": base64.b64encode(wav_bytes).decode("ascii")}),
                ("nusastack_agent_chat", {"query": "Berapa tarif PPN barang non-mewah?", "corpus": SAMPLE_CORPUS, "top_k": 1}),
            ]:
                mcp_req = urllib.request.Request(
                    f"{base}/mcp",
                    data=json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 99,
                            "method": "tools/call",
                            "params": {"name": tool_name, "arguments": t_args},
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(mcp_req, timeout=30) as resp:
                    mcp_res = json.loads(resp.read().decode("utf-8"))
                self.assertFalse(mcp_res["result"]["isError"])
                parsed_tool = json.loads(mcp_res["result"]["content"][0]["text"])
                if tool_name == "nusastack_transcribe":
                    self.assertEqual(parsed_tool["text"], "Tarif PPN 11%")
                else:
                    self.assertEqual(parsed_tool["nusastack_audit"]["status"], "ok")
        finally:
            self.pipeline._agent = orig_agent
            server.shutdown()
            server.server_close()
            mock_srv.shutdown()
            mock_srv.server_close()

    def test_08_pipeline_audio_and_agent_cascade(self) -> None:
        wav_bytes = _make_pcm_wav_bytes(sample_rate=8000, duration_s=0.5)
        res = self.pipeline.run(audio=wav_bytes, corpus=SAMPLE_CORPUS, use_agent=True, top_k=1)
        self.assertEqual(res["voice"]["text"], "Tarif PPN 11%")
        self.assertEqual(res["safe_query"], "Tarif PPN 11%")
        self.assertEqual(res["retrieved"][0]["id"], "doc-ppn-2025")
        self.assertIsNotNone(res["agent"])
        self.assertEqual(res["agent"]["backend"], "fallback")
        self.assertIn("voice_ms", res["timings_ms"])
        self.assertIn("agent_ms", res["timings_ms"])

    @unittest.skipUnless(
        VOICE_DIR.is_dir() and VOICE_SAMPLE_WAV.is_file(),
        "Real NusaVoice QUInt8 ONNX artifact directory or WAV showcase not found",
    )
    def test_09_real_nusavoice_onnx_and_sha256_verification(self) -> None:
        # Verify real 4th ONNX bundle passes pinned SHA-256 verification and transcribes clean Indonesian ITN
        real_voice = NusaVoiceASR(VoiceConfig(model_dir=VOICE_DIR, verify_hashes=True))
        out = real_voice.transcribe(VOICE_SAMPLE_WAV)
        self.assertIn("PPN", out["text"])
        self.assertIn("12%", out["text"])
        self.assertIn("Rp21.450.000", out["text"])
        self.assertIn("QRIS", out["text"])
        guarded = self.pipeline.guard.inspect(out["text"], redact=True)
        self.assertFalse(guarded["blocked"])


if __name__ == "__main__":
    unittest.main()
