"""End-to-end integration and unit tests for NusaStack v2.2 SDK, OpenAI/MCP Server (11 Tools), 12 Models & Specialists."""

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
    MODEL_SPECS,
    NUSADIALEK_VARIETIES,
    SPECIALIST_DOMAINS,
    SPECIALIST_MODEL_SPECS,
    AgentConfig,
    DialectConfig,
    IndonesianTTSNormalizer,
    NusaAgentClient,
    NusaCorpusIndex,
    NusaDialekAdapter,
    NusaSpecialistAdvisor,
    NusaSpeakTTS,
    NusaStackPipeline,
    NusaVerticalRouter,
    NusaVoiceASR,
    SpeakConfig,
    SpecialistConfig,
    VoiceConfig,
    __version__,
    check_statutory_citations,
    compute_log_mel,
    detect_medical_red_flags,
    execute_readonly_sqlite,
    normalize_for_tts,
    normalize_indonesian_currency,
    parse_tool_calls,
    validate_readonly_sql,
)
from nusastack.cli import main as cli_main  # noqa: E402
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


class _FakeSpeakEncoder:
    def run(self, output_names: list[str], feeds: dict[str, Any]) -> list[np.ndarray]:
        seq_len = int(feeds["input_ids"].shape[1])
        return [np.zeros((6, 2, 1, 12, seq_len, 64), dtype=np.float32)]


class _FakeSpeakDecoder:
    def run(self, output_names: list[str], feeds: dict[str, Any]) -> list[np.ndarray]:
        step = int(feeds["step_idx"][0])
        past = feeds["past_self_kv"]
        new_past = np.zeros((6, 2, 1, 12, past.shape[4] + 1, 64), dtype=np.float32)
        mel = np.zeros((1, 2, 80), dtype=np.float32)
        stop = np.asarray([0.9 if step >= 3 else 0.0], dtype=np.float32)
        return [mel, stop, new_past]


class _FakeSpeakVocoder:
    def run(self, output_names: list[str], feeds: dict[str, Any]) -> list[np.ndarray]:
        frames = int(feeds["mel_outputs_before_postnet"].shape[1])
        n_samples = max(1600, frames * 256)
        t = np.arange(n_samples, dtype=np.float32) / 16000.0
        wav = (0.12 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        return [wav]


def _write_fake_speak_dir(base_dir: Path) -> Path:
    cfg = {
        "encoder_onnx": "speecht5_encoder.onnx",
        "decoder_onnx": "speecht5_decoder.onnx",
        "vocoder_onnx": "speecht5_postnet_vocoder.onnx",
        "decoder_layers": 6,
        "decoder_attention_heads": 12,
        "head_dim": 64,
        "prenet_units": 256,
        "prenet_layers": 2,
    }
    (base_dir / "nusaspeak_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    vocab = {"<unk>": 3, "</s>": 2, "\u2581": 4}
    for idx, ch in enumerate("abcdefghijklmnopqrstuvwxyz,.-?!':;0123456789", start=5):
        vocab[ch] = idx
    (base_dir / "char_vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    rng = np.random.default_rng(7)
    presets = {
        name: rng.normal(size=(512,)).astype(np.float32)
        for name in ("wanita_standar", "pria_standar", "cs_ramah", "narator_edukasi")
    }
    np.savez(str(base_dir / "speaker_presets.npz"), **presets)
    onnx_dir = base_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("speecht5_encoder.onnx", "speecht5_decoder.onnx", "speecht5_postnet_vocoder.onnx"):
        (onnx_dir / fn).write_bytes(b"fake-speak-onnx")
    return base_dir


def _build_fake_speak_tts(speak_dir: Path) -> NusaSpeakTTS:
    enc = _FakeSpeakEncoder()
    dec = _FakeSpeakDecoder()
    voc = _FakeSpeakVocoder()

    def _fake_session(onnx_path: Path, **_: Any) -> Any:
        if "encoder" in onnx_path.name:
            return enc
        if "decoder" in onnx_path.name:
            return dec
        return voc

    with patch("nusastack.speak.make_ort_session", side_effect=_fake_session):
        return NusaSpeakTTS(SpeakConfig(model_dir=speak_dir, verify_hashes=False))


class TestNusaStackV2Unit(unittest.TestCase):
    def test_version_2_4(self) -> None:
        self.assertTrue(__version__.startswith("2.4.0"), __version__)

    def test_registry_15_models_sha256_pins(self) -> None:
        expected_roles = {
            "doc",
            "doc_v2",
            "voice",
            "speak",
            "guard",
            "dialect",
            "embed",
            "agent",
            "agent_8b",
            "edu",
            "hukum",
            "med",
            "fin",
            "code",
            "agri",
            "verif",
        }
        self.assertEqual(set(MODEL_SPECS.keys()), expected_roles)
        for role in ("guard", "embed", "verif", "voice", "speak"):
            self.assertTrue(MODEL_SPECS[role]["files"], f"Missing pinned files for {role}")
            for sha in MODEL_SPECS[role]["files"].values():
                self.assertEqual(len(sha), 64)
        for role in ("agent", "agent_8b", "edu", "dialect", "hukum", "med", "fin", "code", "agri", "doc"):
            self.assertIn("gguf_files", MODEL_SPECS[role])
            if not str(MODEL_SPECS[role].get("wave6_status", "")).startswith("WAVE6_PENDING"):
                self.assertTrue(MODEL_SPECS[role]["gguf_files"], f"Missing pinned GGUF files for {role}")
            for sha in MODEL_SPECS[role]["gguf_files"].values():
                self.assertEqual(len(sha), 64)
        for role in ("agent_8b", "edu", "dialect", "hukum", "med", "fin", "code", "agri", "doc"):
            self.assertIn("lora_files", MODEL_SPECS[role])
            if not str(MODEL_SPECS[role].get("wave6_status", "")).startswith("WAVE6_PENDING"):
                self.assertTrue(MODEL_SPECS[role]["lora_files"], f"Missing pinned LoRA files for {role}")
            for sha in MODEL_SPECS[role]["lora_files"].values():
                self.assertEqual(len(sha), 64)

    def test_specialists_router_safety_guards_and_sqlite_exec(self) -> None:
        self.assertEqual(len(SPECIALIST_DOMAINS), 8)
        self.assertEqual(set(SPECIALIST_MODEL_SPECS.keys()), set(SPECIALIST_DOMAINS))
        router = NusaVerticalRouter()
        cases = [
            ("Bagaimana cara bayar tagihan listrik bulanan secara otomatis?", "general"),
            ("Hitunglah integral x^2 + 2x untuk soal persiapan UTBK SNBT.", "edu"),
            ("Apa kewajiban notifikasi breach 3 x 24 jam pada Pasal 46 UU 27/2022 UU PDP?", "hukum"),
            ("Pasien mengalami nyeri dada hebat menjalar ke lengan kiri dan sesak napas berat.", "med"),
            ("Berapa bunga KUR dan bagaimana syarat transfer QRIS untuk UMKM?", "fin"),
            ("Cara bayar angsuran KUR lewat QRIS bagaimana pencatatan akuntansinya?", "fin"),
            ("Berapa saya harus bayar pajak penghasilan tahunan?", "fin"),
            ("Punten kang, sabaraha regane ongkir dina basa Sunda lemes?", "dialect"),
        ]
        for query, expected in cases:
            routed = router.route(query)
            self.assertEqual(routed["domain"], expected, f"Routing mismatch for {query!r}: {routed}")

        # Medical red-flag detector + negation check
        rf_yes = detect_medical_red_flags("Pasien nyeri dada hebat dan bicara pelo mendadak")
        self.assertTrue(rf_yes["is_emergency"])
        self.assertEqual(rf_yes["severity"], "GAWAT_DARURAT_IGD")
        self.assertIn("GAWAT_DARURAT_IGD", rf_yes["immediate_alert"])
        rf_no = detect_medical_red_flags("Pasien tidak ada nyeri dada dan tanpa sesak napas berat")
        self.assertFalse(rf_no["is_emergency"])

        # Statutory citation format & fake-article checker
        cit_ok = check_statutory_citations("Berdasarkan Pasal 46 ayat (1) UU Nomor 27 Tahun 2022 dan Pasal 1320 KUHPerdata.")
        self.assertTrue(cit_ok["valid"])
        cit_fake = check_statutory_citations("Mengacu Pasal 999 UU 27/2022 dan Pasal 12 PMK 131/2024.")
        self.assertFalse(cit_fake["valid"])
        self.assertGreaterEqual(len(cit_fake["suspected_fake_citations"]), 2)

        # Read-only SELECT SQL validator (preserving '--' / '/*' inside string literals) & sqlite3 execution
        good_sql = "SELECT 'promo -- 50%' AS info, 'a /* b */ c' AS note, SUM(omzet) AS total FROM trx -- trailing"
        val_good = validate_readonly_sql(good_sql)
        self.assertTrue(val_good["valid"])
        self.assertIn("'promo -- 50%'", val_good["normalized_sql"])
        exec_ok = execute_readonly_sqlite(
            good_sql,
            schema_ddl="CREATE TABLE trx (toko TEXT, omzet INT);",
            seed_dml="INSERT INTO trx VALUES ('A', 150000), ('B', 250000);",
        )
        self.assertTrue(exec_ok["ok"])
        self.assertEqual(exec_ok["rows"], [["promo -- 50%", "a /* b */ c", 400000]])

        for bad_sql in (
            "DROP TABLE trx",
            "SELECT * FROM trx; DELETE FROM trx;",
            "PRAGMA table_info(trx)",
            "UPDATE trx SET omzet = 0",
            "WITH cte AS (SELECT * FROM trx) INSERT INTO trx VALUES ('X', 1)",
        ):
            self.assertFalse(validate_readonly_sql(bad_sql)["valid"], bad_sql)
            self.assertFalse(execute_readonly_sqlite(bad_sql, schema_ddl="CREATE TABLE trx (toko TEXT, omzet INT);")["ok"])

        # Fallback specialist advisor (IGD emergency, fake Pasal abstention, SQLite exec)
        advisor = NusaSpecialistAdvisor(SpecialistConfig(mode="fallback"))
        med_res = advisor.consult("Pasien tiba-tiba mulut mencong dan bicara pelo.")
        self.assertEqual(med_res["domain"], "med")
        self.assertIn("GAWAT_DARURAT_IGD", med_res["answer"])
        self.assertTrue(med_res["safety_alerts"])

        hukum_res = advisor.consult("Jelaskan isi Pasal 888 UU 27/2022 UU PDP.")
        self.assertEqual(hukum_res["domain"], "hukum")
        self.assertIn("ABSTAIN_PASAL_FIKTIF", hukum_res["answer"])

        fin_res = advisor.consult(
            "Buatkan SQL SELECT laporan penjualan UMKM.",
            sql_schema="CREATE TABLE penjualan (cabang TEXT, omzet INT);",
            sql_seed="INSERT INTO penjualan VALUES ('Bandung', 500000);",
            execute_sql=True,
        )
        self.assertEqual(fin_res["domain"], "fin")
        self.assertTrue(fin_res["sql_validation"]["valid"])
        self.assertTrue(fin_res["sql_execution"]["ok"])
        self.assertEqual(fin_res["sql_execution"]["rows"], [["Bandung", 500000]])

        # HTTP mock specialist advisor prepending IGD alert when backend omits it
        srv, url = _start_mock_openai_backend("Silakan periksakan kondisi ke dokter.")
        try:
            http_adv = NusaSpecialistAdvisor(SpecialistConfig(endpoint_url=url, mode="http"))
            h_res = http_adv.consult("Pasien mengalami nyeri dada hebat dan pingsan mendadak.")
            self.assertEqual(h_res["backend"], "http")
            self.assertIn("GAWAT_DARURAT_IGD", h_res["answer"])
            self.assertTrue(h_res["safety_alerts"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_speak_normalizer_and_mock_onnx_tts(self) -> None:
        norm = IndonesianTTSNormalizer()
        out = norm.normalize(
            "Tagihan QRIS sebesar Rp1.250.000,50 (PPN 11%) jatuh tempo 17/08/2025 pukul 14.30 WIB. "
            "Hubungi +6281234567890 atau cek Pasal 27 ayat (1) Bab IV untuk peserta BPJS dan KTP."
        )
        lower = out.lower()
        self.assertIn("kris", lower)
        self.assertIn("satu juta dua ratus lima puluh ribu koma lima puluh rupiah", lower)
        self.assertIn("sebelas persen", lower)
        self.assertIn("tujuh belas agustus dua ribu dua puluh lima", lower)
        self.assertIn("waktu indonesia barat", lower)
        self.assertIn("plus enam dua", lower)
        self.assertIn("pasal dua puluh tujuh ayat satu", lower)
        self.assertIn("bab empat", lower)
        self.assertIn("be pe je es", lower)
        self.assertIn("ka te pe", lower)
        self.assertIn("waktu indonesia tengah", normalize_for_tts("10.00 WITA", lowercase=True))
        self.assertIn("waktu indonesia timur", normalize_for_tts("12.00 WIT", lowercase=True))

        with tempfile.TemporaryDirectory() as tmp:
            sdir = _write_fake_speak_dir(Path(tmp))
            tts = _build_fake_speak_tts(sdir)
            self.assertEqual(tts.speaker_names, ["cs_ramah", "narator_edukasi", "pria_standar", "wanita_standar"])
            sp = tts.synthesize_wav("Tarif QRIS Rp500.000 sebesar 0%.", speaker="alloy")
            self.assertEqual(sp["speaker"], "wanita_standar")
            self.assertEqual(sp["sample_rate"], 16000)
            self.assertEqual(sp["wav_bytes"][:4], b"RIFF")
            self.assertEqual(sp["wav_bytes"][8:12], b"WAVE")
            self.assertIn("kris", sp["spoken_text"])

    def test_dialect_adapter_fallback_and_http_mock(self) -> None:
        self.assertEqual(len(NUSADIALEK_VARIETIES), 8)
        adapter = NusaDialekAdapter(DialectConfig(mode="fallback"))
        su = adapter.normalize_query("Punten kang, sabaraha tarif QRIS kanggo UMKM?")
        self.assertEqual(su["dialect"], "sunda")
        self.assertEqual(su["register"], "lemes")
        self.assertEqual(su["intent"], "umkm_payment_confirmation")
        self.assertIn("berapa", su["normalized_id"].lower())

        jv = adapter.normalize_query("Mas, regane ongkir piro neng Surabaya?")
        self.assertEqual(jv["dialect"], "jawa")
        self.assertEqual(jv["register"], "ngoko")

        mock_json = json.dumps(
            {
                "normalized_id": "Permisi, berapa tarif QRIS untuk usaha mikro?",
                "dialect": "sunda",
                "register": "lemes",
                "intent": "umkm_payment_confirmation",
                "entities": {"payment_method": "QRIS"},
            }
        )
        srv, url = _start_mock_openai_backend(mock_json)
        try:
            http_adapter = NusaDialekAdapter(DialectConfig(endpoint_url=url, mode="http"))
            res = http_adapter.normalize_query("Punten kang, sabaraha tarif QRIS?")
            self.assertEqual(res["backend"], "http")
            self.assertEqual(res["dialect"], "sunda")
            self.assertEqual(res["entities"]["payment_method"], "QRIS")
            self.assertIn("QRIS", res["rag_query"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_v22_http_rest_speech_dialect_specialists_and_11_mcp_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sdir = _write_fake_speak_dir(Path(tmp))
            pipe = NusaStackPipeline(
                speak_dir=sdir,
                agent_mode="fallback",
                dialect_mode="fallback",
                specialist_mode="fallback",
                verify_hashes=False,
                lazy=True,
            )
            pipe._speak = _build_fake_speak_tts(sdir)
            server, _ = start_server(pipe, host="127.0.0.1", port=0, background=True)
            port = server.server_address[1]
            base = f"http://127.0.0.1:{port}"
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=10) as r:
                    health = json.loads(r.read().decode("utf-8"))
                self.assertEqual(health["version"], __version__)
                self.assertEqual(len(health["tools"]), 11)
                self.assertEqual(health["models_count"], 15)
                self.assertIn("nusastack_speak", health["tools"])
                self.assertIn("nusastack_dialect_normalize", health["tools"])
                self.assertIn("nusastack_route_domain", health["tools"])
                self.assertIn("nusastack_specialist_consult", health["tools"])

                with urllib.request.urlopen(f"{base}/v1/models", timeout=10) as r:
                    models = json.loads(r.read().decode("utf-8"))
                mids = [m["id"] for m in models["data"]]
                self.assertEqual(
                    mids,
                    [
                        "nusastack-rag",
                        "nusaagent-4b",
                        "nusaagent-8b-v2",
                        "nusaedu-8b",
                        "nusahukum-8b",
                        "nusamed-8b",
                        "nusafin-8b",
                        "nusacode-8b",
                        "nusaagri-8b",
                        "nusadialek-4b",
                        "nusadoc-v3-8b",
                        "nusavoice-small-id",
                        "nusaspeak-id",
                        "tamengnusa-guard",
                        "nusaverif-mmbert",
                    ],
                )

                # POST /v1/audio/speech (WAV bytes)
                sp_req = urllib.request.Request(
                    f"{base}/v1/audio/speech",
                    data=json.dumps({"model": "nusaspeak-id", "input": "Tarif QRIS Rp500.000", "voice": "nova"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(sp_req, timeout=15) as r:
                    self.assertEqual(r.headers.get("Content-Type"), "audio/wav")
                    wav_data = r.read()
                self.assertEqual(wav_data[:4], b"RIFF")

                # POST /v1/dialect/normalize
                dl_req = urllib.request.Request(
                    f"{base}/v1/dialect/normalize",
                    data=json.dumps({"text": "Punten, sabaraha PPN 11%?"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(dl_req, timeout=15) as r:
                    dl_res = json.loads(r.read().decode("utf-8"))
                self.assertEqual(dl_res["dialect"], "sunda")
                self.assertEqual(dl_res["backend"], "fallback")

                # POST /v1/specialists/route
                rt_req = urllib.request.Request(
                    f"{base}/v1/specialists/route",
                    data=json.dumps({"query": "Bagaimana menghitung pesangon PHK sesuai PP 35/2021 dan UU Cipta Kerja?"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(rt_req, timeout=15) as r:
                    rt_res = json.loads(r.read().decode("utf-8"))
                self.assertEqual(rt_res["domain"], "hukum")
                self.assertEqual(rt_res["model_id"], "nusahukum-8b")

                # POST /v1/specialists/consult (Fin SQLite + Med IGD)
                cs_req = urllib.request.Request(
                    f"{base}/v1/specialists/consult",
                    data=json.dumps(
                        {
                            "query": "Buatkan SQLite SELECT transaksi QRIS toko.",
                            "sql_schema": "CREATE TABLE trx (toko TEXT, total INT);",
                            "sql_seed": "INSERT INTO trx VALUES ('Warung Maju', 120000);",
                            "execute_sql": True,
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(cs_req, timeout=15) as r:
                    cs_res = json.loads(r.read().decode("utf-8"))
                self.assertEqual(cs_res["domain"], "fin")
                self.assertTrue(cs_res["sql_execution"]["ok"])
                self.assertEqual(cs_res["sql_execution"]["rows"], [["Warung Maju", 120000]])

                # MCP tools/list + tools/call for v2.1 & v2.2 tools
                for tool_name, t_args in [
                    ("nusastack_speak", {"text": "PPN 11% mulai 17/08/2025", "speaker": "wanita_standar"}),
                    ("nusastack_dialect_normalize", {"text": "Tabe', siaga tarif QRIS?"}),
                    ("nusastack_route_domain", {"query": "Pasien sesak napas berat dan nyeri dada kiri."}),
                    ("nusastack_specialist_consult", {"query": "Pasien nyeri dada hebat menjalar ke lengan kiri."}),
                ]:
                    m_req = urllib.request.Request(
                        f"{base}/mcp",
                        data=json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "id": 101,
                                "method": "tools/call",
                                "params": {"name": tool_name, "arguments": t_args},
                            }
                        ).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(m_req, timeout=15) as r:
                        m_res = json.loads(r.read().decode("utf-8"))
                    self.assertFalse(m_res["result"]["isError"])
                    inner = json.loads(m_res["result"]["content"][0]["text"])
                    if tool_name == "nusastack_speak":
                        self.assertIn("sebelas persen", inner["spoken_text"])
                        self.assertEqual(base64.b64decode(inner["audio_base64"])[:4], b"RIFF")
                    elif tool_name == "nusastack_dialect_normalize":
                        self.assertEqual(inner["dialect"], "bugis_makassar")
                    elif tool_name == "nusastack_route_domain":
                        self.assertEqual(inner["domain"], "med")
                        self.assertEqual(inner["model_id"], "nusamed-8b")
                    else:
                        self.assertEqual(inner["domain"], "med")
                        self.assertIn("GAWAT_DARURAT_IGD", inner["answer"])
            finally:
                server.shutdown()
                server.server_close()

    def test_cli_route_consult_and_integrations_v22(self) -> None:
        buf_rt = io.StringIO()
        with patch("sys.stdout", buf_rt):
            rc = cli_main(["route", "--query", "Hitung PPh Final UMKM PP 55/2022 untuk omzet Rp400 juta."])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(buf_rt.getvalue())["domain"], "fin")

        buf_cs = io.StringIO()
        with patch("sys.stdout", buf_cs):
            rc2 = cli_main(["consult", "--query", "Pasien nyeri dada hebat dan sesak napas berat.", "--mode", "fallback"])
        self.assertEqual(rc2, 0)
        self.assertIn("GAWAT_DARURAT_IGD", json.loads(buf_cs.getvalue())["answer"])

        dify = json.loads((ROOT_PKG / "integrations" / "dify_openapi_tool.json").read_text(encoding="utf-8"))
        self.assertTrue(str(dify["info"]["version"]).startswith("2.4.0"))
        self.assertIn("/v1/specialists/route", dify["paths"])
        self.assertIn("/v1/specialists/consult", dify["paths"])

        n8n = json.loads((ROOT_PKG / "integrations" / "n8n_nusastack_workflow.json").read_text(encoding="utf-8"))
        self.assertIn("2.4", n8n["name"])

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
            self.assertEqual(health["version"], __version__)
            self.assertIn("nusastack_pipeline", health["tools"])
            self.assertEqual(len(health["tools"]), 11)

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
            self.assertEqual(mcp_init["result"]["serverInfo"]["version"], __version__)

            mcp_list = post("/mcp", {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
            tool_names = [t["name"] for t in mcp_list["result"]["tools"]]
            self.assertEqual(len(tool_names), 11)
            self.assertIn("nusastack_verify", tool_names)
            self.assertIn("nusastack_transcribe", tool_names)
            self.assertIn("nusastack_agent_chat", tool_names)
            self.assertIn("nusastack_speak", tool_names)
            self.assertIn("nusastack_dialect_normalize", tool_names)
            self.assertIn("nusastack_route_domain", tool_names)
            self.assertIn("nusastack_specialist_consult", tool_names)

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
            self.assertEqual(
                model_ids,
                [
                    "nusastack-rag",
                    "nusaagent-4b",
                    "nusaagent-8b-v2",
                    "nusaedu-8b",
                    "nusahukum-8b",
                    "nusamed-8b",
                    "nusafin-8b",
                    "nusacode-8b",
                    "nusaagri-8b",
                    "nusadialek-4b",
                    "nusadoc-v3-8b",
                    "nusavoice-small-id",
                    "nusaspeak-id",
                    "tamengnusa-guard",
                    "nusaverif-mmbert",
                ],
            )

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

    def test_10_pipeline_dialect_and_speech_cascade(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sdir = _write_fake_speak_dir(Path(tmp))
            orig_speak = self.pipeline._speak
            self.pipeline._speak = _build_fake_speak_tts(sdir)
            self.pipeline._dialect = NusaDialekAdapter(DialectConfig(mode="fallback"))
            try:
                res = self.pipeline.run(
                    query="Punten kang, sabaraha tarif MDR QRIS di luhur Rp500.000?",
                    corpus=SAMPLE_CORPUS,
                    use_agent=True,
                    normalize_dialect=True,
                    synthesize_speech=True,
                    top_k=1,
                )
                self.assertEqual(res["dialect"]["dialect"], "sunda")
                self.assertEqual(res["retrieved"][0]["id"], "doc-qris-bi")
                self.assertIsNotNone(res["speech"])
                self.assertEqual(res["speech"]["speaker"], "wanita_standar")
                self.assertEqual(base64.b64decode(res["speech"]["audio_base64"])[:4], b"RIFF")
            finally:
                self.pipeline._speak = orig_speak


if __name__ == "__main__":
    unittest.main()
