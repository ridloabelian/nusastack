"""Stage 0b Indonesian Speech-to-Text ASR backed by NusaVoice (Whisper Small ONNX)."""

from __future__ import annotations

import io
import json
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .registry import MODEL_SPECS, make_ort_session, resolve_model_dir

WHISPER_SAMPLE_RATE = 16_000
WHISPER_CHUNK_SECONDS = 30
WHISPER_N_SAMPLES = WHISPER_SAMPLE_RATE * WHISPER_CHUNK_SECONDS  # 480,000
WHISPER_N_FFT = 400
WHISPER_HOP_LENGTH = 160
WHISPER_N_FRAMES = 3000
WHISPER_N_MELS = 80


def _default_gpt2_byte_decoder() -> dict[str, int]:
    """Build standard GPT-2 unicode-char to byte value mapping."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def load_wav_bytes(data: bytes, target_sr: int = WHISPER_SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Decode 8/16/24/32-bit PCM WAV bytes into mono float32 resampled via `np.interp`."""
    with wave.open(io.BytesIO(data), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        orig_sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw_frames = wf.readframes(n_frames)

    if n_frames == 0 or not raw_frames:
        return np.zeros(0, dtype=np.float32), target_sr

    if sampwidth == 1:
        samples = (np.frombuffer(raw_frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        samples = np.frombuffer(raw_frames, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        raw_u8 = np.frombuffer(raw_frames, dtype=np.uint8).reshape(-1, 3)
        signed = (
            raw_u8[:, 0].astype(np.int32)
            | (raw_u8[:, 1].astype(np.int32) << 8)
            | (raw_u8[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        samples = signed.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        samples = np.frombuffer(raw_frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV PCM sample width: {sampwidth * 8}-bit")

    if n_channels > 1:
        usable = (len(samples) // n_channels) * n_channels
        samples = samples[:usable].reshape(-1, n_channels).mean(axis=1).astype(np.float32)

    if orig_sr != target_sr and samples.size > 0:
        out_len = max(1, int(round(len(samples) * float(target_sr) / float(orig_sr))))
        x_old = np.arange(len(samples), dtype=np.float64)
        x_new = np.arange(out_len, dtype=np.float64) * (float(orig_sr) / float(target_sr))
        samples = np.interp(x_new, x_old, samples).astype(np.float32)

    return samples.astype(np.float32), target_sr


def load_audio(
    audio: str | Path | bytes | bytearray | np.ndarray,
    sample_rate: int | None = None,
    target_sr: int = WHISPER_SAMPLE_RATE,
) -> tuple[np.ndarray, int]:
    """Load WAV file path, raw WAV bytes, or numpy waveform into mono 16 kHz float32."""
    if isinstance(audio, (str, Path)):
        return load_wav_bytes(Path(audio).read_bytes(), target_sr=target_sr)
    if isinstance(audio, (bytes, bytearray)):
        return load_wav_bytes(bytes(audio), target_sr=target_sr)

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1 if arr.shape[1] <= arr.shape[0] else 0).astype(np.float32)
    elif arr.ndim != 1:
        arr = arr.reshape(-1).astype(np.float32)

    orig_sr = sample_rate or target_sr
    if orig_sr != target_sr and arr.size > 0:
        out_len = max(1, int(round(len(arr) * float(target_sr) / float(orig_sr))))
        x_old = np.arange(len(arr), dtype=np.float64)
        x_new = np.arange(out_len, dtype=np.float64) * (float(orig_sr) / float(target_sr))
        arr = np.interp(x_new, x_old, arr).astype(np.float32)

    return arr.astype(np.float32), target_sr


def compute_log_mel(audio_16k: np.ndarray, mel_filters: np.ndarray) -> np.ndarray:
    """Compute Whisper `(1, 80, 3000)` float32 log-mel spectrogram matching `WhisperFeatureExtractor`."""
    waveform = np.asarray(audio_16k, dtype=np.float64).reshape(-1)
    if waveform.size > WHISPER_N_SAMPLES:
        waveform = waveform[:WHISPER_N_SAMPLES]
    elif waveform.size < WHISPER_N_SAMPLES:
        waveform = np.pad(waveform, (0, WHISPER_N_SAMPLES - waveform.size), mode="constant")

    mf = np.asarray(mel_filters, dtype=np.float64)
    if mf.shape == (WHISPER_N_MELS, WHISPER_N_FFT // 2 + 1):
        mf = mf.T
    if mf.shape != (WHISPER_N_FFT // 2 + 1, WHISPER_N_MELS):
        raise ValueError(
            f"Expected mel_filters shape ({WHISPER_N_FFT // 2 + 1}, {WHISPER_N_MELS}), got {mf.shape}"
        )

    pad_len = WHISPER_N_FFT // 2
    padded = np.pad(waveform, (pad_len, pad_len), mode="reflect")
    window = np.hanning(WHISPER_N_FFT + 1)[:-1]
    frames = np.lib.stride_tricks.sliding_window_view(padded, WHISPER_N_FFT)[::WHISPER_HOP_LENGTH]
    stft = np.fft.rfft(frames * window, n=WHISPER_N_FFT, axis=-1).T  # (201, 3001)
    magnitudes = np.abs(stft[..., :-1]) ** 2  # (201, 3000)

    mel_spec = mf.T @ magnitudes  # (80, 3000)
    log_spec = np.log10(np.maximum(mel_spec, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec[np.newaxis, :, :].astype(np.float32)


@dataclass
class VoiceConfig:
    """Configuration for `NusaVoiceASR`."""

    model_dir: str | Path | None = None
    verify_hashes: bool = True
    max_tokens: int = 128
    sample_rate: int = WHISPER_SAMPLE_RATE
    cache_dir: str | Path | None = None
    providers: list[str] | None = None
    intra_threads: int | None = None


class NusaVoiceASR:
    """Pure-NumPy + ONNX Runtime Whisper Small Indonesian ASR wrapper."""

    def __init__(self, config: VoiceConfig | None = None, **kwargs: Any) -> None:
        self.config = config or VoiceConfig(**kwargs)
        root = resolve_model_dir(
            "voice",
            local_dir=self.config.model_dir,
            verify_hashes=self.config.verify_hashes,
            cache_dir=self.config.cache_dir,
        )
        spec = MODEL_SPECS["voice"]
        self.model_dir = root

        cfg_path = root / spec["config_relpath"]
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing voice_config.json in {root}")
        self.voice_cfg: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))

        tok_path = root / spec["tokenizer_relpath"]
        self.tokenizer_json: dict[str, Any] = (
            json.loads(tok_path.read_text(encoding="utf-8")) if tok_path.is_file() else {}
        )

        self.mel_filters = np.asarray(self.voice_cfg["mel_filters"], dtype=np.float64)
        self.sot_sequence: list[int] = [
            int(x) for x in (self.voice_cfg.get("sot_sequence") or self.voice_cfg.get("prompt_ids") or [50258])
        ]
        self.eot_id: int = int(self.voice_cfg.get("eot", self.voice_cfg.get("eos_token_id", 50257)))
        self.suppress_tokens: list[int] = [int(x) for x in self.voice_cfg.get("suppress_tokens", [])]
        self.begin_suppress_tokens: list[int] = [
            int(x) for x in self.voice_cfg.get("begin_suppress_tokens", [])
        ]
        self.id_to_token = self._build_id_to_token()
        self.byte_decoder: dict[str, int] = {
            str(k): int(v)
            for k, v in self.voice_cfg.get("byte_decoder", _default_gpt2_byte_decoder()).items()
        }
        self.special_token_ids: set[int] = self._collect_special_ids()

        self.encoder_session = make_ort_session(
            root / spec["encoder_relpath"],
            providers=self.config.providers,
            intra_threads=self.config.intra_threads,
        )
        self.decoder_session = make_ort_session(
            root / spec["decoder_relpath"],
            providers=self.config.providers,
            intra_threads=self.config.intra_threads,
        )

    def _build_id_to_token(self) -> dict[int, str]:
        raw = self.voice_cfg.get("id_to_token")
        mapping: dict[int, str] = {}
        if isinstance(raw, list):
            mapping = {idx: str(tok) for idx, tok in enumerate(raw)}
        elif isinstance(raw, dict):
            mapping = {int(k): str(v) for k, v in raw.items()}

        if not mapping and self.tokenizer_json:
            vocab = self.tokenizer_json.get("model", {}).get("vocab", {})
            for tok, idx in vocab.items():
                mapping[int(idx)] = str(tok)
            for entry in self.tokenizer_json.get("added_tokens", []):
                mapping[int(entry["id"])] = str(entry["content"])
        return mapping

    def _collect_special_ids(self) -> set[int]:
        specials: set[int] = {self.eot_id, *self.sot_sequence}
        for tid in self.voice_cfg.get("special_tokens", []):
            specials.add(int(tid))
        for entry in self.tokenizer_json.get("added_tokens", []):
            if entry.get("special"):
                specials.add(int(entry["id"]))
        return specials

    def decode_tokens(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        """Decode GPT-2 byte-BPE token IDs back into clean UTF-8 text."""
        raw_bytes = bytearray()
        for tid in token_ids:
            if skip_special_tokens and tid in self.special_token_ids:
                continue
            tok = self.id_to_token.get(int(tid), "")
            if skip_special_tokens and tok.startswith("<|") and tok.endswith("|>"):
                continue
            for ch in tok:
                if ch in self.byte_decoder:
                    raw_bytes.append(self.byte_decoder[ch])
                else:
                    raw_bytes.extend(ch.encode("utf-8"))
        return raw_bytes.decode("utf-8", errors="replace").strip()

    def _run_encoder(self, input_features: np.ndarray) -> np.ndarray:
        enc_in = self.encoder_session.get_inputs()[0].name
        enc_out = self.encoder_session.get_outputs()[0].name
        return self.encoder_session.run([enc_out], {enc_in: input_features})[0]

    def _greedy_decode(self, encoder_hidden: np.ndarray, max_tokens: int) -> list[int]:
        dec_inputs = self.decoder_session.get_inputs()
        dec_input_names = {inp.name for inp in dec_inputs}
        ids_name = "input_ids" if "input_ids" in dec_input_names else dec_inputs[0].name
        dec_outputs = self.decoder_session.get_outputs()
        logits_name = "logits" if any(o.name == "logits" for o in dec_outputs) else dec_outputs[0].name

        tokens = list(self.sot_sequence)
        generated: list[int] = []
        for step in range(max_tokens):
            feed: dict[str, Any] = {ids_name: np.array([tokens], dtype=np.int64)}
            if "encoder_hidden_states" in dec_input_names:
                feed["encoder_hidden_states"] = encoder_hidden
            if "encoder_attention_mask" in dec_input_names:
                feed["encoder_attention_mask"] = np.ones((1, encoder_hidden.shape[1]), dtype=np.int64)
            if "use_cache_branch" in dec_input_names:
                feed["use_cache_branch"] = np.array([False], dtype=bool)

            logits = self.decoder_session.run([logits_name], feed)[0]
            next_logits = np.asarray(logits[0, -1, :], dtype=np.float32).copy()
            vocab_size = next_logits.shape[0]
            if self.suppress_tokens:
                valid = [t for t in self.suppress_tokens if 0 <= t < vocab_size]
                if valid:
                    next_logits[valid] = -np.inf
            if step == 0 and self.begin_suppress_tokens:
                valid_b = [t for t in self.begin_suppress_tokens if 0 <= t < vocab_size]
                if valid_b:
                    next_logits[valid_b] = -np.inf

            next_id = int(np.argmax(next_logits))
            if next_id == self.eot_id:
                break
            tokens.append(next_id)
            generated.append(next_id)
        return generated

    def transcribe(
        self,
        audio: str | Path | bytes | bytearray | np.ndarray,
        sample_rate: int | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Transcribe Indonesian speech audio to text via NusaVoice ONNX."""
        if isinstance(audio, np.ndarray):
            samples_16k, _ = load_audio(audio, sample_rate=sample_rate, target_sr=self.config.sample_rate)
        else:
            samples_16k, _ = load_audio(audio, target_sr=self.config.sample_rate)

        features = compute_log_mel(samples_16k, self.mel_filters)
        encoder_hidden = self._run_encoder(features)
        limit = int(self.config.max_tokens if max_tokens is None else max_tokens)
        token_ids = self._greedy_decode(encoder_hidden, max_tokens=limit)
        text = self.decode_tokens(token_ids, skip_special_tokens=True)

        duration_s = float(len(samples_16k)) / float(self.config.sample_rate)
        return {
            "text": text,
            "token_ids": token_ids,
            "language": str(self.voice_cfg.get("language", "id")),
            "duration_s": round(duration_s, 3),
            "audio_samples": int(len(samples_16k)),
        }

    def transcribe_and_guard(
        self,
        audio: str | Path | bytes | bytearray | np.ndarray,
        guard: Any,
        redact: bool = True,
        sample_rate: int | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Transcribe speech and run TamengNusa threat + UU-PDP PII inspection on the transcript."""
        asr = self.transcribe(audio, sample_rate=sample_rate, max_tokens=max_tokens)
        guard_res = guard.inspect(asr["text"], redact=redact)
        return {
            "text": asr["text"],
            "safe_text": None if guard_res["blocked"] else guard_res["redacted_text"],
            "blocked": guard_res["blocked"],
            "token_ids": asr["token_ids"],
            "language": asr["language"],
            "duration_s": asr["duration_s"],
            "audio_samples": asr["audio_samples"],
            "guard": guard_res,
        }
