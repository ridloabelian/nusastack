"""Model artifact registry, SHA-256 verification, and lazy Hugging Face Hub downloads."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import onnxruntime as ort

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "guard": {
        "repo_id": "ridloabelian/tamengnusa-mmbert-guard-onnx",
        "onnx_relpath": "onnx/tamengnusa-mmbert-guard-v1-int8.onnx",
        "tokenizer_relpath": "tokenizer.json",
        "files": {
            "onnx/tamengnusa-mmbert-guard-v1-int8.onnx": "1c8fa8454f003bf3e9ba699b6a44e39e08bb3dd30ed7cffe70f9eab07152732e",
            "tokenizer.json": "f1d63190fe930b3ae2b8f041ad4fc1681b92d05c63e26429d543fccd1e1b66e5",
        },
    },
    "embed": {
        "repo_id": "ridloabelian/nusarag-mmbert-embed-onnx",
        "onnx_relpath": "onnx/nusarag-mmbert-embed-v1-int8.onnx",
        "tokenizer_relpath": "tokenizer.json",
        "files": {
            "onnx/nusarag-mmbert-embed-v1-int8.onnx": "681eb2d7a62e499dd471d0c6f8794d29b948f2f6c2f5564ffb504a2a17ff1d32",
            "tokenizer.json": "6f714ec2039a33e3139628a12a155780499a1d5f86797d7c972fe411426e270d",
        },
    },
    "verif": {
        "repo_id": "ridloabelian/nusaverif-mmbert-onnx",
        "onnx_relpath": "onnx/nusaverif-mmbert-v1-int8.onnx",
        "tokenizer_relpath": "tokenizer.json",
        "config_relpath": "verif_config.json",
        "files": {
            "onnx/nusaverif-mmbert-v1-int8.onnx": "6e10df71d1981154c8c681235535e9d547b067b392bc327c96c3f5137cadeb3f",
            "tokenizer.json": "2f6c25b9da6381f2be0f596708366a2c2d5f85210032f69cbf3a921c48648c7c",
            "verif_config.json": "79fa7a2236289048b3ec83a5e8fe372fedd8e12c1e3b5612434615004b94873a",
        },
    },
    "doc": {
        "repo_id": "ridloabelian/nusadoc-v2-qwen3-vl-4b-lora",
        "base_model": "Qwen/Qwen3-VL-4B-Instruct",
        "files": {},
    },
    "voice": {
        "repo_id": "ridloabelian/nusavoice-whisper-small-onnx",
        "encoder_relpath": "onnx/encoder_model_quantized.onnx",
        "decoder_relpath": "onnx/decoder_model_quantized.onnx",
        "tokenizer_relpath": "tokenizer.json",
        "config_relpath": "voice_config.json",
        "files": {
            "onnx/encoder_model_quantized.onnx": "76964fe5143b43660470c9ec3c5416906bb5ed20c5d8e44a818e0e431eda6fce",
            "onnx/decoder_model_quantized.onnx": "f8bd17bdfe2582059bdc8064160ac8fe43c32e5a2e69651452bfd62710f790b3",
            "tokenizer.json": "7b469ff15eb7816315aa45eec391f5943d639b9d73d110f5c003df5192fd54e3",
            "voice_config.json": "23cbc78cb90b94233f73b1f9678271dbcf6f0613a0c5a877f5ed558595113ddb",
        },
        "optional_hashes": {},
    },
    "speak": {
        "repo_id": "ridloabelian/nusaspeak-speecht5-id",
        "base_model": "microsoft/speecht5_tts",
        "encoder_relpath": "onnx/speecht5_encoder.onnx",
        "decoder_relpath": "onnx/speecht5_decoder.onnx",
        "vocoder_relpath": "onnx/speecht5_postnet_vocoder.onnx",
        "vocab_relpath": "char_vocab.json",
        "presets_relpath": "speaker_presets.npz",
        "config_relpath": "nusaspeak_config.json",
        "files": {
            "onnx/speecht5_encoder.onnx": "5846a33158638cb5866e212af62684d1417dceb98cb330a4c4602e3a6ac1f33e",
            "onnx/speecht5_decoder.onnx": "6b326cc1cfc2b8c259c3260c98b737341e6243ff651d4b323639fcbf15630357",
            "onnx/speecht5_postnet_vocoder.onnx": "5797cb80779368f2a9a623eb0456792d2851b432f215f0fac2b6048db2d628f4",
            "speaker_presets.npz": "4e75f63b04fcbdb115cdbe9f72c499a0164f0015bcd051c79a97a5802b182c97",
            "nusaspeak_config.json": "a662ebcc6e23d662a83ab087bb326aa0b424b54e37a4308ee78712f493519b5d",
            "char_vocab.json": "ddb1a7a826188566b7eb19fac5bc903fe334b11812b60cfd8be2fc99344b5059",
        },
        "optional_hashes": {
            "pytorch_weights/model.safetensors": "421921402de8336e663235ab05bf398bfdec3228b034085388461cb96b71f66d",
            "eval_metrics.json": "2ce50aa7deaf41b20eb16942012982c57af0121d3c071c4b1eaf672735c12ed5",
            "checksums.sha256": "5206180cda326ae42dd43e4c2c0fbfcd0c72d7b0f489925ad835c0a316adc8c1",
        },
    },
    "agent": {
        "repo_id": "ridloabelian/nusaagent-qwen3-4b-lora",
        "base_model": "Qwen/Qwen3-4B-Instruct-2507",
        "gguf_repo_id": "ridloabelian/nusaagent-qwen3-4b-gguf",
        "gguf_files": {
            "nusaagent-qwen3-4b-v1-Q4_K_M.gguf": "d46c6bc1729d60055ab89f4923fbe11fcd57d53d76e5baaf676307f799c3ff4e",
            "nusaagent-qwen3-4b-v1-Q8_0.gguf": "24564cec32111b7c34c0ae63f548e8f80d5a26e8f52f482e9308ecc2e8884608",
            "nusaagent-qwen3-4b-v1-lora-f16.gguf": "d57e565baf8fa5087841e6cbaf5ee0eb32e6a9bcb457890a97cc572e75031667",
        },
        "files": {},
    },
    "edu": {
        "repo_id": "ridloabelian/nusaedu-qwen3-8b-lora",
        "base_model": "Qwen/Qwen3-8B",
        "gguf_repo_id": "ridloabelian/nusaedu-qwen3-8b-gguf",
        "lora_files": {
            "adapter_model.safetensors": "428653e84702d5184321820f8751c33c2da62507d8a647f4917bc27028ce5a8c",
            "tokenizer.json": "fd9dcae7842989dbf9a4e401ef7e4780c8baae5e17174c6e345ef52f50f1422a",
            "eval_metrics.json": "0a106fac3c3267f78d1ad536445770a236e9870017f7427ef695af6f5eed0654",
        },
        "gguf_files": {
            "nusaedu-qwen3-8b-v1-Q4_K_M.gguf": "f050728109fb3984065dbaed6721f3a376d9359aa9160d38a5bf93ccfb257d6b",
            "nusaedu-qwen3-8b-v1-lora-f16.gguf": "a05c39321702be71b45f567ca2eb1e9225dd3a04efda3b5ec454b38e025527fc",
            "Modelfile": "94fdd89af0239a315751d059889faf42349a54a4367bdca88e6e15b397c6c831",
        },
        "files": {},
    },
    "dialect": {
        "repo_id": "ridloabelian/nusadialek-qwen3-4b-lora",
        "base_model": "Qwen/Qwen3-4B-Instruct-2507",
        "gguf_repo_id": "ridloabelian/nusadialek-qwen3-4b-gguf",
        "lora_files": {
            "adapter_model.safetensors": "acadf26961910fe79e23a62284c18a2fc0fc7a4a2f9bb36f6846e647038ae14c",
            "tokenizer.json": "9fbb75e98504b6ad46a7cef832d50d56c642fc77ba2c0926ea22d2d35ad4ea68",
            "eval_metrics.json": "304b8e1d4cf9eb93ebc83121a6abcb9bb8742656d40ba5e6d5803d797b4f7277",
        },
        "gguf_files": {
            "nusadialek-qwen3-4b-v1-Q4_K_M.gguf": "81da1db1f17f5ff1ef2d56aa3b708ef5443e2cb4869bda3fcaf2381b5323c001",
            "nusadialek-qwen3-4b-v1-lora-f16.gguf": "967ab4b1055c68568a29179f1a08ad06049535f3fd7c3b5fc4ca3e4a912b803c",
            "Modelfile": "0826fff3e438d41b4120dfec06e39d62bd8ca9b0dd048074640d5dc25a95cc3c",
        },
        "files": {},
    },
}


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify_directory_checksums(role: str, model_dir: Path) -> None:
    """Verify all pinned files in `model_dir` match the canonical SHA-256 digests."""
    spec = MODEL_SPECS[role]
    for relpath, expected_sha in spec.get("files", {}).items():
        fpath = model_dir / relpath
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing required {role} artifact: {fpath}")
        actual_sha = compute_sha256(fpath)
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {role} ({relpath}): expected {expected_sha}, got {actual_sha}"
            )


def resolve_model_dir(
    role: str,
    local_dir: str | Path | None = None,
    verify_hashes: bool = True,
    cache_dir: str | Path | None = None,
) -> Path:
    """Resolve a local directory or download pinned artifacts from Hugging Face Hub."""
    if role not in MODEL_SPECS:
        raise ValueError(f"Unknown model role {role!r}; expected one of {sorted(MODEL_SPECS)}")

    spec = MODEL_SPECS[role]
    env_override = os.environ.get(f"NUSASTACK_{role.upper()}_DIR")
    candidate = local_dir or env_override

    if candidate is not None:
        resolved = Path(candidate).expanduser().resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(f"Model directory for {role!r} does not exist: {resolved}")
        if verify_hashes and spec.get("files"):
            verify_directory_checksums(role, resolved)
        return resolved

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            f"huggingface_hub is required to download {spec['repo_id']} automatically. "
            f"Install `huggingface-hub` or pass `local_dir` / NUSASTACK_{role.upper()}_DIR."
        ) from exc

    patterns = list(spec["files"].keys()) if spec.get("files") else None
    dl_path = Path(
        snapshot_download(
            repo_id=spec["repo_id"],
            allow_patterns=patterns,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
        )
    )
    if verify_hashes and spec.get("files"):
        verify_directory_checksums(role, dl_path)
    return dl_path


def make_ort_session(
    onnx_path: Path,
    providers: list[str] | None = None,
    intra_threads: int | None = None,
) -> ort.InferenceSession:
    """Create a quiet `onnxruntime.InferenceSession` tuned for CPU/edge inference."""
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    if intra_threads is not None and intra_threads > 0:
        opts.intra_op_num_threads = intra_threads
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=providers or ["CPUExecutionProvider"],
    )
