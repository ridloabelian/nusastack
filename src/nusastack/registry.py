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
    "agent": {
        "repo_id": "ridloabelian/nusaagent-qwen3-4b-lora",
        "base_model": "Qwen/Qwen3-4B-Instruct-2507",
        "gguf_repo_id": "ridloabelian/nusaagent-qwen3-4b-gguf",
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
