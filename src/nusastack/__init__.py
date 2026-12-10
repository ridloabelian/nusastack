"""NusaStack v2.1: Zero-PyTorch Indonesian Sovereign AI SDK, OpenAI/MCP Server, Voice ASR/TTS, Dialects & Reasoning."""

from __future__ import annotations

from .agent import AgentConfig, NusaAgentClient, normalize_indonesian_currency, parse_tool_calls
from .dialect import DialectConfig, NUSADIALEK_VARIETIES, NusaDialekAdapter, detect_dialect_and_register
from .doc_client import DocConfig, NusaDocExtractor, SUPPORTED_DOC_GENRES
from .guard import GuardConfig, NusaGuard, PII_BIO_LABELS, THREAT_LABELS, inspect_obfuscation
from .pipeline import NusaStackPipeline
from .registry import MODEL_SPECS, resolve_model_dir
from .retriever import NusaCorpusIndex, NusaRetriever, RetrieverConfig
from .speak import (
    IndonesianTTSNormalizer,
    NormalizerConfig,
    NusaSpeakTTS,
    SpeakConfig,
    encode_wav_bytes,
    normalize_for_tts,
)
from .verifier import NusaVerifier, VerifierConfig
from .voice import NusaVoiceASR, VoiceConfig, compute_log_mel

__version__ = "2.1.0"

__all__ = [
    "__version__",
    "MODEL_SPECS",
    "THREAT_LABELS",
    "PII_BIO_LABELS",
    "SUPPORTED_DOC_GENRES",
    "NUSADIALEK_VARIETIES",
    "GuardConfig",
    "RetrieverConfig",
    "VerifierConfig",
    "DocConfig",
    "VoiceConfig",
    "SpeakConfig",
    "NormalizerConfig",
    "AgentConfig",
    "DialectConfig",
    "NusaGuard",
    "NusaRetriever",
    "NusaCorpusIndex",
    "NusaVerifier",
    "NusaDocExtractor",
    "NusaVoiceASR",
    "NusaSpeakTTS",
    "IndonesianTTSNormalizer",
    "NusaAgentClient",
    "NusaDialekAdapter",
    "NusaStackPipeline",
    "resolve_model_dir",
    "inspect_obfuscation",
    "compute_log_mel",
    "encode_wav_bytes",
    "normalize_for_tts",
    "normalize_indonesian_currency",
    "parse_tool_calls",
    "detect_dialect_and_register",
]
