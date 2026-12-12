"""NusaStack v2.4: Zero-PyTorch 15-Model Indonesian Sovereign AI SDK, OpenAI/MCP Server, Specialists, Voice & Dialects."""

from __future__ import annotations

from ._version import __version__
from .agent import AGENT_TIER_SPECS, AgentConfig, NusaAgentClient, normalize_indonesian_currency, parse_tool_calls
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
from .specialists import (
    AGENT_8B_SPEC,
    SPECIALIST_DOMAINS,
    SPECIALIST_MODEL_SPECS,
    NusaSpecialistAdvisor,
    NusaVerticalRouter,
    SpecialistConfig,
    check_agri_safety,
    check_code_safety,
    check_statutory_citations,
    detect_medical_red_flags,
    execute_readonly_sqlite,
    validate_readonly_sql,
)
from .verifier import NusaVerifier, VerifierConfig
from .voice import NusaVoiceASR, VoiceConfig, compute_log_mel

__all__ = [
    "__version__",
    "MODEL_SPECS",
    "AGENT_TIER_SPECS",
    "AGENT_8B_SPEC",
    "THREAT_LABELS",
    "PII_BIO_LABELS",
    "SUPPORTED_DOC_GENRES",
    "NUSADIALEK_VARIETIES",
    "SPECIALIST_DOMAINS",
    "SPECIALIST_MODEL_SPECS",
    "GuardConfig",
    "RetrieverConfig",
    "VerifierConfig",
    "DocConfig",
    "VoiceConfig",
    "SpeakConfig",
    "NormalizerConfig",
    "AgentConfig",
    "DialectConfig",
    "SpecialistConfig",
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
    "NusaVerticalRouter",
    "NusaSpecialistAdvisor",
    "NusaStackPipeline",
    "resolve_model_dir",
    "inspect_obfuscation",
    "compute_log_mel",
    "encode_wav_bytes",
    "normalize_for_tts",
    "normalize_indonesian_currency",
    "parse_tool_calls",
    "detect_dialect_and_register",
    "detect_medical_red_flags",
    "check_statutory_citations",
    "check_code_safety",
    "check_agri_safety",
    "validate_readonly_sql",
    "execute_readonly_sqlite",
]
