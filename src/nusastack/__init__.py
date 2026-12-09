"""NusaStack v2.0: Zero-PyTorch Indonesian Sovereign AI SDK, OpenAI/MCP Server, Voice ASR & Agent."""

from __future__ import annotations

from .agent import AgentConfig, NusaAgentClient, normalize_indonesian_currency, parse_tool_calls
from .doc_client import DocConfig, NusaDocExtractor, SUPPORTED_DOC_GENRES
from .guard import GuardConfig, NusaGuard, PII_BIO_LABELS, THREAT_LABELS, inspect_obfuscation
from .pipeline import NusaStackPipeline
from .registry import MODEL_SPECS, resolve_model_dir
from .retriever import NusaCorpusIndex, NusaRetriever, RetrieverConfig
from .verifier import NusaVerifier, VerifierConfig
from .voice import NusaVoiceASR, VoiceConfig, compute_log_mel

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "MODEL_SPECS",
    "THREAT_LABELS",
    "PII_BIO_LABELS",
    "SUPPORTED_DOC_GENRES",
    "GuardConfig",
    "RetrieverConfig",
    "VerifierConfig",
    "DocConfig",
    "VoiceConfig",
    "AgentConfig",
    "NusaGuard",
    "NusaRetriever",
    "NusaCorpusIndex",
    "NusaVerifier",
    "NusaDocExtractor",
    "NusaVoiceASR",
    "NusaAgentClient",
    "NusaStackPipeline",
    "resolve_model_dir",
    "inspect_obfuscation",
    "compute_log_mel",
    "normalize_indonesian_currency",
    "parse_tool_calls",
]
