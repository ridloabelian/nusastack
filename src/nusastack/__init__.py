"""NusaStack v1.0: Zero-PyTorch Indonesian Sovereign AI SDK, HTTP REST API, and MCP Server."""

from __future__ import annotations

from .doc_client import DocConfig, NusaDocExtractor
from .guard import GuardConfig, NusaGuard, PII_BIO_LABELS, THREAT_LABELS, inspect_obfuscation
from .pipeline import NusaStackPipeline
from .registry import MODEL_SPECS, resolve_model_dir
from .retriever import NusaCorpusIndex, NusaRetriever, RetrieverConfig
from .verifier import NusaVerifier, VerifierConfig

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "MODEL_SPECS",
    "THREAT_LABELS",
    "PII_BIO_LABELS",
    "GuardConfig",
    "RetrieverConfig",
    "VerifierConfig",
    "DocConfig",
    "NusaGuard",
    "NusaRetriever",
    "NusaCorpusIndex",
    "NusaVerifier",
    "NusaDocExtractor",
    "NusaStackPipeline",
    "resolve_model_dir",
    "inspect_obfuscation",
]
