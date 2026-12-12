"""OpenWebUI Pipe integration forwarding chat through NusaStack /v1/chat/completions with groundedness badges."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

try:
    from pydantic import BaseModel, Field
except ImportError:  # Allow standalone import without pydantic installed
    class BaseModel:  # type: ignore[no-redef]
        def __init__(self, **kwargs: Any) -> None:
            for cls in reversed(type(self).__mro__):
                for key, val in cls.__dict__.items():
                    if not key.startswith("_") and not callable(val):
                        setattr(self, key, kwargs.get(key, val))

    def Field(default: Any = None, **_: Any) -> Any:  # type: ignore[no-redef]
        return default


def format_audit_badges(audit: dict[str, Any]) -> str:
    """Format TamengNusa Guard and NusaVerif faithfulness badges from `nusastack_audit`."""
    guard_in = audit.get("guard_input") or {}
    guard_action = str(guard_in.get("action") or "allow").upper()
    pii_count = len(guard_in.get("pii_spans") or [])

    if audit.get("status") == "blocked":
        guard_badge = f"TamengNusa: BLOCK ({guard_in.get('threat_label', 'threat')})"
    elif pii_count > 0 or guard_action == "REDACT":
        guard_badge = f"TamengNusa: REDACT ({pii_count} PII)"
    else:
        guard_badge = "TamengNusa: ALLOW"

    verif = audit.get("verification")
    if isinstance(verif, dict):
        if verif.get("is_faithful"):
            verif_badge = "NusaVerif: FAITHFUL"
        else:
            spans = len(verif.get("flagged_spans") or [])
            verif_badge = f"NusaVerif: HALLUCINATION FLAGGED ({spans} span)"
    else:
        verif_badge = "NusaVerif: NO CORPUS"

    backend = audit.get("backend") or "nusaagent"
    return f"\n\n---\n`[{guard_badge}]` · `[{verif_badge}]` · `[{backend}]`"


class Pipe:
    """OpenWebUI Manifold/Pipe wrapping NusaStack OpenAI-compatible Chat Completions."""

    class Valves(BaseModel):
        NUSASTACK_URL: str = Field(
            default=os.environ.get("NUSASTACK_URL", "http://nusastack:8765"),
            description="Base URL of the running NusaStack HTTP server.",
        )
        MODEL_ID: str = Field(
            default="nusaagent-4b",
            description="Target NusaStack model ID.",
        )
        VERIFY_ANSWER: bool = Field(
            default=True,
            description="Run NusaVerif token-level hallucination audit when corpus is supplied.",
        )
        REDACT_PII: bool = Field(
            default=True,
            description="Redact UU-PDP PII spans via TamengNusa.",
        )
        SHOW_AUDIT_BADGES: bool = Field(
            default=True,
            description="Append TamengNusa and NusaVerif groundedness badges to responses.",
        )
        TIMEOUT_S: float = Field(default=60.0, description="HTTP request timeout in seconds.")

    def __init__(self) -> None:
        self.type = "pipe"
        self.id = "nusastack_sovereign_rag"
        self.name = "NusaStack v2.4 (15-Model Sovereign AI + Audit)"
        self.valves = self.Valves()

    def pipes(self) -> list[dict[str, str]]:
        return [
            {"id": "nusastack-rag", "name": "NusaStack Guarded RAG"},
            {"id": "nusaagent-4b", "name": "NusaAgent 4B (Edge) + Verifier"},
            {"id": "nusaagent-8b-v2", "name": "NusaAgent 8B v2.0 (Orchestrator) + Verifier"},
            {"id": "nusaedu-8b", "name": "NusaEdu 8B (STEM / UTBK / CPNS) + Verifier"},
            {"id": "nusahukum-8b", "name": "NusaHukum 8B (UU-PDP / KUHP / Pajak / Kontrak)"},
            {"id": "nusamed-8b", "name": "NusaMed 8B (Triase IGD / BPJS / Dosis Klinis)"},
            {"id": "nusafin-8b", "name": "NusaFin 8B (SAK EMKM / Coretax / Text-to-SQL)"},
            {"id": "nusacode-8b", "name": "NusaCode 8B (CoreTax / BI-SNAP QRIS / SATUSEHAT FHIR)"},
            {"id": "nusaagri-8b", "name": "NusaAgri 8B (PHT / Pupuk / Perikanan / Maritim BMKG)"},
            {"id": "nusadialek-4b", "name": "NusaDialek 4B (8 Bahasa Daerah) + Verifier"},
        ]

    def pipe(self, body: dict[str, Any]) -> str:
        messages = body.get("messages") or []
        corpus = body.get("corpus")
        payload: dict[str, Any] = {
            "model": body.get("model") or self.valves.MODEL_ID,
            "messages": messages,
            "verify": bool(body.get("verify", self.valves.VERIFY_ANSWER)),
            "redact_pii": bool(body.get("redact_pii", self.valves.REDACT_PII)),
        }
        if corpus:
            payload["corpus"] = corpus
        if body.get("tools"):
            payload["tools"] = body["tools"]

        url = self.valves.NUSASTACK_URL.rstrip("/") + "/v1/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=float(self.valves.TIMEOUT_S)) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            return f"Error menghubungi NusaStack di `{url}`: {exc}"

        choices = data.get("choices") or []
        content = ""
        if choices:
            content = str((choices[0].get("message") or {}).get("content") or "")
        audit = data.get("nusastack_audit") or {}
        if self.valves.SHOW_AUDIT_BADGES and audit:
            content += format_audit_badges(audit)
        return content
