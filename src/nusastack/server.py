"""Zero-dependency stdlib OpenAI-compatible HTTP REST + MCP JSON-RPC 2.0 server for NusaStack v2.4."""

from __future__ import annotations

import base64
import json
import threading
import time
import uuid
from email import policy
from email.parser import BytesParser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ._version import __version__
from .doc_client import SUPPORTED_DOC_GENRES
from .pipeline import NusaStackPipeline
from .speak import normalize_for_tts
from .specialists import SPECIALIST_DOMAINS

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_VERSION = __version__

OPENAI_MODELS: list[dict[str, Any]] = [
    {"id": "nusastack-rag", "object": "model", "created": 1735689600, "owned_by": "nusastack"},
    {"id": "nusaagent-4b", "object": "model", "created": 1735689600, "owned_by": "ridloabelian"},
    {"id": "nusaagent-8b-v2", "object": "model", "created": 1735689600, "owned_by": "ridloabelian"},
    {"id": "nusaedu-8b", "object": "model", "created": 1735689600, "owned_by": "ridloabelian"},
    {"id": "nusahukum-8b", "object": "model", "created": 1735689600, "owned_by": "ridloabelian"},
    {"id": "nusamed-8b", "object": "model", "created": 1735689600, "owned_by": "ridloabelian"},
    {"id": "nusafin-8b", "object": "model", "created": 1735689600, "owned_by": "ridloabelian"},
    {"id": "nusacode-8b", "object": "model", "created": 1735689600, "owned_by": "ridloabelian"},
    {"id": "nusaagri-8b", "object": "model", "created": 1735689600, "owned_by": "ridloabelian"},
    {"id": "nusadialek-4b", "object": "model", "created": 1735689600, "owned_by": "ridloabelian"},
    {"id": "nusadoc-v3-8b", "object": "model", "created": 1735689600, "owned_by": "ridloabelian"},
    {"id": "nusavoice-small-id", "object": "model", "created": 1735689600, "owned_by": "ridloabelian"},
    {"id": "nusaspeak-id", "object": "model", "created": 1735689600, "owned_by": "ridloabelian"},
    {"id": "tamengnusa-guard", "object": "model", "created": 1735689600, "owned_by": "ridloabelian"},
    {"id": "nusaverif-mmbert", "object": "model", "created": 1735689600, "owned_by": "ridloabelian"},
]

_UI_STATIC_ASSETS: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
}

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "nusastack_guard",
        "description": "Screen Indonesian text for cyber threats (judol, APK phishing, illegal pinjol, UMKM fraud) and redact UU-PDP PII spans.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Input text to inspect."},
                "redact": {"type": "boolean", "default": True},
            },
            "required": ["text"],
        },
    },
    {
        "name": "nusastack_retrieve",
        "description": "Retrieve top-k Indonesian/mixed-language corpus passages using NusaRAG-mmBERT Matryoshka embeddings.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "corpus": {"type": "array", "items": {"type": ["string", "object"]}},
                "top_k": {"type": "integer", "default": 3},
                "dim": {"type": "integer", "enum": [384, 256, 128, 64], "default": 384},
            },
            "required": ["query", "corpus"],
        },
    },
    {
        "name": "nusastack_verify",
        "description": "Audit a candidate RAG answer against retrieved context token-by-token and flag hallucinated spans.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "context": {"type": "string"},
                "question": {"type": "string", "default": ""},
                "answer": {"type": "string"},
                "threshold": {"type": "number", "default": 0.4},
            },
            "required": ["context", "answer"],
        },
    },
    {
        "name": "nusastack_pipeline",
        "description": "Execute the full NusaStack Guard -> Dialect -> Retrieve -> Answer Verify cascade in one call.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "corpus": {"type": "array", "items": {"type": ["string", "object"]}},
                "answer": {"type": "string"},
                "use_agent": {"type": "boolean", "default": False},
                "normalize_dialect": {"type": "boolean", "default": False},
                "top_k": {"type": "integer", "default": 3},
                "dim": {"type": "integer", "enum": [384, 256, 128, 64], "default": 384},
                "redact_pii": {"type": "boolean", "default": True},
            },
            "required": ["query", "corpus"],
        },
    },
    {
        "name": "nusastack_doc_extract",
        "description": "Extract structured JSON fields from an Indonesian document image path using NusaDoc v3.0 (Qwen3-VL-8B LoRA, 12 genres).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_path": {"type": "string"},
                "doc_type": {"type": "string", "enum": list(SUPPORTED_DOC_GENRES)},
                "prompt": {"type": "string"},
            },
            "required": ["image_path"],
        },
    },
    {
        "name": "nusastack_transcribe",
        "description": "Transcribe Indonesian WAV audio using NusaVoice Whisper Small ONNX and screen transcript with TamengNusa Guard.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "audio_path": {"type": "string", "description": "Local path to WAV audio file."},
                "audio_base64": {"type": "string", "description": "Base64-encoded WAV bytes."},
                "redact": {"type": "boolean", "default": True},
                "max_tokens": {"type": "integer", "default": 128},
            },
        },
    },
    {
        "name": "nusastack_agent_chat",
        "description": "Run guarded OpenAI-compatible NusaAgent-4B / NusaAgent-8B v2.0 / NusaEdu chat with optional RAG retrieval, tool definitions, and NusaVerif audit.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "messages": {"type": "array", "items": {"type": "object"}},
                "query": {"type": "string"},
                "corpus": {"type": "array", "items": {"type": ["string", "object"]}},
                "tools": {"type": "array", "items": {"type": "object"}},
                "top_k": {"type": "integer", "default": 3},
                "dim": {"type": "integer", "enum": [384, 256, 128, 64], "default": 384},
                "verify": {"type": "boolean", "default": True},
                "redact_pii": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "nusastack_speak",
        "description": "Normalize Indonesian text (Rupiah, dates, percentages, acronyms) and synthesize 16 kHz PCM WAV speech via NusaSpeak SpeechT5 ONNX.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Indonesian text to normalize and speak."},
                "speaker": {"type": "string", "default": "wanita_standar"},
                "normalize": {"type": "boolean", "default": True},
                "normalize_only": {"type": "boolean", "default": False},
            },
            "required": ["text"],
        },
    },
    {
        "name": "nusastack_dialect_normalize",
        "description": "Normalize 8 Nusantara regional languages or code-switched UMKM queries into structured JSON ready for NusaRAG.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Regional or code-switched Indonesian text."},
                "dialect": {"type": "string", "description": "Optional dialect hint (jawa, sunda, minang, bali, batak_toba, bugis_makassar, banjar, betawi_cs)."},
                "corpus": {"type": "array", "items": {"type": ["string", "object"]}},
                "top_k": {"type": "integer", "default": 3},
                "dim": {"type": "integer", "enum": [384, 256, 128, 64], "default": 256},
            },
            "required": ["text"],
        },
    },
    {
        "name": "nusastack_route_domain",
        "description": "Classify an Indonesian query across all 8 vertical specialist domains (general, edu, hukum, med, fin, code, agri, dialect) and select the target NusaStack model (including NusaAgent-4B edge vs NusaAgent-8B v2.0 orchestrator).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Indonesian user query to route."},
                "dialect_hint": {"type": "string"},
                "has_sql_schema": {"type": "boolean", "default": False},
                "prefer_8b": {"type": "boolean"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "nusastack_specialist_consult",
        "description": "Consult vertical Indonesian specialists (NusaHukum-8B, NusaMed-8B, NusaFin-8B, NusaCode-8B v2.0, NusaAgri-8B v2.0, NusaEdu-8B, NusaDialek-4B, NusaAgent-4B, NusaAgent-8B v2.0) with IGD red-flag, statutory citation, read-only SQLite, GovTech CoreTax/QRIS/SATUSEHAT code safety & Kementan/KKP agri safety guards.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Indonesian specialist query."},
                "domain": {"type": "string", "enum": ["auto", *SPECIALIST_DOMAINS], "default": "auto"},
                "context": {"type": "string"},
                "corpus": {"type": "array", "items": {"type": ["string", "object"]}},
                "sql_schema": {"type": "string"},
                "sql_seed": {"type": "string"},
                "dialect_hint": {"type": "string"},
                "execute_sql": {"type": "boolean", "default": False},
                "model_tier": {"type": "string", "enum": ["auto", "4b", "8b"], "default": "auto"},
                "guard": {"type": "boolean", "default": False},
                "redact_pii": {"type": "boolean", "default": True},
                "top_k": {"type": "integer", "default": 3},
                "dim": {"type": "integer", "enum": [384, 256, 128, 64], "default": 256},
            },
            "required": ["query"],
        },
    },
]


def _decode_base64_payload(b64_text: str) -> bytes:
    cleaned = b64_text.strip()
    if cleaned.startswith("data:") and "," in cleaned:
        cleaned = cleaned.split(",", 1)[1]
    return base64.b64decode(cleaned)


def _parse_multipart_form_data(content_type: str, body: bytes) -> tuple[dict[str, bytes], dict[str, str]]:
    """Parse `multipart/form-data` using stdlib `email.parser.BytesParser` (Python 3.14 safe)."""
    header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
    msg = BytesParser(policy=policy.default).parsebytes(header + body)
    if not msg.is_multipart():
        raise ValueError("Invalid multipart/form-data request body")

    files: dict[str, bytes] = {}
    fields: dict[str, str] = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        payload = part.get_payload(decode=True) or b""
        if part.get_filename() is not None or name in ("file", "audio"):
            files[str(name)] = payload
        else:
            fields[str(name)] = payload.decode("utf-8", errors="replace")
    return files, fields


def _extract_user_message(messages: list[dict[str, Any]]) -> tuple[int | None, str]:
    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, list):
                txt = " ".join(
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                ).strip()
                return idx, txt
            return idx, str(content)
    return None, ""


def _run_chat_completions(pipeline: NusaStackPipeline, body: dict[str, Any]) -> dict[str, Any]:
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("`messages` must be a non-empty list of chat message objects")

    req_model = str(body.get("model") or "nusaagent-4b")
    tools = body.get("tools")
    corpus = body.get("corpus")
    verify = bool(body.get("verify", True))
    redact_pii = bool(body.get("redact_pii", True))
    top_k = int(body.get("top_k", 3))
    dim = body.get("dim")
    threshold = body.get("threshold")
    temperature = body.get("temperature")
    max_tokens = body.get("max_tokens")

    timings: dict[str, float] = {}
    last_user_idx, user_text = _extract_user_message(messages)

    t0 = time.perf_counter()
    guard_in = pipeline.guard.inspect(user_text, redact=redact_pii)
    timings["guard_input_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    if guard_in["blocked"]:
        timings["total_ms"] = timings["guard_input_ms"]
        refusal = "Permintaan diblokir oleh TamengNusa Guard karena terindikasi ancaman keamanan."
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req_model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": refusal},
                    "finish_reason": "content_filter",
                }
            ],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "nusastack_audit": {
                "status": "blocked",
                "blocked_at": "guard_input",
                "safe_query": None,
                "guard_input": guard_in,
                "retrieved": [],
                "verification": None,
                "guard_output": None,
                "backend": None,
                "timings_ms": timings,
            },
        }

    safe_query = guard_in["redacted_text"] if redact_pii else user_text
    sanitized_messages = [dict(m) for m in messages]
    if last_user_idx is not None and redact_pii:
        sanitized_messages[last_user_idx]["content"] = safe_query

    retrieved: list[dict[str, Any]] = []
    context = ""
    if corpus:
        t1 = time.perf_counter()
        retrieved = pipeline.retriever.search(safe_query, corpus=list(corpus), top_k=top_k, dim=dim)
        timings["retrieve_ms"] = round((time.perf_counter() - t1) * 1000.0, 2)
        context = "\n\n".join(hit["text"] for hit in retrieved if hit.get("text"))

    t_ag = time.perf_counter()
    agent_res = pipeline.agent.chat(
        sanitized_messages,
        tools=tools,
        context=context or None,
        max_new_tokens=int(max_tokens) if max_tokens is not None else None,
        temperature=float(temperature) if temperature is not None else None,
    )
    timings["agent_ms"] = round((time.perf_counter() - t_ag) * 1000.0, 2)

    candidate_answer = str(agent_res.get("content") or "")
    verification: dict[str, Any] | None = None
    guard_out: dict[str, Any] | None = None
    final_answer = candidate_answer

    if candidate_answer:
        if verify and context.strip():
            t2 = time.perf_counter()
            verification = pipeline.verifier.verify(
                context=context,
                question=safe_query,
                answer=candidate_answer,
                threshold=threshold,
            )
            timings["verify_ms"] = round((time.perf_counter() - t2) * 1000.0, 2)

        t3 = time.perf_counter()
        guard_out = pipeline.guard.inspect(candidate_answer, redact=redact_pii)
        timings["guard_output_ms"] = round((time.perf_counter() - t3) * 1000.0, 2)
        final_answer = guard_out["redacted_text"] if redact_pii else candidate_answer

    timings["total_ms"] = round(sum(timings.values()), 2)

    if guard_out and guard_out["blocked"]:
        status = "blocked"
        blocked_at: str | None = "guard_output"
        finish_reason = "content_filter"
    elif verification is not None and not verification["is_faithful"]:
        status = "hallucination_flagged"
        blocked_at = None
        finish_reason = "tool_calls" if agent_res.get("tool_calls") else "stop"
    else:
        status = "ok"
        blocked_at = None
        finish_reason = "tool_calls" if agent_res.get("tool_calls") else "stop"

    assistant_message: dict[str, Any] = {"role": "assistant", "content": final_answer}
    if agent_res.get("tool_calls"):
        assistant_message["tool_calls"] = [
            {"id": tc["id"], "type": "function", "function": tc["function"]}
            for tc in agent_res["tool_calls"]
        ]

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req_model,
        "choices": [
            {
                "index": 0,
                "message": assistant_message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": agent_res.get("usage", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}),
        "nusastack_audit": {
            "status": status,
            "blocked_at": blocked_at,
            "safe_query": safe_query,
            "guard_input": guard_in,
            "retrieved": retrieved,
            "verification": verification,
            "guard_output": guard_out,
            "backend": agent_res.get("backend"),
            "tool_calls": agent_res.get("tool_calls", []),
            "timings_ms": timings,
        },
    }


def _run_dialect_normalize(pipeline: NusaStackPipeline, body: dict[str, Any]) -> dict[str, Any]:
    text = str(body.get("text") or "")
    dialect = body.get("dialect")
    res = pipeline.dialect.normalize_query(text, dialect=str(dialect) if dialect else None)
    corpus = body.get("corpus")
    if isinstance(corpus, list) and corpus:
        top_k = int(body.get("top_k", 3))
        dim = body.get("dim", 256)
        hits = pipeline.retriever.search(res["rag_query"], corpus=corpus, top_k=top_k, dim=dim)
        res["hits"] = hits
    return res


def _run_specialist_route(pipeline: NusaStackPipeline, body: dict[str, Any]) -> dict[str, Any]:
    query = str(body.get("query") or "")
    dialect_hint = body.get("dialect_hint")
    has_sql_schema = bool(body.get("has_sql_schema", False) or body.get("sql_schema"))
    prefer_8b = body.get("prefer_8b")
    return pipeline.specialists.route(
        query,
        dialect_hint=str(dialect_hint) if dialect_hint else None,
        has_sql_schema=has_sql_schema,
        prefer_8b=bool(prefer_8b) if prefer_8b is not None else None,
    )


def _run_specialist_consult(pipeline: NusaStackPipeline, body: dict[str, Any]) -> dict[str, Any]:
    query = str(body.get("query") or "")
    if not query.strip():
        raise ValueError("`query` must be a non-empty string")
    domain = body.get("domain")
    context = body.get("context")
    corpus = body.get("corpus")
    sql_schema = body.get("sql_schema")
    sql_seed = body.get("sql_seed")
    dialect_hint = body.get("dialect_hint")
    execute_sql = bool(body.get("execute_sql", False))
    prefer_8b = body.get("prefer_8b")
    model_tier = str(body.get("model_tier") or "auto")
    redact_pii = bool(body.get("redact_pii", True))
    use_guard = bool(body.get("guard", False)) or pipeline._guard is not None

    guard_in: dict[str, Any] | None = None
    effective_query = query
    if use_guard:
        guard_in = pipeline.guard.inspect(query, redact=redact_pii)
        if guard_in["blocked"]:
            return {
                "status": "blocked",
                "blocked_at": "guard_input",
                "guard_input": guard_in,
                "domain": str(domain) if domain else "general",
                "answer": "Permintaan diblokir oleh TamengNusa Guard karena terindikasi ancaman keamanan.",
                "safety_alerts": ["GUARD_BLOCKED"],
                "retrieved": [],
            }
        if redact_pii:
            effective_query = guard_in["redacted_text"]

    retrieved: list[dict[str, Any]] = []
    effective_context = str(context) if context else None
    if isinstance(corpus, list) and corpus:
        top_k = int(body.get("top_k", 3))
        dim = body.get("dim", 256)
        retrieved = pipeline.retriever.search(effective_query, corpus=corpus, top_k=top_k, dim=dim)
        if not effective_context:
            effective_context = "\n\n".join(hit["text"] for hit in retrieved if hit.get("text"))

    res = pipeline.specialists.consult(
        effective_query,
        domain=str(domain) if domain else None,
        context=effective_context,
        sql_schema=str(sql_schema) if sql_schema else None,
        sql_seed=str(sql_seed) if sql_seed else None,
        dialect_hint=str(dialect_hint) if dialect_hint else None,
        execute_sql=execute_sql,
        prefer_8b=bool(prefer_8b) if prefer_8b is not None else None,
        model_tier=model_tier,
    )
    res["status"] = "ok"
    res["guard_input"] = guard_in
    res["retrieved"] = retrieved
    return res


def _dispatch_mcp_tool(pipeline: NusaStackPipeline, name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "nusastack_guard":
        return pipeline.guard.inspect(str(args["text"]), redact=bool(args.get("redact", True)))
    if name == "nusastack_retrieve":
        hits = pipeline.retriever.search(
            query=str(args["query"]),
            corpus=list(args["corpus"]),
            top_k=int(args.get("top_k", 3)),
            dim=args.get("dim"),
        )
        return {"hits": hits}
    if name == "nusastack_verify":
        return pipeline.verifier.verify(
            context=str(args["context"]),
            question=str(args.get("question", "")),
            answer=str(args["answer"]),
            threshold=args.get("threshold"),
        )
    if name == "nusastack_pipeline":
        return pipeline.run(
            query=str(args["query"]),
            corpus=list(args["corpus"]),
            answer=args.get("answer"),
            use_agent=bool(args.get("use_agent", False)),
            normalize_dialect=bool(args.get("normalize_dialect", False)),
            top_k=int(args.get("top_k", 3)),
            embed_dim=args.get("dim"),
            redact_pii=bool(args.get("redact_pii", True)),
        )
    if name == "nusastack_doc_extract":
        return pipeline.doc.extract(
            image=str(args["image_path"]),
            prompt=args.get("prompt"),
            doc_type=args.get("doc_type"),
        )
    if name == "nusastack_transcribe":
        if "audio_base64" in args and args["audio_base64"]:
            audio_src: str | bytes = _decode_base64_payload(str(args["audio_base64"]))
        elif "audio_path" in args and args["audio_path"]:
            audio_src = str(args["audio_path"])
        else:
            raise ValueError("nusastack_transcribe requires `audio_path` or `audio_base64`")
        return pipeline.voice.transcribe_and_guard(
            audio_src,
            guard=pipeline.guard,
            redact=bool(args.get("redact", True)),
            max_tokens=int(args.get("max_tokens", 128)),
        )
    if name == "nusastack_agent_chat":
        payload = dict(args)
        if not payload.get("messages") and payload.get("query"):
            payload["messages"] = [{"role": "user", "content": str(payload["query"])}]
        return _run_chat_completions(pipeline, payload)
    if name == "nusastack_speak":
        text = str(args["text"])
        normalize = bool(args.get("normalize", True))
        if bool(args.get("normalize_only", False)):
            return {
                "spoken_text": normalize_for_tts(text, lowercase=True) if normalize else text,
                "text": text,
                "speaker": str(args.get("speaker") or "wanita_standar"),
            }
        sp = pipeline.speak.synthesize_wav(
            text,
            speaker=args.get("speaker"),
            normalize=normalize,
        )
        return {
            "audio_base64": sp["audio_base64"],
            "spoken_text": sp["spoken_text"],
            "speaker": sp["speaker"],
            "sample_rate": sp["sample_rate"],
            "duration_s": sp["duration_s"],
        }
    if name == "nusastack_dialect_normalize":
        return _run_dialect_normalize(pipeline, args)
    if name == "nusastack_route_domain":
        return _run_specialist_route(pipeline, args)
    if name == "nusastack_specialist_consult":
        return _run_specialist_consult(pipeline, args)
    raise KeyError(f"Unknown MCP tool: {name}")


def _make_handler(
    pipeline: NusaStackPipeline,
    ui_dir: Path | None = None,
) -> type[BaseHTTPRequestHandler]:
    resolved_ui = Path(ui_dir).resolve() if ui_dir is not None else None

    class NusaHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_text(self, status: int, text: str) -> None:
            body = text.encode("utf-8")
            self.send_response(status)
            self._send_cors_headers()
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, status: int, data: bytes, content_type: str) -> None:
            self.send_response(status)
            self._send_cors_headers()
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_raw_body(self) -> bytes:
            length = int(self.headers.get("Content-Length", "0"))
            return self.rfile.read(length) if length > 0 else b""

        def _read_json(self) -> dict[str, Any]:
            raw = self._read_raw_body() or b"{}"
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON request body must be an object")
            return parsed

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "service": "nusastack",
                        "version": SERVER_VERSION,
                        "models_count": len(OPENAI_MODELS),
                        "specialist_domains": list(SPECIALIST_DOMAINS),
                        "tools": [t["name"] for t in MCP_TOOLS],
                    },
                )
                return
            if path == "/v1/models":
                self._send_json(HTTPStatus.OK, {"object": "list", "data": OPENAI_MODELS})
                return
            if resolved_ui is not None and path in _UI_STATIC_ASSETS:
                filename, ctype = _UI_STATIC_ASSETS[path]
                target = resolved_ui / filename
                if target.is_file():
                    self._send_bytes(HTTPStatus.OK, target.read_bytes(), ctype)
                    return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown GET path: {self.path}"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                if path == "/v1/audio/transcriptions":
                    self._handle_audio_transcription()
                    return

                body = self._read_json()
                if path == "/v1/audio/speech":
                    self._handle_audio_speech(body)
                    return
                if path == "/v1/dialect/normalize":
                    self._send_json(HTTPStatus.OK, _run_dialect_normalize(pipeline, body))
                    return
                if path == "/v1/specialists/route":
                    self._send_json(HTTPStatus.OK, _run_specialist_route(pipeline, body))
                    return
                if path == "/v1/specialists/consult":
                    self._send_json(HTTPStatus.OK, _run_specialist_consult(pipeline, body))
                    return
                if path == "/v1/guard":
                    res = pipeline.guard.inspect(str(body["text"]), redact=bool(body.get("redact", True)))
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/v1/embed":
                    emb = pipeline.retriever.embed(
                        texts=[str(t) for t in body["texts"]],
                        prefix=str(body.get("prefix", "query: ")),
                        dim=body.get("dim"),
                    )
                    self._send_json(
                        HTTPStatus.OK,
                        {"embeddings": emb.tolist(), "dim": int(emb.shape[1]) if emb.size else 0},
                    )
                    return
                if path == "/v1/retrieve":
                    hits = pipeline.retriever.search(
                        query=str(body["query"]),
                        corpus=list(body["corpus"]),
                        top_k=int(body.get("top_k", 3)),
                        dim=body.get("dim"),
                    )
                    self._send_json(HTTPStatus.OK, {"hits": hits})
                    return
                if path == "/v1/verify":
                    res = pipeline.verifier.verify(
                        context=str(body["context"]),
                        question=str(body.get("question", "")),
                        answer=str(body["answer"]),
                        threshold=body.get("threshold"),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path in ("/v1/pipeline", "/pipeline"):
                    audio_arg: bytes | None = None
                    if body.get("audio_base64"):
                        audio_arg = _decode_base64_payload(str(body["audio_base64"]))
                    res = pipeline.run(
                        query=body.get("query"),
                        corpus=list(body.get("corpus", [])),
                        answer=body.get("answer"),
                        audio=audio_arg,
                        use_agent=bool(body.get("use_agent", False)),
                        normalize_dialect=bool(body.get("normalize_dialect", False)),
                        dialect_hint=body.get("dialect_hint"),
                        synthesize_speech=bool(body.get("synthesize_speech", False)),
                        tts_speaker=str(body.get("tts_speaker") or "wanita_standar"),
                        tools=body.get("tools"),
                        top_k=int(body.get("top_k", 3)),
                        embed_dim=body.get("dim"),
                        verif_threshold=body.get("threshold"),
                        redact_pii=bool(body.get("redact_pii", True)),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/v1/chat/completions":
                    self._send_json(HTTPStatus.OK, _run_chat_completions(pipeline, body))
                    return
                if path == "/mcp":
                    self._handle_mcp(body)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown POST path: {self.path}"})
            except (KeyError, ValueError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except ImportError as exc:
                self._send_json(HTTPStatus.NOT_IMPLEMENTED, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

        def _handle_audio_speech(self, body: dict[str, Any]) -> None:
            raw_input = body.get("input") or body.get("text")
            if not raw_input or not str(raw_input).strip():
                raise ValueError("Missing non-empty `input` text for /v1/audio/speech")

            text = str(raw_input)
            speaker = body.get("voice") or body.get("speaker") or "wanita_standar"
            normalize = bool(body.get("normalize", True))
            response_format = str(body.get("response_format", "wav")).strip().lower()

            if bool(body.get("normalize_only", False)):
                spoken = normalize_for_tts(text, lowercase=True) if normalize else text
                self._send_json(HTTPStatus.OK, {"text": text, "spoken_text": spoken, "speaker": str(speaker)})
                return

            sp = pipeline.speak.synthesize_wav(text, speaker=str(speaker), normalize=normalize)
            if response_format == "json":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "audio_base64": sp["audio_base64"],
                        "spoken_text": sp["spoken_text"],
                        "speaker": sp["speaker"],
                        "sample_rate": sp["sample_rate"],
                        "duration_s": sp["duration_s"],
                    },
                )
                return
            self._send_bytes(HTTPStatus.OK, sp["wav_bytes"], "audio/wav")

        def _handle_audio_transcription(self) -> None:
            ctype = self.headers.get("Content-Type", "")
            raw = self._read_raw_body()

            redact = True
            max_tokens = 128
            response_format = "json"
            audio_bytes: bytes | None = None

            if ctype.lower().startswith("multipart/form-data"):
                files, fields = _parse_multipart_form_data(ctype, raw)
                audio_bytes = files.get("file") or files.get("audio")
                if "redact" in fields:
                    redact = fields["redact"].strip().lower() not in ("0", "false", "no")
                if "max_tokens" in fields and fields["max_tokens"].strip():
                    max_tokens = int(fields["max_tokens"].strip())
                if "response_format" in fields and fields["response_format"].strip():
                    response_format = fields["response_format"].strip().lower()
            else:
                body = json.loads((raw or b"{}").decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("JSON request body must be an object")
                if body.get("audio_base64"):
                    audio_bytes = _decode_base64_payload(str(body["audio_base64"]))
                redact = bool(body.get("redact", True))
                max_tokens = int(body.get("max_tokens", 128))
                response_format = str(body.get("response_format", "json")).lower()

            if not audio_bytes:
                raise ValueError("Missing audio payload (`file` multipart field or `audio_base64` JSON field)")

            res = pipeline.voice.transcribe_and_guard(
                audio_bytes,
                guard=pipeline.guard,
                redact=redact,
                max_tokens=max_tokens,
            )
            out_text = res["safe_text"] if res["safe_text"] is not None else ""
            if response_format == "text":
                self._send_text(HTTPStatus.OK, out_text)
                return

            self._send_json(
                HTTPStatus.OK,
                {
                    "text": out_text,
                    "raw_text": res["text"],
                    "blocked": res["blocked"],
                    "language": res["language"],
                    "duration": res["duration_s"],
                    "guard": res["guard"],
                },
            )

        def _handle_mcp(self, rpc: dict[str, Any]) -> None:
            rpc_id = rpc.get("id")
            method = rpc.get("method")
            params = rpc.get("params") or {}

            def reply(result: Any) -> None:
                self._send_json(HTTPStatus.OK, {"jsonrpc": "2.0", "id": rpc_id, "result": result})

            def rpc_error(code: int, message: str) -> None:
                self._send_json(
                    HTTPStatus.OK,
                    {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": code, "message": message}},
                )

            if method == "initialize":
                reply(
                    {
                        "protocolVersion": MCP_PROTOCOL_VERSION,
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "nusastack", "version": SERVER_VERSION},
                    }
                )
            elif method == "notifications/initialized":
                self._send_json(HTTPStatus.OK, {"jsonrpc": "2.0", "id": rpc_id, "result": {}})
            elif method == "tools/list":
                reply({"tools": MCP_TOOLS})
            elif method == "tools/call":
                tool_name = str(params.get("name", ""))
                tool_args = params.get("arguments") or {}
                try:
                    data = _dispatch_mcp_tool(pipeline, tool_name, tool_args)
                    reply(
                        {
                            "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}],
                            "isError": False,
                        }
                    )
                except KeyError as exc:
                    rpc_error(-32601, str(exc))
            else:
                rpc_error(-32601, f"Unsupported MCP method: {method}")

    return NusaHandler


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def start_server(
    pipeline: NusaStackPipeline,
    host: str = "127.0.0.1",
    port: int = 8765,
    background: bool = False,
    ui_dir: str | Path | None = None,
) -> tuple[ThreadingHTTPServer, threading.Thread | None]:
    """Start the NusaStack OpenAI-compatible REST + MCP HTTP server."""
    ui_path = Path(ui_dir) if ui_dir is not None else None
    server = _ReusableThreadingHTTPServer((host, port), _make_handler(pipeline, ui_dir=ui_path))
    if background:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server, thread
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return server, None
