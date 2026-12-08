"""Zero-dependency stdlib HTTP REST + MCP JSON-RPC 2.0 server for NusaStack."""

from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .pipeline import NusaStackPipeline

MCP_PROTOCOL_VERSION = "2024-11-05"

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
        "description": "Execute the full NusaStack Guard -> Retrieve -> Answer Verify cascade in one call.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "corpus": {"type": "array", "items": {"type": ["string", "object"]}},
                "answer": {"type": "string"},
                "top_k": {"type": "integer", "default": 3},
                "dim": {"type": "integer", "enum": [384, 256, 128, 64], "default": 384},
                "redact_pii": {"type": "boolean", "default": True},
            },
            "required": ["query", "corpus"],
        },
    },
    {
        "name": "nusastack_doc_extract",
        "description": "Extract structured JSON fields from an Indonesian document image path using NusaDoc (Qwen3-VL-4B LoRA).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_path": {"type": "string"},
                "doc_type": {"type": "string"},
                "prompt": {"type": "string"},
            },
            "required": ["image_path"],
        },
    },
]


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
    raise KeyError(f"Unknown MCP tool: {name}")


def _make_handler(pipeline: NusaStackPipeline) -> type[BaseHTTPRequestHandler]:
    class NusaHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON request body must be an object")
            return parsed

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "service": "nusastack",
                        "version": "1.0.0",
                        "tools": [t["name"] for t in MCP_TOOLS],
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown GET path: {self.path}"})

        def do_POST(self) -> None:
            try:
                body = self._read_json()
                if self.path == "/v1/guard":
                    res = pipeline.guard.inspect(str(body["text"]), redact=bool(body.get("redact", True)))
                    self._send_json(HTTPStatus.OK, res)
                    return
                if self.path == "/v1/embed":
                    emb = pipeline.retriever.embed(
                        texts=[str(t) for t in body["texts"]],
                        prefix=str(body.get("prefix", "query: ")),
                        dim=body.get("dim"),
                    )
                    self._send_json(HTTPStatus.OK, {"embeddings": emb.tolist(), "dim": int(emb.shape[1]) if emb.size else 0})
                    return
                if self.path == "/v1/retrieve":
                    hits = pipeline.retriever.search(
                        query=str(body["query"]),
                        corpus=list(body["corpus"]),
                        top_k=int(body.get("top_k", 3)),
                        dim=body.get("dim"),
                    )
                    self._send_json(HTTPStatus.OK, {"hits": hits})
                    return
                if self.path == "/v1/verify":
                    res = pipeline.verifier.verify(
                        context=str(body["context"]),
                        question=str(body.get("question", "")),
                        answer=str(body["answer"]),
                        threshold=body.get("threshold"),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return
                if self.path in ("/v1/pipeline", "/pipeline"):
                    res = pipeline.run(
                        query=str(body["query"]),
                        corpus=list(body["corpus"]),
                        answer=body.get("answer"),
                        top_k=int(body.get("top_k", 3)),
                        embed_dim=body.get("dim"),
                        verif_threshold=body.get("threshold"),
                        redact_pii=bool(body.get("redact_pii", True)),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return
                if self.path == "/mcp":
                    self._handle_mcp(body)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown POST path: {self.path}"})
            except (KeyError, ValueError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except ImportError as exc:
                self._send_json(HTTPStatus.NOT_IMPLEMENTED, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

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
                        "serverInfo": {"name": "nusastack", "version": "1.0.0"},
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
                    reply({"content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}], "isError": False})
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
) -> tuple[ThreadingHTTPServer, threading.Thread | None]:
    """Start the NusaStack REST + MCP HTTP server."""
    server = _ReusableThreadingHTTPServer((host, port), _make_handler(pipeline))
    if background:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server, thread
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return server, None
