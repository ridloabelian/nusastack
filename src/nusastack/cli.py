"""Command-line interface for NusaStack v2.0 SDK and local HTTP/MCP server."""

from __future__ import annotations

import argparse
import json
from typing import Any

from .pipeline import NusaStackPipeline
from .server import start_server


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--guard-dir", default=None, help="Local directory for TamengNusa ONNX bundle")
    parser.add_argument("--embed-dir", default=None, help="Local directory for NusaRAG ONNX bundle")
    parser.add_argument("--verif-dir", default=None, help="Local directory for NusaVerif ONNX bundle")
    parser.add_argument("--doc-dir", default=None, help="Local directory for NusaDoc LoRA adapter")
    parser.add_argument("--voice-dir", default=None, help="Local directory for NusaVoice Whisper ONNX bundle")
    parser.add_argument("--agent-dir", default=None, help="Local directory for NusaAgent LoRA adapter")
    parser.add_argument("--agent-url", default=None, help="OpenAI-compatible NusaAgent endpoint URL")
    parser.add_argument(
        "--agent-mode",
        default="auto",
        choices=["auto", "http", "local", "fallback"],
        help="NusaAgent inference mode",
    )
    parser.add_argument("--no-verify-hashes", action="store_true", help="Skip SHA-256 verification on load")


def _build_pipeline(args: argparse.Namespace) -> NusaStackPipeline:
    return NusaStackPipeline(
        guard_dir=args.guard_dir,
        embed_dir=args.embed_dir,
        verif_dir=args.verif_dir,
        doc_dir=args.doc_dir,
        voice_dir=args.voice_dir,
        agent_dir=args.agent_dir,
        agent_endpoint_url=args.agent_url,
        agent_mode=getattr(args, "mode", None) or args.agent_mode,
        verify_hashes=not args.no_verify_hashes,
    )


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nusastack", description="NusaStack v2.0 Indonesian Sovereign AI CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_guard = sub.add_parser("guard", help="Run threat & UU-PDP PII inspection")
    _add_model_args(p_guard)
    p_guard.add_argument("--text", required=True)
    p_guard.add_argument("--no-redact", action="store_true")

    p_ret = sub.add_parser("retrieve", help="Retrieve top-k passages for an Indonesian query")
    _add_model_args(p_ret)
    p_ret.add_argument("--query", required=True)
    p_ret.add_argument("--doc", action="append", required=True, help="Corpus passage (repeatable)")
    p_ret.add_argument("--top-k", type=int, default=3)
    p_ret.add_argument("--dim", type=int, default=384, choices=[384, 256, 128, 64])

    p_ver = sub.add_parser("verify", help="Verify RAG answer faithfulness span-by-span")
    _add_model_args(p_ver)
    p_ver.add_argument("--context", required=True)
    p_ver.add_argument("--question", default="")
    p_ver.add_argument("--answer", required=True)
    p_ver.add_argument("--threshold", type=float, default=None)

    p_tr = sub.add_parser("transcribe", help="Transcribe Indonesian WAV audio using NusaVoice ONNX")
    _add_model_args(p_tr)
    p_tr.add_argument("--audio", required=True, help="Path to WAV file")
    p_tr.add_argument("--guard", action="store_true", help="Run TamengNusa Guard on the transcript")
    p_tr.add_argument("--no-redact", action="store_true")
    p_tr.add_argument("--max-tokens", type=int, default=128)

    p_chat = sub.add_parser("chat", help="Run guarded RAG + NusaAgent synthesis + NusaVerif audit")
    _add_model_args(p_chat)
    p_chat.add_argument("--query", required=True)
    p_chat.add_argument("--doc", action="append", default=[], help="Optional corpus passage (repeatable)")
    p_chat.add_argument("--mode", default=None, choices=["auto", "http", "local", "fallback"])
    p_chat.add_argument("--top-k", type=int, default=3)
    p_chat.add_argument("--dim", type=int, default=384, choices=[384, 256, 128, 64])
    p_chat.add_argument("--no-verify", action="store_true")

    p_pipe = sub.add_parser("pipeline", help="Run full Guard -> Retrieve -> Verify pipeline")
    _add_model_args(p_pipe)
    p_pipe.add_argument("--query", default=None)
    p_pipe.add_argument("--audio", default=None, help="Optional WAV audio query path")
    p_pipe.add_argument("--doc", action="append", default=[])
    p_pipe.add_argument("--answer", default=None)
    p_pipe.add_argument("--use-agent", action="store_true")
    p_pipe.add_argument("--top-k", type=int, default=3)
    p_pipe.add_argument("--dim", type=int, default=384, choices=[384, 256, 128, 64])

    p_srv = sub.add_parser("serve", help="Start OpenAI-compatible HTTP REST + MCP JSON-RPC 2.0 server")
    _add_model_args(p_srv)
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8765)

    args = parser.parse_args(argv)
    pipe = _build_pipeline(args)

    if args.command == "guard":
        _print_json(pipe.guard.inspect(args.text, redact=not args.no_redact))
    elif args.command == "retrieve":
        _print_json({"hits": pipe.retriever.search(args.query, corpus=args.doc, top_k=args.top_k, dim=args.dim)})
    elif args.command == "verify":
        _print_json(pipe.verifier.verify(args.context, args.question, args.answer, threshold=args.threshold))
    elif args.command == "transcribe":
        if args.guard:
            _print_json(
                pipe.voice.transcribe_and_guard(
                    args.audio,
                    guard=pipe.guard,
                    redact=not args.no_redact,
                    max_tokens=args.max_tokens,
                )
            )
        else:
            _print_json(pipe.voice.transcribe(args.audio, max_tokens=args.max_tokens))
    elif args.command == "chat":
        _print_json(
            pipe.run(
                query=args.query,
                corpus=args.doc,
                use_agent=True,
                top_k=args.top_k,
                embed_dim=args.dim,
                verify_answer=not args.no_verify,
            )
        )
    elif args.command == "pipeline":
        _print_json(
            pipe.run(
                query=args.query,
                audio=args.audio,
                corpus=args.doc,
                answer=args.answer,
                use_agent=args.use_agent,
                top_k=args.top_k,
                embed_dim=args.dim,
            )
        )
    elif args.command == "serve":
        print(f"Serving NusaStack v2.0 REST + OpenAI + MCP at http://{args.host}:{args.port} (/health, /v1/*, /mcp)")
        start_server(pipe, host=args.host, port=args.port, background=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
