"""Command-line interface for NusaStack v2.4 SDK, Quickstart Wizard, Cross-Platform Bundler, Diagnostics & HTTP/MCP Server."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ._version import __version__
from .pipeline import NusaStackPipeline
from .server import start_server
from .speak import normalize_for_tts
from .specialists import SPECIALIST_DOMAINS
from .wizard import (
    BUNDLE_OS_TARGETS,
    BUNDLE_PROFILES,
    INIT_PRESETS,
    PRESET_SPECS,
    format_doctor_report,
    generate_bundle,
    run_doctor,
    scaffold_project,
)


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--guard-dir", default=None, help="Local directory for TamengNusa ONNX bundle")
    parser.add_argument("--embed-dir", default=None, help="Local directory for NusaRAG ONNX bundle")
    parser.add_argument("--verif-dir", default=None, help="Local directory for NusaVerif ONNX bundle")
    parser.add_argument("--doc-dir", default=None, help="Local directory for NusaDoc LoRA adapter")
    parser.add_argument("--voice-dir", default=None, help="Local directory for NusaVoice Whisper ONNX bundle")
    parser.add_argument("--speak-dir", default=None, help="Local directory for NusaSpeak SpeechT5 ONNX bundle")
    parser.add_argument("--agent-dir", default=None, help="Local directory for NusaAgent LoRA adapter")
    parser.add_argument("--agent-url", default=None, help="OpenAI-compatible NusaAgent endpoint URL")
    parser.add_argument(
        "--agent-mode",
        default="auto",
        choices=["auto", "http", "local", "fallback"],
        help="NusaAgent inference mode",
    )
    parser.add_argument("--dialect-url", default=None, help="OpenAI-compatible NusaDialek endpoint URL")
    parser.add_argument(
        "--dialect-mode",
        default="auto",
        choices=["auto", "http", "local", "fallback"],
        help="NusaDialek inference mode",
    )
    parser.add_argument("--specialist-url", default=None, help="OpenAI-compatible vertical specialist endpoint URL")
    parser.add_argument(
        "--specialist-mode",
        default="auto",
        choices=["auto", "http", "fallback"],
        help="Vertical specialist advisor mode",
    )
    parser.add_argument("--no-verify-hashes", action="store_true", help="Skip SHA-256 verification on load")


def _build_pipeline(args: argparse.Namespace) -> NusaStackPipeline:
    return NusaStackPipeline(
        guard_dir=args.guard_dir,
        embed_dir=args.embed_dir,
        verif_dir=args.verif_dir,
        doc_dir=args.doc_dir,
        voice_dir=args.voice_dir,
        speak_dir=args.speak_dir,
        agent_dir=args.agent_dir,
        agent_endpoint_url=args.agent_url,
        agent_mode=getattr(args, "mode", None) or args.agent_mode,
        dialect_endpoint_url=args.dialect_url,
        dialect_mode=args.dialect_mode,
        specialist_endpoint_url=args.specialist_url,
        specialist_mode=getattr(args, "consult_mode", None) or args.specialist_mode,
        verify_hashes=not args.no_verify_hashes,
    )


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def _resolve_init_options(args: argparse.Namespace) -> tuple[str, Path]:
    preset = args.preset
    out_dir_arg = args.out_dir
    interactive = (not args.non_interactive) and sys.stdin.isatty()

    if interactive and preset is None:
        print("Select a NusaStack starter preset:")
        for idx, name in enumerate(INIT_PRESETS, start=1):
            print(f"  [{idx}] {name} — {PRESET_SPECS[name]['title']}")
        try:
            choice = input("Preset [umkm]: ").strip().lower()
        except EOFError:
            choice = ""
        if choice.isdigit() and 1 <= int(choice) <= len(INIT_PRESETS):
            preset = INIT_PRESETS[int(choice) - 1]
        elif choice in INIT_PRESETS:
            preset = choice
        else:
            preset = "umkm"
    elif preset is None:
        preset = "umkm"

    if interactive and out_dir_arg is None:
        default_dir = f"./nusastack-{preset}"
        try:
            entered = input(f"Output directory [{default_dir}]: ").strip()
        except EOFError:
            entered = ""
        out_dir_arg = entered or default_dir
    elif out_dir_arg is None:
        out_dir_arg = f"./nusastack-{preset}"

    return preset, Path(out_dir_arg)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nusastack",
        description=f"NusaStack v{__version__} Indonesian Sovereign AI CLI (15-Model Ecosystem)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Scaffold a ready-to-run NusaStack starter project")
    p_init.add_argument("--preset", default=None, choices=list(INIT_PRESETS), help="Starter project preset")
    p_init.add_argument("--out-dir", default=None, help="Target directory for scaffolded project")
    p_init.add_argument("--non-interactive", action="store_true", help="Do not prompt for interactive input")
    p_init.add_argument("--json", action="store_true", help="Print JSON output")

    p_bundle = sub.add_parser(
        "bundle",
        help="Generate a one-click cross-platform (Linux/macOS/Windows) Ollama + Docker + MCP setup bundle",
    )
    p_bundle.add_argument("--profile", default="umkm", choices=list(BUNDLE_PROFILES), help="Bundle profile")
    p_bundle.add_argument("--os", dest="target_os", default="all", choices=list(BUNDLE_OS_TARGETS), help="Target OS script(s)")
    p_bundle.add_argument("--out-dir", default=None, help="Target output directory for generated bundle")
    p_bundle.add_argument("--non-interactive", action="store_true", help="Non-interactive mode")
    p_bundle.add_argument("--json", action="store_true", help="Print JSON output")

    p_doc = sub.add_parser("doctor", help="Check Python, onnxruntime, registry SHA-256s, HF cache & Ollama")
    p_doc.add_argument("--json", action="store_true", help="Print JSON diagnostics")
    p_doc.add_argument("--ollama-timeout", type=float, default=1.5, help="Optional Ollama HTTP check timeout (seconds)")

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

    p_sp = sub.add_parser("speak", help="Normalize Indonesian text or synthesize 16 kHz WAV via NusaSpeak ONNX")
    _add_model_args(p_sp)
    p_sp.add_argument("--text", required=True)
    p_sp.add_argument("--speaker", default="wanita_standar")
    p_sp.add_argument("--out-wav", default=None, help="Output WAV path (omit with --normalize-only)")
    p_sp.add_argument("--normalize-only", action="store_true")

    p_dl = sub.add_parser("dialect", help="Normalize regional/code-switched query to structured JSON via NusaDialek")
    _add_model_args(p_dl)
    p_dl.add_argument("--text", required=True)
    p_dl.add_argument("--dialect", default=None)

    p_rt = sub.add_parser("route", help="Route an Indonesian query across vertical specialist domains")
    _add_model_args(p_rt)
    p_rt.add_argument("--query", required=True)
    p_rt.add_argument("--dialect-hint", default=None)
    p_rt.add_argument("--has-sql-schema", action="store_true")

    p_cs = sub.add_parser(
        "consult",
        help="Consult NusaHukum/NusaMed/NusaFin/NusaCode/NusaAgri/NusaEdu/NusaDialek with built-in safety guards",
    )
    _add_model_args(p_cs)
    p_cs.add_argument("--query", required=True)
    p_cs.add_argument("--domain", default="auto", choices=["auto", *SPECIALIST_DOMAINS])
    p_cs.add_argument("--context", default=None)
    p_cs.add_argument("--sql-schema", default=None)
    p_cs.add_argument("--sql-seed", default=None)
    p_cs.add_argument("--dialect-hint", default=None)
    p_cs.add_argument("--execute-sql", action="store_true")
    p_cs.add_argument("--mode", dest="consult_mode", default=None, choices=["auto", "http", "fallback"])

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
    p_pipe.add_argument("--normalize-dialect", action="store_true")
    p_pipe.add_argument("--top-k", type=int, default=3)
    p_pipe.add_argument("--dim", type=int, default=384, choices=[384, 256, 128, 64])

    p_srv = sub.add_parser("serve", help="Start OpenAI-compatible HTTP REST + MCP JSON-RPC 2.0 server")
    _add_model_args(p_srv)
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8765)
    p_srv.add_argument("--ui-dir", default=None, help="Optional static UI directory served at GET /")

    args = parser.parse_args(argv)
    if args.command == "init":
        preset, out_dir = _resolve_init_options(args)
        res = scaffold_project(preset, out_dir)
        if args.json:
            _print_json(res)
        else:
            print(f"Scaffolded NusaStack '{res['preset']}' project in {res['out_dir']}")
            for fpath in res["files"]:
                print(f"  - {fpath}")
            print("Next steps: cd " + res["out_dir"] + " && python3 demo_app.py")
        return 0

    if args.command == "bundle":
        res = generate_bundle(
            profile=args.profile,
            target_os=args.target_os,
            out_dir=args.out_dir,
        )
        if args.json:
            _print_json(res)
        else:
            print(f"Generated NusaStack '{res['profile']}' bundle (os={res['os']}) in {res['out_dir']}")
            for fpath in res["files"]:
                print(f"  - {fpath}")
        return 0

    if args.command == "doctor":
        report = run_doctor(ollama_timeout=args.ollama_timeout)
        if args.json:
            _print_json(report)
        else:
            print(format_doctor_report(report))
        return 0 if report["ok"] else 1

    if args.command == "speak" and args.normalize_only:
        _print_json({"text": args.text, "spoken_text": normalize_for_tts(args.text, lowercase=True)})
        return 0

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
    elif args.command == "speak":
        sp = pipe.speak.synthesize_wav(args.text, speaker=args.speaker)
        if args.out_wav:
            Path(args.out_wav).write_bytes(sp["wav_bytes"])
        _print_json(
            {
                "speaker": sp["speaker"],
                "spoken_text": sp["spoken_text"],
                "sample_rate": sp["sample_rate"],
                "duration_s": sp["duration_s"],
                "out_wav": args.out_wav,
            }
        )
    elif args.command == "dialect":
        _print_json(pipe.dialect.normalize_query(args.text, dialect=args.dialect))
    elif args.command == "route":
        _print_json(
            pipe.specialists.route(
                args.query,
                dialect_hint=args.dialect_hint,
                has_sql_schema=args.has_sql_schema,
            )
        )
    elif args.command == "consult":
        _print_json(
            pipe.specialists.consult(
                args.query,
                domain=args.domain,
                context=args.context,
                sql_schema=args.sql_schema,
                sql_seed=args.sql_seed,
                dialect_hint=args.dialect_hint,
                execute_sql=args.execute_sql,
            )
        )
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
                normalize_dialect=args.normalize_dialect,
                top_k=args.top_k,
                embed_dim=args.dim,
            )
        )
    elif args.command == "serve":
        print(f"Serving NusaStack v{__version__} REST + OpenAI + MCP at http://{args.host}:{args.port} (/health, /v1/*, /mcp)")
        start_server(pipe, host=args.host, port=args.port, background=False, ui_dir=args.ui_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
