"""Hugging Face Docker Space entrypoint running the real NusaStack REST + MCP server."""

from __future__ import annotations

import os
from pathlib import Path

from nusastack import NusaStackPipeline
from nusastack.server import start_server


def main() -> None:
    host = os.environ.get("NUSASTACK_HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", os.environ.get("NUSASTACK_PORT", "7860")))
    ui_dir = Path(__file__).resolve().parent / "static"

    pipeline = NusaStackPipeline(
        agent_mode=os.environ.get("NUSASTACK_AGENT_MODE", "fallback"),
        dialect_mode=os.environ.get("NUSASTACK_DIALECT_MODE", "fallback"),
        specialist_mode=os.environ.get("NUSASTACK_SPECIALIST_MODE", "fallback"),
        verify_hashes=True,
        lazy=True,
    )
    print(f"Starting NusaStack Live API Space on http://{host}:{port} (lazy ONNX + UI={ui_dir})")
    start_server(pipeline, host=host, port=port, background=False, ui_dir=ui_dir)


if __name__ == "__main__":
    main()
