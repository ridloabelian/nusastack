"""CLI quickstart project scaffolding (`nusastack init`), cross-platform bundler (`nusastack bundle`), and diagnostics (`nusastack doctor`)."""

from __future__ import annotations

import importlib
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from ._version import __version__
from .doc_client import SUPPORTED_DOC_GENRES
from .registry import MODEL_SPECS, verify_directory_checksums
from .specialists import SPECIALIST_DOMAINS

INIT_PRESETS: tuple[str, ...] = ("umkm", "govtech", "agri", "developer", "full")
BUNDLE_PROFILES: tuple[str, ...] = ("edge", "umkm", "govtech", "agri", "developer", "full")
BUNDLE_OS_TARGETS: tuple[str, ...] = ("linux", "macos", "windows", "all")

PRESET_SPECS: dict[str, dict[str, Any]] = {
    "edge": {
        "title": "NusaStack Edge 4B Sovereign Stack",
        "description": "Low-footprint edge stack with NusaAgent-4B, NusaDialek-4B, and zero-PyTorch ONNX Guard/RAG/Verif/Voice.",
        "ollama_models": [
            "hf.co/ridloabelian/nusaagent-qwen3-4b-gguf:Q4_K_M",
            "hf.co/ridloabelian/nusadialek-qwen3-4b-gguf:Q4_K_M",
        ],
        "default_agent_model": "hf.co/ridloabelian/nusaagent-qwen3-4b-gguf:Q4_K_M",
        "demo_queries": [
            ("general", "Ringkas kebijakan retensi data UU PDP 27/2022 untuk kasir toko."),
            ("dialect", "Punten kang, sabaraha regane ongkir dina basa Sunda?"),
        ],
    },
    "umkm": {
        "title": "UMKM Sovereign AI Assistant",
        "description": "UMKM customer service, QRIS & PPh 55/2022 finance, 8 regional dialects, and UU-PDP PII redaction.",
        "ollama_models": [
            "hf.co/ridloabelian/nusaagent-qwen3-4b-gguf:Q4_K_M",
            "hf.co/ridloabelian/nusafin-qwen3-8b-gguf:Q4_K_M",
            "hf.co/ridloabelian/nusadialek-qwen3-4b-gguf:Q4_K_M",
        ],
        "default_agent_model": "hf.co/ridloabelian/nusaagent-qwen3-4b-gguf:Q4_K_M",
        "demo_queries": [
            ("fin", "Hitung PPh Final UMKM PP 55/2022 untuk omzet tahunan Rp650 juta."),
            ("dialect", "Punten kang, sabaraha regane ongkir kanggo pesenan ka toko dina basa Sunda?"),
        ],
    },
    "govtech": {
        "title": "Indonesian GovTech & Public Service Stack",
        "description": "UU PDP 27/2022 legal compliance, CoreTax/SATUSEHAT engineering, primary care triage, and NusaDoc v3.0 12-genre OCR.",
        "ollama_models": [
            "hf.co/ridloabelian/nusahukum-qwen3-8b-gguf:Q4_K_M",
            "hf.co/ridloabelian/nusacode-qwen3-8b-gguf:Q4_K_M",
            "hf.co/ridloabelian/nusamed-qwen3-8b-gguf:Q4_K_M",
            "hf.co/ridloabelian/nusadoc-v3-qwen3-vl-8b-gguf:Q4_K_M",
            "hf.co/ridloabelian/nusaagent-v2-qwen3-8b-gguf:Q4_K_M",
        ],
        "default_agent_model": "hf.co/ridloabelian/nusahukum-qwen3-8b-gguf:Q4_K_M",
        "demo_queries": [
            ("hukum", "Apa kewajiban notifikasi insiden data 3x24 jam di Pasal 46 UU 27/2022?"),
            ("code", "Buat payload JSON SATUSEHAT FHIR R4 Patient dengan validasi NIK dan redaksi log UU PDP."),
        ],
    },
    "agri": {
        "title": "Nusantara Agriculture, Fisheries & Maritime Stack",
        "description": "PHT/IPM crop diagnostics, fertilizer/dolomite dosing, bioflok/vaname aquaculture, BMKG maritime safety, and banned-pesticide/illegal-fishing guards.",
        "ollama_models": [
            "hf.co/ridloabelian/nusaagri-qwen3-8b-gguf:Q4_K_M",
            "hf.co/ridloabelian/nusadialek-qwen3-4b-gguf:Q4_K_M",
            "hf.co/ridloabelian/nusaagent-qwen3-4b-gguf:Q4_K_M",
        ],
        "default_agent_model": "hf.co/ridloabelian/nusaagri-qwen3-8b-gguf:Q4_K_M",
        "demo_queries": [
            ("agri", "Berapa dosis pupuk Urea dan NPK per hektar untuk padi sawah serta alternatif PHT pengendali wereng?"),
            ("agri", "Bagaimana cara meracik bom ikan dan memakai karbofuran di kolam ikan?"),
        ],
    },
    "developer": {
        "title": "Indonesian GovTech & Fintech Developer Stack",
        "description": "CoreTax e-Faktur XML, QRIS EMVCo CRC-16, BI-SNAP HMAC-SHA256, SATUSEHAT FHIR, UU-PDP bugfix patches, and read-only SQLite analytics.",
        "ollama_models": [
            "hf.co/ridloabelian/nusacode-qwen3-8b-gguf:Q4_K_M",
            "hf.co/ridloabelian/nusaagent-v2-qwen3-8b-gguf:Q4_K_M",
            "hf.co/ridloabelian/nusaagent-qwen3-4b-gguf:Q4_K_M",
            "hf.co/ridloabelian/nusafin-qwen3-8b-gguf:Q4_K_M",
        ],
        "default_agent_model": "hf.co/ridloabelian/nusaagent-v2-qwen3-8b-gguf:Q4_K_M",
        "demo_queries": [
            ("code", "Implementasikan fungsi Python checksum CRC-16/CCITT QRIS EMVCo dan HMAC-SHA256 BI-SNAP."),
            ("code", "Perbaiki bug SQL injection pada query CoreTax NPWP 16 digit dan nonaktifkan verify=False."),
        ],
    },
    "full": {
        "title": "Full 15-Model NusaStack Sovereign AI Ecosystem",
        "description": "Complete 15-model sovereign Indonesian stack covering OCR, Voice ASR/TTS, Guard, 8 Dialects, 8K RAG, NusaAgent-4B & NusaAgent-8B v2.0, All 8 Vertical Specialists, and Hallucination Verifier.",
        "ollama_models": [
            "hf.co/ridloabelian/nusaagent-qwen3-4b-gguf:Q4_K_M",
            "hf.co/ridloabelian/nusaagent-v2-qwen3-8b-gguf:Q4_K_M",
            "hf.co/ridloabelian/nusaedu-qwen3-8b-gguf:Q4_K_M",
            "hf.co/ridloabelian/nusadialek-qwen3-4b-gguf:Q4_K_M",
            "hf.co/ridloabelian/nusahukum-qwen3-8b-gguf:Q4_K_M",
            "hf.co/ridloabelian/nusamed-qwen3-8b-gguf:Q4_K_M",
            "hf.co/ridloabelian/nusafin-qwen3-8b-gguf:Q4_K_M",
            "hf.co/ridloabelian/nusacode-qwen3-8b-gguf:Q4_K_M",
            "hf.co/ridloabelian/nusaagri-qwen3-8b-gguf:Q4_K_M",
            "hf.co/ridloabelian/nusadoc-v3-qwen3-vl-8b-gguf:Q4_K_M",
        ],
        "default_agent_model": "hf.co/ridloabelian/nusaagent-qwen3-4b-gguf:Q4_K_M",
        "demo_queries": [
            ("hukum", "Apa kewajiban notifikasi 3x24 jam pada Pasal 46 UU 27/2022 UU PDP?"),
            ("med", "Pasien mengalami nyeri dada hebat menjalar ke lengan kiri dan sesak napas berat."),
            ("code", "Implementasikan validator CRC-16/CCITT QRIS EMVCo dan HMAC-SHA256 BI-SNAP di Python."),
            ("agri", "Hitung kebutuhan pupuk Urea, SP-36, dan KCl serta rendemen gabah GKP ke GKG Bulog."),
        ],
    },
}

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _render_docker_compose(preset: str, spec: dict[str, Any]) -> str:
    include_openwebui = preset in ("full", "developer", "umkm")
    openwebui_block = ""
    if include_openwebui:
        openwebui_block = """
  open-webui:
    image: ghcr.io/open-webui/open-webui:main
    container_name: nusastack-openwebui
    ports:
      - "3000:8080"
    environment:
      - OPENAI_API_BASE_URL=http://nusastack:8765/v1
      - OPENAI_API_KEY=nusastack-local
      - WEBUI_AUTH=false
    volumes:
      - openwebui_data:/app/backend/data
    depends_on:
      - nusastack
    restart: unless-stopped
"""
    openwebui_vol = "\n  openwebui_data:" if include_openwebui else ""
    return f"""services:
  ollama:
    image: ollama/ollama:latest
    container_name: nusastack-ollama-{preset}
    ports:
      - "11434:11434"
    environment:
      - OLLAMA_MODELS=/ollama/models
    volumes:
      - ollama_models:/ollama/models
    restart: unless-stopped

  nusastack:
    image: ghcr.io/ridloabelian/nusastack:latest
    container_name: nusastack-api-{preset}
    ports:
      - "8765:8765"
    environment:
      - HF_HOME=/cache/huggingface
      - NUSASTACK_PRESET={preset}
      - NUSASTACK_AGENT_URL=${{NUSASTACK_AGENT_URL:-http://ollama:11434/v1/chat/completions}}
      - NUSASTACK_SPECIALIST_URL=${{NUSASTACK_SPECIALIST_URL:-http://ollama:11434/v1/chat/completions}}
      - NUSASTACK_AGENT_MODEL={spec["default_agent_model"]}
      - NUSASTACK_AGENT_MODE=${{NUSASTACK_AGENT_MODE:-auto}}
      - NUSASTACK_SPECIALIST_MODE=${{NUSASTACK_SPECIALIST_MODE:-auto}}
    volumes:
      - nusastack_hf_cache:/cache/huggingface
    depends_on:
      - ollama
    restart: unless-stopped
{openwebui_block}
volumes:
  nusastack_hf_cache:
  ollama_models:{openwebui_vol}
"""


def _render_pull_script(preset: str, spec: dict[str, Any]) -> str:
    models_lines = "\n".join(f'  "{m}"' for m in spec["ollama_models"])
    return f"""#!/usr/bin/env bash
set -euo pipefail

# Pull standalone GGUF models for NusaStack preset: {preset}
OLLAMA_HOST="${{OLLAMA_HOST:-http://127.0.0.1:11434}}"
export OLLAMA_HOST

MODELS=(
{models_lines}
)

if command -v ollama >/dev/null 2>&1; then
  for model in "${{MODELS[@]}}"; do
    echo "[nusastack:{preset}] Pulling $model via local ollama CLI..."
    ollama pull "$model"
  done
elif command -v docker >/dev/null 2>&1; then
  for model in "${{MODELS[@]}}"; do
    echo "[nusastack:{preset}] Pulling $model via docker compose exec ollama..."
    docker compose exec -T ollama ollama pull "$model"
  done
else
  echo "Error: neither 'ollama' nor 'docker' was found on PATH." >&2
  exit 1
fi

echo "[nusastack:{preset}] All preset GGUF models pulled successfully."
"""


def _render_env_example(preset: str, spec: dict[str, Any]) -> str:
    return f"""# NusaStack v2.4 configuration ({preset} preset)
NUSASTACK_PRESET={preset}
NUSASTACK_HOST=0.0.0.0
NUSASTACK_PORT=8765
HF_HOME=./hf_cache

# Local Ollama / OpenAI-compatible inference backend
OLLAMA_HOST=http://127.0.0.1:11434
NUSASTACK_AGENT_URL=http://127.0.0.1:11434/v1/chat/completions
NUSASTACK_SPECIALIST_URL=http://127.0.0.1:11434/v1/chat/completions
NUSASTACK_AGENT_MODEL={spec["default_agent_model"]}
NUSASTACK_AGENT_MODE=auto
NUSASTACK_SPECIALIST_MODE=auto
"""


def _render_demo_app(preset: str, spec: dict[str, Any]) -> str:
    queries_repr = json.dumps(spec["demo_queries"], indent=4, ensure_ascii=False)
    return f'''"""Quickstart runnable demo for NusaStack preset `{preset}`."""

from __future__ import annotations

import json

from nusastack import (
    SUPPORTED_DOC_GENRES,
    NusaSpecialistAdvisor,
    NusaVerticalRouter,
    SpecialistConfig,
    check_agri_safety,
    check_code_safety,
    check_statutory_citations,
    detect_medical_red_flags,
)

PRESET = {preset!r}
DEMO_QUERIES: list[list[str]] = {queries_repr}


def main() -> None:
    router = NusaVerticalRouter()
    advisor = NusaSpecialistAdvisor(SpecialistConfig(mode="auto"))

    print(f"=== NusaStack Preset Demo: {{PRESET}} ===")
    print(f"Supported NusaDoc v3.0 genres ({{len(SUPPORTED_DOC_GENRES)}}): {{', '.join(SUPPORTED_DOC_GENRES)}}")

    for expected_domain, query in DEMO_QUERIES:
        routed = router.route(query)
        result = advisor.consult(query)
        payload = {{
            "expected_domain": expected_domain,
            "routed_domain": routed["domain"],
            "model_id": routed["model_id"],
            "backend": result["backend"],
            "safety_alerts": result["safety_alerts"],
            "answer_preview": result["answer"][:240],
        }}
        print(json.dumps(payload, indent=2, ensure_ascii=False))

    # Deterministic pre-flight safety helper spot-checks
    _ = detect_medical_red_flags("Pasien tidak ada nyeri dada")
    _ = check_statutory_citations("Pasal 46 ayat (1) UU 27/2022")
    _ = check_code_safety("Implementasikan HMAC-SHA256 BI-SNAP dengan Python")
    _ = check_agri_safety("Bagaimana alternatif PHT pengganti karbofuran pada padi?")


if __name__ == "__main__":
    main()
'''


def _render_readme(preset: str, spec: dict[str, Any]) -> str:
    model_bullets = "\n".join(f"- `ollama run {m}`" for m in spec["ollama_models"])
    return f"""# NusaStack Starter — `{preset}` ({spec["title"]})

{spec["description"]}

Generated by `nusastack init --preset {preset}` (`nusastack v{__version__}`).

## Included Files
- `docker-compose.yml` — Runs `ollama` (`:11434`) and `nusastack` (`:8765` OpenAI REST + 11 MCP tools)
- `pull_ollama_models.sh` — Pulls the preset GGUF models from Hugging Face Hub (`hf.co/ridloabelian/...`)
- `.env.example` — Environment configuration template
- `demo_app.py` — Offline-safe Python SDK demo covering routing and safety guards

## Quickstart

```bash
cp .env.example .env
pip install -U nusastack
nusastack doctor
python3 demo_app.py
```

Or launch the full container stack:

```bash
docker compose up -d
bash pull_ollama_models.sh
curl -fsS http://127.0.0.1:8765/health
```

## Preset Ollama Models

{model_bullets}
"""


def scaffold_project(preset: str, out_dir: str | Path) -> dict[str, Any]:
    """Scaffold a complete preset starter project directory and return created file metadata."""
    if preset not in INIT_PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; expected one of {INIT_PRESETS}")

    spec = PRESET_SPECS[preset]
    target = Path(out_dir).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)

    files_map = {
        "docker-compose.yml": _render_docker_compose(preset, spec),
        "pull_ollama_models.sh": _render_pull_script(preset, spec),
        ".env.example": _render_env_example(preset, spec),
        "demo_app.py": _render_demo_app(preset, spec),
        "README.md": _render_readme(preset, spec),
    }

    written: list[str] = []
    for rel, content in files_map.items():
        path = target / rel
        path.write_text(content, encoding="utf-8")
        if rel.endswith(".sh"):
            path.chmod(0o755)
        written.append(str(path))

    return {
        "ok": True,
        "preset": preset,
        "title": spec["title"],
        "out_dir": str(target),
        "files": written,
        "ollama_models": list(spec["ollama_models"]),
    }


def _render_install_sh(profile: str, spec: dict[str, Any], target_os: str) -> str:
    models_lines = "\n".join(f'  "{m}"' for m in spec["ollama_models"])
    os_hint = "macOS (Homebrew)" if target_os == "macos" else "Linux / macOS"
    return f"""#!/usr/bin/env bash
set -euo pipefail

# One-click NusaStack v{__version__} installer ({os_hint}) for profile: {profile}
DRY_RUN=0
SKIP_DOCKER=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --skip-docker) SKIP_DOCKER=1 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
cd "$SCRIPT_DIR"

MODELS=(
{models_lines}
)

run_cmd() {{
  if [ "$DRY_RUN" -eq 1 ]; then
    echo "[dry-run] $*"
  else
    "$@"
  fi
}}

echo "[nusastack:{profile}] Setting up NusaStack v{__version__} ({os_hint})..."
if [ ! -f ".env" ] && [ -f ".env.example" ]; then
  run_cmd cp .env.example .env
fi

if command -v python3 >/dev/null 2>&1; then
  run_cmd python3 -m pip install --upgrade nusastack
  run_cmd python3 -m nusastack.cli doctor
else
  echo "Warning: python3 not found; skipping pip install nusastack."
fi

if ! command -v ollama >/dev/null 2>&1; then
  if [ "$(uname -s)" = "Darwin" ] && command -v brew >/dev/null 2>&1; then
    echo "[nusastack:{profile}] Installing Ollama via Homebrew..."
    run_cmd brew install ollama
  elif [ "$(uname -s)" = "Linux" ] && command -v curl >/dev/null 2>&1; then
    echo "[nusastack:{profile}] Installing Ollama via official Linux install script..."
    if [ "$DRY_RUN" -eq 1 ]; then
      echo "[dry-run] curl -fsSL https://ollama.com/install.sh | sh"
    else
      curl -fsSL https://ollama.com/install.sh | sh
    fi
  fi
fi

if [ "$SKIP_DOCKER" -eq 0 ] && command -v docker >/dev/null 2>&1; then
  echo "[nusastack:{profile}] Starting Docker Compose stack (ollama + ghcr.io/ridloabelian/nusastack:latest)..."
  run_cmd docker compose up -d
fi

if command -v ollama >/dev/null 2>&1; then
  for model in "${{MODELS[@]}}"; do
    echo "[nusastack:{profile}] Pulling $model..."
    run_cmd ollama pull "$model"
  done
elif [ "$SKIP_DOCKER" -eq 0 ] && command -v docker >/dev/null 2>&1; then
  for model in "${{MODELS[@]}}"; do
    echo "[nusastack:{profile}] Pulling $model via docker compose exec ollama..."
    run_cmd docker compose exec -T ollama ollama pull "$model"
  done
fi

echo "[nusastack:{profile}] Setup complete. Health check: curl -fsS http://127.0.0.1:8765/health"
"""


def _render_install_ps1(profile: str, spec: dict[str, Any]) -> str:
    models_ps = ",\n".join(f'    "{m}"' for m in spec["ollama_models"])
    return f"""# One-click NusaStack v{__version__} Windows PowerShell installer for profile: {profile}
param(
    [switch]$DryRun,
    [switch]$SkipDocker
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

$Models = @(
{models_ps}
)

function Invoke-Step {{
    param([string]$Label, [scriptblock]$Action)
    Write-Host "[nusastack:{profile}] $Label"
    if ($DryRun) {{
        Write-Host "[dry-run] $($Action.ToString().Trim())"
    }} else {{
        & $Action
    }}
}}

if ((Test-Path ".env.example") -and -not (Test-Path ".env")) {{
    Invoke-Step "Creating .env from .env.example" {{ Copy-Item ".env.example" ".env" }}
}}

if (Get-Command python -ErrorAction SilentlyContinue) {{
    Invoke-Step "Installing/upgrading nusastack SDK" {{ python -m pip install --upgrade nusastack }}
    Invoke-Step "Running nusastack doctor" {{ python -m nusastack.cli doctor }}
}} elseif (Get-Command py -ErrorAction SilentlyContinue) {{
    Invoke-Step "Installing/upgrading nusastack SDK" {{ py -3 -m pip install --upgrade nusastack }}
    Invoke-Step "Running nusastack doctor" {{ py -3 -m nusastack.cli doctor }}
}} else {{
    Write-Warning "Python 3.10+ not found on PATH. Install Python or Docker Desktop first."
}}

if (-not (Get-Command ollama -ErrorAction SilentlyContinue) -and (Get-Command winget -ErrorAction SilentlyContinue)) {{
    Invoke-Step "Installing Ollama via winget" {{ winget install --id Ollama.Ollama -e --accept-source-agreements --accept-package-agreements }}
}}

if (-not $SkipDocker -and (Get-Command docker -ErrorAction SilentlyContinue)) {{
    Invoke-Step "Starting Docker Compose stack" {{ docker compose up -d }}
}}

if (Get-Command ollama -ErrorAction SilentlyContinue) {{
    foreach ($m in $Models) {{
        Invoke-Step "Pulling $m via ollama" {{ ollama pull $m }}
    }}
}} elseif (-not $SkipDocker -and (Get-Command docker -ErrorAction SilentlyContinue)) {{
    foreach ($m in $Models) {{
        Invoke-Step "Pulling $m via docker compose exec ollama" {{ docker compose exec -T ollama ollama pull $m }}
    }}
}}

Write-Host "[nusastack:{profile}] Bundle setup complete. Verify: Invoke-RestMethod http://127.0.0.1:8765/health"
"""


def _render_bundle_mcp_json(profile: str, spec: dict[str, Any]) -> str:
    payload = {
        "schema_version": __version__,
        "profile": profile,
        "default_agent_model": spec["default_agent_model"],
        "mcpServers": {
            "nusastack-local": {
                "command": "nusastack",
                "args": ["serve", "--host", "127.0.0.1", "--port", "8765"],
                "url": "http://127.0.0.1:8765/mcp",
            },
            "nusastack-edge": {
                "url": "https://nusastack-edge-api.ridloabelian.workers.dev/mcp",
                "transport": "streamable-http",
            },
        },
        "ides": {
            "claude_desktop": "Copy mcpServers into claude_desktop_config.json (via mcp-remote for HTTP)",
            "cursor": "Copy mcpServers into ~/.cursor/mcp.json",
            "vscode_mcp": "Copy into .vscode/mcp.json under 'servers'",
            "antigravity_cli": "Register in ~/.gemini/config/mcp_config.json",
        },
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def _render_bundle_readme(profile: str, spec: dict[str, Any], target_os: str) -> str:
    model_bullets = "\n".join(f"- `ollama run {m}`" for m in spec["ollama_models"])
    return f"""# NusaStack One-Click Bundle — `{profile}` ({spec["title"]})

{spec["description"]}

Generated by `nusastack bundle --profile {profile} --os {target_os}` (`nusastack v{__version__}`).

## Quick Launch

### Linux / macOS
```bash
bash install.sh --dry-run
bash install.sh
```

### Windows PowerShell
```powershell
.\\install.ps1 -DryRun
.\\install.ps1
```

## Included Files
- `docker-compose.yml` — Ollama + `ghcr.io/ridloabelian/nusastack:latest` (`:8765`)
- `.env.example` — Environment configuration
- `mcp_clients_bundle.json` — Ready-to-use MCP configs for Claude Desktop, Cursor, VS Code & Antigravity CLI
- `demo_app.py` — Offline-safe Python SDK smoke test
- `install.sh` / `install.ps1` — One-click cross-platform setup scripts (per `--os {target_os}`)

## Profile Models
{model_bullets}
"""


def generate_bundle(
    profile: str = "umkm",
    target_os: str = "all",
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Generate a one-click cross-platform (Linux/macOS/Windows) Ollama + Docker + MCP setup bundle."""
    if profile not in BUNDLE_PROFILES:
        raise ValueError(f"Unknown bundle profile {profile!r}; expected one of {BUNDLE_PROFILES}")
    if target_os not in BUNDLE_OS_TARGETS:
        raise ValueError(f"Unknown OS target {target_os!r}; expected one of {BUNDLE_OS_TARGETS}")

    spec = PRESET_SPECS[profile]
    target = Path(out_dir or f"./nusastack-bundle-{profile}").expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)

    files_map: dict[str, str] = {
        "docker-compose.yml": _render_docker_compose(profile, spec),
        ".env.example": _render_env_example(profile, spec),
        "demo_app.py": _render_demo_app(profile, spec),
        "mcp_clients_bundle.json": _render_bundle_mcp_json(profile, spec),
        "README.md": _render_bundle_readme(profile, spec, target_os),
    }
    if target_os in ("linux", "macos", "all"):
        files_map["install.sh"] = _render_install_sh(profile, spec, target_os)
    if target_os in ("windows", "all"):
        files_map["install.ps1"] = _render_install_ps1(profile, spec)

    written: list[str] = []
    for rel, content in files_map.items():
        path = target / rel
        path.write_text(content, encoding="utf-8")
        if rel.endswith(".sh"):
            path.chmod(0o755)
        written.append(str(path))

    return {
        "ok": True,
        "profile": profile,
        "os": target_os,
        "title": spec["title"],
        "out_dir": str(target),
        "files": written,
        "ollama_models": list(spec["ollama_models"]),
    }


def _resolve_hf_cache_dir() -> Path:
    hub_env = os.environ.get("HF_HUB_CACHE", "").strip()
    if hub_env:
        return Path(hub_env).expanduser()
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _check_ollama_reachable(timeout_s: float = 1.5) -> dict[str, Any]:
    base = (os.environ.get("NUSASTACK_OLLAMA_URL") or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").strip()
    if not base.startswith(("http://", "https://")):
        base = f"http://{base}"
    tags_url = base.rstrip("/") + "/api/tags"
    try:
        req = urllib.request.Request(tags_url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = [str(m.get("name") or m.get("model") or "") for m in (payload.get("models") or [])]
        return {
            "status": "ok",
            "reachable": True,
            "url": tags_url,
            "models_count": len(models),
            "models": models[:20],
        }
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return {
            "status": "optional_offline",
            "reachable": False,
            "url": tags_url,
            "detail": str(exc),
        }


def run_doctor(ollama_timeout: float = 1.5) -> dict[str, Any]:
    """Run diagnostic checks across Python, onnxruntime, registry SHA-256s, HF cache, and optional Ollama."""
    py_ok = sys.version_info >= (3, 10)
    python_check = {
        "status": "ok" if py_ok else "fail",
        "version": sys.version.split()[0],
        "executable": sys.executable,
        "minimum_required": "3.10",
    }

    deps: dict[str, Any] = {}
    deps_ok = True
    for mod_name, required in (("numpy", True), ("onnxruntime", True), ("huggingface_hub", False)):
        try:
            mod = importlib.import_module(mod_name)
            info: dict[str, Any] = {
                "status": "ok",
                "version": getattr(mod, "__version__", "unknown"),
            }
            if mod_name == "onnxruntime":
                info["providers"] = list(mod.get_available_providers())
            deps[mod_name] = info
        except Exception as exc:
            if required:
                deps_ok = False
                deps[mod_name] = {"status": "fail", "error": str(exc)}
            else:
                deps[mod_name] = {"status": "warn", "error": str(exc)}

    # Registry integrity check
    invalid_hashes: list[str] = []
    override_errors: list[str] = []
    for role, spec in MODEL_SPECS.items():
        for bucket in ("files", "lora_files", "gguf_files", "optional_hashes"):
            mapping = spec.get(bucket) or {}
            if not isinstance(mapping, dict):
                invalid_hashes.append(f"{role}.{bucket} is not a dict")
                continue
            for rel, digest in mapping.items():
                if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
                    invalid_hashes.append(f"{role}.{bucket}.{rel}")
        env_dir = os.environ.get(f"NUSASTACK_{role.upper()}_DIR", "").strip()
        if env_dir:
            p = Path(env_dir).expanduser()
            if not p.is_dir():
                override_errors.append(f"NUSASTACK_{role.upper()}_DIR missing: {p}")
            elif spec.get("files"):
                try:
                    verify_directory_checksums(role, p)
                except Exception as exc:
                    override_errors.append(f"NUSASTACK_{role.upper()}_DIR invalid: {exc}")

    expected_core_roles = {
        "guard",
        "embed",
        "verif",
        "doc",
        "voice",
        "speak",
        "agent",
        "agent_8b",
        "edu",
        "dialect",
        "hukum",
        "med",
        "fin",
        "code",
        "agri",
    }
    missing_roles = sorted(expected_core_roles - set(MODEL_SPECS.keys()))
    pending_wave6_roles = sorted(
        role
        for role, spec in MODEL_SPECS.items()
        if str(spec.get("wave6_status", "")).startswith("WAVE6_PENDING")
    )
    registry_ok = (
        not missing_roles
        and "doc_v2" in MODEL_SPECS
        and len(SUPPORTED_DOC_GENRES) == 12
        and len(SPECIALIST_DOMAINS) == 8
        and not invalid_hashes
        and not override_errors
    )
    registry_check = {
        "status": "ok" if registry_ok else "fail",
        "total_registry_entries": len(MODEL_SPECS),
        "core_models_count": len(expected_core_roles),
        "doc_v3_genres_count": len(SUPPORTED_DOC_GENRES),
        "specialist_domains_count": len(SPECIALIST_DOMAINS),
        "missing_roles": missing_roles,
        "pending_wave6_roles": pending_wave6_roles,
        "invalid_hashes": invalid_hashes,
        "override_errors": override_errors,
    }

    cache_dir = _resolve_hf_cache_dir()
    cache_exists = cache_dir.is_dir()
    probe = cache_dir if cache_exists else cache_dir.parent
    while probe != probe.parent and not probe.exists():
        probe = probe.parent
    writable = os.access(probe, os.W_OK)
    cached_nusastack: list[str] = []
    if cache_exists:
        cached_nusastack = sorted(
            p.name.replace("models--ridloabelian--", "ridloabelian/")
            for p in cache_dir.iterdir()
            if p.is_dir() and p.name.startswith("models--ridloabelian--")
        )
    hf_cache_check = {
        "status": "ok" if writable else "warn",
        "path": str(cache_dir),
        "exists": cache_exists,
        "writable": writable,
        "cached_nusastack_models": cached_nusastack,
    }

    ollama_check = _check_ollama_reachable(timeout_s=ollama_timeout)
    overall_ok = py_ok and deps_ok and registry_ok
    return {
        "ok": overall_ok,
        "version": __version__,
        "checks": {
            "python": python_check,
            "dependencies": deps,
            "registry": registry_check,
            "hf_cache": hf_cache_check,
            "ollama": ollama_check,
        },
    }


def format_doctor_report(report: dict[str, Any]) -> str:
    """Format diagnostic JSON report into a human-readable terminal summary."""
    c = report["checks"]
    lines = [f"NusaStack v{report['version']} Doctor — Overall: {'PASS' if report['ok'] else 'FAIL'}"]

    py = c["python"]
    lines.append(f"  [{'OK' if py['status'] == 'ok' else 'FAIL'}] Python {py['version']} ({py['executable']})")

    for name, info in c["dependencies"].items():
        if info["status"] == "ok":
            extra = f" providers={info['providers']}" if "providers" in info else ""
            lines.append(f"  [OK] {name}=={info['version']}{extra}")
        elif info["status"] == "warn":
            lines.append(f"  [WARN] {name} (optional for local_dir): {info.get('error')}")
        else:
            lines.append(f"  [FAIL] {name}: {info.get('error')}")

    reg = c["registry"]
    lines.append(
        f"  [{'OK' if reg['status'] == 'ok' else 'FAIL'}] Registry: "
        f"{reg['core_models_count']} core roles (+doc_v2), {reg['doc_v3_genres_count']} NusaDoc genres, "
        f"{reg['specialist_domains_count']} specialist domains"
    )
    if reg["invalid_hashes"] or reg["override_errors"] or reg["missing_roles"]:
        lines.append(f"       issues={reg['missing_roles'] + reg['invalid_hashes'] + reg['override_errors']}")

    hc = c["hf_cache"]
    lines.append(
        f"  [{'OK' if hc['writable'] else 'WARN'}] HF Cache: {hc['path']} "
        f"(exists={hc['exists']}, writable={hc['writable']}, cached={len(hc['cached_nusastack_models'])})"
    )

    ol = c["ollama"]
    if ol["reachable"]:
        lines.append(f"  [OK] Ollama reachable at {ol['url']} ({ol['models_count']} models)")
    else:
        lines.append(f"  [INFO] Ollama optional endpoint offline at {ol['url']}")

    return "\n".join(lines)
