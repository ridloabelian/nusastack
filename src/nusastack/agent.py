"""Stage 2.5 Indonesian Agentic Tool-Calling & Grounded Synthesis client (NusaAgent)."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_CURRENCY_RE = re.compile(
    r"(?i)(?:(?P<prefix>rp\.?|idr)\s*)?(?P<num>\d+(?:[.,]\d+)*)\s*"
    r"(?P<unit>triliun|miliar|milyar|juta|jt|ribu|rb|k\b|m\b|t\b)?"
)
_UNIT_MULTIPLIERS: dict[str, int] = {
    "rb": 1_000,
    "ribu": 1_000,
    "k": 1_000,
    "jt": 1_000_000,
    "juta": 1_000_000,
    "m": 1_000_000_000,
    "miliar": 1_000_000_000,
    "milyar": 1_000_000_000,
    "t": 1_000_000_000_000,
    "triliun": 1_000_000_000_000,
}
_ID_STOPWORDS = frozenset(
    {
        "apa", "apakah", "bagaimana", "berapa", "bila", "boleh", "dan", "dari",
        "dengan", "di", "ini", "itu", "jika", "ke", "karena", "mana", "mengapa",
        "pada", "saja", "siapa", "tidak", "tolong", "untuk", "yang", "adalah",
    }
)


def _parse_id_number(num_str: str, has_unit: bool) -> float:
    if "." in num_str and "," in num_str:
        # Indonesian standard: 1.500.000,50
        return float(num_str.replace(".", "").replace(",", "."))
    if "," in num_str:
        if not has_unit and re.fullmatch(r"\d{1,3}(?:,\d{3})+", num_str):
            return float(num_str.replace(",", ""))
        return float(num_str.replace(",", "."))
    if "." in num_str:
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", num_str):
            return float(num_str.replace(".", ""))
        return float(num_str)
    return float(num_str)


def normalize_indonesian_currency(text: str) -> int | None:
    """Parse Indonesian Rupiah shorthand (e.g. `'1,5 jt'` -> 1500000, `'250rb'` -> 250000)."""
    if not text or not isinstance(text, str):
        return None
    matches = list(_CURRENCY_RE.finditer(text))
    if not matches:
        return None

    def score_match(m: re.Match[str]) -> int:
        score = 0
        if m.group("prefix"):
            score += 3
        if m.group("unit"):
            score += 2
        if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", m.group("num")):
            score += 1
        return score

    best = max(matches, key=score_match)
    num_val = _parse_id_number(best.group("num"), has_unit=bool(best.group("unit")))
    unit = (best.group("unit") or "").lower()
    mult = _UNIT_MULTIPLIERS.get(unit, 1)
    return int(round(num_val * mult))


def _coerce_arguments(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}
        try:
            loaded = json.loads(stripped)
            return loaded if isinstance(loaded, dict) else {"value": loaded}
        except json.JSONDecodeError:
            return {"raw": raw_args}
    return {}


def parse_tool_calls(
    content: str,
    openai_tool_calls: list[dict[str, Any]] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Parse both Qwen3 `<tool_call>{...}</tool_call>` XML and OpenAI `tool_calls` JSON."""
    parsed: list[dict[str, Any]] = []

    for idx, tc in enumerate(openai_tool_calls or []):
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        name = str(fn.get("name") or tc.get("name") or "")
        if not name:
            continue
        args_dict = _coerce_arguments(fn.get("arguments", tc.get("arguments", {})))
        parsed.append(
            {
                "id": str(tc.get("id") or f"call_{idx + 1}"),
                "type": "function",
                "name": name,
                "arguments": args_dict,
                "function": {
                    "name": name,
                    "arguments": json.dumps(args_dict, ensure_ascii=False),
                },
            }
        )

    text = content or ""
    for match in _TOOL_CALL_RE.finditer(text):
        raw_json = match.group(1).strip()
        try:
            obj = json.loads(raw_json)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or not obj.get("name"):
            continue
        name = str(obj["name"])
        args_dict = _coerce_arguments(obj.get("arguments", {}))
        parsed.append(
            {
                "id": f"call_{len(parsed) + 1}",
                "type": "function",
                "name": name,
                "arguments": args_dict,
                "function": {
                    "name": name,
                    "arguments": json.dumps(args_dict, ensure_ascii=False),
                },
            }
        )

    cleaned = _TOOL_CALL_RE.sub("", text).strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned, parsed


def _extract_last_user_text(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, list):
                return " ".join(
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                ).strip()
            return str(content).strip()
    return ""


def _extract_embedded_context(messages: list[dict[str, Any]]) -> str:
    chunks: list[str] = []
    for msg in messages:
        if msg.get("role") in ("system", "tool"):
            txt = str(msg.get("content", "")).strip()
            if txt:
                chunks.append(txt)
    return "\n\n".join(chunks)


AGENT_TIER_SPECS: dict[str, dict[str, str]] = {
    "4b": {
        "role": "agent",
        "openai_id": "nusaagent-4b",
        "adapter_repo": "ridloabelian/nusaagent-qwen3-4b-lora",
        "base_model": "Qwen/Qwen3-4B-Instruct-2507",
        "gguf_repo": "ridloabelian/nusaagent-qwen3-4b-gguf",
        "ollama_model": "hf.co/ridloabelian/nusaagent-qwen3-4b-gguf:Q4_K_M",
    },
    "8b": {
        "role": "agent_8b",
        "openai_id": "nusaagent-8b-v2",
        "adapter_repo": "ridloabelian/nusaagent-v2-qwen3-8b-lora",
        "base_model": "Qwen/Qwen3-8B",
        "gguf_repo": "ridloabelian/nusaagent-v2-qwen3-8b-gguf",
        "ollama_model": "hf.co/ridloabelian/nusaagent-v2-qwen3-8b-gguf:Q4_K_M",
    },
}


@dataclass
class AgentConfig:
    """Configuration for `NusaAgentClient`."""

    endpoint_url: str | None = None
    model: str = "nusaagent"
    tier: str = "4b"  # "4b" (edge) | "8b" (NusaAgent-8B v2.0 orchestrator)
    adapter_repo: str | None = None
    base_model: str | None = None
    model_dir: str | Path | None = None
    mode: str = "auto"  # "auto" | "http" | "local" | "fallback"
    allow_fallback: bool = True
    timeout: float = 60.0
    max_new_tokens: int = 512
    temperature: float = 0.0
    api_key: str | None = None
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.model in ("nusaagent-8b-v2", "nusaagent-8b", "agent_8b") or str(self.tier).lower() == "8b":
            self.tier = "8b"
        else:
            self.tier = "4b"
        tier_spec = AGENT_TIER_SPECS[self.tier]
        if self.adapter_repo is None:
            self.adapter_repo = tier_spec["adapter_repo"]
        if self.base_model is None:
            self.base_model = tier_spec["base_model"]
        if self.endpoint_url is None:
            self.endpoint_url = os.environ.get(
                "NUSASTACK_AGENT_URL",
                "http://127.0.0.1:11434/v1/chat/completions",
            )
        if self.api_key is None:
            self.api_key = os.environ.get("NUSASTACK_AGENT_API_KEY")


class NusaAgentClient:
    """Client for NusaAgent (OpenAI-compatible HTTP endpoint, local HF PeftModel, or extractive fallback)."""

    def __init__(self, config: AgentConfig | None = None, **kwargs: Any) -> None:
        self.config = config or AgentConfig(**kwargs)
        self._model: Any = None
        self._tokenizer: Any = None

    def _ensure_local_model(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                'Local NusaAgent inference requires optional dependencies: pip install "nusastack[agent]" '
                "or point `endpoint_url` to an Ollama/vLLM OpenAI-compatible endpoint."
            ) from exc

        dtype = (
            torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
            else torch.float16
        )
        base = AutoModelForCausalLM.from_pretrained(
            self.config.base_model,
            torch_dtype=dtype if torch.cuda.is_available() else torch.float32,
            device_map=self.config.device if torch.cuda.is_available() else None,
        )
        adapter_source = str(self.config.model_dir) if self.config.model_dir else self.config.adapter_repo
        self._model = PeftModel.from_pretrained(base, adapter_source)
        self._model.eval()
        self._tokenizer = AutoTokenizer.from_pretrained(adapter_source)

    def _prepare_messages(
        self,
        messages: list[dict[str, Any]] | str,
        context: str | None = None,
    ) -> list[dict[str, Any]]:
        msgs = [{"role": "user", "content": messages}] if isinstance(messages, str) else [dict(m) for m in messages]
        if context and context.strip():
            has_context_sys = any(
                m.get("role") == "system" and context.strip() in str(m.get("content", ""))
                for m in msgs
            )
            if not has_context_sys:
                msgs = [
                    {
                        "role": "system",
                        "content": (
                            "Anda adalah NusaAgent, asisten AI Indonesia berdaulat. "
                            "Jawab HANYA berdasarkan konteks berikut tanpa mengarang angka atau fakta.\n\n"
                            f"Konteks:\n{context.strip()}"
                        ),
                    },
                    *msgs,
                ]
        return msgs

    def _call_http(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature if temperature is None else temperature,
            "max_tokens": self.config.max_new_tokens if max_new_tokens is None else max_new_tokens,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools

        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        req = urllib.request.Request(
            str(self.config.endpoint_url),
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.config.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        if isinstance(data.get("choices"), list) and data["choices"]:
            msg = data["choices"][0].get("message") or {}
            raw_content = str(msg.get("content") or "")
            raw_tcs = msg.get("tool_calls")
            usage = data.get("usage") or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            model_used = str(data.get("model") or self.config.model)
        elif isinstance(data.get("message"), dict):
            msg = data["message"]
            raw_content = str(msg.get("content") or "")
            raw_tcs = msg.get("tool_calls")
            usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            model_used = str(data.get("model") or self.config.model)
        else:
            raise ValueError(f"Unsupported chat endpoint response schema: {list(data.keys())}")

        clean_content, tool_calls = parse_tool_calls(raw_content, raw_tcs)
        return {
            "content": clean_content,
            "raw_content": raw_content,
            "tool_calls": tool_calls,
            "finish_reason": "tool_calls" if tool_calls else "stop",
            "model": model_used,
            "backend": "http",
            "usage": usage,
        }

    def _call_local(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        self._ensure_local_model()
        import torch

        tmpl_kwargs: dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": True,
            "return_dict": True,
            "return_tensors": "pt",
        }
        if tools:
            tmpl_kwargs["tools"] = tools

        inputs = self._tokenizer.apply_chat_template(messages, **tmpl_kwargs)
        inputs = inputs.to(self._model.device)
        temp = self.config.temperature if temperature is None else temperature
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.config.max_new_tokens if max_new_tokens is None else max_new_tokens,
            "do_sample": temp > 0.0,
        }
        if temp > 0.0:
            gen_kwargs["temperature"] = temp

        with torch.no_grad():
            out_ids = self._model.generate(**inputs, **gen_kwargs)
        trimmed = [out[len(inp) :] for inp, out in zip(inputs.input_ids, out_ids)]
        raw_content = self._tokenizer.batch_decode(trimmed, skip_special_tokens=False)[0]
        clean_content, tool_calls = parse_tool_calls(raw_content)
        return {
            "content": clean_content,
            "raw_content": raw_content,
            "tool_calls": tool_calls,
            "finish_reason": "tool_calls" if tool_calls else "stop",
            "model": self.config.adapter_repo,
            "backend": "local",
            "usage": {
                "prompt_tokens": int(inputs.input_ids.shape[1]),
                "completion_tokens": int(len(trimmed[0])),
                "total_tokens": int(inputs.input_ids.shape[1] + len(trimmed[0])),
            },
        }

    def extractive_fallback(
        self,
        messages: list[dict[str, Any]] | str,
        context: str | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Deterministic offline grounded synthesis selecting top-matching sentences from context."""
        msgs = [{"role": "user", "content": messages}] if isinstance(messages, str) else messages
        query = _extract_last_user_text(msgs)
        src_ctx = (context or _extract_embedded_context(msgs)).strip()

        if not src_ctx:
            content = (
                "Mode fallback luring NusaAgent aktif. Tidak ada konteks dokumen terambil untuk "
                "menjawab pertanyaan secara terverifikasi."
            )
            return {
                "content": content,
                "raw_content": content,
                "tool_calls": [],
                "finish_reason": "stop",
                "model": f"{self.config.model}-fallback",
                "backend": "fallback",
                "usage": {"prompt_tokens": len(query.split()), "completion_tokens": len(content.split()), "total_tokens": len(query.split()) + len(content.split())},
            }

        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+|\n+", src_ctx)
            if s.strip() and not s.strip().lower().startswith(("anda adalah nusaagent", "konteks:"))
        ]
        if not sentences:
            sentences = [src_ctx]

        q_tokens = {
            tok
            for tok in re.findall(r"[a-z0-9]+", query.lower())
            if len(tok) >= 2 and tok not in _ID_STOPWORDS
        }

        scored: list[tuple[int, int, str]] = []
        for idx, sent in enumerate(sentences):
            s_tokens = set(re.findall(r"[a-z0-9]+", sent.lower()))
            overlap = len(q_tokens & s_tokens)
            scored.append((overlap, -idx, sent))
        scored.sort(reverse=True)

        chosen = [s for ov, _, s in scored[:2] if ov > 0]
        if not chosen:
            chosen = sentences[:2]
        answer = " ".join(chosen)

        return {
            "content": answer,
            "raw_content": answer,
            "tool_calls": [],
            "finish_reason": "stop",
            "model": f"{self.config.model}-fallback",
            "backend": "fallback",
            "usage": {
                "prompt_tokens": len(query.split()) + len(src_ctx.split()),
                "completion_tokens": len(answer.split()),
                "total_tokens": len(query.split()) + len(src_ctx.split()) + len(answer.split()),
            },
        }

    def chat(
        self,
        messages: list[dict[str, Any]] | str,
        tools: list[dict[str, Any]] | None = None,
        context: str | None = None,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """Run chat completion via configured HTTP endpoint, local PEFT model, or offline fallback."""
        prepared = self._prepare_messages(messages, context=context)
        mode = self.config.mode.lower()

        if mode == "fallback":
            return self.extractive_fallback(messages, context=context, tools=tools)
        if mode == "local":
            return self._call_local(
                prepared,
                tools=tools,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
        if mode in ("http", "auto"):
            try:
                return self._call_http(
                    prepared,
                    tools=tools,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                )
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError) as exc:
                if self.config.allow_fallback and mode == "auto":
                    res = self.extractive_fallback(messages, context=context, tools=tools)
                    res["fallback_reason"] = str(exc)
                    return res
                raise
        raise ValueError(f"Unknown agent mode {self.config.mode!r}; expected 'auto', 'http', 'local', or 'fallback'")
