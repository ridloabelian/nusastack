"""Zero-dependency WhatsApp webhook bridge (Fonnte & Meta Cloud API) -> NusaStack REST."""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

NUSASTACK_URL = os.environ.get("NUSASTACK_URL", "http://127.0.0.1:8765").rstrip("/")
BRIDGE_HOST = os.environ.get("WA_BRIDGE_HOST", "0.0.0.0")
BRIDGE_PORT = int(os.environ.get("WA_BRIDGE_PORT", "8780"))
VERIFY_TOKEN = os.environ.get("WA_VERIFY_TOKEN", "nusastack-wa-verify")
FONNTE_TOKEN = os.environ.get("FONNTE_TOKEN", "")
WA_CLOUD_TOKEN = os.environ.get("WA_CLOUD_TOKEN", "")
WA_PHONE_NUMBER_ID = os.environ.get("WA_PHONE_NUMBER_ID", "")


def _load_default_corpus() -> list[str | dict[str, Any]]:
    raw = os.environ.get("NUSASTACK_DEFAULT_CORPUS_JSON", "").strip()
    if not raw:
        return []
    parsed = json.loads(raw)
    return parsed if isinstance(parsed, list) else []


def extract_incoming_wa_message(payload: dict[str, Any]) -> tuple[str, str, str]:
    """Extract `(provider, sender, text)` from Fonnte or Meta WhatsApp Cloud webhook JSON."""
    if "sender" in payload and "message" in payload:
        return "fonnte", str(payload["sender"]), str(payload["message"])

    entries = payload.get("entry")
    if isinstance(entries, list) and entries:
        changes = entries[0].get("changes") or []
        value = changes[0].get("value") or {} if changes else {}
        messages = value.get("messages") or []
        if messages:
            msg = messages[0]
            sender = str(msg.get("from", ""))
            text = str((msg.get("text") or {}).get("body", ""))
            return "meta_cloud", sender, text

    if "query" in payload or "text" in payload:
        return "generic", str(payload.get("sender", "anonymous")), str(payload.get("query") or payload.get("text") or "")

    raise ValueError("Unrecognized WhatsApp webhook payload")


def call_nusastack_chat(query: str, corpus: list[str | dict[str, Any]] | None = None) -> dict[str, Any]:
    """Forward incoming WhatsApp query through NusaStack `/v1/chat/completions`."""
    body: dict[str, Any] = {
        "model": "nusaagent-4b",
        "messages": [{"role": "user", "content": query}],
        "verify": bool(corpus),
        "redact_pii": True,
    }
    if corpus:
        body["corpus"] = corpus

    req = urllib.request.Request(
        f"{NUSASTACK_URL}/v1/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def format_wa_reply(chat_resp: dict[str, Any]) -> str:
    """Format redacted and verified reply text suitable for WhatsApp."""
    choices = chat_resp.get("choices") or []
    text = str((choices[0].get("message") or {}).get("content") or "") if choices else ""
    audit = chat_resp.get("nusastack_audit") or {}
    status = audit.get("status", "ok")
    if status == "hallucination_flagged":
        return f"[Perlu Tinjauan NusaVerif]\n{text}"
    return text


def send_wa_outbound(provider: str, recipient: str, message: str) -> dict[str, Any] | None:
    """Dispatch reply back through Fonnte or Meta Cloud API when outbound credentials exist."""
    if not recipient or not message:
        return None
    if provider == "fonnte" and FONNTE_TOKEN:
        form = urllib.parse.urlencode({"target": recipient, "message": message}).encode("utf-8")
        req = urllib.request.Request(
            "https://api.fonnte.com/send",
            data=form,
            headers={"Authorization": FONNTE_TOKEN},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))

    if provider == "meta_cloud" and WA_CLOUD_TOKEN and WA_PHONE_NUMBER_ID:
        payload = json.dumps(
            {
                "messaging_product": "whatsapp",
                "to": recipient,
                "type": "text",
                "text": {"body": message},
            },
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            f"https://graph.facebook.com/v21.0/{WA_PHONE_NUMBER_ID}/messages",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {WA_CLOUD_TOKEN}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))

    return None


class WhatsAppBridgeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: Any) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/health":
            self._send_json(HTTPStatus.OK, {"status": "ok", "service": "nusastack-whatsapp-bridge"})
            return
        if parsed.path == "/webhook":
            qs = urllib.parse.parse_qs(parsed.query)
            if qs.get("hub.mode", [""])[0] == "subscribe" and qs.get("hub.verify_token", [""])[0] == VERIFY_TOKEN:
                challenge = qs.get("hub.challenge", [""])[0].encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(challenge)))
                self.end_headers()
                self.wfile.write(challenge)
                return
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid webhook verify token"})
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown GET path: {parsed.path}"})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/webhook":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown POST path: {parsed.path}"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8"))
            provider, sender, query = extract_incoming_wa_message(payload)
            corpus = payload.get("corpus") or _load_default_corpus()
            chat_resp = call_nusastack_chat(query=query, corpus=corpus)
            reply_text = format_wa_reply(chat_resp)
            outbound = send_wa_outbound(provider, sender, reply_text)
            self._send_json(
                HTTPStatus.OK,
                {
                    "provider": provider,
                    "sender": sender,
                    "reply": reply_text,
                    "outbound_dispatched": outbound is not None,
                    "nusastack_audit": chat_resp.get("nusastack_audit"),
                },
            )
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})


def main() -> int:
    server = ThreadingHTTPServer((BRIDGE_HOST, BRIDGE_PORT), WhatsAppBridgeHandler)
    print(f"NusaStack WhatsApp Webhook Bridge listening on http://{BRIDGE_HOST}:{BRIDGE_PORT}/webhook -> {NUSASTACK_URL}")
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
