#!/usr/bin/env python3
"""
CodeAlpha Task 2 — Chatbot for FAQs.
Stdlib-only server:  python3 app.py   ->   http://localhost:8000

Endpoints:
  GET  /              chat UI
  GET  /api/faqs      all FAQ questions (for suggestion chips)
  POST /api/chat      {"question": "..."} -> {answer, matched_question, confidence, ...}
"""
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from chatbot import FAQChatbot

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BOT = FAQChatbot.from_file()


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            path = os.path.join(BASE_DIR, "static", "index.html")
            with open(path, "rb") as fh:
                body = fh.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/faqs":
            self._send_json({
                "faqs": [{"question": f["question"], "category": f.get("category")}
                         for f in BOT.faqs],
                "topics": BOT.topics(),
            })
        elif self.path == "/api/health":
            self._send_json({"status": "ok", "faqs": len(BOT.faqs)})
        else:
            self._send_json({"error": "not found"}, 404)

    def do_POST(self):
        if self.path != "/api/chat":
            self._send_json({"error": "not found"}, 404)
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send_json({"error": "invalid JSON"}, 400)
            return
        question = str(payload.get("question", "")).strip()
        if not question:
            self._send_json({"error": "question is required"}, 400)
            return
        self._send_json(BOT.ask(question))

    def log_message(self, fmt, *args):
        pass  # keep console clean


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    print(f"FAQ Chatbot running at http://localhost:{port}  ({len(BOT.faqs)} FAQs loaded)")
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
