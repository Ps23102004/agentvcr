"""A tiny http.server mock of POST /v1/messages that replays a cassette's assistant turns.

Honest about scope: no streaming, no real tokenization, no system-prompt/tool-schema
validation. It replays recorded assistant responses IN ORDER, one per request. That's it.
Bound to 127.0.0.1 only.
"""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

from .cassette import load_cassette


def _assistant_steps(cassette):
    return [s for s in cassette["steps"] if s["role"] == "assistant"]


def _to_anthropic_response(step, idx):
    content = []
    if step["text"]:
        content.append({"type": "text", "text": step["text"]})
    for tc in step["tool_calls"]:
        content.append({"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc["input"]})
    usage = step.get("usage") or {"input_tokens": 0, "output_tokens": 0}
    return {
        "id": f"msg_cassette_{idx:06d}",
        "type": "message",
        "role": "assistant",
        "model": step["model"] or "cassette-replay",
        "content": content or [{"type": "text", "text": ""}],
        "stop_reason": "tool_use" if step["tool_calls"] else "end_turn",
        "stop_sequence": None,
        "usage": usage,
    }


def make_handler(steps):
    state = {"next": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass  # keep stdout quiet; this is a mock, not a real server

        def _json(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/v1/messages":
                self._json(404, {"error": "only POST /v1/messages is emulated"})
                return
            length = int(self.headers.get("Content-Length", 0))
            self.rfile.read(length)  # request body is ignored — this is a replay, not a model
            i = state["next"]
            if i >= len(steps):
                self._json(409, {"error": "cassette exhausted: no more recorded assistant turns"})
                return
            state["next"] += 1
            self._json(200, _to_anthropic_response(steps[i], i))

        def do_GET(self):
            self._json(200, {
                "agentvcr": "serve",
                "note": "mock replay of recorded Anthropic Messages API responses; no streaming",
                "steps_remaining": len(steps) - state["next"],
            })

    return Handler


def serve(cassette_path, port=8787):
    cassette = load_cassette(cassette_path)
    steps = _assistant_steps(cassette)
    handler = make_handler(steps)
    httpd = HTTPServer(("127.0.0.1", port), handler)
    print(f"agentvcr serve: {len(steps)} recorded assistant turns, replaying in order")
    print(f"POST http://127.0.0.1:{port}/v1/messages  (no streaming, 127.0.0.1 only)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
