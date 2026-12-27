"""Loopback-only Messages API for the unmodified Claude CLI. No forwarding or request header recording."""
import json
import os
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from fake_providers import FakeAnthropic
from fakes import SERVER_POLL_INTERVAL, send_json


class Gateway:
    def __init__(self, blocks, *, pause=False):
        self.blocks = blocks
        self.requests = []
        self.release = threading.Event()
        self.pause = pause
        self.usage = {"input_tokens": 25, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                if not secrets.compare_digest(self.headers.get("x-api-key", ""), os.environ["ANTHROPIC_API_KEY"]):
                    send_json(self, 401, {"error": {"type": "authentication_error", "message": "Test key required"}})
                    return
                path = urlsplit(self.path).path
                if path == "/v1/messages/count_tokens":
                    send_json(self, 200, {"input_tokens": 25})
                    return
                if path != "/v1/messages":
                    send_json(self, 404, {})
                    return
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                gateway.requests.append(body)
                index = len(gateway.requests) - 1
                if index >= len(gateway.blocks) or not body.get("stream"):
                    send_json(self, 400, {"error": {"type": "invalid_request_error", "message": "Unexpected request"}})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                try:
                    for name, payload in gateway.events(index, body["model"]):
                        self.wfile.write(f"event: {name}\ndata: {json.dumps(payload)}\n\n".encode())
                        self.wfile.flush()
                        if gateway.pause and name == "content_block_delta":
                            gateway.release.wait(20)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.worker = threading.Thread(target=self.server.serve_forever, args=(SERVER_POLL_INTERVAL,), daemon=True)
        self.worker.start()

    def events(self, index, model):
        block = self.blocks[index]
        reason = "tool_use" if block["type"] == "tool_use" else "end_turn"
        for name, event in FakeAnthropic.events(self, [block], reason, model):
            if name == "message_start":
                event["message"]["id"] = f"msg_offline_{index}"
            yield name, event

    def close(self):
        self.release.set()
        self.server.shutdown()
        self.server.server_close()
        self.worker.join()
