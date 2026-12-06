"""OllamaClient against a local fake /api/chat server (no network, no model)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from cdsa.llm import OllamaClient, build_client

SEEN = {}


class Fake(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.update(body)
        out = {"model": body["model"], "message": {"role": "assistant", "content": '{"answer": "B"}'},
               "prompt_eval_count": 321, "eval_count": 12}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def test_ollama_client_sends_context_and_reads_usage():
    srv = HTTPServer(("127.0.0.1", 0), Fake)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        c = build_client({"provider": "ollama", "base_url": f"http://127.0.0.1:{srv.server_port}",
                          "model": "qwen2.5:7b-instruct", "temperature": 0.0, "seed": 7, "num_ctx": 8192})
        assert isinstance(c, OllamaClient)
        r = c.chat("ROLE: answerer", "Q?")
        assert r.ok and r.text == '{"answer": "B"}'
        assert (r.prompt_tokens, r.completion_tokens) == (321, 12)
        assert SEEN["options"]["num_ctx"] == 8192 and SEEN["options"]["seed"] == 7
        assert SEEN["options"]["temperature"] == 0.0 and SEEN["format"] == "json"
    finally:
        srv.shutdown()


def test_ollama_client_reports_failure_without_raising():
    c = OllamaClient("http://127.0.0.1:9", "m", max_retries=0, timeout_s=2)
    r = c.chat("s", "u")
    assert not r.ok and r.error
