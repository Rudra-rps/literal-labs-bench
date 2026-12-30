"""Offline tests: a fake Ollama server on localhost stands in for the real one."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from bench import run as runmod
from bench.ollama_client import OllamaClient, OllamaError
from bench.tasks import generate_tasks

MODEL = "fake:1b"


class FakeOllama:
    """mode: 'perfect' answers with ground truth, 'garbage' with non-JSON, 'malformed' breaks the protocol."""

    def __init__(self, mode="perfect", load_ns=0):
        self.mode = mode
        self.load_ns = load_ns
        self.answers = {t.prompt: t.expected for t in generate_tasks(2, seed=7)}
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, obj, raw=None):
                body = raw if raw is not None else json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/api/tags":
                    self._send({"models": [{"name": MODEL, "size": 2 * 1024**3}]})
                elif self.path == "/api/ps":
                    self._send({"models": [{"name": MODEL, "size": 3 * 1024**3, "size_vram": 1024**3}]})
                else:
                    self.send_error(404)

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/api/generate":
                    return self._send({"done": True})
                if req.get("model") != MODEL:
                    return self.send_error(404)
                if fake.mode == "malformed":
                    return self._send(None, raw=b"{not json")
                user = req["messages"][-1]["content"]
                exp = fake.answers.get(user)
                content = json.dumps(exp) if (exp and fake.mode == "perfect") else "I think it is hot."
                self._send({"message": {"role": "assistant", "content": content},
                            "eval_count": 40, "eval_duration": 400_000_000,
                            "prompt_eval_count": 200, "prompt_eval_duration": 100_000_000,
                            "load_duration": fake.load_ns})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


@pytest.fixture
def fake():
    servers = []

    def make(mode="perfect", load_ns=0):
        s = FakeOllama(mode, load_ns)
        servers.append(s)
        return s

    yield make
    for s in servers:
        s.close()


def test_chat_parses_timing(fake):
    c = OllamaClient(fake().url, timeout_s=5)
    g = c.chat(MODEL, "sys", "hello")
    assert g.eval_tokens == 40 and g.tokens_per_s == pytest.approx(100.0)
    assert c.residency(MODEL).vram_bytes == 1024**3
    assert c.file_size("missing:1b") is None


def test_malformed_response_raises(fake):
    with pytest.raises(OllamaError, match="malformed"):
        OllamaClient(fake("malformed").url, timeout_s=5).chat(MODEL, "s", "u")


def test_http_error_raises_without_retry(fake):
    with pytest.raises(OllamaError, match="HTTP 404"):
        OllamaClient(fake().url, timeout_s=5).chat("other:1b", "s", "u")


def test_server_down_raises_after_retry():
    with pytest.raises(OllamaError):
        OllamaClient("http://127.0.0.1:9", timeout_s=1, retries=1).chat(MODEL, "s", "u")


def test_run_model_perfect_and_garbage(fake):
    tasks = generate_tasks(2, seed=7)
    good = runmod.run_model(OllamaClient(fake().url, timeout_s=5), MODEL, tasks, verbose=False, seed=0)
    assert good["summary"]["correct_pct"] == 100.0
    assert good["loaded_vram_gb"] == 1.0 and good["file_size_gb"] == 2.0
    assert good["summary"]["tokens_per_s_median"] == 100.0

    bad = runmod.run_model(OllamaClient(fake("garbage").url, timeout_s=5), MODEL, tasks, verbose=False, seed=0)
    assert bad["summary"]["correct_pct"] == 0.0 and bad["summary"]["json_valid_pct"] == 0.0


def test_main_writes_results_and_skips_missing_models(fake, tmp_path, monkeypatch):
    url = fake().url
    monkeypatch.setattr(runmod, "OllamaClient", lambda: OllamaClient(url, timeout_s=5))
    monkeypatch.setattr(runmod, "hardware_info", lambda: {"cpu": "test"})
    rc = runmod.main(["--models", MODEL, "missing:1b", "--per-level", "2", "--out", str(tmp_path)])
    assert rc == 0
    data = json.loads((tmp_path / "results.json").read_text())
    assert [m["model"] for m in data["models"]] == [MODEL]
    assert "| fake:1b |" in (tmp_path / "results.md").read_text()


def test_main_fails_when_nothing_runs(fake, tmp_path, monkeypatch):
    url = fake().url
    monkeypatch.setattr(runmod, "OllamaClient", lambda: OllamaClient(url, timeout_s=5))
    monkeypatch.setattr(runmod, "hardware_info", lambda: {})
    assert runmod.main(["--models", "missing:1b", "--out", str(tmp_path)]) == 1


def test_reloads_are_counted_and_flagged(fake, tmp_path, monkeypatch):
    url = fake(load_ns=2_000_000_000).url  # every request reports a 2 s model load
    monkeypatch.setattr(runmod, "OllamaClient", lambda: OllamaClient(url, timeout_s=5))
    monkeypatch.setattr(runmod, "hardware_info", lambda: {})
    assert runmod.main(["--models", MODEL, "--per-level", "2", "--out", str(tmp_path)]) == 0
    data = json.loads((tmp_path / "results.json").read_text())
    assert data["models"][0]["summary"]["reloads"] == 6
    assert "not reliable" in data["warning"]


def test_no_reload_warning_when_model_stays_loaded(fake, tmp_path, monkeypatch):
    url = fake().url
    monkeypatch.setattr(runmod, "OllamaClient", lambda: OllamaClient(url, timeout_s=5))
    monkeypatch.setattr(runmod, "hardware_info", lambda: {})
    runmod.main(["--models", MODEL, "--per-level", "2", "--out", str(tmp_path)])
    data = json.loads((tmp_path / "results.json").read_text())
    assert data["models"][0]["summary"]["reloads"] == 0 and "warning" not in data
