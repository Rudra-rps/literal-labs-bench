"""Minimal Ollama HTTP client (stdlib only). Provider payloads stay inside this module."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

DEFAULT_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
if not DEFAULT_HOST.startswith("http"):
    DEFAULT_HOST = "http://" + DEFAULT_HOST


class OllamaError(RuntimeError):
    pass


@dataclass(frozen=True)
class Generation:
    text: str
    wall_s: float          # client-side wall-clock time for the request
    eval_tokens: int       # generated tokens
    eval_s: float          # time spent generating them
    prompt_tokens: int
    prompt_s: float
    load_s: float = 0.0    # >0.5 s means the model was (re)loaded for this request

    @property
    def tokens_per_s(self) -> float:
        return self.eval_tokens / self.eval_s if self.eval_s > 0 else 0.0


@dataclass(frozen=True)
class Residency:
    size_bytes: int        # total memory the loaded model occupies
    vram_bytes: int        # part of it on the GPU


class OllamaClient:
    def __init__(self, host: str = DEFAULT_HOST, timeout_s: float = 180.0, retries: int = 1):
        self.host = host.rstrip("/")
        self.timeout_s = timeout_s
        self.retries = retries  # generation with temperature 0 + fixed seed is safe to repeat

    def _request(self, path: str, payload: dict | None = None) -> dict:
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(
            self.host + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST" if data is not None else "GET",
        )
        last: Exception | None = None
        for _ in range(self.retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    body = resp.read()
                break
            except urllib.error.HTTPError as e:  # server answered: do not retry
                raise OllamaError(f"{path}: HTTP {e.code}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last = e
        else:
            raise OllamaError(f"{path}: {last}") from last
        try:
            obj = json.loads(body)
        except json.JSONDecodeError as e:
            raise OllamaError(f"{path}: malformed JSON from server") from e
        if not isinstance(obj, dict):
            raise OllamaError(f"{path}: unexpected response shape")
        return obj

    def chat(self, model: str, system: str, user: str, *, seed: int = 0, num_predict: int = 300) -> Generation:
        payload = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "think": False,
            "options": {"temperature": 0, "seed": seed, "num_ctx": 2048, "num_predict": num_predict},
        }
        t0 = time.perf_counter()
        obj = self._request("/api/chat", payload)
        wall = time.perf_counter() - t0
        msg = obj.get("message")
        if not isinstance(msg, dict) or not isinstance(msg.get("content"), str):
            raise OllamaError("/api/chat: response has no message content")
        return Generation(
            text=msg["content"],
            wall_s=wall,
            eval_tokens=int(obj.get("eval_count", 0)),
            eval_s=int(obj.get("eval_duration", 0)) / 1e9,
            prompt_tokens=int(obj.get("prompt_eval_count", 0)),
            prompt_s=int(obj.get("prompt_eval_duration", 0)) / 1e9,
            load_s=int(obj.get("load_duration", 0)) / 1e9,
        )

    def residency(self, model: str) -> Residency | None:
        for m in self._request("/api/ps").get("models", []):
            if m.get("name") == model or m.get("model") == model:
                return Residency(int(m.get("size", 0)), int(m.get("size_vram", 0)))
        return None

    def file_size(self, model: str) -> int | None:
        for m in self._request("/api/tags").get("models", []):
            if m.get("name") == model or m.get("model") == model:
                return int(m.get("size", 0))
        return None

    def unload(self, model: str) -> None:
        self._request("/api/generate", {"model": model, "keep_alive": 0})
