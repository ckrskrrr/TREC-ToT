"""One LLM client for every role (rewrite, rerank, closed-book, perturb).

- Each role has a chain of (provider, model, thinking) in config.LLM_CHAINS,
  tried in order. A model that is retired (404) or out of daily quota is
  skipped for the rest of the run.
- Every response is cached in SQLite (key = provider + model + prompt + options),
  so re-running an experiment costs no quota. The cache records which model
  answered, so mixed-model runs can be reported honestly.
- Free-tier limits: requests are paced per model, 429s are retried with the
  server's suggested delay.
- Usage (calls, cached calls, tokens) is counted per role and per model.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from collections import defaultdict
from dataclasses import dataclass

import requests

from .. import config


@dataclass
class LLMUsage:
    calls: int = 0
    cached_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class ModelUnavailable(Exception):
    """Daily quota used up, or the model is retired: skip it for this run."""


class LLMClient:
    def __init__(self, cache_path=config.LLM_CACHE, chains: dict | None = None, min_interval: float = 2.0):
        self.chains = chains or config.LLM_CHAINS
        self.min_interval = {"gemini": min_interval, "groq": 2.0}
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(cache_path), check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, provider TEXT, model TEXT, "
                        "role TEXT, response TEXT, in_tok INT, out_tok INT, created REAL)")
        self.db.commit()
        self.lock = threading.Lock()
        self.model_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
        self.last_call: dict[str, float] = defaultdict(float)
        self.unavailable: set[str] = set()
        self.usage: dict[str, LLMUsage] = defaultdict(LLMUsage)
        self.answered_by: dict[str, int] = defaultdict(int)  # "role:model" -> calls (incl. cached)

    # ------------------------------------------------------------ public
    def complete(self, prompt: str, *, role: str, json_mode: bool = False, max_tokens: int = 4096,
                 temperature: float = 0.0) -> str:
        chain = self.chains.get(role) or self.chains["rewrite"]
        # 1) any model's cached answer counts (cheap re-runs)
        for provider, model, think in chain:
            hit = self._cache_get(self._key(provider, model, think, prompt, json_mode, max_tokens, temperature))
            if hit is not None:
                self.usage[role].cached_calls += 1
                self.answered_by[f"{role}:{model}"] += 1
                return hit
        # 2) live call, falling through the chain
        last_err = None
        for provider, model, think in chain:
            if model in self.unavailable:
                continue
            try:
                text, tin, tout = self._call(provider, model, think, prompt, json_mode, max_tokens, temperature)
            except ModelUnavailable as e:
                self.unavailable.add(model)
                last_err = e
                print(f"  [llm] {model} unavailable ({str(e)[:90]}) -> next model", flush=True)
                continue
            except Exception as e:  # noqa: BLE001 - try the next model
                last_err = e
                print(f"  [llm] {model} failed: {str(e)[:160]} -> next model", flush=True)
                continue
            self._cache_put(self._key(provider, model, think, prompt, json_mode, max_tokens, temperature),
                            provider, model, role, text, tin, tout)
            u = self.usage[role]
            u.calls += 1
            u.input_tokens += tin
            u.output_tokens += tout
            self.answered_by[f"{role}:{model}"] += 1
            return text
        raise RuntimeError(f"all LLM models failed for role {role}: {last_err}")

    def complete_json(self, prompt: str, *, role: str, max_tokens: int = 4096) -> dict | list | None:
        """complete() + tolerant JSON parsing (strips code fences, finds the first {...} or [...])."""
        return parse_json(self.complete(prompt, role=role, json_mode=True, max_tokens=max_tokens))

    def usage_summary(self) -> dict:
        return {"by_role": {r: vars(u) for r, u in self.usage.items()}, "answered_by": dict(self.answered_by)}

    # ------------------------------------------------------------ cache
    @staticmethod
    def _key(*parts) -> str:
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()

    def _cache_get(self, key):
        with self.lock:
            row = self.db.execute("SELECT response FROM cache WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def _cache_put(self, key, provider, model, role, text, tin, tout):
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?,?,?,?,?,?)",
                            (key, provider, model, role, text, tin, tout, time.time()))
            self.db.commit()

    # ------------------------------------------------------------ providers
    def _pace(self, provider, model):
        with self.model_locks[model]:
            wait = self.last_call[model] + self.min_interval[provider] - time.time()
            self.last_call[model] = time.time() + max(wait, 0)
        if wait > 0:
            time.sleep(wait)

    def _call(self, provider, model, think, prompt, json_mode, max_tokens, temperature, attempts: int = 6):
        for attempt in range(attempts):
            self._pace(provider, model)
            try:
                if provider == "gemini":
                    r = self._gemini(model, think, prompt, json_mode, max_tokens, temperature)
                else:
                    r = self._groq(model, prompt, json_mode, max_tokens, temperature)
            except requests.RequestException as e:
                time.sleep(2 * (attempt + 1))
                if attempt == attempts - 1:
                    raise RuntimeError(f"network error: {e}") from e
                continue
            if r.status_code == 200:
                text, tin, tout = self._parse(provider, r.json())
                if text.strip():
                    return text, tin, tout
                time.sleep(2)  # empty answer (e.g. safety/length): retry once more
                continue
            body = r.text
            if r.status_code == 404 or (r.status_code == 429 and "PerDay" in body):
                raise ModelUnavailable(body[:200])
            if r.status_code == 429:
                delay = _retry_delay(r) or 10 * (attempt + 1)
                print(f"  [llm] {model} rate-limited, waiting {delay:.0f}s", flush=True)
                time.sleep(min(delay, 90))
                continue
            if r.status_code in (500, 502, 503, 504):
                time.sleep(5 * (attempt + 1))
                continue
            raise RuntimeError(f"HTTP {r.status_code}: {body[:300]}")
        raise RuntimeError(f"{model} gave up after {attempts} attempts")

    def _gemini(self, model, think, prompt, json_mode, max_tokens, temperature):
        gen = {"temperature": temperature, "maxOutputTokens": max_tokens}
        if json_mode:
            gen["responseMimeType"] = "application/json"
        if think:
            gen["thinkingConfig"] = {"thinkingLevel": think}
        return requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                             headers={"x-goog-api-key": config.GEMINI_API_KEY},
                             json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": gen},
                             timeout=180)

    def _groq(self, model, prompt, json_mode, max_tokens, temperature):
        body = {"model": model, "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature, "max_completion_tokens": min(max_tokens, 2048)}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if "gpt-oss" in model:
            body["reasoning_effort"] = "low"
        return requests.post("https://api.groq.com/openai/v1/chat/completions",
                             headers={"Authorization": f"Bearer {config.GROQ_API_KEY}"}, json=body, timeout=120)

    @staticmethod
    def _parse(provider, data):
        if provider == "gemini":
            cand = (data.get("candidates") or [{}])[0]
            parts = (cand.get("content") or {}).get("parts") or []
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            um = data.get("usageMetadata") or {}
            return text, um.get("promptTokenCount", 0), um.get("candidatesTokenCount", 0) + um.get("thoughtsTokenCount", 0)
        msg = data["choices"][0]["message"]
        um = data.get("usage") or {}
        return msg.get("content") or "", um.get("prompt_tokens", 0), um.get("completion_tokens", 0)


def _retry_delay(r) -> float | None:
    if r.headers.get("retry-after"):
        try:
            return float(r.headers["retry-after"])
        except ValueError:
            pass
    m = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', r.text)
    return float(m.group(1)) + 1 if m else None


def parse_json(text: str):
    if not text:
        return None
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"(\{.*\}|\[.*\])", t, re.S)
        if m:
            try:
                return json.loads(m.group(1))
            except json.JSONDecodeError:
                return None
    return None


_client: LLMClient | None = None


def get_client() -> LLMClient:
    """Process-wide shared client (one cache connection, shared pacing)."""
    global _client
    if _client is None:
        _client = LLMClient()
    return _client
