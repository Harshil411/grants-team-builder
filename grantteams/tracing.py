"""Observability and budgets for every LLM call (requirements 20 and 23; Module 7, Lab 9).

`Tracer` records one row per model call (purpose, model, tokens, latency, cache hit) so
the UI can show what a team-build actually cost. `Budget` is a deterministic circuit
breaker that is checked in code *before* each call — the model never decides how much
it may spend.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


class BudgetExceeded(RuntimeError):
    """Raised before a model call that would break the per-request budget."""


@dataclass
class CallRecord:
    ts: float
    purpose: str                 # e.g. "analyze", "narrate", "repair", "route", "answer"
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    cached: bool
    ok: bool
    error: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class Tracer:
    """Collects call records; thread-safe because harvest/eval may use worker threads."""
    records: list[CallRecord] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, rec: CallRecord) -> None:
        with self._lock:
            self.records.append(rec)

    def since(self, index: int) -> list[CallRecord]:
        return self.records[index:]

    def summary(self, records: list[CallRecord] | None = None,
                usd_in: float = 0.0, usd_out: float = 0.0) -> dict:
        recs = self.records if records is None else records
        live = [r for r in recs if not r.cached]
        prompt = sum(r.prompt_tokens for r in live)
        completion = sum(r.completion_tokens for r in live)
        return {
            "model_calls": len(live),
            "cache_hits": sum(1 for r in recs if r.cached),
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
            "total_latency_s": round(sum(r.latency_s for r in live), 2),
            "est_cost_usd": round(prompt / 1e6 * usd_in + completion / 1e6 * usd_out, 5),
            "failures": sum(1 for r in recs if not r.ok),
        }

    def dump_jsonl(self, path: Path, records: list[CallRecord] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            for r in (self.records if records is None else records):
                fh.write(json.dumps(asdict(r)) + "\n")


@dataclass
class Budget:
    """Per-request ceiling on model calls and tokens. `check()` runs before a call using
    a cheap chars/4 estimate; `charge()` runs after, using the server's real usage."""
    max_calls: int = 4
    max_tokens: int = 60_000
    calls: int = 0
    tokens: int = 0

    def check(self, estimated_tokens: int) -> None:
        if self.calls + 1 > self.max_calls:
            raise BudgetExceeded(f"call budget exhausted ({self.max_calls} calls)")
        if self.tokens + estimated_tokens > self.max_tokens:
            raise BudgetExceeded(
                f"token budget would be exceeded ({self.tokens}+{estimated_tokens} > "
                f"{self.max_tokens})")

    def charge(self, rec: CallRecord) -> None:
        if not rec.cached:
            self.calls += 1
            self.tokens += rec.total_tokens


def estimate_tokens(text: str) -> int:
    """~4 characters per token: good enough for a pre-call budget check, and avoids a
    tokenizer download whose encoding would not match the served model anyway."""
    return max(1, len(text) // 4)


def now() -> float:
    return time.time()
