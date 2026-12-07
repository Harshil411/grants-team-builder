"""VT ARC LLM client: retries, rate limiting, structured output, caching, tracing.

Ported from the course labs (structured_outputs/extract.py and rag_reranker/rag.py) and
hardened for an app that a grader runs unattended:

* Endpoint realities baked in (see the labs):
  - `vt-arc-llm` is a REASONING model: it spends hidden tokens before answering, so a
    small `max_tokens` returns content=None. We never go below 1024.
  - VT ARC allows ~30 requests/minute. A client-side sliding-window limiter keeps us
    under that, and "Rate limit" errors are waited out instead of crashing.
  - Strict `.parse()` output is sometimes corrupted by a stray leading "{". We fall
    back to a non-strict json_schema request and validate leniently ourselves.
  - Even "non-thinking" models (e.g. DeepSeek-V4.1-Flash) spend hidden tokens before
    the JSON; when the budget runs out the reply is EMPTY with finish_reason="length".
    Truncated replies are retried with a doubled budget (up to the 8k proxy cap).
* temperature=0 everywhere: we want the same output for the same input (Module 2).
* A disk cache keyed by sha256(model, messages, schema, max_tokens) makes repeated
  requests free AND identical — the cheapest reproducibility mechanism there is.
* Every call is traced (tokens, latency, cache hit) and checked against a Budget.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import deque
from typing import Type, TypeVar

import openai
from openai import OpenAI
from pydantic import BaseModel, ValidationError

from .config import CACHE_DIR, LLMSettings, get_settings
from .tracing import Budget, CallRecord, Tracer, estimate_tokens

T = TypeVar("T", bound=BaseModel)

MIN_MAX_TOKENS = 1024
# VT ARC caps NON-streaming output at 8,000 tokens; a truncated reply is retried with a
# doubled budget up to this ceiling.
MAX_OUTPUT_TOKENS = 8000


class LLMUnavailable(RuntimeError):
    """The LLM cannot be reached or is not configured. Callers switch to degraded mode
    (keyword profile / templated explanation) instead of failing the user (requirement 23)."""


class LLMOutputError(RuntimeError):
    """The model answered, but not in a usable shape after all retries."""


class _Truncated(LLMOutputError):
    """Internal: the reply hit max_tokens before finishing (retried with more budget)."""


# ------------------------------------------------------------------ rate limiter ----
class _RateLimiter:
    """Sliding-window limiter shared by every client in the process."""

    def __init__(self, per_minute: int):
        self.per_minute = max(1, per_minute)
        self.calls: deque[float] = deque()
        self.lock = threading.Lock()

    def wait(self) -> None:
        while True:
            with self.lock:
                now = time.monotonic()
                while self.calls and now - self.calls[0] > 60:
                    self.calls.popleft()
                if len(self.calls) < self.per_minute:
                    self.calls.append(now)
                    return
                sleep_for = 60 - (now - self.calls[0]) + 0.05
            time.sleep(max(0.05, sleep_for))


_LIMITER: _RateLimiter | None = None


def _limiter(per_minute: int) -> _RateLimiter:
    global _LIMITER
    if _LIMITER is None:
        _LIMITER = _RateLimiter(per_minute)
    return _LIMITER


# ------------------------------------------------------------------ JSON repair -----
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def _validate_lenient(schema: Type[T], text: str) -> T:
    """Validate `text` against `schema`, repairing the corruptions we have seen:
    markdown code fences, prose before the JSON, and the VT ARC stray leading '{'."""
    text = (text or "").strip()
    candidates = [text, _FENCE_RE.sub("", text).strip()]
    first = text.find("{")
    if first != -1:
        candidates.append(text[first:text.rfind("}") + 1])
        second = text.find("{", first + 1)
        if second != -1:
            candidates.append(text[second:text.rfind("}") + 1])
    last_err: Exception | None = None
    for cand in candidates:
        if not cand:
            continue
        try:
            return schema.model_validate_json(cand)
        except (ValidationError, ValueError) as exc:
            last_err = exc
    raise LLMOutputError(f"unparseable {schema.__name__} output: {last_err}")


def _usage_dict(usage) -> dict:
    """Normalise the SDK usage object (or a cached dict, or None) to plain ints."""
    if usage is None:
        return {"prompt_tokens": 0, "completion_tokens": 0}
    if isinstance(usage, dict):
        return {"prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0)}
    return {"prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0)}


# ------------------------------------------------------------------ the client ------
class LLMClient:
    def __init__(self, settings: LLMSettings | None = None, tracer: Tracer | None = None,
                 use_cache: bool = True):
        self.settings = settings or get_settings().llm
        self.tracer = tracer or Tracer()
        self.use_cache = use_cache
        self._client: OpenAI | None = None
        self._cache_dir = CACHE_DIR / "llm"

    # -- plumbing -------------------------------------------------------------------
    @property
    def available(self) -> bool:
        return self.settings.configured

    def _openai(self) -> OpenAI:
        if not self.settings.configured:
            raise LLMUnavailable("VT ARC credentials are not configured (see .env.example)")
        if self._client is None:
            # max_retries=0: we own the retry policy below (the SDK's default would
            # silently multiply our call count against the 30/min limit).
            self._client = OpenAI(base_url=self.settings.base_url,
                                  api_key=self.settings.api_key,
                                  timeout=300, max_retries=0)
        return self._client

    def model_for(self, tier: str) -> str:
        return self.settings.fast_model if tier == "fast" else self.settings.model

    def _cache_key(self, payload: dict) -> str:
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _cache_get(self, key: str) -> dict | None:
        path = self._cache_dir / f"{key}.json"
        if self.use_cache and path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None
        return None

    def _cache_put(self, key: str, value: dict) -> None:
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = self._cache_dir / f"{key}.tmp"
        tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._cache_dir / f"{key}.json")

    def _call_with_retries(self, fn, *, purpose: str, model: str):
        """Run one API call with the lab-proven retry policy. Connection failures (no
        VPN, endpoint down) surface quickly as LLMUnavailable so the UI can degrade."""
        limiter = _limiter(self.settings.requests_per_minute)
        rate_waits, outage_waits = 0, 0
        while True:
            limiter.wait()
            try:
                return fn()
            except openai.AuthenticationError as exc:
                raise LLMUnavailable(f"VT ARC rejected the API key: {exc}") from exc
            except openai.APIConnectionError as exc:
                outage_waits += 1
                if outage_waits > 1:
                    raise LLMUnavailable(f"cannot reach VT ARC (VPN?): {exc}") from exc
                time.sleep(3)
            except Exception as exc:  # RateLimitError, 5xx, proxy hiccups
                msg = str(exc)
                if "rate limit" in msg.lower() or isinstance(exc, openai.RateLimitError):
                    rate_waits += 1
                    if rate_waits > 4:
                        raise LLMUnavailable("rate-limited for too long; try again soon") \
                            from exc
                    time.sleep(30)
                    continue
                if "unavailable" in msg.lower() or "disconnected" in msg.lower() \
                        or isinstance(exc, openai.InternalServerError):
                    outage_waits += 1
                    if outage_waits > 3:
                        raise LLMUnavailable(f"VT ARC unavailable: {exc}") from exc
                    time.sleep(10)
                    continue
                raise

    def _trace(self, *, purpose, model, usage, t0, cached, ok, error=None,
               budget: Budget | None = None) -> CallRecord:
        u = _usage_dict(usage)
        rec = CallRecord(ts=time.time(), purpose=purpose, model=model,
                         prompt_tokens=u["prompt_tokens"],
                         completion_tokens=u["completion_tokens"],
                         latency_s=round(time.time() - t0, 3), cached=cached, ok=ok,
                         error=error)
        self.tracer.record(rec)
        if budget is not None:
            budget.charge(rec)
        return rec

    # -- public API -----------------------------------------------------------------
    def chat(self, messages: list[dict], *, purpose: str, tier: str = "smart",
             max_tokens: int = 2048, budget: Budget | None = None) -> str:
        """Plain text completion (used for grounded follow-up answers)."""
        model = self.model_for(tier)
        max_tokens = max(MIN_MAX_TOKENS, max_tokens)
        key = self._cache_key({"kind": "chat", "model": model, "messages": messages,
                               "max_tokens": max_tokens})
        t0 = time.time()
        hit = self._cache_get(key)
        if hit is not None:
            self._trace(purpose=purpose, model=model, usage=hit.get("usage", {}), t0=t0,
                        cached=True, ok=True, budget=budget)
            return hit["content"]
        if budget is not None:
            budget.check(estimate_tokens(json.dumps(messages)) + max_tokens)
        client = self._openai()
        budget_tokens = max_tokens
        while True:
            resp = self._call_with_retries(
                lambda n=budget_tokens: client.chat.completions.create(
                    model=model, messages=messages, temperature=0, max_tokens=n),
                purpose=purpose, model=model)
            content = (resp.choices[0].message.content or "").strip()
            truncated = resp.choices[0].finish_reason == "length"
            if not truncated or budget_tokens >= MAX_OUTPUT_TOKENS:
                break
            self._trace(purpose=purpose, model=model, usage=resp.usage, t0=t0, cached=False,
                        ok=False, error=f"truncated at {budget_tokens} tokens; retrying",
                        budget=budget)
            budget_tokens = min(MAX_OUTPUT_TOKENS, budget_tokens * 2)
            t0 = time.time()
        ok = bool(content)
        self._trace(purpose=purpose, model=model, usage=resp.usage, t0=t0, cached=False,
                    ok=ok, error=None if ok else "empty content", budget=budget)
        if not ok:
            raise LLMOutputError("model returned empty content (reasoning budget?)")
        self._cache_put(key, {"content": content, "usage": _usage_dict(resp.usage)})
        return content

    def structured(self, messages: list[dict], schema: Type[T], *, purpose: str,
                   tier: str = "smart", max_tokens: int = 4096, max_retries: int = 2,
                   budget: Budget | None = None, cache_salt: str = "") -> T:
        """Return a validated Pydantic object. Structured output is a *control
        mechanism* (Module 5): downstream code relies on the shape, not on prose."""
        model = self.model_for(tier)
        max_tokens = max(MIN_MAX_TOKENS, max_tokens)
        json_schema = schema.model_json_schema()
        key = self._cache_key({"kind": "structured", "model": model, "messages": messages,
                               "schema": json_schema, "max_tokens": max_tokens,
                               **({"salt": cache_salt} if cache_salt else {})})
        t0 = time.time()
        hit = self._cache_get(key)
        if hit is not None:
            try:
                obj = schema.model_validate(hit["content"])
                self._trace(purpose=purpose, model=model, usage=hit.get("usage", {}),
                            t0=t0, cached=True, ok=True, budget=budget)
                return obj
            except ValidationError:
                pass  # schema changed since caching; fall through to a live call

        client = self._openai()
        last_error: Exception | None = None
        attempt_messages = list(messages)
        budget_tokens = max_tokens
        for _attempt in range(max_retries + 1):
            if budget is not None:
                budget.check(estimate_tokens(json.dumps(attempt_messages)) + budget_tokens)
            t0 = time.time()
            resp = None
            try:
                # Non-strict json_schema request + our own lenient validation. (The
                # labs showed strict .parse() is the path VT ARC most often corrupts.)
                resp = self._call_with_retries(
                    lambda msgs=attempt_messages, n=budget_tokens: client.chat.completions.create(
                        model=model, messages=msgs, temperature=0,
                        max_tokens=n,
                        response_format={"type": "json_schema",
                                         "json_schema": {"name": schema.__name__,
                                                         "schema": json_schema}}),
                    purpose=purpose, model=model)
                message = resp.choices[0].message
                if getattr(message, "refusal", None):
                    raise LLMOutputError(f"model refused: {message.refusal}")
                if resp.choices[0].finish_reason == "length" and budget_tokens < MAX_OUTPUT_TOKENS:
                    raise _Truncated(f"reply truncated at {budget_tokens} tokens")
                obj = _validate_lenient(schema, message.content or "")
                self._trace(purpose=purpose, model=model, usage=resp.usage, t0=t0,
                            cached=False, ok=True, budget=budget)
                self._cache_put(key, {"content": obj.model_dump(mode="json"),
                                      "usage": _usage_dict(resp.usage)})
                return obj
            except _Truncated as exc:
                # Out of output budget (hidden reasoning ate it): same request, 2x budget.
                last_error = exc
                self._trace(purpose=purpose, model=model, usage=resp.usage, t0=t0,
                            cached=False, ok=False, error=str(exc), budget=budget)
                budget_tokens = min(MAX_OUTPUT_TOKENS, budget_tokens * 2)
                continue
            except (ValidationError, ValueError, LLMOutputError) as exc:
                last_error = exc
                self._trace(purpose=purpose, model=model,
                            usage=resp.usage if resp is not None else None, t0=t0,
                            cached=False, ok=False, error=str(exc)[:300], budget=budget)
                # Bounded self-repair: show the model its own validation error once.
                attempt_messages = list(messages) + [{
                    "role": "user",
                    "content": f"Your previous reply was not valid JSON for the schema "
                               f"({str(exc)[:300]}). Reply again with ONLY the JSON object."}]
        raise LLMOutputError(f"no valid {schema.__name__} after {max_retries} attempts: "
                             f"{last_error}")
