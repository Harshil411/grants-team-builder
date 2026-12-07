"""CLI: list the models VT ARC currently serves and smoke-test the configured tiers.

    uv run python scripts/list_models.py           # list model ids
    uv run python scripts/list_models.py --test    # + one tiny call to each configured tier

VT ARC re-points aliases and adds models often (Module 2 / provisioning page), so check
here before setting VT_ARC_MODEL / VT_ARC_FAST_MODEL in .env.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openai import OpenAI  # noqa: E402

from grantteams.config import get_settings  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="smoke-test the configured models")
    args = ap.parse_args()
    s = get_settings().llm
    if not s.configured:
        print("VT_ARC_API_KEY is not set (save your .env file?).")
        return 1
    client = OpenAI(base_url=s.base_url, api_key=s.api_key, timeout=60, max_retries=0)
    try:
        models = sorted(m.id for m in client.models.list().data)
    except Exception as exc:
        print(f"Could not list models ({type(exc).__name__}: {exc}). On VPN/eduroam?")
        return 1
    print(f"{len(models)} models served by {s.base_url}:")
    for m in models:
        tag = " <- VT_ARC_MODEL" if m == s.model else " <- VT_ARC_FAST_MODEL" \
            if m == s.fast_model else ""
        print(f"  {m}{tag}")
    for label, name in (("smart", s.model), ("fast", s.fast_model)):
        if name not in models:
            print(f"WARNING: configured {label} model '{name}' is not in the list")
    if args.test:
        for label, name in (("smart", s.model), ("fast", s.fast_model)):
            t0 = time.time()
            try:
                r = client.chat.completions.create(
                    model=name, temperature=0, max_tokens=1024,
                    messages=[{"role": "user", "content": "Reply with the single word: ok"}])
                text = (r.choices[0].message.content or "").strip()
                u = r.usage
                print(f"[{label}] {name}: {text[:40]!r} in {time.time() - t0:.1f}s "
                      f"(prompt {u.prompt_tokens}, completion {u.completion_tokens} tokens)")
            except Exception as exc:
                print(f"[{label}] {name}: FAILED {type(exc).__name__}: {str(exc)[:200]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
