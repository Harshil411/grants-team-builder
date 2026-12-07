"""CLI: refresh the local solicitation database from grants.gov.

    uv run python scripts/harvest.py               # full incremental harvest
    uv run python scripts/harvest.py --limit 100   # cap detail fetches (quick test)

The same function backs the "Refresh solicitations" button in the Streamlit app.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from grantteams.config import GRANTS_DB, ensure_dirs  # noqa: E402
from grantteams.grants.harvest import harvest  # noqa: E402
from grantteams.grants.store import GrantStore  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None, help="max detail fetches this run")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    ensure_dirs()
    store = GrantStore(GRANTS_DB)
    last = [0.0]

    def progress(done: int, total: int, msg: str) -> None:
        if time.time() - last[0] > 5 or done == total:
            print(f"  {msg}", flush=True)
            last[0] = time.time()

    report = harvest(store, max_workers=args.workers, detail_limit=args.limit,
                     progress=progress)
    print(json.dumps(report.__dict__, indent=2))
    print(f"active={len(store.active())} archived={len(store.archived())} -> {GRANTS_DB}")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
