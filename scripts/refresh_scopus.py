"""CLI: pull recent publications for every faculty member from the Scopus API.

    uv run python scripts/refresh_scopus.py --since 2025      # needs ELSEVIER_API_KEY
    uv run python scripts/build_index.py                       # then rebuild the index

Writes data/raw/publications_scopus_update.csv (same columns as publications.csv),
which the loader merges with the base CSV (duplicates by EID are dropped). Run it on
the VT network so abstracts are entitled. ~500 requests; responses are cached 7 days.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from grantteams.config import RAW_DIR  # noqa: E402
from grantteams.faculty.elsevier import ElsevierUnavailable, ScopusClient  # noqa: E402
from grantteams.faculty.load import load_authors  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", type=int, default=2025, help="first publication year to pull")
    ap.add_argument("--limit", type=int, default=None, help="only the first N authors")
    args = ap.parse_args()
    client = ScopusClient()
    if not client.available:
        print("Set ELSEVIER_API_KEY in .env first (https://dev.elsevier.com).")
        return 1
    authors = load_authors()
    ids = sorted(set(authors["scopus_id"]))[: args.limit]
    rows = []
    for i, sid in enumerate(ids, start=1):
        try:
            rows.extend(client.recent_publications(sid, args.since))
        except ElsevierUnavailable as exc:
            print(f"stopping: {exc}")
            break
        except Exception as exc:  # one bad author should not stop the refresh
            print(f"  {sid}: {exc}")
        if i % 25 == 0:
            print(f"  {i}/{len(ids)} authors, {len(rows)} publications")
    if not rows:
        print("no publications retrieved")
        return 1
    df = pd.DataFrame(rows).drop_duplicates("EID")
    out = RAW_DIR / "publications_scopus_update.csv"
    df.to_csv(out, index=False)
    print(f"wrote {len(df)} publications -> {out}. Now run scripts/build_index.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
