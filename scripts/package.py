"""CLI: build the Canvas submission zip.

    uv run python scripts/package.py            # -> dist/grant_team_builder_<date>.zip
    uv run python scripts/package.py --video ~/Desktop/demo.mp4   # + video/grant_team_builder_demo.mp4

Includes code, README, docs, prompts, config, eval fixtures/reports, the pre-harvested
data/grants.json and the zipped faculty CSVs. EXCLUDES secrets (.env), the virtualenv,
the locally built index, caches, sessions and traces — and refuses to run if anything
that looks like a secret would be included.
"""
from __future__ import annotations

import argparse
import re
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXCLUDE_DIRS = {".venv", ".git", ".vscode", "__pycache__", ".pytest_cache", ".ruff_cache", "dist",
                "data/index", "data/cache", "data/sessions", "data/traces",
                "sample_solutions"}   # the instructor's course materials, not part of the submission
# data/profiles IS shipped: the frozen solicitation profiles make the grader's first
# builds reproduce the documented teams instead of re-sampling the LLM.
EXCLUDE_FILES = {".env", "data/approved_teams.jsonl", "data/raw/authors.csv",
                 "data/raw/publications.csv", ".DS_Store"}
EXCLUDE_SUFFIXES = {".pyc", ".tmp", ".zip"}
KEEP_ZIPS = {"data/raw/authors.csv.zip", "data/raw/publications.csv.zip"}
SECRET_RE = re.compile(r"(VT_ARC_API_KEY|OPEN_AI_API_KEY|ELSEVIER_API_KEY)[ \t]*=[ \t]*[A-Za-z0-9_\-]{12,}")


def included(rel: str) -> bool:
    if rel in KEEP_ZIPS:
        return True
    parts = rel.split("/")
    if any("/".join(parts[:i]) in EXCLUDE_DIRS for i in range(1, len(parts) + 1)):
        return False
    if rel in EXCLUDE_FILES or Path(rel).name in EXCLUDE_FILES:
        return False
    return Path(rel).suffix not in EXCLUDE_SUFFIXES


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--video", type=Path, help="demo video to ship as video/grant_team_builder_demo.mp4")
    args = ap.parse_args()
    if args.video and not args.video.expanduser().is_file():
        print(f"REFUSING: video not found: {args.video}")
        return 1
    files = sorted(p for p in ROOT.rglob("*") if p.is_file()
                   and included(p.relative_to(ROOT).as_posix()))
    for p in files:
        if p.suffix in {".py", ".md", ".txt", ".yaml", ".toml", ".example", ".json"} and \
                p.stat().st_size < 2_000_000:
            if SECRET_RE.search(p.read_text(encoding="utf-8", errors="ignore")):
                print(f"REFUSING: {p.relative_to(ROOT)} appears to contain a secret")
                return 1
    out_dir = ROOT / "dist"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"grant_team_builder_{time.strftime('%Y%m%d')}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zf.write(p, Path("grant_team_builder") / p.relative_to(ROOT))
        if args.video:   # already compressed: store it, don't deflate it again
            zf.write(args.video.expanduser(), "grant_team_builder/video/grant_team_builder_demo.mp4",
                     compress_type=zipfile.ZIP_STORED)
    size = out.stat().st_size / 1e6
    print(f"wrote {out} ({len(files) + bool(args.video)} files, {size:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
