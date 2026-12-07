"""CLI: build the faculty evidence index (ChromaDB + BM25 + metrics + co-author graph).

    uv run python scripts/build_index.py

Takes a few minutes on a laptop CPU with the default local ONNX embedder (the model,
~80 MB, is downloaded once on first use). Re-running rebuilds from scratch.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from grantteams.config import ensure_dirs  # noqa: E402
from grantteams.faculty.index import build_index  # noqa: E402

if __name__ == "__main__":
    ensure_dirs()
    build_index(progress=lambda m: print(m, flush=True))
