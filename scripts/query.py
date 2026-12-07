"""CLI: inspect retrieval + scoring for one or more expertise areas (no LLM).

    uv run python scripts/query.py "bayesian functional data analysis"
    uv run python scripts/query.py "neural circuits" "zebrafish genetics" --team
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from grantteams.config import load_scoring_config  # noqa: E402
from grantteams.faculty.index import FacultyIndex  # noqa: E402
from grantteams.team.models import TeamConstraints  # noqa: E402
from grantteams.team.retrieve import retrieve_for_areas  # noqa: E402
from grantteams.team.score import build_candidates  # noqa: E402
from grantteams.team.select import select_team  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("areas", nargs="+")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--team", action="store_true", help="also run team selection")
    args = ap.parse_args()

    cfg = load_scoring_config()
    index = FacultyIndex()
    areas = sorted(a.lower() for a in args.areas)
    cons = TeamConstraints()
    hits, best = retrieve_for_areas(index, areas, cons, cfg)
    cands = build_candidates(index, areas, hits, cons, cfg)
    for a in areas:
        print(f"\n=== {a}  (best cosine {best[a]:.3f})")
        top = sorted(cands.values(), key=lambda c: (-c.areas[a].rel, c.faculty_id))[:args.top]
        for c in top:
            fit = c.areas[a]
            print(f"  {fit.rel:.3f}  {'COVERS' if fit.covered else '      '}  "
                  f"n={fit.n_support:<2} best={fit.best_cosine:.2f}  {c.name:<28} "
                  f"{c.department:<22} {c.rank}")
    if args.team:
        res = select_team(opp_id="cli", areas=areas, cands=cands, constraints=cons,
                          counts=index.coauthors, pubs=index.pubs, cfg=cfg, best_cosines=best)
        print(f"\nSTATUS {res.status}  J={res.objective}  parts={res.objective_parts}  "
              f"pool={res.pool_size}")
        for m in res.members:
            print(f"  {m.role:<17} {m.candidate.name:<28} {m.candidate.department}")
            for r in m.reasons:
                print(f"      - {r}")
        for msg in res.messages:
            print("  *", msg)


if __name__ == "__main__":
    main()
