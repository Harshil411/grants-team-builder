"""Team export + build log (requirements 22 and 23; "10 Principles" #8 provenance).

* `team_record` turns a team version into the final-team artifact requirement 22 asks
  for: member, department, role, rationale, area(s) covered and supporting publication
  IDs (Scopus EID + DOI) — used for the approval log and the download buttons.
* `log_build` appends one JSON line per build to data/traces/builds.jsonl with
  everything needed to reproduce it: the solicitation text hash, the frozen profile,
  the constraints, the scoring-config and template hashes, the model names, the
  resulting team signature, and every LLM call (purpose, model, tokens, latency,
  cache hit). Same inputs in the log => same team out of the code.
"""
from __future__ import annotations

import csv
import io
import json
from dataclasses import asdict
from datetime import datetime, timezone

from .config import TRACES_DIR
from .team.models import Explanation, ProfileRecord, TeamConstraints, TeamResult

BUILD_LOG = TRACES_DIR / "builds.jsonl"


def team_record(team: TeamResult, explanation: Explanation | None, *, opp: dict,
                version: int | None = None) -> dict:
    narr = {m.faculty_id: m for m in explanation.narrative.members} if explanation else {}
    ev = {e.id: e for e in team.evidence}
    members = []
    for m in team.members:
        c = m.candidate
        members.append({
            "faculty_id": m.faculty_id, "scopus_id": m.faculty_id.split("~")[0],
            "name": c.name, "department": c.department, "rank": c.rank, "role": m.role,
            "areas_covered": [a for a in c.covered_areas if a in team.areas],
            "rationale": narr[m.faculty_id].contribution if m.faculty_id in narr else "",
            "computed_facts": m.reasons,
            "supporting_publications": [
                {"id": e, "eid": ev[e].eid, "doi": ev[e].doi, "title": ev[e].title,
                 "year": ev[e].year, "journal": ev[e].venue, "area": ev[e].area}
                for e in m.evidence_ids if e in ev],
        })
    return {"opp_id": team.opp_id, "opp_title": opp.get("title", ""),
            "opp_number": opp.get("number", ""), "version": version, "status": team.status,
            "areas": team.areas, "no_evidence_areas": team.uncovered_areas,
            "team_gaps": team.team_gaps, "scoring_hash": team.scoring_hash,
            "explanation_source": explanation.source if explanation else None,
            "team_summary": explanation.narrative.team_summary if explanation else "",
            "members": members}


def team_csv(record: dict) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["role", "name", "department", "rank", "areas_covered", "rationale",
                "supporting_publication_ids", "supporting_dois"])
    for m in record["members"]:
        w.writerow([m["role"], m["name"], m["department"], m["rank"],
                    "; ".join(m["areas_covered"]), m["rationale"],
                    "; ".join(p["eid"] for p in m["supporting_publications"]),
                    "; ".join(p["doi"] for p in m["supporting_publications"] if p["doi"])])
    return buf.getvalue()


def log_build(*, team: TeamResult, explanation: Explanation | None, profile: ProfileRecord,
              constraints: TeamConstraints, template_hash: str, models: dict,
              calls: list, elapsed_s: float, source: str = "app") -> dict:
    row = {
        "ts": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "source": source, "opp_id": team.opp_id,
        "inputs": {"solicitation_text_hash": profile.text_hash,
                   "profile": {"source": profile.source, "prompt_version": profile.prompt_version,
                               "model": profile.model,
                               "areas": profile.profile.expertise_areas},
                   "effective_areas": team.areas,
                   "constraints": constraints.model_dump(),
                   "scoring_hash": team.scoring_hash, "template_hash": template_hash,
                   "models": models},
        # who was CONSIDERED, not just who was chosen (Module 15, "Why was I never
        # suggested?"): with the frozen inputs above, any build can also be replayed exactly
        "considered": team.pool_ids,
        "output": {"status": team.status, "team": [list(x) for x in team.signature()],
                   "no_evidence_areas": team.uncovered_areas, "team_gaps": team.team_gaps,
                   "explanation_source": explanation.source if explanation else None,
                   "verifier_findings": len(explanation.verification_errors)
                   if explanation else 0},
        "llm_calls": [asdict(r) for r in calls], "elapsed_s": elapsed_s,
    }
    try:
        BUILD_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(BUILD_LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
    except OSError:
        pass   # logging must never break a build
    return row
