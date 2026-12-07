"""Explain an already-selected team (the LLM's only job in team building).

Prompt = fixed SYSTEM rules (not editable)  +  user-editable TEMPLATE with named slots.

The template is the spec's "user-defined prompt template": the user can change tone,
emphasis or structure, but NOT membership — selection already happened in code, the
system rules forbid adding people, and the verifier rejects any output that does.
Template slots are whitelisted and validated before use (Primer 07: versioned templates
with named slots; validate and truncate slot values before filling them).
"""
from __future__ import annotations

import hashlib
import re
from string import Template

from ..config import PROMPTS_DIR
from ..llm import LLMClient
from ..tracing import Budget
from .models import TeamNarrative, TeamResult

DEFAULT_TEMPLATE_VERSION = "narrative.v1"
ALLOWED_SLOTS = {"solicitation", "areas", "team_table", "evidence", "constraints"}
REQUIRED_SLOTS = {"team_table", "evidence"}
MAX_TEMPLATE_CHARS = 4000
_SLOT_RE = re.compile(r"\$(?:\{(\w+)\}|(\w+))")


def system_prompt() -> str:
    return (PROMPTS_DIR / "system.md").read_text(encoding="utf-8")


def default_template(version: str = DEFAULT_TEMPLATE_VERSION) -> str:
    return (PROMPTS_DIR / f"{version}.md").read_text(encoding="utf-8")


def latest_template_version() -> str:
    """Highest narrative.vN.md on disk (the prompt optimizer writes new versions)."""
    versions = sorted((int(m.group(1)), p.stem) for p in PROMPTS_DIR.glob("narrative.v*.md")
                      if (m := re.match(r"narrative\.v(\d+)$", p.stem)))
    return versions[-1][1] if versions else DEFAULT_TEMPLATE_VERSION


def template_hash(template: str) -> str:
    return hashlib.sha256(template.encode()).hexdigest()[:10]


def validate_template(template: str) -> list[str]:
    """Return a list of problems ([] = valid)."""
    problems = []
    if len(template) > MAX_TEMPLATE_CHARS:
        problems.append(f"template is longer than {MAX_TEMPLATE_CHARS} characters")
    used = {a or b for a, b in _SLOT_RE.findall(template)}
    unknown = used - ALLOWED_SLOTS
    if unknown:
        problems.append("unknown slot(s): " + ", ".join("$" + u for u in sorted(unknown))
                        + f" (allowed: {', '.join('$' + s for s in sorted(ALLOWED_SLOTS))})")
    missing = REQUIRED_SLOTS - used
    if missing:
        problems.append("missing required slot(s): " + ", ".join("$" + m for m in sorted(missing)))
    return problems


def _fence_safe(text: str) -> str:
    """Neutralise anything in DATA that could close or forge our XML-style fences."""
    return re.sub(r"</?\s*(solicitation|team|evidence|system)\b[^>]*>", "[tag removed]",
                  text or "", flags=re.I)


def build_slots(team: TeamResult, solicitation_text: str, constraints_desc: list[str]) -> dict:
    team_lines = [f"- faculty_id={m.faculty_id} | {m.candidate.name} | role={m.role} | "
                  f"{m.candidate.department} | {m.candidate.rank} | evidence: "
                  f"{', '.join(m.evidence_ids) or 'none'}" for m in team.members]
    ev_lines = []
    for e in team.evidence:
        year = f" ({e.year})" if e.year else ""
        ev_lines.append(f"[{e.id}] person={e.faculty_id} area=\"{e.area}\" | "
                        f"{_fence_safe(e.title)}{year}, {_fence_safe(e.venue)}. "
                        f"{_fence_safe(e.snippet)}")
    areas = "; ".join(team.areas)
    gaps = list(team.uncovered_areas) + list(team.team_gaps)
    if gaps:
        areas += " (UNCOVERED by the team's evidence: " + "; ".join(gaps) + ")"
    return {"solicitation": _fence_safe(solicitation_text[:2500]),
            "areas": areas,
            "team_table": "\n".join(team_lines),
            "evidence": "\n".join(ev_lines),
            "constraints": "; ".join(constraints_desc) or "none"}


def build_messages(team: TeamResult, template: str, solicitation_text: str,
                   constraints_desc: list[str]) -> list[dict]:
    problems = validate_template(template)
    if problems:
        raise ValueError("invalid prompt template: " + "; ".join(problems))
    user = Template(template).safe_substitute(build_slots(team, solicitation_text,
                                                          constraints_desc))
    return [{"role": "system", "content": system_prompt()},
            {"role": "user", "content": user}]


def narrate(llm: LLMClient, team: TeamResult, template: str, solicitation_text: str,
            constraints_desc: list[str], *, budget: Budget | None = None,
            repair_errors: list[str] | None = None, previous: TeamNarrative | None = None
            ) -> TeamNarrative:
    messages = build_messages(team, template, solicitation_text, constraints_desc)
    purpose = "narrate"
    if repair_errors:
        # One bounded repair turn: show the model the verifier's findings (Reflexion
        # with an OBJECTIVE signal — code found these errors, not the model itself).
        purpose = "repair"
        messages += [{"role": "assistant", "content": previous.model_dump_json() if previous
                      else "{}"},
                     {"role": "user", "content": "The application's fact checker rejected "
                      "your answer:\n- " + "\n- ".join(repair_errors[:12]) +
                      "\nReturn corrected JSON that fixes every problem."}]
    # Start at the proxy's 8k output cap: reasoning models (DeepSeek Flash behind
    # vt-arc-llm) spend thousands of hidden tokens first, and a truncated reply would
    # cost a whole extra call. max_tokens is a ceiling, not a charge.
    return llm.structured(messages, TeamNarrative, purpose=purpose, tier="smart",
                          max_tokens=8000, budget=budget)


def template_narrative(team: TeamResult) -> TeamNarrative:
    """Deterministic fallback explanation, assembled from code-verified facts only."""
    from .models import MemberNarrative
    members = []
    ev_by_id = {e.id: e for e in team.evidence}
    for m in team.members:
        areas = m.candidate.covered_areas[:2]
        cites = " ".join(f"[{e}]" for e in m.evidence_ids[:2])
        if areas:
            titles = "; ".join(f"“{ev_by_id[e].title[:70]}”" for e in m.evidence_ids[:1])
            text = (f"Has published on {' and '.join(areas)}, including "
                    f"{titles} {cites}").strip()
        else:
            text = "Included at your request. No strong publication evidence was found for " \
                   "the solicitation's areas."
        members.append(MemberNarrative(faculty_id=m.faculty_id, role=m.role,
                                       contribution=text[:400], evidence_ids=m.evidence_ids[:2]))
    covered = sorted({a for m in team.members for a in m.candidate.covered_areas})
    summary = (f"The scoring program chose this team to cover these expertise areas from "
               f"the solicitation: {'; '.join(covered)}.") if covered \
        else "The scoring program chose this team."
    return TeamNarrative(team_summary=summary, members=members,
                         gaps=list(team.uncovered_areas) + list(team.team_gaps))
