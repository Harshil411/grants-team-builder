"""Persisted team-building sessions (episodic memory; requirement 12).

Streamlit's st.session_state lives in server memory and is LOST on a browser refresh
(a refresh opens a new websocket session). So every session is saved to
data/sessions/{session_id}.json after each change and its id is put in the URL
(?session=...). A refresh, a new tab, or a server restart restores the exact same
conversation and team versions.

Memory model (Module 6):
  working   - the current constraints + latest team version (pinned, small)
  episodic  - this file: every team version, chat message and usage record
  semantic  - the faculty index (data/index), shared by all sessions
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

from .config import APPROVED_LOG, SESSIONS_DIR
from .team.models import Explanation, TeamConstraints, TeamResult


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class TeamVersion(BaseModel):
    version: int
    created_at: str
    reason: str                    # "initial build", "Removed Jane Doe", ...
    team: TeamResult
    explanation: Explanation | None = None
    usage: dict = Field(default_factory=dict)
    template_hash: str = ""
    profile_source: str = ""


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    kind: Literal["text", "team", "answer", "notice"] = "text"
    version: int | None = None     # for kind="team"
    warnings: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=now)


class Session(BaseModel):
    session_id: str
    opp_id: str
    opp_title: str
    created_at: str
    updated_at: str
    template: str
    template_version: str
    constraints: TeamConstraints = Field(default_factory=TeamConstraints)
    versions: list[TeamVersion] = Field(default_factory=list)
    messages: list[ChatMessage] = Field(default_factory=list)
    usage_total: dict = Field(default_factory=dict)
    approved_version: int | None = None

    @property
    def latest(self) -> TeamVersion | None:
        return self.versions[-1] if self.versions else None

    def add_usage(self, usage: dict) -> None:
        for k, v in usage.items():
            if isinstance(v, (int, float)):
                self.usage_total[k] = round(self.usage_total.get(k, 0) + v, 6)


def new_session(opp_id: str, opp_title: str, template: str, template_version: str) -> Session:
    ts = now()
    return Session(session_id=uuid.uuid4().hex[:12], opp_id=opp_id, opp_title=opp_title,
                   created_at=ts, updated_at=ts, template=template,
                   template_version=template_version)


def _path(session_id: str):
    safe = "".join(ch for ch in session_id if ch.isalnum())[:32]
    return SESSIONS_DIR / f"{safe}.json"


def save(session: Session) -> None:
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    session.updated_at = now()
    tmp = _path(session.session_id).with_suffix(".tmp")
    tmp.write_text(session.model_dump_json(), encoding="utf-8")
    tmp.replace(_path(session.session_id))


def load(session_id: str | None) -> Session | None:
    if not session_id:
        return None
    p = _path(session_id)
    if not p.exists():
        return None
    try:
        return Session.model_validate_json(p.read_text(encoding="utf-8"))
    except ValueError:
        return None


def list_sessions(opp_id: str | None = None) -> list[dict]:
    """Lightweight listing (newest first) for the 'resume a session' picker."""
    out = []
    if not SESSIONS_DIR.exists():
        return out
    for p in SESSIONS_DIR.glob("*.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if opp_id and d.get("opp_id") != opp_id:
            continue
        out.append({"session_id": d["session_id"], "opp_id": d["opp_id"],
                    "opp_title": d.get("opp_title", ""), "updated_at": d.get("updated_at", ""),
                    "versions": len(d.get("versions", [])),
                    "approved": d.get("approved_version") is not None})
    return sorted(out, key=lambda x: x["updated_at"], reverse=True)


def record_approval(session: Session, version: TeamVersion, opp: dict | None = None) -> None:
    """Human approval checkpoint (Module 15): only an explicitly approved team is
    recorded — the full final-team record (requirement 22). This log is NEVER read back
    as a scoring signal, so past selections cannot snowball into future ones."""
    from .export import team_record
    APPROVED_LOG.parent.mkdir(parents=True, exist_ok=True)
    row = {"approved_at": now(), "session_id": session.session_id,
           **team_record(version.team, version.explanation,
                         opp=opp or {"title": session.opp_title}, version=version.version)}
    with open(APPROVED_LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
    session.approved_version = version.version
