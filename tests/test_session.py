"""Session persistence: a saved session restores identically (survives browser refresh)."""
from __future__ import annotations

import json

from grantteams import session_store
from grantteams.session_store import ChatMessage, TeamVersion


def test_round_trip_and_approval(tmp_path, monkeypatch, team_result):
    monkeypatch.setattr(session_store, "SESSIONS_DIR", tmp_path / "s")
    monkeypatch.setattr(session_store, "APPROVED_LOG", tmp_path / "approved.jsonl")
    s = session_store.new_session("1", "Opp", "$team_table $evidence", "narrative.v1")
    v = TeamVersion(version=1, created_at=session_store.now(), reason="initial",
                    team=team_result)
    s.versions.append(v)
    s.messages.append(ChatMessage(role="assistant", content="initial", kind="team", version=1))
    s.add_usage({"model_calls": 2, "total_tokens": 1000})
    session_store.save(s)

    back = session_store.load(s.session_id)
    assert back.latest.team.signature() == team_result.signature()
    assert back.usage_total["model_calls"] == 2

    session_store.record_approval(back, back.latest)
    row = json.loads((tmp_path / "approved.jsonl").read_text().splitlines()[0])
    assert row["members"][0]["role"] == "PI" and back.approved_version == 1
    assert session_store.list_sessions("1")[0]["session_id"] == s.session_id


def test_unknown_or_malicious_session_id(tmp_path, monkeypatch):
    monkeypatch.setattr(session_store, "SESSIONS_DIR", tmp_path)
    assert session_store.load("../../etc/passwd") is None
    assert session_store.load(None) is None
