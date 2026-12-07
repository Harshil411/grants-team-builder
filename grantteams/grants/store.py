"""Local JSON solicitation database (requirements 2 and 3).

Layout of data/grants.json:
{
  "schema_version": 1,
  "meta": {"last_harvest": {...report...}, "harvests": [...last 20 reports...]},
  "records": {
     "<opp id>": {
        "id", "status": "active" | "archived",
        "first_seen", "last_seen", "archived_at", "archive_reason",
        "hit_hash", "detail_fetched_at", "detail_error",
        "opp":    {...normalized search-hit fields...},
        "detail": {...normalized fetchOpportunity fields...} | null,
        "history": [{"ts", "event", "note"}]
     }
  }
}

Records are NEVER deleted. A solicitation that stops being listed as open is marked
"archived" with a reason, and is reactivated if it reappears — so the local DB keeps
the full history of what grants.gov published (requirement 3).
"""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 1
MAX_HISTORY = 30


def utcnow() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class GrantStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.data = {"schema_version": SCHEMA_VERSION, "meta": {}, "records": {}}
        if self.path.exists():
            with open(self.path, encoding="utf-8") as fh:
                loaded = json.load(fh)
            if loaded.get("schema_version") != SCHEMA_VERSION:
                raise ValueError(f"{self.path} has unsupported schema version")
            self.data = loaded

    # -- persistence ------------------------------------------------------------------
    def save(self) -> None:
        """Atomic write: a crash or a Streamlit rerun mid-save can never leave a
        half-written database behind (write temp file in the same dir, then rename)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(self.data, fh, ensure_ascii=False, separators=(",", ":"))
            os.chmod(tmp, 0o644)
            os.replace(tmp, self.path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    # -- accessors --------------------------------------------------------------------
    @property
    def records(self) -> dict[str, dict]:
        return self.data["records"]

    @property
    def meta(self) -> dict:
        return self.data.setdefault("meta", {})

    def get(self, opp_id: str) -> dict | None:
        return self.records.get(str(opp_id))

    def active(self) -> list[dict]:
        return [r for r in self.records.values() if r["status"] == "active"]

    def archived(self) -> list[dict]:
        return [r for r in self.records.values() if r["status"] == "archived"]

    # -- mutations --------------------------------------------------------------------
    @staticmethod
    def _log(rec: dict, event: str, note: str = "") -> None:
        rec.setdefault("history", []).append({"ts": utcnow(), "event": event, "note": note})
        rec["history"] = rec["history"][-MAX_HISTORY:]

    def upsert_hit(self, norm_hit: dict, h: str, ts: str) -> tuple[dict, str]:
        """Insert or update from a search hit. Returns (record, change) where change is
        one of: "new", "reactivated", "changed", "unchanged"."""
        opp_id = norm_hit["id"]
        rec = self.records.get(opp_id)
        if rec is None:
            rec = {"id": opp_id, "status": "active", "first_seen": ts, "last_seen": ts,
                   "archived_at": None, "archive_reason": None, "hit_hash": h,
                   "detail_fetched_at": None, "detail_error": None,
                   "opp": norm_hit, "detail": None, "history": []}
            self._log(rec, "new", f"first seen as {norm_hit['opp_status']}")
            self.records[opp_id] = rec
            return rec, "new"
        change = "unchanged"
        if rec["status"] == "archived":
            rec["status"] = "active"
            rec["archived_at"], rec["archive_reason"] = None, None
            self._log(rec, "reactivated", "listed as open again")
            change = "reactivated"
        if rec.get("hit_hash") != h:
            old = rec.get("opp", {})
            diffs = [f"{k}: {old.get(k)!r} -> {norm_hit.get(k)!r}"
                     for k in ("opp_status", "doc_type", "close_date", "title")
                     if old.get(k) != norm_hit.get(k)]
            self._log(rec, "changed", "; ".join(diffs)[:500])
            rec["hit_hash"] = h
            change = "changed" if change == "unchanged" else change
        rec["opp"] = norm_hit
        rec["last_seen"] = ts
        return rec, change

    def set_detail(self, opp_id: str, detail: dict | None, error: str | None, ts: str) -> None:
        rec = self.records[opp_id]
        if detail is not None:
            rec["detail"] = detail
            rec["detail_fetched_at"] = ts
            rec["detail_error"] = None
        else:
            rec["detail_error"] = error  # keep any older detail; retried next harvest

    def archive(self, opp_id: str, reason: str, ts: str) -> None:
        rec = self.records[opp_id]
        if rec["status"] != "archived":
            rec["status"] = "archived"
            rec["archived_at"] = ts
            rec["archive_reason"] = reason
            self._log(rec, "archived", reason)

    def record_harvest(self, report: dict) -> None:
        self.meta["last_harvest"] = report
        runs = self.meta.setdefault("harvests", [])
        runs.append(report)
        self.meta["harvests"] = runs[-20:]
