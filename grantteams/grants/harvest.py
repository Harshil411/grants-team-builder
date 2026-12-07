"""Harvest pipeline: grants.gov -> local JSON DB (deterministic, no LLM involved).

Steps:
  1. search2 for every open (forecasted|posted) opportunity; validate the response.
  2. Upsert each hit. Only NEW, CHANGED or REACTIVATED hits (or hits missing detail)
     get a fetchOpportunity call — after the first run, a refresh costs a few dozen
     requests instead of ~1,500.
  3. Fetch details with a small thread pool; progress is reported from the calling
     thread (Streamlit widgets cannot be touched from worker threads). The store is
     saved every 50 details so an interrupted harvest resumes where it stopped.
  4. Archive (never delete) records that are no longer listed as open — UNLESS the
     safety guard fires: if the open count collapsed versus the last harvest, the API
     is more likely broken than 50% of federal funding vanishing, so we archive nothing.
"""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field

import requests

from . import client as gg
from .normalize import hit_hash, normalize_detail, normalize_hit
from .store import GrantStore, utcnow

ARCHIVE_REASON = "no longer listed as forecasted/posted on grants.gov"
SAVE_EVERY = 50


@dataclass
class HarvestReport:
    started_at: str
    finished_at: str | None = None
    hit_count: int = 0
    new: int = 0
    changed: int = 0
    reactivated: int = 0
    unchanged: int = 0
    details_fetched: int = 0
    detail_errors: int = 0
    archived: int = 0
    archive_skipped_reason: str | None = None
    ok: bool = False
    error: str | None = None
    notes: list[str] = field(default_factory=list)


ProgressFn = Callable[[int, int, str], None]


def harvest(store: GrantStore, *, max_workers: int = 6, detail_limit: int | None = None,
            progress: ProgressFn | None = None, search_fn=None, fetch_fn=None,
            min_open_ratio: float = 0.5) -> HarvestReport:
    """Run one harvest. `search_fn`/`fetch_fn` are injectable for tests and eval
    (e.g. a malformed-response adversarial case)."""
    search_fn = search_fn or gg.search_open
    fetch_fn = fetch_fn or gg.fetch_opportunity
    report = HarvestReport(started_at=utcnow())
    say = progress or (lambda done, total, msg: None)

    # ---- 1. search (a failure here aborts BEFORE anything is modified) ------------
    say(0, 1, "Searching grants.gov for open opportunities…")
    try:
        hits, hit_count = search_fn()
    except Exception as exc:  # GrantsAPIError, network, malformed payload
        report.error = (f"The grants.gov search failed, so the local database was left "
                        f"untouched. Try the refresh again later. Error: {exc}")
        report.finished_at = utcnow()
        return report
    report.hit_count = hit_count

    prev_active = len(store.active())
    ts = utcnow()

    # ---- 2. upsert hits -----------------------------------------------------------
    open_ids: set[str] = set()
    needs_detail: list[str] = []
    for raw in hits:
        norm = normalize_hit(raw)
        open_ids.add(norm["id"])
        rec, change = store.upsert_hit(norm, hit_hash(norm), ts)
        setattr(report, change, getattr(report, change) + 1)
        if change != "unchanged" or rec.get("detail") is None:
            needs_detail.append(norm["id"])
    needs_detail.sort()  # deterministic order
    if detail_limit is not None:
        if len(needs_detail) > detail_limit:
            report.notes.append(f"detail fetch limited to {detail_limit} of "
                                f"{len(needs_detail)}; run again to continue")
        needs_detail = needs_detail[:detail_limit]

    # ---- 3. fetch details (threads do I/O only; the store is mutated here) -------
    total = len(needs_detail)
    say(0, max(total, 1), f"Fetching details for {total} new or changed opportunities…")
    if total:
        with requests.Session() as session, ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {ex.submit(fetch_fn, oid, session=session): oid for oid in needs_detail}
            for i, fut in enumerate(as_completed(futures), start=1):
                oid = futures[fut]
                try:
                    store.set_detail(oid, normalize_detail(fut.result()), None, utcnow())
                    report.details_fetched += 1
                except Exception as exc:
                    store.set_detail(oid, None, str(exc)[:300], utcnow())
                    report.detail_errors += 1
                if i % SAVE_EVERY == 0:
                    store.save()
                say(i, total, f"Fetched {i} of {total} details")

    # ---- 4. archive what is no longer open (with the safety guard) ---------------
    missing = sorted(r["id"] for r in store.active() if r["id"] not in open_ids)
    if prev_active >= 50 and len(open_ids) < min_open_ratio * prev_active:
        report.archive_skipped_reason = (
            f"the open count dropped from {prev_active} to {len(open_ids)} (below "
            f"{min_open_ratio:.0%} of the previous count). The response looks broken, so "
            f"nothing was archived.")
    elif hit_count and len(hits) < hit_count * 0.95:
        report.archive_skipped_reason = (
            f"only {len(hits)} of {hit_count} results came back. The pull looks incomplete, so "
            f"nothing was archived.")
    else:
        for oid in missing:
            store.archive(oid, ARCHIVE_REASON, ts)
        report.archived = len(missing)

    report.ok = True
    report.finished_at = utcnow()
    store.record_harvest(asdict(report))
    store.save()
    say(1, 1, "Harvest complete")
    return report
