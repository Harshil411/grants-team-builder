"""Harvest pipeline: upsert/archive/reactivate logic and the safety guards (R2, R3)."""
from __future__ import annotations

import pytest

from grantteams.grants.client import GrantsAPIError
from grantteams.grants.harvest import harvest
from grantteams.grants.normalize import normalize_detail, parse_amount, vt_eligibility
from grantteams.grants.store import GrantStore


def _hit(i: int, status: str = "posted", close: str = "12/01/2030", title: str | None = None):
    return {"id": str(i), "number": f"N-{i}", "title": title or f"Opp {i} &amp; more",
            "agencyCode": "NSF", "agency": "National Science Foundation", "openDate": "01/01/2026",
            "closeDate": close, "oppStatus": status,
            "docType": "synopsis" if status == "posted" else "forecast", "cfdaList": ["47.049"]}


def _detail(oid, session=None):
    return {"synopsis": {"synopsisDesc": "<p>Research in <b>math</b></p>", "awardCeiling": "1,200,000",
                         "awardFloor": "none", "estimatedFunding": "18000000",
                         "responseDateStr": "2030-12-01-00-00-00",
                         "applicantTypes": [{"id": "99", "description": "Unrestricted"}],
                         "fundingInstruments": [{"id": "G", "description": "Grant"}],
                         "fundingActivityCategories": [{"id": "ST", "description": "Science"}]}}


def _search(hits):
    return lambda: (hits, len(hits))


@pytest.fixture
def store(tmp_path):
    return GrantStore(tmp_path / "grants.json")


def test_first_harvest_inserts_and_fetches_details(store):
    rep = harvest(store, search_fn=_search([_hit(i) for i in range(5)]), fetch_fn=_detail)
    assert rep.ok and rep.new == 5 and rep.details_fetched == 5
    rec = store.get("3")
    assert rec["opp"]["title"] == "Opp 3 & more"            # entities decoded
    assert rec["detail"]["amount"] == 1_200_000
    assert rec["detail"]["amount_source"] == "award ceiling"
    assert rec["detail"]["description"] == "Research in math"  # HTML stripped
    assert store.path.exists()


def test_rerun_is_incremental_and_unchanged(store):
    hits = [_hit(i) for i in range(5)]
    harvest(store, search_fn=_search(hits), fetch_fn=_detail)
    calls = []
    rep = harvest(store, search_fn=_search(hits),
                  fetch_fn=lambda oid, session=None: calls.append(oid) or _detail(oid))
    assert rep.unchanged == 5 and calls == [] and rep.archived == 0


def test_change_triggers_refetch_and_history(store):
    harvest(store, search_fn=_search([_hit(1, "forecasted")]), fetch_fn=_detail)
    rep = harvest(store, search_fn=_search([_hit(1, "posted")]), fetch_fn=_detail)
    assert rep.changed == 1 and rep.details_fetched == 1
    assert any(h["event"] == "changed" for h in store.get("1")["history"])


def test_missing_records_are_archived_not_deleted(store):
    harvest(store, search_fn=_search([_hit(i) for i in range(4)]), fetch_fn=_detail)
    rep = harvest(store, search_fn=_search([_hit(i) for i in range(3)]), fetch_fn=_detail)
    assert rep.archived == 1
    rec = store.get("3")
    assert rec is not None and rec["status"] == "archived" and rec["archive_reason"]
    assert len(store.records) == 4  # nothing deleted


def test_archived_record_reactivates(store):
    harvest(store, search_fn=_search([_hit(i) for i in range(2)]), fetch_fn=_detail)
    harvest(store, search_fn=_search([_hit(0)]), fetch_fn=_detail)
    rep = harvest(store, search_fn=_search([_hit(0), _hit(1)]), fetch_fn=_detail)
    assert rep.reactivated == 1 and store.get("1")["status"] == "active"


def test_malformed_search_leaves_db_untouched(store):
    harvest(store, search_fn=_search([_hit(i) for i in range(3)]), fetch_fn=_detail)

    def broken():
        raise GrantsAPIError("search2 response missing oppHits list or hitCount")

    rep = harvest(store, search_fn=broken, fetch_fn=_detail)
    assert not rep.ok and "untouched" in rep.error
    assert len(store.active()) == 3


def test_collapse_guard_refuses_to_archive(store):
    harvest(store, search_fn=_search([_hit(i) for i in range(100)]), fetch_fn=_detail)
    rep = harvest(store, search_fn=_search([_hit(i) for i in range(10)]), fetch_fn=_detail)
    assert rep.archived == 0 and rep.archive_skipped_reason
    assert len(store.active()) == 100


def test_detail_errors_do_not_abort(store):
    def flaky(oid, session=None):
        if oid == "2":
            raise GrantsAPIError("boom")
        return _detail(oid)

    rep = harvest(store, search_fn=_search([_hit(i) for i in range(4)]), fetch_fn=flaky)
    assert rep.ok and rep.detail_errors == 1 and store.get("2")["detail_error"]


@pytest.mark.parametrize("raw,expected", [
    ("1,200,000", 1_200_000), ("none", None), ("", None), ("0", None), ("1", None),
    (None, None), ("250000", 250_000), ("abc", None)])
def test_parse_amount(raw, expected):
    assert parse_amount(raw) == expected


def test_amount_falls_back_to_estimated_funding():
    d = normalize_detail({"synopsis": {"awardCeiling": "none", "estimatedFunding": "500000"}})
    assert d["amount"] == 500_000 and d["amount_source"].startswith("estimated")


def test_forecast_detail_uses_forecast_fields():
    d = normalize_detail({"forecast": {"forecastDesc": "<p>Soon</p>",
                                       "estApplicationResponseDateStr": "2027-02-15-00-00-00"}})
    assert d["description"] == "Soon" and d["detail_close_date"] == "2027-02-15"


def test_vt_eligibility_codes():
    assert vt_eligibility(["06"]) is True
    assert vt_eligibility(["99"]) is True
    assert vt_eligibility(["25"]) is None
    assert vt_eligibility([]) is None
    assert vt_eligibility(["12", "20"]) is False
