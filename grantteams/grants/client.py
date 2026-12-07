"""Thin, defensive client for the public grants.gov REST API (no credentials needed).

Endpoints (verified live):
  POST https://api.grants.gov/v1/api/search2           -> list of opportunity "hits"
  POST https://api.grants.gov/v1/api/fetchOpportunity  -> full detail for one opportunity

"Never trust tool output blindly" (Module 5): every response is checked for shape
(errorcode, data, oppHits list, hitCount) before the harvester is allowed to act on it.
A malformed response raises GrantsAPIError, and the harvester then archives nothing.
"""
from __future__ import annotations

import time

import requests

SEARCH_URL = "https://api.grants.gov/v1/api/search2"
FETCH_URL = "https://api.grants.gov/v1/api/fetchOpportunity"
DETAIL_PAGE = "https://www.grants.gov/search-results-detail/{opp_id}"
OPEN_STATUSES = "forecasted|posted"   # the spec: open = forecasted or posted

_HEADERS = {"Content-Type": "application/json",
            "User-Agent": "VT-ADS5984-grant-team-builder/0.1 (student project)"}


class GrantsAPIError(RuntimeError):
    """grants.gov returned an error or a response we cannot trust."""


def _post(url: str, body: dict, *, timeout: int = 60, retries: int = 4,
          session: requests.Session | None = None) -> dict:
    """POST with exponential backoff on network errors, 429 and 5xx."""
    http = session or requests
    delay = 2.0
    for attempt in range(1, retries + 1):
        try:
            resp = http.post(url, json=body, headers=_HEADERS, timeout=timeout)
            if resp.status_code == 429 or resp.status_code >= 500:
                raise GrantsAPIError(f"HTTP {resp.status_code}")
            resp.raise_for_status()
            payload = resp.json()
            if not isinstance(payload, dict):
                raise GrantsAPIError("response is not a JSON object")
            if payload.get("errorcode") not in (0, "0", None):
                raise GrantsAPIError(f"errorcode={payload.get('errorcode')} "
                                     f"msg={payload.get('msg')}")
            if not isinstance(payload.get("data"), dict):
                raise GrantsAPIError("response has no 'data' object")
            return payload
        except (requests.RequestException, ValueError, GrantsAPIError) as exc:
            if attempt == retries:
                raise GrantsAPIError(f"{url} failed after {retries} attempts: {exc}") from exc
            time.sleep(delay)
            delay *= 2
    raise GrantsAPIError("unreachable")  # pragma: no cover


def search_open(*, rows: int = 5000, keyword: str | None = None,
                session: requests.Session | None = None) -> tuple[list[dict], int]:
    """Return (hits, hitCount) for ALL currently open opportunities, paging if needed.

    One call with rows=5000 normally returns everything (~1.5k open items), but we
    page with startRecordNum anyway in case the server caps page size."""
    hits: list[dict] = []
    hit_count: int | None = None
    start = 0
    while True:
        body = {"oppStatuses": OPEN_STATUSES, "rows": rows, "startRecordNum": start}
        if keyword:
            body["keyword"] = keyword
        data = _post(SEARCH_URL, body, session=session)["data"]
        page = data.get("oppHits")
        count = data.get("hitCount")
        if not isinstance(page, list) or not isinstance(count, int):
            raise GrantsAPIError("search2 response missing oppHits list or hitCount")
        if hit_count is None:
            hit_count = count
        for h in page:
            if not isinstance(h, dict) or not h.get("id"):
                raise GrantsAPIError("search2 returned a hit without an id")
        hits.extend(page)
        start += len(page)
        if not page or len(hits) >= hit_count:
            break
    # De-duplicate defensively (pages can overlap if the index shifts mid-harvest).
    seen, unique = set(), []
    for h in hits:
        if h["id"] not in seen:
            seen.add(h["id"])
            unique.append(h)
    return unique, int(hit_count or 0)


def fetch_opportunity(opp_id: str | int, *, session: requests.Session | None = None) -> dict:
    """Full detail for one opportunity. The search hit id is a string; this endpoint
    needs an int."""
    data = _post(FETCH_URL, {"opportunityId": int(opp_id)}, session=session)["data"]
    if not (data.get("synopsis") or data.get("forecast")):
        raise GrantsAPIError(f"opportunity {opp_id} has neither synopsis nor forecast")
    return data
