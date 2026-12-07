"""Turn raw grants.gov payloads into one flat, typed record per opportunity.

Real-world messiness handled here (all observed in live responses):
  * award amounts arrive as strings: "1200000", "1,200,000", "none", "", "0", "1"
  * search-hit titles contain HTML entities ("&amp;"); descriptions are HTML
  * dates come as "MM/DD/YYYY" (search) or "YYYY-MM-DD-HH-MM-SS" (*DateStr fields)
  * posted items carry `synopsis`, forecasted items carry `forecast` instead
"""
from __future__ import annotations

import hashlib
import html
import re
from datetime import datetime

from bs4 import BeautifulSoup

from .client import DETAIL_PAGE

# Applicant-type codes relevant to Virginia Tech (a public, state-controlled university).
VT_ELIGIBLE_CODES = {"06", "99"}   # 06 = public/state higher-ed, 99 = unrestricted
AMBIGUOUS_CODES = {"25"}           # 25 = "Others (see text)" -> needs a human look

_WS = re.compile(r"\s+")


def clean_text(value: str | None) -> str:
    """HTML -> plain text, entities decoded, whitespace collapsed."""
    if not value:
        return ""
    text = BeautifulSoup(value, "html.parser").get_text(" ", strip=True)
    return _WS.sub(" ", html.unescape(text)).strip()


def parse_amount(value) -> int | None:
    """'1,200,000' -> 1200000; 'none' / '' / '0' / '1' / garbage -> None.
    A floor/ceiling of 0 or 1 is a grants.gov placeholder, not a real amount."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        amount = int(value)
    else:
        digits = re.sub(r"[^\d.]", "", str(value))
        if not digits:
            return None
        try:
            amount = int(float(digits))
        except ValueError:
            return None
    return amount if amount > 1 else None


def parse_us_date(value: str | None) -> str | None:
    """'07/27/2021' -> '2021-07-27'."""
    if not value:
        return None
    try:
        return datetime.strptime(value.strip(), "%m/%d/%Y").date().isoformat()
    except ValueError:
        return None


def parse_datestr(value: str | None) -> str | None:
    """'2026-12-01-00-00-00' -> '2026-12-01'."""
    if not value or len(value) < 10:
        return None
    try:
        return datetime.strptime(value[:10], "%Y-%m-%d").date().isoformat()
    except ValueError:
        return None


def normalize_hit(hit: dict) -> dict:
    """Fields available from search2 alone (cheap; used for change detection)."""
    return {
        "id": str(hit["id"]),
        "number": hit.get("number") or "",
        "title": clean_text(hit.get("title")),
        "agency_code": hit.get("agencyCode") or "",
        "agency": clean_text(hit.get("agency")),
        "opp_status": hit.get("oppStatus") or "",
        "doc_type": hit.get("docType") or "",
        "open_date": parse_us_date(hit.get("openDate")),
        "close_date": parse_us_date(hit.get("closeDate")),
        "cfda": list(hit.get("cfdaList") or []),
        "url": DETAIL_PAGE.format(opp_id=hit["id"]),
    }


def hit_hash(norm_hit: dict) -> str:
    """Change detector: a forecast that becomes a posted synopsis (same id), a moved
    close date, or a retitled call all change this hash and trigger a detail refetch."""
    key = "|".join(str(norm_hit.get(k)) for k in ("doc_type", "close_date", "opp_status",
                                                   "title"))
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def _codes(items) -> list[dict]:
    out = []
    for it in items or []:
        if isinstance(it, dict) and it.get("id"):
            out.append({"code": str(it["id"]), "label": clean_text(it.get("description"))})
    return out


def vt_eligibility(applicant_codes: list[str]) -> bool | None:
    """True = VT clearly eligible, False = clearly not, None = unclear (check the text).
    A deterministic code check — no model judgement involved."""
    codes = set(applicant_codes)
    if codes & VT_ELIGIBLE_CODES:
        return True
    if not codes or codes & AMBIGUOUS_CODES:
        return None
    return False


def normalize_detail(data: dict) -> dict:
    """Fields that only fetchOpportunity provides (amounts, description, eligibility)."""
    is_forecast = bool(data.get("forecast")) and not data.get("synopsis")
    body = data.get("forecast") if is_forecast else data.get("synopsis")
    body = body or {}

    ceiling = parse_amount(body.get("awardCeiling"))
    floor = parse_amount(body.get("awardFloor"))
    estimated = parse_amount(body.get("estimatedFunding"))
    # The amount used for filtering/sorting, plus WHERE it came from (explainability).
    if ceiling is not None:
        amount, amount_source = ceiling, "award ceiling"
    elif estimated is not None:
        amount, amount_source = estimated, "estimated total program funding"
    else:
        amount, amount_source = None, None

    applicants = _codes(body.get("applicantTypes"))
    if is_forecast:
        close = parse_datestr(body.get("estApplicationResponseDateStr"))
        close_desc = "estimated application due date (forecast)"
        description = clean_text(body.get("forecastDesc"))
    else:
        close = parse_datestr(body.get("responseDateStr"))
        close_desc = clean_text(body.get("responseDateDesc"))
        description = clean_text(body.get("synopsisDesc"))

    try:
        n_awards = int(str(body.get("numberOfAwards") or "").replace(",", "")) or None
    except ValueError:
        n_awards = None

    return {
        "description": description,
        "award_ceiling": ceiling,
        "award_floor": floor,
        "estimated_funding": estimated,
        "amount": amount,
        "amount_source": amount_source,
        "num_awards": n_awards,
        "cost_sharing": bool(body.get("costSharing")),
        "funding_instruments": _codes(body.get("fundingInstruments")),
        "funding_categories": _codes(body.get("fundingActivityCategories")),
        "applicant_types": applicants,
        "eligibility_desc": clean_text(body.get("applicantEligibilityDesc")),
        "vt_eligible": vt_eligibility([a["code"] for a in applicants]),
        "detail_close_date": close,
        "close_date_desc": close_desc,
        "posting_date": parse_datestr(body.get("postingDateStr")),
        "archive_date": parse_datestr(body.get("archiveDateStr")),
        "fiscal_year": body.get("fiscalYear"),
        "agency_link": body.get("fundingDescLinkUrl") or "",
        "last_updated": clean_text(body.get("lastUpdatedDate")),
    }
