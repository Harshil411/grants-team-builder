"""Federal funding history from the public NSF Award Search API (no key, no VPN).

Why: the course's own follow-up example (Modules 8 and 14) is "swap the second co-PI
for someone with NSF experience", and neither authors.csv nor publications.csv holds
any funding data. Scopus funding fields need VT's Elsevier entitlement, so the source
is NSF's own award database: https://api.nsf.gov/services/v1/awards.json

Used ONLY when the user asks for NSF experience — it never enters normal scoring, so a
plain build stays reproducible from the frozen CSVs. When it is used:

  * awards are looked up by name AT VIRGINIA TECH (awardeeName filter), as PI or co-PI.
    Name search across all institutions would confuse namesakes (e.g. 15 NSF awards for
    a different "Kyle Lepage"), so the claim is deliberately narrower: "holds NSF
    awards at Virginia Tech";
  * every returned award is re-checked in code (last name + first name) before it
    counts — the API's name search is fuzzy;
  * responses are cached on disk WITHOUT expiry (data/cache/nsf/), so the same request
    gives the same team again; delete the folder to refresh.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import requests

from ..config import CACHE_DIR

NSF_API = "https://api.nsf.gov/services/v1/awards.json"
AWARDEE = "Virginia Polytechnic"          # matches "Virginia Polytechnic Institute and State University"
AWARD_URL = "https://www.nsf.gov/awardsearch/showAward?AWD_ID={id}"
FIELDS = ("id,title,piFirstName,piLastName,coPDPI,startDate,expDate,fundsObligatedAmt,"
          "estimatedTotalAmt,awardeeName,program")
PAGE, MAX_PAGES = 25, 4


class FundingUnavailable(RuntimeError):
    pass


def split_name(name: str) -> tuple[str, str]:
    """'Park, Seongmin A.' -> ('seongmin', 'park'). First token of the given name only."""
    last, _, first = name.partition(",")
    first_tok = (first.strip().split() or [""])[0].strip(".").lower()
    return first_tok, last.strip().lower()


def _tokens(s: str) -> list[str]:
    return [t.strip(".").lower() for t in re.split(r"[\s,]+", s) if t.strip(".")]


def _is_person(first: str, last: str, given: str, family: str) -> bool:
    """Code re-check of a name match: same last name, same first name (or initial when
    NSF only stores an initial)."""
    g = given.strip(".").lower()
    return family.strip().lower() == last and bool(g) and (
        g == first or (len(g) == 1 and first.startswith(g)))


def _parse_date(s: str) -> str:
    try:
        return datetime.strptime(s, "%m/%d/%Y").date().isoformat()
    except (TypeError, ValueError):
        return ""


def parse_awards(data: dict, name: str, role: str) -> list[dict]:
    """NSF API response -> verified awards for this person in this role (tested)."""
    first, last = split_name(name)
    out = []
    for a in (data.get("response") or {}).get("award") or []:
        if not isinstance(a, dict) or not a.get("id"):
            continue
        if role == "PI":
            ok = _is_person(first, last, a.get("piFirstName", ""), a.get("piLastName", ""))
        else:   # coPDPI entries look like "Jung-Min Park jungmin@vt.edu"
            ok = False
            for entry in a.get("coPDPI") or []:
                toks = [t for t in _tokens(entry) if "@" not in t]
                if len(toks) >= 2 and _is_person(first, last, toks[0], toks[-1]):
                    ok = True
                    break
        if not ok:
            continue
        amt = a.get("fundsObligatedAmt") or a.get("estimatedTotalAmt")
        out.append({"id": str(a["id"]), "title": a.get("title", ""), "role": role,
                    "start": _parse_date(a.get("startDate", "")),
                    "end": _parse_date(a.get("expDate", "")),
                    "amount": int(amt) if str(amt or "").isdigit() else None,
                    "program": a.get("program", ""),
                    "url": AWARD_URL.format(id=a["id"])})
    return out


class NSFAwards:
    """Cached client. `awards(name)` -> verified NSF awards at VT, newest first."""

    def __init__(self, cache_dir: Path = CACHE_DIR / "nsf", session=None, timeout: int = 30):
        self.cache_dir = cache_dir
        self.http = session or requests.Session()
        self.timeout = timeout

    def _get(self, params: dict) -> dict:
        key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
        cpath = self.cache_dir / f"{key}.json"
        if cpath.exists():                     # frozen: no expiry (reproducibility)
            return json.loads(cpath.read_text(encoding="utf-8"))
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                resp = self.http.get(NSF_API, params=params, timeout=self.timeout)
                resp.raise_for_status()
                data = resp.json()
                break
            except (requests.RequestException, ValueError) as exc:
                last_exc = exc
                time.sleep(1.5 * (attempt + 1))
        else:
            raise FundingUnavailable(f"NSF Award Search is unreachable ({last_exc})")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cpath.write_text(json.dumps(data), encoding="utf-8")
        return data

    def awards(self, name: str) -> list[dict]:
        first, last = split_name(name)
        if not first or not last:
            return []
        full = f"{first} {last}"
        found: dict[str, dict] = {}
        for role, param in (("PI", "pdPIName"), ("Co-PI", "coPDPI")):
            for page in range(MAX_PAGES):
                data = self._get({param: full, "awardeeName": AWARDEE, "printFields": FIELDS,
                                  "rpp": PAGE, "offset": page * PAGE})   # 0-based
                for a in parse_awards(data, name, role):
                    found.setdefault(a["id"], a)        # PI wins over Co-PI for the same award
                if len((data.get("response") or {}).get("award") or []) < PAGE:
                    break
        return sorted(found.values(), key=lambda a: (a["start"], a["id"]), reverse=True)

    def awards_many(self, names: dict[str, str], workers: int = 6) -> dict[str, list[dict]]:
        """faculty_id -> awards, looked up in parallel (cached after the first time)."""
        ids = sorted(names)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(lambda f: self.awards(names[f]), ids))
        return dict(zip(ids, results))
