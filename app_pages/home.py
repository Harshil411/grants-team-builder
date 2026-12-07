"""Home page: what the tool does, live numbers, and the fastest way into the flow.

Layout follows the ui-ux-pro-max "3-step funnel" pattern — hero, three steps
(Find -> Build -> Refine & approve) each with a clear action, then the main calls to
action — using VT maroon throughout instead of the pattern's traffic-light colours.
"""
from __future__ import annotations

import glob
import json

import pandas as pd
import streamlit as st

from grantteams import brand, session_store
from grantteams.config import APPROVED_LOG, EVAL_DIR
from grantteams.ui_common import (PAGES, days_left, fmt_money, get_index, get_store,
                                  sidebar_status, start_team_session)

sidebar_status()


@st.cache_data(show_spinner=False)
def snapshot(mtime: float) -> dict:
    """Small, cached summary of the solicitation database for the home page."""
    store = get_store()
    rows = []
    for r in store.active():
        o, d = r["opp"], r.get("detail") or {}
        rows.append({"id": o["id"], "title": o["title"], "agency": o["agency_code"].split("-")[0],
                     "close": pd.to_datetime(o.get("close_date") or d.get("detail_close_date"),
                                             errors="coerce"),
                     "amount": d.get("amount"), "eligible": d.get("vt_eligible")})
    df = pd.DataFrame(rows)
    today = pd.Timestamp.today().normalize()
    soon = df[(df["eligible"] == True) & df["close"].between(today, today + pd.Timedelta(days=30))]  # noqa: E712
    return {"open": len(df), "eligible": int((df["eligible"] == True).sum()),  # noqa: E712
            "closing30": int(df["close"].between(today, today + pd.Timedelta(days=30)).sum()),
            "soon": soon.sort_values(["close", "id"]).head(5).to_dict("records"),
            "last": (store.meta.get("last_harvest") or {}).get("finished_at", "")}


def latest_eval() -> dict | None:
    reports = sorted(glob.glob(str(EVAL_DIR / "reports" / "eval_*.json")))
    if not reports:
        return None
    try:
        return json.loads(open(reports[-1], encoding="utf-8").read())
    except (OSError, json.JSONDecodeError):
        return None


store = get_store()
snap = snapshot(store.path.stat().st_mtime if store.path.exists() else 0.0)
index = get_index()
approved = sum(1 for _ in open(APPROVED_LOG, encoding="utf-8")) if APPROVED_LOG.exists() else 0

# ---------------------------------------------------------------- hero + CTAs ---------
brand.hero_large(
    "Build a faculty team for an open grant",
    "Pick an open federal funding opportunity and get a team of College of Science faculty "
    "in about a minute. Each member is chosen for their own publications, and every claim in "
    "the explanation is fact-checked.",
    kicker="Virginia Tech · College of Science · Grant Team Builder")
recent = session_store.list_sessions()[:5]
c1, c2, _ = st.columns([1.2, 1.2, 2.6])
if c1.button("Find a solicitation", icon=":material/search:", type="primary", width="stretch"):
    st.switch_page(PAGES["solicitations"])
if recent and c2.button("Resume last session", icon=":material/history:", width="stretch"):
    st.switch_page(PAGES["team"], query_params={"session": recent[0]["session_id"]})

# ---------------------------------------------------------------- three steps ---------
brand.section("How it works")
brand.steps([
    ("Find", f"Browse {snap['open']:,} open grants.gov solicitations. Filter by deadline, award, "
             f"agency and VT eligibility."),
    ("Build", f"Code searches {index.manifest['n_publications']:,} faculty papers and picks the "
              f"smallest team that covers every area it can. The AI then explains the team, "
              f"and a fact checker verifies each claim." if index else
              "Code picks the smallest team that covers every area it can. The AI then explains "
              "the team, and a fact checker verifies each claim."),
    ("Refine & approve", "Ask in plain English to swap members, change roles or change "
                         "departments. Then approve the team and download it with its evidence."),
])

# ---------------------------------------------------------------- live numbers --------
s1, s2, s3, s4, s5 = st.columns(5)
s1.metric("Open grants", f"{snap['open']:,}")
s2.metric("VT eligible", f"{snap['eligible']:,}")
s3.metric("Closing in 30 days", f"{snap['closing30']:,}")
s4.metric("Faculty indexed", f"{index.manifest['n_faculty']:,}" if index else "—")
s5.metric("Teams approved", f"{approved:,}")

# ---------------------------------------------------------------- act now -------------
left, right = st.columns([1.35, 1], gap="large")
with left:
    brand.section("Closing soon", "VT-eligible, next 30 days")
    if not snap["soon"]:
        brand.empty_state("Nothing VT-eligible closes in the next 30 days",
                          "Browse all solicitations to plan ahead.")
    for r in snap["soon"]:
        with st.container(border=True):
            a, b = st.columns([4, 1.4], vertical_alignment="center")
            dl = days_left(r["close"])
            when = "today" if dl == 0 else "tomorrow" if dl == 1 else \
                f'{r["close"].strftime("%b %d")} ({dl} days)'
            award = fmt_money(r["amount"]) if pd.notna(r["amount"]) else "not stated"
            a.html(f'<div class="gt-list-item">{brand.esc(r["title"])}</div>'
                   f'<div class="gt-list-meta">{brand.esc(r["agency"])} · closes {when} · '
                   f'award {brand.esc(award)}</div>')
            if b.button("Build", key=f"soon-{r['id']}", icon=":material/groups:",
                        width="stretch", help="Start a team for this solicitation"):
                start_team_session(r["id"], r["title"])
with right:
    brand.section("Recent sessions")
    if not recent:
        brand.empty_state("No sessions yet",
                          "Pick a solicitation and click “Build a team”. Your sessions "
                          "will appear here.")
    for r in recent:
        with st.container(border=True):
            a, b = st.columns([3.2, 1.3], vertical_alignment="center")
            a.html(f'<div class="gt-list-item">{brand.esc(r["opp_title"][:90])}</div>'
                   f'<div class="gt-list-meta">{brand.esc(r["updated_at"][:16].replace("T", " "))}'
                   f' UTC · {r["versions"]} version(s)'
                   f'{" · approved" if r["approved"] else ""}</div>')
            if b.button("Resume", key=f"res-{r['session_id']}", width="stretch"):
                st.switch_page(PAGES["team"], query_params={"session": r["session_id"]})

# ---------------------------------------------------------------- trust strip ---------
rep = latest_eval()
brand.section("How a team is chosen and checked")
t1, t2, t3 = st.columns(3, gap="medium")
with t1:
    with st.container(border=True):
        st.markdown("**:material/menu_book: Based on publications**")
        st.caption("Each member is on the team because of their own papers, linked by DOI. An "
                   "area counts as covered only when both search methods agree.")
with t2:
    with st.container(border=True):
        st.markdown("**:material/rule: Code picks the team**")
        st.caption("Selection, roles and every number are computed in code. The AI only writes "
                   "the explanation, and a fact checker rejects any unsupported claim.")
with t3:
    with st.container(border=True):
        st.markdown("**:material/verified: Evaluation results**")
        if rep:
            inv = rep.get("invariants", [])
            passed = sum(1 for i in inv if i.get("passed"))
            rates = rep.get("rates", {})
            st.caption(f"{passed}/{len(inv)} safety checks passed on frozen, held-out and "
                       f"adversarial solicitations. Department precision is "
                       f"{rates.get('dept_precision', 0):.2f}, compared with "
                       f"{rates.get('baseline_dept_precision_no_llm', 0):.2f} without AI.")
        else:
            st.caption("No evaluation report yet. Run the evaluation harness to see results "
                       "here.")
        if st.button("See the evaluation", icon=":material/fact_check:", key="to-eval"):
            st.switch_page(PAGES["eval"])

brand.footer()
