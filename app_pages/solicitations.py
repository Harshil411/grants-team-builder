"""Solicitations page: refresh from grants.gov, filter/sort, select, "Build a team".

Only OPEN (forecasted/posted) solicitations are listed; archived ones are kept in the
local database for history but never shown here, per the spec (only a count appears).
"""
from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from grantteams import brand, session_store
from grantteams.grants.harvest import harvest
from grantteams.ui_common import (PAGES, days_left, eligibility_badge, fmt_eastern, fmt_money,
                                  get_store, sidebar_status, start_team_session)

sidebar_status()


@st.cache_data(show_spinner=False)
def load_table(mtime: float) -> tuple[pd.DataFrame, dict]:
    """Flatten active records into a DataFrame. `mtime` busts the cache after a harvest."""
    store = get_store()
    rows = []
    for r in store.active():
        o, d = r["opp"], r.get("detail") or {}
        rows.append({
            "id": o["id"], "title": o["title"], "number": o["number"],
            "agency": o["agency"], "agency_code": (o["agency_code"] or "").split("-")[0],
            "status": o["opp_status"], "type": o["doc_type"],
            "instruments": ", ".join(i["label"] for i in d.get("funding_instruments", [])),
            "categories": ", ".join(c["label"] for c in d.get("funding_categories", [])),
            "close_date": pd.to_datetime(o.get("close_date") or d.get("detail_close_date"),
                                         errors="coerce"),
            "open_date": pd.to_datetime(o.get("open_date"), errors="coerce"),
            "amount": d.get("amount"), "amount_source": d.get("amount_source"),
            "vt_eligible": d.get("vt_eligible"),
            "description": d.get("description", ""), "url": o["url"],
            "last_seen": r.get("last_seen"), "detail_fetched_at": r.get("detail_fetched_at"),
        })
    meta = {"active": len(store.active()), "archived": len(store.archived()),
            "last": store.meta.get("last_harvest")}
    return pd.DataFrame(rows), meta


def _mtime() -> float:
    store = get_store()
    return store.path.stat().st_mtime if store.path.exists() else 0.0


# ---------------------------------------------------------------- header + refresh --
df, meta = load_table(_mtime())
last = meta["last"] or {}
last_txt = fmt_eastern(last.get("finished_at"))
brand.hero("Find a funding opportunity",
           "Open grants.gov solicitations, pulled from the public REST API. Filter the list, "
           "pick one and build a College of Science team for it.",
           kicker="Step 1 · Solicitations",
           meta=[f"{meta['active']:,} open", f"{meta['archived']:,} archived (hidden)",
                 f"Last harvest {last_txt}"])
r1, r2 = st.columns([3, 1.1], vertical_alignment="center")
r1.caption("A refresh only re-fetches new or changed opportunities. Closed ones are archived, "
           "never deleted. If grants.gov returns a broken or unusually small response, a safety "
           "guard skips archiving.")
refresh = r2.button("Refresh from grants.gov", icon=":material/sync:", type="primary",
                    width="stretch")

if refresh:
    bar = st.progress(0.0, text="Starting harvest…")

    def progress(done: int, total: int, msg: str) -> None:
        bar.progress(min(1.0, done / max(total, 1)), text=msg)

    store = get_store()
    report = harvest(store, progress=progress)
    load_table.clear()
    if report.ok:
        flash = [("success", f"Harvest complete: {report.new} new, {report.changed} changed, "
                             f"{report.reactivated} reactivated, {report.archived} archived, "
                             f"{report.details_fetched} details fetched"
                             + (f", {report.detail_errors} detail errors"
                                if report.detail_errors else ""))]
        if report.archive_skipped_reason:
            flash.append(("warning", "Safety guard: " + report.archive_skipped_reason))
    else:
        flash = [("error", report.error)]
    # The header above was drawn from the pre-harvest data, so rerun the page to redraw it
    # (counts and last-harvest time); the report is shown after the rerun.
    st.session_state["harvest_flash"] = flash
    st.rerun()

for kind, text in st.session_state.pop("harvest_flash", []):
    getattr(st, kind)(text)

if df.empty:
    st.info("The local database is empty. Click **Refresh from grants.gov** to load open "
            "solicitations.")
    st.stop()

# ---------------------------------------------------------------- filters -----------
FILTER_KEYS = ["f_kw", "f_types", "f_elig", "f_sort", "f_close", "f_nodate", "f_instr", "f_cat",
               "f_agency", "f_min", "f_max", "f_unknown"]


def clear_filters() -> None:
    for k in FILTER_KEYS:
        st.session_state.pop(k, None)


brand.section("Filter and sort")
with st.container(border=True):
    f1, f2, f3, f4 = st.columns([2, 1, 1.6, 1.3])
    keyword = f1.text_input("Keyword (title or description)", placeholder="e.g. neuroscience",
                            icon=":material/search:", key="f_kw")
    types = f2.multiselect("Type", sorted(df["type"].unique()), key="f_types",
                           help="synopsis = posted and accepting applications; "
                                "forecast = announced")
    eligible = f3.multiselect("VT eligibility", ["eligible", "unclear", "not eligible"],
                              default=["eligible", "unclear"], key="f_elig")
    sort_by = f4.selectbox("Sort by", ["Close date (soonest)", "Award amount (largest)",
                                       "Open date (newest)", "Title"], key="f_sort")
    today = pd.Timestamp(date.today())
    h1, h2, h3 = st.columns([2.2, 2.6, 1], vertical_alignment="bottom")
    close_range = h1.date_input("Closes between", value=(date.today(),
                                                       date(date.today().year + 2, 12, 31)),
                                key="f_close")
    include_no_date = h2.checkbox("Include rolling / no-close-date solicitations", value=True,
                                  key="f_nodate")
    h3.button("Clear filters", icon=":material/filter_alt_off:", on_click=clear_filters,
              width="stretch")
    with st.expander("More filters: instrument, category, agency, award amount"):
        g1, g2, g3 = st.columns(3)
        instruments = g1.multiselect("Funding instrument", sorted({
            x.strip() for s_ in df["instruments"] for x in s_.split(",") if x.strip()}),
            key="f_instr")
        categories = g2.multiselect("Category", sorted({
            x.strip() for s_ in df["categories"] for x in s_.split(",") if x.strip()}),
            key="f_cat")
        agencies = g3.multiselect("Agency", sorted(df["agency_code"].dropna().unique()),
                                  key="f_agency")
        a1, a2, a3 = st.columns(3, vertical_alignment="bottom")
        min_amt = a1.number_input("Min award ($)", min_value=0, value=0, step=50_000, key="f_min")
        max_amt = a2.number_input("Max award ($)", min_value=0, value=0, step=50_000,
                                  help="0 = no maximum", key="f_max")
        include_unknown = a3.checkbox("Include unknown amounts", value=True, key="f_unknown")

view = df.copy()
if keyword:
    k = keyword.lower()
    view = view[view["title"].str.lower().str.contains(k, regex=False)
                | view["description"].str.lower().str.contains(k, regex=False)]
if types:
    view = view[view["type"].isin(types)]
elig_map = {"eligible": True, "unclear": None, "not eligible": False}
if eligible:
    wanted = [elig_map[e] for e in eligible]
    view = view[view["vt_eligible"].map(lambda v: v in wanted)]
if instruments:
    view = view[view["instruments"].map(lambda x: any(i in x for i in instruments))]
if categories:
    view = view[view["categories"].map(lambda x: any(c in x for c in categories))]
if agencies:
    view = view[view["agency_code"].isin(agencies)]
if isinstance(close_range, tuple) and len(close_range) == 2:
    lo, hi = pd.Timestamp(close_range[0]), pd.Timestamp(close_range[1])
    in_range = view["close_date"].between(lo, hi)
    view = view[in_range | (view["close_date"].isna() & include_no_date)]
amt = view["amount"]
amount_ok = amt.isna() & include_unknown
amount_ok |= amt.notna() & (amt >= min_amt) & ((max_amt == 0) | (amt <= max_amt))
view = view[amount_ok]

sort_spec = {"Close date (soonest)": ("close_date", True),
             "Award amount (largest)": ("amount", False),
             "Open date (newest)": ("open_date", False), "Title": ("title", True)}[sort_by]
view = view.sort_values([sort_spec[0], "id"], ascending=[sort_spec[1], True],
                        na_position="last").reset_index(drop=True)

# ---------------------------------------------------------------- summary ------------
soon = view["close_date"].between(today, today + pd.Timedelta(days=30)).sum()
m1, m2, m3, m4 = st.columns(4)
m1.metric("Matching", f"{len(view):,}", help=f"of {len(df):,} open solicitations")
m2.metric("VT eligible", f"{int((view['vt_eligible'] == True).sum()):,}")  # noqa: E712
m3.metric("Closing in 30 days", f"{int(soon):,}")
med = view["amount"].dropna().median()
m4.metric("Median award", fmt_money(med) if pd.notna(med) else "—")

# ---------------------------------------------------------------- split view ---------
ELIG_TEXT = {True: "Eligible", False: "Not eligible", None: "Unclear"}
ELIG_COLOR = {"Eligible": "color: #1E6B34; font-weight: 600",
              "Not eligible": "color: #9B2C22; font-weight: 600",
              "Unclear": "color: #8A4A00; font-weight: 600"}

left, right = st.columns([1.85, 1], gap="medium")
with left:
    brand.section("Solicitations", f"{len(view):,} of {len(df):,} shown · select a row")
    if view.empty:
        brand.empty_state("No solicitations match these filters",
                          "Try a broader keyword, include rolling deadlines or clear the "
                          "filters.")
        st.button("Clear all filters", icon=":material/filter_alt_off:", on_click=clear_filters,
                  key="clear2")
        rows = []
    else:
        table = pd.DataFrame({
            "Title": view["title"], "Agency": view["agency_code"],
            "Closes": view["close_date"],
            "Days left": view["close_date"].map(days_left),
            # formatted text keeps "$1.2M" readable and shows "—" for unknown amounts;
            # the "Sort by" control (not header clicks) does the numeric sort
            "Award": view["amount"].map(lambda v: fmt_money(v) if pd.notna(v) else "—"),
            "VT": view["vt_eligible"].map(lambda v: ELIG_TEXT.get(v, "Unclear"))})
        styled = table.style.map(lambda v: ELIG_COLOR.get(v, ""), subset=["VT"])
        event = st.dataframe(
            styled, hide_index=True, width="stretch", height=560, on_select="rerun",
            selection_mode="single-row", key="sol_table",
            column_config={
                "Title": st.column_config.TextColumn("Title", width=270),
                "Agency": st.column_config.TextColumn("Agency", width=70),
                "Closes": st.column_config.DateColumn("Closes", format="MMM D"),
                "Days left": st.column_config.NumberColumn("Days left", format="%d",
                                                           help="Days until the close date"),
                "Award": st.column_config.TextColumn("Award", width=70,
                                                     help="Award ceiling, or the estimated "
                                                          "total program funding when no "
                                                          "ceiling is given"),
                "VT": st.column_config.TextColumn("VT", width=95,
                                                  help="VT eligibility, based on the "
                                                       "applicant types listed on grants.gov")})
        rows = event.selection.rows if event and hasattr(event, "selection") else []

with right:
    with st.container(border=True, key="detail-panel"):
        if not rows:
            brand.empty_state("Pick a solicitation",
                              "Select a row to see its deadline, award and eligibility. Then "
                              "click “Build a team” to start a College of Science team for it.")
        else:
            sel = view.iloc[rows[0]]
            st.html(f'<div class="gt-detail-title">{brand.esc(sel["title"])}</div>')
            st.markdown(f"**{sel['agency']}** · `{sel['number']}` · {sel['type']} · "
                        f"{eligibility_badge(sel['vt_eligible'])}")
            dl = days_left(sel["close_date"])
            brand.facts_grid([
                ("Closes", sel["close_date"].strftime("%b %d, %Y")
                 if pd.notna(sel["close_date"]) else "Rolling / not stated"),
                ("Days left", "Today" if dl == 0 else "Tomorrow" if dl == 1 else
                 f"{dl}" if dl is not None else "—"),
                ("Award", fmt_money(sel["amount"]) if pd.notna(sel["amount"]) else "Not stated"),
                ("Instrument", sel["instruments"] or "—")])
            if isinstance(sel["amount_source"], str) and sel["amount_source"]:
                st.caption(f"Award amount source: {sel['amount_source']}.")
            if sel["vt_eligible"] is False:
                st.warning("The applicant types listed on grants.gov do not include public "
                           "universities, so Virginia Tech may not be eligible.")
            if st.button("Build a team", icon=":material/groups:", type="primary",
                         width="stretch"):
                start_team_session(sel["id"], sel["title"])
            st.link_button("Open on grants.gov", sel["url"], icon=":material/open_in_new:",
                           width="stretch")
            with st.expander("Description", icon=":material/description:"):
                brand.description(sel["description"])
            fetched = (sel["detail_fetched_at"] or "")[:16].replace("T", " ")
            seen = (sel["last_seen"] or "")[:16].replace("T", " ")
            st.caption(f"Last confirmed open: {seen + ' UTC' if seen else 'unknown'} · "
                       f"details fetched: {fetched + ' UTC' if fetched else 'not yet'}")
            previous = session_store.list_sessions(sel["id"])
            if previous:
                labels = {p_["session_id"]: f"{p_['updated_at'][:16].replace('T', ' ')} · "
                                            f"{p_['versions']} version(s)"
                                            + (" · approved" if p_["approved"] else "")
                          for p_ in previous}
                pick = st.selectbox("Resume a previous session", ["—"] + list(labels),
                                    format_func=lambda k_: labels.get(k_, "—"))
                if pick != "—":
                    st.switch_page(PAGES["team"], query_params={"session": pick})

brand.footer()
