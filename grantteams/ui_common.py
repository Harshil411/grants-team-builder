"""Shared Streamlit helpers: cached resources, formatting, sidebar status.

Heavy, read-only objects (Chroma client, BM25 index, faculty tables, LLM client) are
created ONCE per server process with st.cache_resource — re-opening Chroma on every
rerun would be slow and can error on hot reload. The grants table is st.cache_data and
is cleared after each harvest.
"""
from __future__ import annotations

import re
import threading
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from . import brand
from .config import GRANTS_DB, INDEX_DIR, get_settings
from .faculty.index import MANIFEST, FacultyIndex, IndexMissing, build_index
from .grants.store import GrantStore
from .llm import LLMClient
from .team.pipeline import TeamPipeline
from .tracing import Tracer

PAGES: dict[str, st.Page] = {}


@st.cache_resource(show_spinner="Loading the faculty index (once per server start)…")
def get_index() -> FacultyIndex | None:
    try:
        return FacultyIndex()
    except IndexMissing:
        return None


@st.cache_resource
def _index_build_lock() -> threading.Lock:
    return threading.Lock()


def ensure_index() -> None:
    """First launch: build the faculty index inside the app, so `streamlit run app.py` is
    all a fresh copy needs (scripts/build_index.py does the same from a terminal).

    The manifest is written last, so an interrupted build is simply redone next launch.
    The lock keeps it to one build per server, however many tabs are open."""
    if (INDEX_DIR / MANIFEST).exists():
        return
    brand.apply_brand()
    st.title("Setting up the Grant Team Builder")
    st.write("First launch: building the faculty search index from the shipped CSVs. This "
             "happens once and takes about 2 to 3 minutes; the app opens by itself when it "
             "is done.")
    with _index_build_lock():
        if not (INDEX_DIR / MANIFEST).exists():      # another tab may have just built it
            bar = st.progress(0.0, text="Starting…")
            done = [0.0]

            def progress(msg: str) -> None:
                m = re.search(r"embedded ([\d,]+)/([\d,]+)", msg)
                if m:
                    n, total = (int(x.replace(",", "")) for x in m.groups())
                    done[0] = 0.95 * n / total
                    msg = f"Embedding publications: {n:,} of {total:,}"
                elif msg.startswith("Done"):
                    done[0], msg = 1.0, "Index built."
                bar.progress(done[0], text=msg.strip())

            try:
                build_index(progress=progress)
            except Exception as e:   # e.g. no internet for the one-off model download
                st.error(f"Building the index failed: {e}. It can also be built from a "
                         "terminal with `python scripts/build_index.py`.")
                st.stop()
    get_index.clear()
    st.rerun()


@st.cache_resource
def get_llm() -> LLMClient:
    return LLMClient(tracer=Tracer())


def get_pipeline() -> TeamPipeline | None:
    index = get_index()
    return TeamPipeline(index, get_llm()) if index is not None else None


def get_store() -> GrantStore:
    return GrantStore(GRANTS_DB)


EASTERN = ZoneInfo("America/New_York")


def fmt_eastern(iso: str | None, default: str = "never") -> str:
    """ISO timestamp (stored in UTC) -> "10/03/2026 3:21 PM EDT", in US Eastern time."""
    if not iso:
        return default
    try:
        t = datetime.fromisoformat(iso)
    except ValueError:
        return iso
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    t = t.astimezone(EASTERN)
    return f"{t:%m/%d/%Y} {t.hour % 12 or 12}:{t:%M %p} {t:%Z}"


def fmt_money(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "—"
    v = float(v)
    if v >= 1e9:
        return f"${v / 1e9:.1f}B"
    if v >= 1e6:
        return f"${v / 1e6:.1f}M"
    if v >= 1e3:
        return f"${v / 1e3:.0f}K"
    return f"${v:,.0f}"


def eligibility_badge(v) -> str:
    return {True: ":green-badge[VT eligible]", False: ":red-badge[Not VT eligible]",
            None: ":orange-badge[Eligibility unclear]"}.get(v, "")


def link_citations(text: str, evidence_links: dict[str, str]) -> str:
    """Turn [E3] / [E3, E4] into clickable links to the DOI / Scopus record."""
    def one(eid: str) -> str:
        url = evidence_links.get(eid)
        return f"[{eid}]({url})" if url else eid

    def repl(m: re.Match) -> str:
        ids = [x.strip() for x in re.split(r"[,;]", m.group(1)) if x.strip()]
        return "[" + ", ".join(one(i) for i in ids) + "]"

    return re.sub(r"\[(\s*E\d+\s*(?:[,;]\s*E\d+\s*)*)\]", repl, text or "")


def sidebar_status() -> None:
    """Brand + LLM / index status, shown on every page."""
    s = get_settings()
    brand.apply_brand()
    with st.sidebar:
        brand.sidebar_unit()
        brand.side_title("System status")
        llm = get_llm()
        if llm.available:
            brand.status_line("ok", f"LLM ready · {s.llm.model} / {s.llm.fast_model}")
        else:
            brand.status_line("warn", "LLM not configured. Running in degraded mode "
                                      "(see .env.example).")
        idx = get_index()
        if idx is None:
            brand.status_line("bad", "Faculty index unusable. Rebuild it with "
                                     "python scripts/build_index.py.")
        else:
            brand.status_line("ok", f"Index · {idx.manifest['n_publications']:,} papers · "
                                    f"{idx.manifest['n_faculty']} faculty")
            if idx.stale:
                st.warning("The faculty CSVs changed after the index was built. Rebuild it "
                           "with scripts/build_index.py.")


def start_team_session(opp_id: str, title: str) -> None:
    """Create a persisted session for a solicitation and open the Team Builder on it."""
    from . import session_store
    from .team.narrate import default_template, latest_template_version
    version = latest_template_version()
    sess = session_store.new_session(opp_id, title, default_template(version), version)
    session_store.save(sess)
    st.switch_page(PAGES["team"], query_params={"session": sess.session_id})


def days_left(close_date) -> int | None:
    if close_date is None or pd.isna(close_date):
        return None
    return int((pd.Timestamp(close_date).normalize() - pd.Timestamp.today().normalize()).days)


def dept_name_map(index: FacultyIndex) -> dict[str, str]:
    a = index.authors
    return dict(sorted(zip(a["dept_code"], a["department"]), key=lambda kv: kv[1]))
