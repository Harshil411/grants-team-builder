"""Grant Team Builder — Streamlit entry point.

    uv run streamlit run app.py

Pages:
  0. Home           — what the tool does, live numbers, closing-soon grants, recent sessions
  1. Solicitations  — refresh from grants.gov, filter/sort, pick one, "Build a team"
  2. Team Builder   — the chatbot: proposed team with evidence, follow-ups, approval
  3. Evaluation     — latest evaluation-harness report (reproducibility, guardrails…)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)                     # relative paths resolve no matter where we start
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from grantteams.config import ensure_dirs  # noqa: E402
from grantteams.ui_common import PAGES, ensure_index  # noqa: E402

st.set_page_config(page_title="Grant Team Builder", page_icon=":material/groups:", layout="wide")
ensure_dirs()

PAGES["home"] = st.Page("app_pages/home.py", title="Home", icon=":material/home:",
                        default=True)
PAGES["solicitations"] = st.Page("app_pages/solicitations.py", title="Solicitations",
                                 icon=":material/search:", url_path="solicitations")
PAGES["team"] = st.Page("app_pages/team_builder.py", title="Team Builder",
                        icon=":material/groups:", url_path="team")
PAGES["eval"] = st.Page("app_pages/evaluation.py", title="Evaluation",
                        icon=":material/fact_check:", url_path="evaluation")

page = st.navigation(list(PAGES.values()))
ensure_index()                     # a fresh copy builds its faculty index on first launch
# Which page the previous run showed, so a page can tell a fresh arrival (a link, the
# sidebar or a browser refresh) from a rerun caused by its own widgets.
st.session_state["_gt_prev_page"] = st.session_state.get("_gt_page")
st.session_state["_gt_page"] = page.url_path
page.run()
