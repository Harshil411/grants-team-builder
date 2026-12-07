"""Team Builder page: the build-a-team chatbot.

Flow (fixed, code-owned):  frozen profile -> retrieve -> score -> select (code)
                           -> explain (LLM, verified) -> user follow-up -> repeat.
Every change creates a new TEAM VERSION in the session file, so a browser refresh
(?session=... in the URL) restores the whole conversation (requirement 12).
"""
from __future__ import annotations

import json
import time
from collections import Counter

import streamlit as st

from grantteams import brand, session_store
from grantteams.export import team_csv, team_record
from grantteams.faculty.elsevier import ScopusClient
from grantteams.faculty.funding import FundingUnavailable, NSFAwards
from grantteams.session_store import ChatMessage, Session, TeamVersion
from grantteams.team import analyze as analyze_mod
from grantteams.team.models import TeamConstraints
from grantteams.team.narrate import (default_template, latest_template_version,
                                     template_hash, validate_template)
from grantteams.team.qa import answer_question
from grantteams.team.router import _display, op_remove, op_role, route
from grantteams.team.select import ordinal
from grantteams.tracing import Budget
from grantteams.ui_common import (PAGES, dept_name_map, fmt_money,
                                  get_llm, get_pipeline, get_store, link_citations,
                                  sidebar_status)

sidebar_status()
pipe = get_pipeline()
if pipe is None:
    st.error("The faculty index can't be loaded. Rebuild it with "
             "`python scripts/build_index.py`, then reload this page.")
    st.stop()
llm = get_llm()
index = pipe.index
SCOPUS = ScopusClient()   # optional; only used when ELSEVIER_API_KEY is set
NSF = NSFAwards()         # public API, no key; cached on disk without expiry


def live_records(fid: str, cand) -> None:
    """On-demand external check of one member (information only — scoring uses the
    frozen CSVs, so teams stay reproducible). Scopus needs ELSEVIER_API_KEY; NSF needs
    nothing."""
    if SCOPUS.available:
        try:
            live = SCOPUS.live_summary(index.authors.at[fid, "scopus_id"])
            facts = [f"Scopus documents now: {live.get('document_count_live')} "
                     f"(CSV snapshot: {cand.metrics.get('scholarly_output', '—')})"]
            if live.get("h_index") is not None:
                facts.append(f"Scopus h-index now: {live['h_index']} "
                             f"(CSV: {cand.metrics.get('h_index', '—')})")
            brand.fact_list(facts)
            for p in live.get("recent", []):
                link = f"https://doi.org/{p['doi']}" if p["doi"] else ""
                st.markdown(f"- {p['date'][:4]} · [{p['title']}]({link}) · *{p['venue']}*"
                            if link else f"- {p['date'][:4]} · {p['title']} · *{p['venue']}*")
            if live.get("metrics_unavailable"):
                st.caption("The live h-index needs Virginia Tech's Elsevier entitlement (campus "
                           "network or an institutional token). This key can only use Scopus "
                           "Search, so you see the document count and newest papers instead.")
        except Exception as exc:  # network / quota
            st.warning(f"Scopus check failed: {exc}")
    else:
        st.caption("Set ELSEVIER_API_KEY in .env to check live Scopus records.")
    try:
        awards = NSF.awards(cand.name)
        if awards:
            brand.label(f"NSF awards at Virginia Tech ({len(awards)})")
            brand.award_list(awards)
        else:
            st.caption("NSF Award Search has no awards at Virginia Tech for this name. Awards "
                       "held at earlier institutions are not counted.")
    except FundingUnavailable as exc:
        st.warning(str(exc))
DEPTS = dept_name_map(index)
NAMES = index.authors["name"].to_dict()

# ---------------------------------------------------------------- session -----------
sess: Session | None = session_store.load(st.query_params.get("session"))
if sess is None:
    brand.hero("Build a team", "Pick a solicitation on the Solicitations page and click "
               "“Build a team”, or resume one of your recent sessions below.",
               kicker="Step 2 · Team Builder")
    if st.button("Go to Solicitations", icon=":material/search:", type="primary"):
        st.switch_page(PAGES["solicitations"])
    recent = session_store.list_sessions()[:10]
    if recent:
        brand.section("Recent sessions")
        for r in recent:
            with st.container(border=True):
                c1, c2 = st.columns([5, 1], vertical_alignment="center")
                c1.markdown(f"**{r['opp_title'][:110]}**  \n"
                            f"{r['updated_at'][:16].replace('T', ' ')} UTC · "
                            f"{r['versions']} version(s)"
                            + (" · :green-badge[approved]" if r["approved"] else ""))
                if c2.button("Resume", key=f"resume-{r['session_id']}", width="stretch"):
                    st.query_params["session"] = r["session_id"]
                    st.rerun()
    brand.footer()
    st.stop()

store = get_store()
record = store.get(sess.opp_id)
if record is None:
    st.error(f"Solicitation {sess.opp_id} is not in the local database.")
    st.stop()
opp, detail = record["opp"], record.get("detail") or {}


def save() -> None:
    session_store.save(sess)


def run_build(reason: str, constraints: TeamConstraints, *, force_profile: bool = False,
              user_msg: str | None = None) -> None:
    """One bounded build step: code selects, the LLM explains, code verifies."""
    if user_msg:
        sess.messages.append(ChatMessage(role="user", content=user_msg))
    # Step indicators instead of a bare spinner (ui-ux-pro-max: Progress Indicators):
    # a build takes ~1 minute, and the user should see which stage is running.
    with st.status("Building the team…", expanded=True) as status:
        board = st.empty()
        state = {"done": [], "current": None}

        def progress(step: str, message: str) -> None:
            if state["current"]:
                state["done"].append(state["current"])
            state["current"] = message
            lines = [f":green[:material/check_circle:] {d}" for d in state["done"]]
            lines.append(f":material/pending: **{message}…**")
            board.markdown("  \n".join(lines))
            status.update(label=f"{message}…")

        t0 = time.time()
        # Follow-ups reuse the FROZEN profile so the team only changes because the user
        # asked; only the first build or an explicit "Re-analyze" may (re)compute it.
        profile = None if (force_profile or not sess.versions) else \
            analyze_mod.load_saved(opp["id"])
        if profile is None:
            progress("analyze", "Reading the solicitation (3 passes)")
            profile = analyze_mod.get_profile(opp, detail, llm, force=force_profile,
                                              phrase_df=index.phrase_df)
        else:
            progress("analyze", "Using the saved solicitation profile")
        out = pipe.build(record, constraints, sess.template, profile=profile,
                         progress=progress)
        progress("done", "Done")
        board.markdown("  \n".join(f":green[:material/check_circle:] {d}"
                                    for d in state["done"]))
        status.update(label=f"Team ready in {time.time() - t0:.0f}s", state="complete",
                      expanded=False)
    if sess.versions and not out.team.members:
        # A follow-up that cannot be met must not replace a good team with an empty one
        # (and must not adopt the impossible constraints): say why, keep the current team.
        status.update(label="No change: that request can't be met", state="error",
                      expanded=False)
        sess.messages.append(ChatMessage(
            role="assistant", kind="notice",
            content=f"I couldn't do that. Your current team (version "
                    f"{sess.latest.version}) is unchanged. "
                    + " ".join(m for m in out.team.messages if not m.startswith("NSF req"))))
        save()
        return
    v = TeamVersion(version=len(sess.versions) + 1, created_at=session_store.now(),
                    reason=reason, team=out.team, explanation=out.explanation,
                    usage={**out.usage, "elapsed_s": out.elapsed_s},
                    template_hash=template_hash(sess.template),
                    profile_source=profile.source)
    sess.constraints = constraints
    sess.versions.append(v)
    sess.add_usage(out.usage)
    sess.messages.append(ChatMessage(role="assistant", content=reason, kind="team",
                                     version=v.version))
    save()


# Arriving here (Build a team, Resume, the sidebar or a browser refresh) starts at the top.
# Streamlit pins a page with a chat box to the bottom, which is right after a chat message
# but hides the team on arrival. The flag survives the rerun after the first build.
if st.session_state.get("_gt_prev_page") != st.session_state.get("_gt_page"):
    st.session_state["_gt_scroll_top"] = True

# First visit of a new session: build the initial team automatically (use case 3).
if not sess.versions:
    run_build("Initial team proposal", sess.constraints)
    st.rerun()

latest = sess.latest
profile = analyze_mod.load_saved(sess.opp_id)

# ---------------------------------------------------------------- chat turn --------
# A sent message must appear at once. The run that receives it only stores it and reruns;
# the next run draws it in the conversation with a reply bubble that shows progress, and
# disables every control (any click would cancel the work in progress), then handles it.
PILL_KEY = f"suggest-{len(sess.messages)}"
PENDING_KEY = f"pending-{sess.session_id}"
pending = st.session_state.get(PENDING_KEY)
BUSY = pending is not None
# The chat box is drawn at the end of the page (the "chat bar" below), so its value is read
# from session state here. Inside a container rather than at the page root, it doesn't switch
# on Streamlit's stick-to-bottom auto-scroll, which fought this page's own scrolling.
CHAT_KEY = "chat-input"
sent = st.session_state.get(CHAT_KEY)
sent = sent or st.session_state.pop(PILL_KEY, None)
if sent and not BUSY:
    st.session_state[PENDING_KEY] = sent
    st.rerun()

# ---------------------------------------------------------------- header -----------
closes = opp.get("close_date") or detail.get("detail_close_date") or "not stated"
elig = {True: "VT eligible", False: "VT may not be eligible", None: "Eligibility unclear"}[
    detail.get("vt_eligible")]
brand.hero(opp["title"], f"{opp['agency']} · {opp['number']}",
           kicker="Step 2 · Build a team",
           meta=[f"Closes {closes}", f"Award {fmt_money(detail['amount'])}"
                 if detail.get("amount") else "Award not stated", elig],
           meta_html=[f'<a href="{brand.esc(opp["url"])}" target="_blank">grants.gov ↗</a>'])
if detail.get("vt_eligible") is False:
    st.warning("grants.gov's applicant types exclude public universities, so Virginia Tech may "
               "not be eligible for this solicitation.")
if profile and (profile.profile.constraints or profile.profile.min_team_size
                or profile.profile.max_team_size):
    pp = profile.profile
    size_note = ""
    if pp.min_team_size or pp.max_team_size:
        size_note = (f"The solicitation states a team size of "
                     f"{pp.min_team_size or '—'} to {pp.max_team_size or '—'} investigators. "
                     f"These limits apply when Team size is Auto. ")
    st.info(size_note + ("Stated rules: " + "; ".join(pp.constraints) if pp.constraints else ""),
            icon=":material/gavel:")

# ---------------------------------------------------------------- controls ---------
with st.expander("Expertise areas & team settings", icon=":material/tune:", expanded=False):
    if profile:
        src = {"llm": f"LLM ({profile.model}, prompt {profile.prompt_version})",
               "keyword-fallback": "keyword fallback (no LLM)",
               "user-edited": "edited by you"}[profile.source]
        st.caption(f"These areas come from a frozen solicitation profile (source: {src}). "
                   f"Each area is one search query. Edit them to steer the search.")
        areas = st.multiselect("Expertise areas the team must cover",
                               options=sorted(set(profile.profile.expertise_areas)),
                               default=sorted(set(profile.profile.expertise_areas)),
                               accept_new_options=True, key=f"areas-{len(sess.versions)}",
                               disabled=BUSY)
        a1, a2 = st.columns(2)
        if a1.button("Apply areas & rebuild", disabled=BUSY or not areas):
            analyze_mod.save_user_edit(profile, areas)
            new_c = sess.constraints.model_copy(update={"extra_areas": [],
                                                        "removed_areas": [], "locked": []})
            run_build("Rebuilt with your edited expertise areas", new_c)
            st.rerun()
        if a2.button("Re-analyze solicitation with the LLM", disabled=BUSY or not llm.available):
            run_build("Re-analyzed the solicitation", sess.constraints, force_profile=True)
            st.rerun()

    st.divider()
    c = sess.constraints
    cols = st.columns(5)
    size_opts = ["Auto"] + list(range(2, 9))
    size = cols[0].selectbox("Team size", size_opts,
                             index=size_opts.index(c.team_size) if c.team_size in size_opts else 0,
                             disabled=BUSY)
    cap_default = pipe.cfg["team"].get("max_per_department") or 8
    cap = cols[4].number_input("Max per department", min_value=1, max_value=8,
                               value=int(c.max_per_department or cap_default),
                               help="Hard rule: never more than this many members from one "
                                    "department (requirement 10).", disabled=BUSY)
    only = cols[1].multiselect("Only departments", list(DEPTS), default=c.include_departments,
                               format_func=DEPTS.get, disabled=BUSY)
    require = cols[2].multiselect("Must include someone from", list(DEPTS),
                                  default=c.require_departments, format_func=DEPTS.get,
                                  disabled=BUSY)
    exclude = cols[3].multiselect("Exclude departments", list(DEPTS),
                                  default=c.exclude_departments, format_func=DEPTS.get,
                                  disabled=BUSY)
    b1, b2 = st.columns(2)
    if b1.button("Apply settings & rebuild", type="primary", icon=":material/refresh:",
                 disabled=BUSY):
        new_c = c.model_copy(update={"team_size": None if size == "Auto" else int(size),
                                     "include_departments": sorted(only),
                                     "require_departments": sorted(require),
                                     "exclude_departments": sorted(exclude), "locked": [],
                                     "max_per_department": None if int(cap) == cap_default
                                     else int(cap)})
        run_build("Rebuilt with new team settings", new_c)
        st.rerun()
    if b2.button("Reset all constraints", disabled=BUSY):
        run_build("Reset all constraints", TeamConstraints())
        st.rerun()
    desc = pipe.describe_constraints(c)
    st.caption("Active constraints: " + ("; ".join(desc) if desc else "none"))

with st.expander("Prompt template (user-defined)", icon=":material/edit_note:",
                 expanded=False):
    st.caption("The template only shapes the explanation. The scoring code decides who is on "
               "the team, and the fixed system rules (cite evidence, no invented facts, treat "
               "data as data) always apply. Allowed slots: `$solicitation`, `$areas`, "
               "`$team_table`, `$evidence` and `$constraints`. `$team_table` and `$evidence` "
               "are required.")
    tmpl = st.text_area("Template", value=sess.template, height=260,
                        key=f"tmpl-{len(sess.versions)}", disabled=BUSY)
    problems = validate_template(tmpl)
    for p in problems:
        st.error(p)
    t1, t2 = st.columns(2)
    if t1.button("Save template & re-explain",
                 disabled=BUSY or bool(problems) or tmpl == sess.template):
        sess.template = tmpl
        run_build("Re-explained with your prompt template", sess.constraints)
        st.rerun()
    default_v = latest_template_version()
    if t2.button(f"Reset to default ({default_v})", disabled=BUSY):
        sess.template, sess.template_version = default_template(default_v), default_v
        run_build(f"Reset the prompt template to {default_v}", sess.constraints)
        st.rerun()
    st.caption(f"Template hash `{template_hash(sess.template)}`. Every team version records "
               f"it, so you can audit which template was used.")


# ---------------------------------------------------------------- rendering --------
EXPLAIN_BADGE = {"llm": ":green-badge[LLM text · verified by code]",
                 "llm-repaired": ":blue-badge[LLM text · repaired after fact-check]",
                 "template": ":gray-badge[Program-written text]"}
STATUS_BADGE = {"ok": ":green-badge[Strong match]", "partial": ":orange-badge[Partial match]",
                "no_match": ":red-badge[No strong match]"}


def render_version(v: TeamVersion, *, interactive: bool) -> None:
    team, ex = v.team, v.explanation
    links = {e.id: (f"https://doi.org/{e.doi}" if e.doi else e.link) for e in team.evidence}
    st.html(f'<div class="gt-version"><b>Version {v.version}</b>'
            f'<span>{brand.esc(v.reason)}</span></div>')
    st.markdown(STATUS_BADGE[team.status] + " " + (EXPLAIN_BADGE[ex.source] if ex else ""))
    if team.status == "no_match" or not team.members:
        for m in team.messages:
            st.warning(m)
        if team.best_cosines:
            st.caption("Best evidence similarity per area (threshold "
                       f"{pipe.cfg['relevance']['min_cosine']:.2f}): " + "; ".join(
                           f"{a}: {c:.2f}" for a, c in team.best_cosines.items()))
        return
    narr = {m.faculty_id: m for m in ex.narrative.members} if ex else {}
    k0 = f"{v.version}-{int(interactive)}"

    # ---- team at a glance ------------------------------------------------------
    covered = {a for m in team.members for a in m.candidate.covered_areas} & set(team.areas)
    with st.container(border=True, key=f"glance-{k0}"):
        g1, g2, g3 = st.columns([1.35, 1, 1.05], gap="large")
        with g1:
            st.html('<div class="gt-glance-label">Team</div>')
            brand.people([(_display(m.candidate.name), m.role, m.candidate.department)
                          for m in team.members])
        with g2:
            brand.meter("Expertise areas covered", len(covered), len(team.areas),
                        "The team covers every area that has College of Science evidence."
                        if not team.team_gaps else
                        f"This team misses {len(team.team_gaps)} area(s) that College of "
                        f"Science faculty could cover.")
            if team.uncovered_areas:
                st.html(f'<div class="gt-note">{len(team.uncovered_areas)} area(s) have no '
                        f'College of Science publication evidence (see the matrix).</div>')
        with g3:
            depts: dict[str, int] = {}
            for m in team.members:
                depts[m.candidate.department] = depts.get(m.candidate.department, 0) + 1
            st.html('<div class="gt-glance-label">Departments</div>'
                    + brand.chips([(d, str(n)) for d, n in sorted(depts.items())]))
            pairs = sum(len(m.collaborators) for m in team.members) // 2
            st.html('<div class="gt-glance-label" style="margin-top:.7rem">Signals</div>'
                    + brand.chips([("Co-author pairs", str(pairs)),
                                   ("Evidence papers", str(len(team.evidence))),
                                   ("Explanation", {"llm": "verified", "llm-repaired":
                                                    "verified after repair",
                                                    "template": "program-written"}
                                    .get(ex.source, "—") if ex else "—")]))

    with st.expander("Who covers what", icon=":material/grid_on:", expanded=interactive):
        brand.coverage_matrix(team, _display)

    if ex:
        with st.container(key=f"summary-{v.version}-{int(interactive)}"):
            brand.label("Team summary")
            st.markdown(link_citations(ex.narrative.team_summary, links))
    for m in team.members:
        cand = m.candidate
        role_key = {"PI": "pi", "Co-PI": "copi"}.get(m.role, "sp")
        with st.container(border=True, key=f"member-{role_key}-{v.version}-{m.faculty_id}-"
                                            f"{int(interactive)}"):
            brand.member_header(m.role, _display(cand.name), f"{cand.department} · {cand.rank}",
                                locked=m.faculty_id in team.constraints.locked)
            text = narr.get(m.faculty_id).contribution if m.faculty_id in narr else ""
            if text:
                st.markdown(link_citations(text, links))
            areas_here = [a for a in cand.covered_areas if a in team.areas]
            if areas_here:
                st.html(brand.chips([(a, "") for a in areas_here], area=True))
            stats = []
            if cand.metrics.get("h5_index") is not None:
                pct = round(100 * cand.strength_parts["h5_pct_within_band"])
                stats.append(("H5 index", f"{cand.metrics['h5_index']:.0f} · {ordinal(pct)} percentile of peers"))
            if cand.metrics.get("top_journal_quartile_pct") is not None:
                stats.append(("Top-quartile journals",
                              f"{cand.metrics['top_journal_quartile_pct']:.0f}%"))
            if m.collaborators:
                stats.append(("Co-authored with",
                              ", ".join(_display(NAMES[o]).split()[-1] for o in m.collaborators)))
            if stats:
                st.html(brand.chips(stats))
            brand.label("Evidence")
            brand.evidence_list([next(x for x in team.evidence if x.id == eid)
                                 for eid in m.evidence_ids], links)
            if team.funding.get(m.faculty_id):
                brand.label("NSF awards at Virginia Tech")
                brand.award_list(team.funding[m.faculty_id])
            with st.expander("All computed facts, scores & alternatives",
                             icon=":material/analytics:"):
                brand.fact_list(m.reasons)
                st.json({"overall_relevance": cand.overall_rel, "strength": cand.strength,
                         "strength_parts": cand.strength_parts,
                         "area_relevance": {a: f.rel for a, f in cand.areas.items()},
                         "metrics": cand.metrics})
                if m.alternates:
                    st.caption("Next-best candidates for this person's main area: " + ", ".join(
                        _display(NAMES[a]) for a in m.alternates))
                if st.button("Check live records (Scopus + NSF)", icon=":material/travel_explore:",
                             key=f"sc-{v.version}-{m.faculty_id}", disabled=BUSY):
                    live_records(m.faculty_id, cand)
            if interactive:
                k = f"{v.version}-{m.faculty_id}"
                x1, x2, x3, x4, _ = st.columns([1, 1, 1, 1.1, 1.1])
                if x1.button("Remove", key=f"rm-{k}", icon=":material/person_remove:",
                             width="stretch", disabled=BUSY):
                    run_build(f"Removed {_display(cand.name)}",
                              op_remove(sess.constraints, team, m.faculty_id, replace=False),
                              user_msg=f"(button) remove {_display(cand.name)}")
                    st.rerun()
                if x2.button("Replace", key=f"sw-{k}", icon=":material/swap_horiz:",
                             width="stretch", disabled=BUSY):
                    run_build(f"Replaced {_display(cand.name)}",
                              op_remove(sess.constraints, team, m.faculty_id, replace=True),
                              user_msg=f"(button) replace {_display(cand.name)}")
                    st.rerun()
                with x4.popover("Role", icon=":material/badge:", width="stretch", disabled=BUSY):
                    roles_ok = ["PI", "Co-PI", "Senior Personnel"] if cand.pi_eligible \
                        else ["Senior Personnel"]
                    new_role = st.radio("Set role", roles_ok, key=f"rr-{k}",
                                        index=roles_ok.index(m.role) if m.role in roles_ok else 0,
                                        disabled=BUSY)
                    if not cand.pi_eligible:
                        st.caption(f"A {cand.rank} appointment is not PI-eligible.")
                    if st.button("Apply role", key=f"ra-{k}",
                                 disabled=BUSY or new_role == m.role):
                        new_c, err = op_role(sess.constraints, team, m.faculty_id, new_role,
                                             index.authors)
                        if err:
                            st.error(err)
                        else:
                            run_build(f"Made {_display(cand.name)} {new_role}", new_c,
                                      user_msg=f"(button) make {_display(cand.name)} {new_role}")
                            st.rerun()
                locked = m.faculty_id in sess.constraints.locked
                if x3.button("Unlock" if locked else "Keep", key=f"lk-{k}",
                             icon=":material/lock_open:" if locked else ":material/lock:",
                             width="stretch", disabled=BUSY,
                             help="Let later versions replace this person" if locked else
                             "Keep this person in every future version"):
                    new_locked = set(sess.constraints.locked) ^ {m.faculty_id}
                    sess.constraints = sess.constraints.model_copy(
                        update={"locked": sorted(new_locked)})
                    save()
                    st.rerun()
    # Gaps are computed in CODE (requirement 19), not taken from the LLM's text.
    if team.uncovered_areas:
        st.warning("No College of Science evidence for: " + "; ".join(team.uncovered_areas)
                   + ". Consider a collaborator from another college or institution.",
                   icon=":material/report:")
    if team.team_gaps:
        st.warning("College of Science faculty could cover " + "; ".join(team.team_gaps)
                   + ", but no one on this team does. Increase the team size or swap a member.",
                   icon=":material/report:")
    for msg in team.messages:
        if msg.startswith("Gap"):   # already shown as the Gaps callout
            continue
        if not msg.startswith("Team size"):
            st.caption(msg)
    u = v.usage or {}
    st.caption(f"Built in {u.get('elapsed_s', 0):.0f}s · {u.get('model_calls', 0)} LLM call(s)"
               f" · {u.get('total_tokens', 0):,} tokens · ≈${u.get('est_cost_usd', 0):.4f}"
               + (f" · {ex.notes[0]}" if ex and ex.notes else ""))
    with st.expander("How this team was chosen", icon=":material/insights:"):
        p = team.objective_parts
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Objective J", f"{team.objective:.3f}")
        c2.metric("Coverage", f"{p.get('coverage', 0):.2f}")
        c3.metric("Strength × relevance", f"{p.get('strength', 0):.2f}")
        c4.metric("Cohesion", f"{p.get('cohesion', 0):.2f}")
        size_msg = next((x for x in team.messages if x.startswith("Team size")), "")
        st.caption(f"{size_msg.split(' (')[0] if size_msg else ''} · candidate pool "
                   f"{team.pool_size} · scoring config `{team.scoring_hash}` · template "
                   f"`{v.template_hash}` · areas from the {v.profile_source} profile")
        if team.best_cosines:
            st.dataframe({"expertise area": list(team.best_cosines),
                          "best evidence match (cosine)": [round(x, 2) for x in
                                                           team.best_cosines.values()],
                          "covered": ["yes" if a not in team.uncovered_areas else "gap"
                                      for a in team.best_cosines]},
                         hide_index=True, width="stretch")
        if ex and ex.verification_errors:
            st.markdown("The fact checker rejected an earlier draft for these reasons. "
                        "That draft was never shown:")
            for e in ex.verification_errors:
                st.markdown(f"- {e}")


# ---------------------------------------------------------------- conversation -----
by_version = {v.version: v for v in sess.versions}
AVATAR = {"user": ":material/person:", "assistant": ":material/diversity_3:"}
for msg in sess.messages:
    with st.chat_message(msg.role, avatar=AVATAR[msg.role]):
        if msg.kind == "team" and msg.version in by_version:
            v = by_version[msg.version]
            if v.version == latest.version:
                render_version(v, interactive=True)
            else:
                with st.expander(f"Version {v.version}: {v.reason} "
                                 f"({', '.join(_display(m.candidate.name) for m in v.team.members) or 'no team'})"):
                    render_version(v, interactive=False)
        else:
            st.markdown(msg.content)
            for w in msg.warnings:
                st.warning("Fact checker: " + w)

# The message being handled: shown now, answered at the end of this run.
if BUSY:
    with st.chat_message("user", avatar=AVATAR["user"]):
        st.markdown(pending)
    reply_box = st.chat_message("assistant", avatar=AVATAR["assistant"])
    waiting = reply_box.empty()
    waiting.caption("Reading your request…")

# ---------------------------------------------------------------- approval ---------
if latest.team.members:
    a1, a2 = st.columns([1.3, 3], vertical_alignment="center")
    if sess.approved_version == latest.version:
        a1.success(f"Version {latest.version} approved", icon=":material/verified:")
    elif a1.button("Approve this team", type="primary", icon=":material/verified:",
                   width="stretch", disabled=BUSY,
                   help="Records this team in data/approved_teams.jsonl. "
                   "Approved teams are never used as a scoring signal."):
        session_store.record_approval(sess, latest, opp)
        sess.messages.append(ChatMessage(role="assistant", kind="notice",
                                         content=f"Version {latest.version} approved and "
                                                 f"recorded."))
        save()
        st.rerun()
    a2.caption("Approval is the human checkpoint. Only approved teams are recorded, and the "
               "record never feeds back into scoring.")
    rec = team_record(latest.team, latest.explanation, opp=opp, version=latest.version)
    d1, d2, _ = st.columns([1, 1, 2.3])
    d1.download_button("Download team (JSON)", json.dumps(rec, indent=2),
                       file_name=f"team_{opp['id']}_v{latest.version}.json",
                       mime="application/json", icon=":material/download:", width="stretch",
                       disabled=BUSY)
    d2.download_button("Download team (CSV)", team_csv(rec),
                       file_name=f"team_{opp['id']}_v{latest.version}.csv", mime="text/csv",
                       icon=":material/table:", width="stretch", disabled=BUSY)

with st.sidebar:
    brand.side_title("This session")
    st.caption(f"{len(sess.versions)} version(s)")
    st.caption(f"Session id `{sess.session_id}`. Bookmark this page to come back to it.")

# ---------------------------------------------------------------- chat input -------
# One-click suggestions built from the CURRENT team (they go through the same router).
suggestions: list[str] = []
if latest.team.members:
    members = latest.team.members
    pi = next((m for m in members if m.role == "PI"), members[0])
    co = next((m for m in members if m.role == "Co-PI"), None)
    per_dept = Counter(m.candidate.dept_code for m in members)
    cons = sess.constraints
    cap = cons.max_per_department or pipe.cfg["team"].get("max_per_department") or 99
    # Offer only what can succeed. The pool holds the people who cover at least one area;
    # someone from it can join if their department is allowed and not already at the cap.
    # Next-best candidates come first, so the suggested department is a relevant one.
    dept_of = index.authors["dept_code"]
    spare = [f for f in [a for m in members for a in m.alternates] + latest.team.pool_ids
             if f in dept_of.index and f not in latest.team.member_ids and f not in cons.excluded
             and dept_of[f] not in cons.exclude_departments and per_dept[dept_of[f]] < cap
             and (not cons.include_departments or dept_of[f] in cons.include_departments)]
    other_dept = next((dept_of[f] for f in spare if dept_of[f] in DEPTS
                       and not per_dept[dept_of[f]] and dept_of[f] != "dean_of_science"), None)
    suggestions = [f"Why is {_display(pi.candidate.name)} the PI?",
                   f"Replace {_display(members[-1].candidate.name)}"]
    if co:
        suggestions.append(f"Make {_display(co.candidate.name)} the PI")
    if spare and len(members) < 8:
        suggestions.append(f"Team of {len(members) + 1}")
    if other_dept:
        suggestions.append(f"Add someone from {DEPTS[other_dept]}")
    with st.expander("What can I ask?", icon=":material/help:"):
        last, nm = _display(members[-1].candidate.name), _display(pi.candidate.name)
        st.markdown(
            "**Change the team.** Each request makes a new version, and the hard rules "
            "still apply.\n"
            f"- Remove or replace someone: `Remove {last}`, `Replace the second co-PI`, "
            f"`Swap {last} for someone in Chemistry`\n"
            "- Add people: `Add one more person`, `Add someone from Physics`, "
            "`Add someone with NSF experience`, or a named Virginia Tech faculty member\n"
            "- Size and departments: `Team of 4`, `Only Physics and Mathematics`, "
            "`Exclude Psychology`, `At most 2 per department`\n"
            + (f"- Roles: `Make {_display(co.candidate.name)} the PI`\n" if co else "")
            + "- Expertise: `Add expertise in machine learning`\n"
            "- `Start over` clears every change\n\n"
            f"**Ask about the team.** `Why is {nm} the PI?`, `What evidence supports {last}?`\n\n"
            "You can name people or refer to them by role: “the PI”, “the second co-PI”, "
            "“the last member”.\n\n"
            "**Not supported.** Searching for people outside the team, requests that need "
            "several steps (“someone who has co-authored with both co-PIs”) and writing the "
            "proposal itself.")
if suggestions:
    # Read at the top of the run (PILL_KEY), so the widget's own return value is unused.
    st.pills("Try", suggestions, key=PILL_KEY, label_visibility="collapsed", disabled=BUSY)
with st.container(key="chatbar"):          # kept at the bottom of the screen by brand.py
    st.chat_input("Working on your request…" if BUSY else "Refine the team or ask a question…",
                  key=CHAT_KEY, disabled=BUSY)
brand.footer()

# Nothing on this page scrolls by itself any more, so each event gets ONE deliberate scroll,
# skipped if the user has started scrolling:
#   arrival        -> the top;
#   send / answer  -> the newest message, one short smooth scroll (instant if the user prefers
#                     reduced motion);
#   new team       -> the new version's header, instantly: the content has just been replaced,
#                     so an instant reposition reads as one cut, and the cards fade in from there.
# RUN makes every emitted script unique: an identical st.html element is reused, not re-run.
SCROLL_JS = """<script>(() => {
  const run = 'RUN';
  const main = document.querySelector('section.stMain');
  if (!main) return;
  let moved = false;
  for (const ev of ['wheel', 'touchstart', 'keydown'])
    main.addEventListener(ev, () => { moved = true; }, {once: true, passive: true});
  const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const go = (again) => {          // `again`: a re-check after late layout; instant moves only
    if (moved) return;
    if (run.startsWith('top')) { main.scrollTo({top: 0}); return; }
    const all = main.querySelectorAll('[data-testid="stChatMessage"]');
    const last = all[all.length - 1];
    if (!last) return;
    if (last.querySelector('[class*="st-key-glance-"]'))
      last.scrollIntoView({block: 'start', behavior: 'auto'});
    else if (!again) last.scrollIntoView({block: 'end', behavior: calm ? 'auto' : 'smooth'});
  };
  requestAnimationFrame(() => { go(false); setTimeout(() => go(true), 150); });
})();</script>"""
_run = f"{len(sess.messages)}-{len(sess.versions)}-{int(BUSY)}"
if BUSY or st.session_state.pop("_gt_scroll_reply", False):
    st.html(SCROLL_JS.replace("RUN", f"reply-{_run}"), unsafe_allow_javascript=True)
elif st.session_state.pop("_gt_scroll_top", False):
    st.html(SCROLL_JS.replace("RUN", f"top-{_run}"), unsafe_allow_javascript=True)


def handle_message(prompt: str) -> None:
    """Route one chat message and act on it. Runs inside the pending reply bubble."""
    team = latest.team
    budget = Budget(max_calls=4, max_tokens=80_000)
    with st.spinner("Reading your request…"):
        act = route(prompt, sess.constraints, team, index.authors, DEPTS, llm, budget=budget)
    if act.kind == "rebuild":
        run_build(act.summary + (f" (note: {'; '.join(act.notes)})" if act.notes else ""),
                  act.constraints, user_msg=prompt)
    elif act.kind == "answer":
        sess.messages.append(ChatMessage(role="user", content=prompt))
        with st.spinner("Answering from the team's evidence…"):
            text = analyze_mod.solicitation_text(opp, detail)
            answer, warnings = answer_question(llm, act.question, team, latest.explanation,
                                               text, index.authors, budget=budget)
        links = {e.id: (f"https://doi.org/{e.doi}" if e.doi else e.link) for e in team.evidence}
        sess.messages.append(ChatMessage(role="assistant", kind="answer",
                                         content=link_citations(answer, links),
                                         warnings=warnings))
        save()
    else:
        sess.messages.append(ChatMessage(role="user", content=prompt))
        sess.messages.append(ChatMessage(role="assistant", kind="notice", content=act.summary))
        save()


if BUSY:
    # Clear the pending message first, so a failure can't make it run again on every rerun.
    st.session_state.pop(PENDING_KEY, None)
    waiting.empty()
    with reply_box:
        handle_message(pending)
    # The run that shows the reply scrolls to it (a fast, cached reply can rerun before the
    # scroll requested above ever reaches the browser).
    st.session_state["_gt_scroll_reply"] = True
    st.rerun()
