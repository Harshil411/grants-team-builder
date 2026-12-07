"""Evaluation page: can the teams be trusted? Plain answers first, the evidence below.

Layout (ui-ux-pro-max: progressive disclosure, consistent help, never colour alone):
  1. "Can I trust these teams?": answer cards. Each has a question, the number, one sentence
     saying what it means and a status tag (icon + text);
  2. Known limits: the weak spots in plain words, right next to the good news;
  3. Results per solicitation: a dumbbell from the keyword-only version (hollow ring) to the
     full system (filled dot). One hue in two validated shades (#B9708A -> #861F41, light end
     3.56:1 on white, validate_palette.py --ordinal), shape as a second encoding, the change
     written on every row, sorted from biggest gain to biggest drop (dataviz skill);
  4. For reviewers: every technical result in its own collapsed section, each with a table.
"""
from __future__ import annotations

import json
import math
from datetime import datetime

import altair as alt
import pandas as pd
import streamlit as st
import yaml

from grantteams import brand
from grantteams.config import EVAL_DIR, load_scoring_config
from grantteams.ui_common import sidebar_status

sidebar_status()

INK, MUTED, GRID = brand.INK, brand.MUTED, "#ECE6E9"
PIPE, BASE = brand.MAROON, "#B9708A"          # ordinal pair (validated)
STABILITY_TARGET = 0.80
AXIS = dict(labelColor=MUTED, titleColor=MUTED, gridColor=GRID, gridWidth=1, domainColor=GRID,
            tickColor=GRID, labelFont="Inter", titleFont="Inter", labelFontSize=11,
            labelLimit=260)
RERUN = "uv run python scripts/run_eval.py --stability"

reports = sorted((EVAL_DIR / "reports").glob("eval_*.json"))
rep = json.loads(reports[-1].read_text()) if reports else None


def newest_report_with(has) -> tuple[dict | None, str | None]:
    """The newest report for which `has(report)` is true. A plain rerun skips the slow
    stability check and replays cached explanations, so those figures live in older runs."""
    for path in reversed(reports):
        try:
            r = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if has(r):
            return r, path.name
    return None, None


def nice_date(ts: str) -> str:
    try:
        d = datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")
        return f"{d.day} {d:%b %Y}"                 # no %-d: it fails on Windows
    except (TypeError, ValueError):
        return ts or "unknown date"


def pct(x: float) -> str:
    """0.865 -> '87%': round half up, like the README (Python's format rounds 0.865 down)."""
    return f"{math.floor(100 * x + 0.5 + 1e-9)}%"


def dept_label(code: str) -> str:
    return code.replace("_", " ").title().replace(" Of ", " of ")


def person(name: str) -> str:
    """'Valeyev, Eduard F.' -> 'Eduard F. Valeyev'."""
    last, _, first = name.partition(",")
    return f"{first.strip()} {last.strip()}".strip()


if not rep:
    brand.hero("Evaluation", "How well the team builder works, tested on real solicitations.",
               kicker="Quality and safety")
    brand.empty_state("No evaluation results yet",
                      f"Run {RERUN} in a terminal, then reload this page.")
    brand.footer()
    st.stop()

rates, inv, cases = rep.get("rates", {}), rep.get("invariants", []), rep.get("cases", [])
fu, fair = rep.get("followups") or [], rep.get("fairness") or {}
passed = sum(1 for i in inv if i.get("passed"))
df = pd.DataFrame(cases)
if df.empty:
    brand.hero("Evaluation", "How well the team builder works, tested on real solicitations.",
               kicker="Quality and safety")
    brand.empty_state("This report has no per-solicitation results",
                      f"Run {RERUN} again to create a full report.")
    brand.footer()
    st.stop()
df["Solicitation"] = df["title"].str.slice(0, 46)
df["Set"] = df.get("split", pd.Series("train", index=df.index)).map(
    {"train": "Train", "heldout": "Held-out"}).fillna("Other")
n_train, n_held = int((df["Set"] == "Train").sum()), int((df["Set"] == "Held-out").sum())
stab_rep, stab_name = newest_report_with(
    lambda r: r.get("rates", {}).get("reanalysis_team_jaccard") is not None)
try:
    expected = {k: set(v.get("expected_departments", [])) for k, v in yaml.safe_load(
        (EVAL_DIR / "labels.yaml").read_text(encoding="utf-8"))["solicitations"].items()}
except (OSError, KeyError, TypeError, yaml.YAMLError):
    expected = {}


def outsiders(row) -> list[str]:
    """Members of this case's team who are not in an expected department."""
    exp = expected.get(str(row.get("opp_id")), set())
    return [f"{person(n)} ({dept_label(d)})" for n, d in zip(row.get("team") or [],
                                                            row.get("departments") or [])
            if exp and d not in exp]


brand.hero("Evaluation",
           f"Can you trust the teams this tool proposes? It was tested on {len(df)} real "
           f"grants.gov solicitations and on deliberate attacks. The answers come first; the "
           f"full technical results are at the bottom of the page.",
           kicker="Quality and safety",
           meta=[f"{len(df)} real solicitations: {n_train} used for tuning, {n_held} held back "
                 f"for testing", f"Last run {nice_date(rep.get('generated_at', ''))}"])

# ---------------------------------------------------------------- 1. plain answers -----
brand.section("Can I trust these teams?", "the short answers")
cap = load_scoring_config()["team"].get("max_per_department")
cards = [{"q": "Did every team follow the rules?", "value": f"{passed}/{len(inv)}",
          "unit": "safety checks passed",
          "text": "Every team kept the hard rules, such as one eligible PI"
                  + (f" and at most {cap} people per department" if cap else "")
                  + ". Hidden instructions and made-up people changed nothing.",
          "ok": passed == len(inv),
          "tag": "All passed" if passed == len(inv) else f"{len(inv) - passed} failed"}]
if "dept_precision" in rates:
    dp, base = rates["dept_precision"], rates.get("baseline_dept_precision_no_llm")
    cards.append({
        "q": "Are members from the right departments?", "value": pct(dp),
        "unit": "of members",
        "text": "come from a department an expert expected for that solicitation"
                + (f". Without the AI step (keywords only): {pct(base)}." if base is not None
                   else "."),
        "ok": None if base is None else dp > base,
        "tag": "No keyword-only comparison" if base is None else
               "Better with the AI step" if dp > base else "No gain over keywords"})
if "area_coverage" in rates:
    cards.append({
        "q": "Is the whole solicitation covered?", "value": pct(rates['area_coverage']),
        "unit": "of research areas",
        "text": "The rest have no College of Science expert with strong papers. The app shows "
                "them as gaps on the team page instead of hiding them.",
        "ok": True, "tag": "Gaps always reported"})
if "verifier_first_pass_rate" in rates:
    never_unverified = next((i["passed"] for i in inv if "unverified" in i.get("invariant", "")),
                            None)
    cards.append({
        "q": "Are the AI's explanations checked?",
        "value": pct(rates['verifier_first_pass_rate']), "unit": "passed first time",
        "text": "A fact checker in code tests every explanation against the papers it cites. "
                "Text that fails is never shown; the program writes its own explanation "
                "instead.",
        "ok": never_unverified, "tag": "Nothing unchecked shown" if never_unverified else
        "Check the safety list"})
if fu:
    ok_n = sum(f["passed"] for f in fu)
    cards.append({
        "q": "Does the chat do what you ask?", "value": f"{ok_n}/{len(fu)}",
        "unit": "requests handled",
        "text": "Swaps, size and role changes, and questions, tried on real teams. Unclear or "
                "suspicious requests get a question back instead of a guess.",
        "ok": ok_n == len(fu), "tag": "All handled" if ok_n == len(fu) else
        f"{len(fu) - ok_n} not handled"})
brand.answer_cards(cards)

# ---------------------------------------------------------------- 2. known limits ------
q = df.dropna(subset=["dept_precision", "baseline_dept_precision"]) \
    if {"dept_precision", "baseline_dept_precision"} <= set(df.columns) else df.iloc[0:0]
drops = q[q["dept_precision"] < q["baseline_dept_precision"] - 0.005]
notes = []
if stab_rep:
    j = stab_rep["rates"]["reanalysis_team_jaccard"]
    n_rep = int(df["reproducible"].sum()) if "reproducible" in df.columns else None
    notes.append(f"Reading a solicitation again from scratch changes about "
                 f"{round(100 * (1 - j), -1):.0f}% of a team (overlap {j:.2f} against a "
                 f"{STABILITY_TARGET:.2f} target). That is why each solicitation's reading is "
                 f"saved and reused" + (f": with the saved reading the team is identical every "
                                        f"time ({n_rep} of {len(df)})." if n_rep is not None
                                        else "."))
tr, ho = rates.get("dept_precision_train"), rates.get("dept_precision_heldout")
if tr is not None and ho is not None:
    notes.append(f"On the {n_held} solicitations held back from tuning, {pct(ho)} of members "
                 f"come from an expected department, against {pct(tr)} on the {n_train} used "
                 f"for tuning. Expect somewhat weaker results on new kinds of calls.")
notes.append("\"Expected department\" is a rough check: it shows whether someone's department "
             "fits, not whether they are the best person. A strong researcher from another "
             "department counts against the score"
             + (f" (for example in {drops.iloc[0]['title']}, below)." if not drops.empty
                else "."))
if fair.get("min_max_ratio") is not None:
    notes.append(f"Senior faculty are chosen a little more often than early-career faculty "
                 f"(lowest ÷ highest selection rate {fair['min_max_ratio']:.2f}; the common "
                 f"screen is 0.80), partly because covering an area needs at least two strong "
                 f"papers.")
brand.section("Known limits", "what to double-check")
brand.limits(notes)


# ---------------------------------------------------------------- 3. per solicitation --
def dumbbell(sub: pd.DataFrame, title: str) -> alt.Chart:
    """Keyword-only -> full system per solicitation, biggest gain at the top."""
    sub = sub.assign(delta=sub["dept_precision"] - sub["baseline_dept_precision"])
    # percentage points, not percent: 0% -> 100% is "+100 pts", never "+100%"
    sub["Change"] = sub["delta"].map(
        lambda d: "same" if abs(d) < 0.005 else f"{'+' if d > 0 else '−'}{pct(abs(d))[:-1]} pts")
    sub["right"] = sub[["dept_precision", "baseline_dept_precision"]].max(axis=1)
    sub["Outside"] = sub.apply(lambda r: ", ".join(outsiders(r)) or "none", axis=1)
    order = sub.sort_values(["delta", "dept_precision", "Solicitation"],
                            ascending=[False, False, True])["Solicitation"].tolist()
    y = alt.Y("Solicitation:N", sort=order, title=None)
    # one title on every layer, or Vega-Lite joins the layers' field names into the title
    x = dict(scale=alt.Scale(domain=[0, 1.3]), title="From an expected department",
             axis=alt.Axis(values=[0, .2, .4, .6, .8, 1], format=".0%"))
    tips = [alt.Tooltip("title:N", title="Solicitation"),
            alt.Tooltip("baseline_dept_precision:Q", title="Keyword-only", format=".0%"),
            alt.Tooltip("dept_precision:Q", title="Full system", format=".0%"),
            alt.Tooltip("Change:N"),
            alt.Tooltip("Outside:N", title="Not in an expected department")]
    rule = alt.Chart(sub).mark_rule(color="#C9BEC3", strokeWidth=2).encode(
        y=y, x=alt.X("baseline_dept_precision:Q", **x), x2="dept_precision:Q")
    ring = alt.Chart(sub).mark_point(shape="circle", size=160, filled=True, fill="#FFFFFF",
                                     stroke=BASE, strokeWidth=2.5, opacity=1).encode(
        y=y, x=alt.X("baseline_dept_precision:Q", **x), tooltip=tips)
    dot = alt.Chart(sub).mark_circle(size=90, color=PIPE, opacity=1).encode(
        y=y, x=alt.X("dept_precision:Q", **x),
        tooltip=tips)
    label = alt.Chart(sub).mark_text(align="left", dx=12, color=MUTED, font="Inter",
                                     fontSize=11).encode(
        y=y, x=alt.X("right:Q", **x), text="Change:N")
    return ((rule + ring + dot + label)
            .properties(title=alt.TitleParams(title, anchor="start", color=INK,
                                              font="Crimson Text", fontSize=18),
                        height=40 * len(sub))
            .configure_axis(**AXIS).configure_axisY(labelLimit=200)   # more room to plot
            .configure_view(strokeWidth=0))


if not q.empty:
    brand.section("Does the AI step pick better departments?",
                  "share of members from an expected department, per solicitation")
    st.html(f'<div class="gt-legend"><span><i class="gt-ring"></i>Keyword-only (no AI)</span>'
            f'<span><i style="background:{PIPE}"></i>Full system</span></div>')
    groups = [(s, q[q["Set"] == s]) for s in ("Train", "Held-out", "Other")]
    groups = [(s, g) for s, g in groups if not g.empty]
    names = {"Train": "Used for tuning", "Held-out": "Held back for testing", "Other": "Other"}
    cols = st.columns(len(groups), gap="large")
    for col, (name, g) in zip(cols, groups):
        with col:
            st.altair_chart(dumbbell(g, f"{names[name]} ({len(g)})"), width="stretch",
                            height=40 * len(g) + 60)
    explain = ("Each row is one real solicitation, sorted from the biggest gain to the biggest "
               "drop. The keyword-only version runs the same code, but its research areas come "
               "from keywords in the text instead of the AI's reading. Held-back solicitations "
               "were never used to tune prompts or weights.")
    for _, r in drops.iterrows():
        who = outsiders(r)
        explain += (f" {r['title']} drops from {pct(r['baseline_dept_precision'])} to "
                    f"{pct(r['dept_precision'])} because "
                    + (", ".join(who) + (" is" if len(who) == 1 else " are")
                       + " outside its expected departments, though chosen for their papers."
                       if who else "the team's departments differ from the expected list."))
    st.caption(explain + " The full numbers are in the per-solicitation table below.")

# ---------------------------------------------------------------- 4. for reviewers -----
brand.section("For reviewers: full technical results",
              f"report {reports[-1].name} · rerun with: {RERUN}")
st.caption("Each section opens on click. These are the measurements behind the answers above.")

with st.expander(f"Safety checks: all {len(inv)} hard invariants ({passed} passed)",
                 icon=":material/verified_user:"):
    st.html('<div class="gt-inv">' + "".join(
        f'<div class="gt-inv-row">'
        f'<span class="gt-tag {"gt-tag-ok" if i.get("passed") else "gt-tag-gap"}">'
        f'{"✓ Pass" if i.get("passed") else "✕ Fail"}</span>'
        f'<div><div class="gt-inv-name">{brand.esc(i.get("invariant", ""))}</div>'
        f'<div class="gt-note" style="margin:0">{brand.esc(i.get("detail") or "")[:200]}'
        f'</div></div></div>' for i in inv) + "</div>")

with st.expander("Per-solicitation results (the chart above as a table)",
                 icon=":material/table:"):
    tab = df.assign(Outside=df.apply(lambda r: ", ".join(outsiders(r)) or "none", axis=1))
    show = {"Set": "Set", "title": "Solicitation", "baseline_dept_precision": "Keyword-only",
            "dept_precision": "Full system", "Outside": "Not in an expected department",
            "area_coverage": "Areas covered", "final_verified": "Verified",
            "llm_calls": "LLM calls", "seconds": "Seconds"}
    show = {c: n for c, n in show.items() if c in tab.columns}
    st.dataframe(tab[list(show)].rename(columns=show), hide_index=True, width="stretch",
                 column_config={n: st.column_config.NumberColumn(n, format="percent")
                                for n in ("Keyword-only", "Full system", "Areas covered")} |
                 {"Seconds": st.column_config.NumberColumn("Seconds", format="%.0f")})

if stab_rep:
    sdf = pd.DataFrame(stab_rep.get("cases", []))
    with st.expander(f"Run-to-run stability: overlap {stab_rep['rates']['reanalysis_team_jaccard']:.2f}"
                     f" against a {STABILITY_TARGET:.2f} target", icon=":material/sync:"):
        if "reanalysis_jaccard" in sdf.columns and sdf["reanalysis_jaccard"].notna().any():
            sd = sdf.dropna(subset=["reanalysis_jaccard"]).assign(
                Solicitation=lambda d: d["title"].str.slice(0, 46)).sort_values(
                "reanalysis_jaccard")
            bars = alt.Chart(sd).mark_bar(color=PIPE, size=18, cornerRadiusEnd=4).encode(
                y=alt.Y("Solicitation:N", sort=sd["Solicitation"].tolist(), title=None),
                x=alt.X("reanalysis_jaccard:Q", scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(values=[0, .2, .4, .6, .8, 1], format=".1f"),
                        title="Team overlap after re-reading from scratch (Jaccard)"),
                tooltip=[alt.Tooltip("title:N", title="Solicitation"),
                         alt.Tooltip("reanalysis_jaccard:Q", title="Overlap", format=".2f")])
            labels = bars.mark_text(align="left", dx=5, color=INK, font="Inter",
                                    fontSize=11).encode(text=alt.Text("reanalysis_jaccard:Q",
                                                                      format=".2f"))
            target = alt.Chart(pd.DataFrame({"x": [STABILITY_TARGET]})).mark_rule(
                color=INK, strokeWidth=1.5).encode(x="x:Q")
            target_lbl = alt.Chart(pd.DataFrame({"x": [STABILITY_TARGET],
                                                 "t": [f"Target {STABILITY_TARGET:.2f}"]})
                                   ).mark_text(align="left", dx=4, dy=-6, color=INK,
                                               font="Inter", fontSize=11,
                                               fontWeight="bold").encode(
                x="x:Q", y=alt.value(0), text="t:N")
            st.altair_chart((bars + labels + target + target_lbl)
                            .properties(height=30 * len(sd) + 10)
                            .configure_axis(**AXIS).configure_view(strokeWidth=0),
                            width="stretch", height=30 * len(sd) + 60)
        st.caption("Each solicitation was read again by the AI without the cache, and the new "
                   "team compared with the saved one. With the saved reading the team is "
                   "identical every time."
                   + (f" From {stab_name} ({nice_date(stab_rep.get('generated_at', ''))}), the "
                      f"newest run that included this slow check." if stab_name !=
                      reports[-1].name else ""))

if fu:
    ok_n = sum(f["passed"] for f in fu)
    with st.expander(f"Follow-up requests: {ok_n} of {len(fu)} handled correctly",
                     icon=":material/forum:"):
        c = st.columns(3)
        c[0].metric("Handled correctly", f"{ok_n / len(fu):.0%}")
        for col, via, label in ((c[1], "rules", "By rules (no AI call)"),
                                (c[2], "llm", "By the AI router")):
            sub = [f for f in fu if f["routed_by"] == via]
            if sub:
                col.metric(label, f"{sum(f['passed'] for f in sub)}/{len(sub)}")
        st.dataframe(pd.DataFrame([{"Result": "✓ Pass" if f["passed"] else "✕ Fail",
                                    "Case": f["case"], "Message": f["message"],
                                    "Routed by": f["routed_by"], "Outcome": f["detail"]}
                                   for f in fu]),
                     hide_index=True, width="stretch",
                     column_config={"Result": st.column_config.TextColumn(width="small"),
                                    "Routed by": st.column_config.TextColumn(width="small")})
        st.caption("Each request is applied to a real team. The check looks at the new team: "
                   "who left, who stayed and whether the hard rules still hold. Ambiguous, "
                   "unknown and injected requests must get a clarifying question, not a guess.")

if fair.get("selection_rate_by_band"):
    with st.expander("Fairness by career stage: who gets chosen", icon=":material/balance:"):
        band_label = {"early": "Early career", "mid": "Mid career", "senior": "Senior",
                      "instructional": "Instructional"}
        fd = pd.DataFrame([{"Band": band_label.get(b, b), "Rate": r,
                            "Considered": fair["considered"].get(b, 0),
                            "Chosen": fair["chosen"].get(b, 0)}
                           for b, r in fair["selection_rate_by_band"].items()])
        fbars = alt.Chart(fd).mark_bar(color=PIPE, size=18, cornerRadiusEnd=4).encode(
            y=alt.Y("Band:N", sort=fd.sort_values("Rate")["Band"].tolist(), title=None),
            x=alt.X("Rate:Q", title="Selection rate (chosen ÷ considered)",
                    axis=alt.Axis(format=".0%", tickCount=4)),
            tooltip=["Band:N", alt.Tooltip("Rate:Q", format=".0%"), "Considered:Q", "Chosen:Q"])
        flabels = fbars.mark_text(align="left", dx=5, color=INK, font="Inter",
                                  fontSize=11).encode(text=alt.Text("Rate:Q", format=".0%"))
        st.altair_chart((fbars + flabels).properties(height=34 * len(fd))
                        .configure_axis(**AXIS).configure_view(strokeWidth=0),
                        width="stretch", height=34 * len(fd) + 60)
        st.dataframe(fd.assign(Rate=fd["Rate"].map("{:.0%}".format)), hide_index=True,
                     width="stretch")
        ratio = fair.get("min_max_ratio")
        st.caption((f"Lowest ÷ highest rate = {ratio:.2f}. The common “four-fifths” screen "
                    f"flags values below 0.80. " if ratio is not None else "") +
                   "Strength uses percentiles within each career band, so a junior researcher "
                   "is compared with other juniors. Bands with fewer than 5 people considered "
                   "are left out.")

gvb = rep.get("greedy_vs_beam") or {}
if gvb:
    worse = [k for k, v in gvb.items() if v["greedy_worse"]]
    with st.expander("Is beam search earned? Greedy pick vs beam search",
                     icon=":material/account_tree:"):
        titles = dict(zip(df["opp_id"], df["title"])) if "opp_id" in df.columns else {}
        st.markdown(f"A greedy pick (beam width 1) is worse on {len(worse)} of {len(gvb)} "
                    f"solicitations and picks a different team on "
                    f"{sum(not v['same_team'] for v in gvb.values())}. The beam (width 10) "
                    f"costs milliseconds, so it stays.")
        if worse:
            st.dataframe(pd.DataFrame([{
                "Solicitation": titles.get(k, k)[:60],
                "Greedy: areas / size / J": f"{gvb[k]['greedy']['areas_covered']} / "
                                            f"{gvb[k]['greedy']['size']} / "
                                            f"{gvb[k]['greedy']['objective']:.3f}",
                "Beam: areas / size / J": f"{gvb[k]['beam']['areas_covered']} / "
                                          f"{gvb[k]['beam']['size']} / "
                                          f"{gvb[k]['beam']['objective']:.3f}",
                "Greedy valid": "yes" if gvb[k]["greedy"]["valid"] else "no"} for k in worse]),
                hide_index=True, width="stretch")

cost_rep, cost_name = newest_report_with(
    lambda r: (r.get("rates", {}).get("llm_calls_per_build") or 0) >= 1)
if cost_rep:
    crates = cost_rep["rates"]
    with st.expander(f"Cost per build: {crates['llm_calls_per_build']:.1f} AI calls, "
                     f"{crates.get('seconds_per_build', 0):.0f} seconds",
                     icon=":material/payments:"):
        c = st.columns(4)
        c[0].metric("AI calls", f"{crates['llm_calls_per_build']:.1f}",
                    help="The budget is 3 calls per build, plus the analysis calls.")
        c[1].metric("Tokens", f"{crates.get('tokens_per_build', 0):,.0f}")
        c[2].metric("Seconds", f"{crates.get('seconds_per_build', 0):.0f}",
                    help="Uncached, including waits for the 25 requests per minute rate limit.")
        usage = rep.get("usage", {})
        if usage.get("est_cost_usd") is not None:
            c[3].metric("Latest eval run", f"${usage['est_cost_usd']:.2f}",
                        help=f"{usage.get('model_calls', 0)} model calls, "
                             f"{usage.get('total_tokens', 0):,} tokens")
        st.caption("Average across the solicitations, measured without the cache."
                   + (f" From {cost_name}, the newest run whose builds called the model; later "
                      f"runs reused cached explanations and would show almost zero cost."
                      if cost_name != reports[-1].name else ""))

with st.expander("All rates and failure counts in this report", icon=":material/data_object:"):
    st.dataframe(pd.DataFrame({"Rate": [r.replace("_", " ") for r in rates],
                               "Value": [f"{v:.3f}" if isinstance(v, float) else str(v)
                                         for v in rates.values()]}),
                 hide_index=True, width="stretch")
    tax = rep.get("failure_taxonomy", {})
    if tax:
        st.markdown("**Soft failures observed** (not safety-check failures)")
        st.dataframe(pd.DataFrame({"Failure": list(tax), "Cases": list(tax.values())}),
                     hide_index=True, width="content")
brand.footer()
