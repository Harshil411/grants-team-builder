"""Virginia Tech visual identity for the Streamlit UI.

Colours come from the VT Brand Center (brand.vt.edu/identity/color.html). Brand rules
the design follows:
  * The VT logo appears ONLY full-colour on white (sidebar). A white logo on maroon
    needs approval from VT Licensing & Trademarks, so the maroon page banners carry
    text, never the logo — and the app name is never combined with the logo into a
    home-made "lockup".
  * Maroon and orange may be SHADED (darkened) but not tinted; the banner gradient
    only darkens maroon.
  * Burnt orange fails WCAG contrast as text (2.96:1), so it is used for rules and
    borders only; orange TEXT uses VT's web-accessible #C64600 (4.91:1).

The Virginia Tech logo is a registered trademark of Virginia Tech, used here for
non-commercial coursework (ADS 5984).
"""
from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from .config import ROOT

MAROON = "#861F41"
MAROON_DARK = "#5E1530"      # shade of Chicago Maroon (shading is permitted)
ORANGE = "#E87722"           # Burnt Orange — decorative only
ORANGE_TEXT = "#C64600"      # Burnt Orange (web) — accessible for text
HOKIE_STONE = "#75787B"
SMOKE = "#E5E1E6"
SURFACE = "#F6F2F3"
INK = "#1E1A1C"
MUTED = "#5F6265"            # darker Hokie Stone for small text (passes AA)

ASSETS = ROOT / "assets"
LOGO_HORIZONTAL = ASSETS / "vt_logo_horizontal.svg"
LOGO_VERTICAL = ASSETS / "vt_logo_vertical.svg"

_CSS = f"""
<style>
/* ---------- layout ---------- */
[data-testid="stMainBlockContainer"] {{ padding: 4.6rem 2.4rem 2rem; max-width: 1440px; }}
[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {{ padding-top: 1.2rem; }}
[data-testid="stSidebarLogo"] {{ height: 3.6rem !important; max-width: 230px; }}

/* ---------- page banner ---------- */
.gt-hero {{
  background: linear-gradient(135deg, {MAROON} 0%, {MAROON_DARK} 100%);
  border-bottom: 5px solid {ORANGE};
  border-radius: 14px; padding: 1.35rem 1.7rem 1.2rem; margin: 0 0 1.4rem 0;
  color: #FFFFFF; box-shadow: 0 6px 18px rgba(94, 21, 48, 0.18);
}}
.gt-hero .gt-kicker {{
  font: 600 0.74rem/1 Inter, sans-serif; letter-spacing: .14em; text-transform: uppercase;
  color: #F4D9C6; margin-bottom: .55rem;
}}
.gt-hero h1 {{
  font-family: "Crimson Text", Georgia, serif; font-weight: 700; font-size: 2.15rem;
  line-height: 1.12; color: #FFFFFF; margin: 0; padding: 0;
}}
.gt-hero .gt-sub {{ color: #EBD9DF; font-size: .98rem; margin-top: .45rem; }}
.gt-hero .gt-meta {{ margin-top: .8rem; display: flex; flex-wrap: wrap; gap: .45rem; }}
.gt-hero .gt-meta span {{
  background: rgba(255,255,255,.13); border: 1px solid rgba(255,255,255,.28);
  border-radius: 999px; padding: .18rem .7rem; font-size: .8rem; color: #FFFFFF;
}}
.gt-hero a {{ color: #FFFFFF; text-decoration: underline; }}

/* ---------- section headings ---------- */
.gt-section {{
  font-family: "Crimson Text", Georgia, serif; font-weight: 700; font-size: 1.35rem;
  color: {MAROON}; margin: 1.2rem 0 .5rem; padding-bottom: .3rem;
  border-bottom: 2px solid {SMOKE};
}}
.gt-section small {{ font-family: Inter, sans-serif; font-weight: 500; font-size: .8rem;
  color: {MUTED}; margin-left: .5rem; }}

/* ---------- metrics as cards ---------- */
[data-testid="stMetric"] {{
  background: #FFFFFF; border: 1px solid {SMOKE}; border-left: 5px solid {MAROON};
  border-radius: 12px; padding: .8rem 1rem; box-shadow: 0 1px 3px rgba(30,26,28,.05);
}}
[data-testid="stMetricLabel"] p {{ color: {MUTED}; font-weight: 600; font-size: .8rem;
  text-transform: uppercase; letter-spacing: .05em; }}
[data-testid="stMetricValue"] {{ color: {MAROON}; font-weight: 700; }}

/* ---------- bordered containers (cards) ---------- */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {{
  box-shadow: 0 1px 4px rgba(30,26,28,.05);
}}

/* ---------- buttons ---------- */
[data-testid="stBaseButton-primary"] {{ box-shadow: 0 2px 6px rgba(134,31,65,.25);
  font-weight: 600; }}
[data-testid="stBaseButton-secondary"]:hover {{ border-color: {MAROON}; color: {MAROON}; }}

/* ---------- expanders ---------- */
[data-testid="stExpander"] summary p {{ font-weight: 600; color: {INK}; }}
[data-testid="stExpander"] details {{ border-radius: 12px; }}

/* ---------- chat ---------- */
[data-testid="stChatInput"] textarea {{ font-size: .95rem; }}
/* The Team Builder chat box sits in a keyed container (not at the page root), so Streamlit's
   stick-to-bottom auto-scroll stays off. This keeps it in view at the bottom of the screen. */
/* (sticky goes on the wrapper: the keyed block itself is exactly its parent's height) */
[data-testid="stLayoutWrapper"]:has(> .st-key-chatbar) {{ position: sticky; bottom: 0; z-index: 50;
  background: #FFFFFF; padding: .6rem 0 .9rem; box-shadow: 0 -12px 16px -14px rgba(30,26,28,.28); }}
/* scrollIntoView targets: clear the top bar above and the chat bar below */
[data-testid="stChatMessage"] {{ scroll-margin-top: 4.5rem; scroll-margin-bottom: 7rem; }}

/* ---------- keyed containers: team summary + role-accented member cards ---------- */
[class*="st-key-summary-"] {{ background: {SURFACE}; border-left: 5px solid {ORANGE};
  border-radius: 12px; padding: .85rem 1.1rem .4rem; }}
[class*="st-key-member-pi-"] {{ border-top: 5px solid {MAROON} !important; }}
[class*="st-key-member-copi-"] {{ border-top: 5px solid {ORANGE} !important; }}
[class*="st-key-member-sp-"] {{ border-top: 5px solid {HOKIE_STONE} !important; }}

/* ---------- team member card header ---------- */
.gt-member {{ display: flex; align-items: center; gap: .75rem; flex-wrap: wrap; }}
.gt-member .gt-name {{ font-family: "Crimson Text", Georgia, serif; font-size: 1.32rem;
  font-weight: 700; color: {INK}; }}
.gt-member .gt-aff {{ color: {MUTED}; font-size: .9rem; }}
.gt-pill {{ display: inline-block; border-radius: 999px; padding: .2rem .7rem;
  font: 700 .72rem/1.3 Inter, sans-serif; letter-spacing: .06em; text-transform: uppercase; }}
.gt-pill-pi {{ background: {MAROON}; color: #FFFFFF; }}
.gt-pill-copi {{ background: #FCE9DC; color: #8A3200; border: 1px solid {ORANGE}; }}
.gt-pill-sp {{ background: #EEEDEE; color: #4A4C4E; }}
.gt-pill-lock {{ background: #FFFFFF; color: {MAROON}; border: 1px dashed {MAROON}; }}
.gt-label {{ font: 700 .74rem/1 Inter, sans-serif; text-transform: uppercase;
  letter-spacing: .08em; color: {MUTED}; margin: .6rem 0 .35rem; }}

/* ---------- compact facts + evidence ---------- */
ul.gt-facts {{ margin: 0; padding-left: 1.1rem; }}
ul.gt-facts li {{ margin: .18rem 0; font-size: .92rem; line-height: 1.4; color: {INK}; }}
ul.gt-facts li::marker {{ color: {ORANGE}; }}
.gt-ev {{ display: flex; gap: .6rem; align-items: flex-start; padding: .45rem 0;
  border-bottom: 1px dashed {SMOKE}; }}
.gt-ev:last-child {{ border-bottom: none; }}
.gt-ev-id {{ flex: none; background: {SURFACE}; color: {MAROON}; border: 1px solid {SMOKE};
  border-radius: 6px; font: 700 .72rem/1.6 Inter, sans-serif; padding: 0 .4rem; }}
.gt-ev-title {{ font-size: .9rem; line-height: 1.35; }}
.gt-ev-title a {{ color: {MAROON}; text-decoration: none; font-weight: 600; }}
.gt-ev-title a:hover {{ text-decoration: underline; }}
.gt-ev-meta {{ font-size: .78rem; color: {MUTED}; margin-top: .15rem; }}

/* ---------- long-form text (solicitation descriptions) ---------- */
.gt-desc {{ text-align: justify; text-justify: inter-word; hyphens: auto;
  -webkit-hyphens: auto; overflow-wrap: break-word; line-height: 1.7; font-size: .97rem;
  color: {INK}; max-width: 75ch; margin: .1rem 0 .3rem; }}
.gt-desc p {{ margin: 0 0 .8rem; }}
.gt-desc-empty {{ color: {MUTED}; font-style: italic; }}

/* ---------- version header in chat ---------- */
.gt-version {{ display: flex; align-items: center; gap: .6rem; flex-wrap: wrap;
  margin-bottom: .4rem; }}
.gt-version b {{ color: {MAROON}; font-size: 1.02rem; }}

/* ---------- sidebar ---------- */
.gt-side-title {{ font: 700 .72rem/1 Inter, sans-serif; letter-spacing: .12em;
  text-transform: uppercase; color: {MUTED}; margin: 1.1rem 0 .45rem; }}
.gt-side-unit {{ font-family: "Crimson Text", Georgia, serif; font-size: 1.05rem;
  color: {MAROON}; font-weight: 700; line-height: 1.25; margin-top: -.3rem; }}
.gt-side-unit span {{ display: block; font-family: Inter, sans-serif; font-weight: 500;
  font-size: .78rem; color: {MUTED}; }}
.gt-status {{ display: flex; align-items: center; gap: .5rem; font-size: .84rem;
  color: {INK}; margin: .25rem 0; }}
.gt-dot {{ width: .55rem; height: .55rem; border-radius: 50%; flex: none; }}
.gt-dot-ok {{ background: #2E8540; }} .gt-dot-warn {{ background: {ORANGE}; }}
.gt-dot-bad {{ background: #B3261E; }}

/* ---------- interaction polish (ui-ux-pro-max: Focus States, Hover States) ---------- */
/* Text fields are left out: Streamlit already draws a maroon focus border around the whole
   field, and an outline on the inner input element showed as a stray bar beside the search
   icon. (Never write a tag inside this stylesheet: st.html drops the whole style block.) */
button:focus-visible, a:focus-visible, summary:focus-visible, [role="button"]:focus-visible,
[tabindex]:not(input):not(textarea):focus-visible {{
  outline: 3px solid {MAROON} !important; outline-offset: 2px; }}
[data-testid^="stBaseButton"] {{ transition: background-color .18s ease, border-color .18s ease,
  box-shadow .18s ease, color .18s ease; cursor: pointer; }}
[data-testid="stBaseButton-primary"]:hover {{ background: {MAROON_DARK}; border-color: {MAROON_DARK};
  box-shadow: 0 4px 12px rgba(134,31,65,.32); }}
a {{ transition: color .15s ease; }}
/* one subtle entrance for key surfaces only; skipped when the user prefers reduced motion */
@media (prefers-reduced-motion: no-preference) {{
  .gt-hero, [class*="st-key-member-"], [class*="st-key-glance-"], .gt-step {{
    animation: gtFade .35s ease-out both; }}
  @keyframes gtFade {{ from {{ opacity: 0; transform: translateY(6px); }}
                       to {{ opacity: 1; transform: none; }} }}
}}
@media (max-width: 640px) {{
  .gt-hero {{ padding: 1rem 1.1rem; }} .gt-hero h1 {{ font-size: 1.6rem; }}
  [data-testid="stMainBlockContainer"] {{ padding-top: 3.8rem; }}
}}

/* ---------- large home hero ---------- */
.gt-hero.gt-hero-lg {{ padding: 2rem 2.1rem 1.8rem; }}
.gt-hero.gt-hero-lg h1 {{ font-size: 2.7rem; max-width: 22ch; }}
.gt-hero.gt-hero-lg .gt-sub {{ font-size: 1.08rem; max-width: 62ch; line-height: 1.55; }}
@media (max-width: 640px) {{ .gt-hero.gt-hero-lg h1 {{ font-size: 1.9rem; }} }}

/* ---------- 3-step flow (home) ---------- */
.gt-steps {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1rem;
  margin: .2rem 0 .6rem; }}
@media (max-width: 760px) {{ .gt-steps {{ grid-template-columns: 1fr; }} }}
.gt-step {{ background: #FFFFFF; border: 1px solid {SMOKE}; border-radius: 14px;
  padding: 1.1rem 1.2rem 1rem; box-shadow: 0 1px 4px rgba(30,26,28,.05); }}
.gt-step-num {{ width: 2rem; height: 2rem; border-radius: 50%; background: {MAROON};
  color: #FFFFFF; display: inline-flex; align-items: center; justify-content: center;
  font: 700 .9rem/1 Inter, sans-serif; }}
.gt-step-title {{ font-family: "Crimson Text", Georgia, serif; font-weight: 700;
  font-size: 1.32rem; color: {INK}; margin: .55rem 0 .25rem; }}
.gt-step-text {{ color: {MUTED}; font-size: .92rem; line-height: 1.55; }}

/* ---------- avatars, people, chips, meters ---------- */
.gt-av {{ display: inline-flex; align-items: center; justify-content: center; width: 2.4rem;
  height: 2.4rem; border-radius: 50%; font: 700 .82rem/1 Inter, sans-serif; flex: none;
  letter-spacing: .02em; }}
.gt-av-sm {{ width: 1.9rem; height: 1.9rem; font-size: .7rem; }}
.gt-av-pi {{ background: {MAROON}; color: #FFFFFF; }}
.gt-av-copi {{ background: #FCE9DC; color: #8A3200; box-shadow: inset 0 0 0 2px {ORANGE}; }}
.gt-av-sp {{ background: #EEEDEE; color: #4A4C4E; }}
.gt-people {{ display: flex; flex-direction: column; gap: .6rem; }}
.gt-person {{ display: flex; align-items: center; gap: .65rem; }}
.gt-person > div > b {{ display: block; font-weight: 600; color: {INK}; font-size: .95rem; }}
.gt-person > div > span {{ display: block; color: {MUTED}; font-size: .8rem; }}
.gt-chips {{ display: flex; flex-wrap: wrap; gap: .4rem; margin: .45rem 0 .25rem; }}
.gt-chip {{ display: inline-flex; align-items: center; gap: .3rem; background: #FFFFFF;
  border: 1px solid {SMOKE}; border-radius: 999px; padding: .2rem .65rem; font-size: .8rem;
  color: {INK}; line-height: 1.35; }}
.gt-chip b {{ color: {MAROON}; font-weight: 700; }}
.gt-chip-area {{ background: {SURFACE}; border-color: #E8D5DC; }}
.gt-meter {{ height: .6rem; background: #EFE7EA; border-radius: 999px; overflow: hidden;
  margin: .35rem 0 .2rem; }}
.gt-meter > i {{ display: block; height: 100%; border-radius: 999px;
  background: linear-gradient(90deg, {MAROON}, #A8325A); }}
.gt-big {{ font: 700 1.9rem/1.1 Inter, sans-serif; color: {MAROON}; }}
.gt-big small {{ font-size: 1rem; color: {MUTED}; font-weight: 600; }}
.gt-glance-label {{ font: 700 .72rem/1 Inter, sans-serif; letter-spacing: .08em;
  text-transform: uppercase; color: {MUTED}; margin-bottom: .45rem; }}
.gt-note {{ color: {MUTED}; font-size: .82rem; line-height: 1.45; margin-top: .35rem; }}

/* ---------- who-covers-what matrix ---------- */
.gt-matrix-wrap {{ overflow-x: auto; border: 1px solid {SMOKE}; border-radius: 12px;
  background: #FFFFFF; }}
table.gt-matrix {{ border-collapse: collapse; width: 100%; font-size: .88rem; }}
.gt-matrix caption {{ text-align: left; padding: .6rem .8rem .2rem; color: {MUTED};
  font-size: .8rem; caption-side: bottom; }}
.gt-matrix th, .gt-matrix td {{ padding: .55rem .7rem; border-bottom: 1px solid {SMOKE};
  text-align: center; white-space: nowrap; }}
.gt-matrix th:first-child, .gt-matrix td:first-child {{ text-align: left; white-space: normal;
  min-width: 12rem; }}
.gt-matrix thead th {{ background: {SURFACE}; color: {MAROON}; font-weight: 600;
  font-size: .78rem; vertical-align: bottom; }}
.gt-matrix thead th .gt-av {{ margin-bottom: .25rem; }}
.gt-matrix tbody tr:hover td {{ background: #FCF8F9; }}
.gt-cell-yes {{ color: {MAROON}; font-weight: 700; }}
.gt-cell-weak {{ color: {HOKIE_STONE}; }}
.gt-cell-no {{ color: #A9A3AA; }}
.gt-tag {{ display: inline-block; border-radius: 999px; padding: .12rem .55rem;
  font-size: .74rem; font-weight: 600; white-space: nowrap; }}
.gt-tag-ok {{ background: #E6F2E9; color: #1E6B34; }}
.gt-tag-gap {{ background: #FDECEA; color: #9B2C22; }}
.gt-tag-warn {{ background: #FFF3E0; color: #8A4A00; }}

/* ---------- evaluation invariants checklist ---------- */
.gt-inv {{ border: 1px solid {SMOKE}; border-radius: 12px; padding: .3rem 1rem;
  background: #FFFFFF; }}
.gt-inv-row {{ display: flex; gap: .7rem; align-items: flex-start; padding: .5rem 0;
  border-bottom: 1px solid #F0EAED; }}
.gt-inv-row:last-child {{ border-bottom: 0; }}
.gt-inv-name {{ font-weight: 600; color: {INK}; }}
.gt-legend {{ display: flex; gap: 1.2rem; font-size: .85rem; color: {INK}; margin: -.2rem 0 .2rem; }}
.gt-legend i {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%;
  margin-right: .4rem; vertical-align: -1px; }}

/* ---------- evaluation: plain-language answers + known limits ---------- */
.gt-answers {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: .9rem; margin: .3rem 0 .6rem; }}
.gt-answer {{ background: #FFFFFF; border: 1px solid {SMOKE}; border-left: 5px solid {MAROON};
  border-radius: 12px; padding: .85rem 1rem .9rem; box-shadow: 0 1px 3px rgba(30,26,28,.05);
  display: flex; flex-direction: column; }}
.gt-answer .gt-q {{ font: 600 .92rem/1.3 Inter, sans-serif; color: {INK}; }}
.gt-answer .gt-a {{ font: 700 2rem/1.05 Inter, sans-serif; color: {MAROON}; margin: .45rem 0 0; }}
.gt-answer .gt-a small {{ display: block; font-size: .8rem; line-height: 1.3; color: {MUTED};
  font-weight: 600; margin-top: .2rem; }}
.gt-answer p {{ color: {INK}; font-size: .86rem; line-height: 1.45; margin: .4rem 0 .6rem;
  flex: 1; }}
.gt-limits {{ background: {SURFACE}; border-left: 5px solid {ORANGE}; border-radius: 12px;
  padding: .75rem 1.1rem .55rem; }}
.gt-limits ul {{ margin: 0; padding-left: 1.1rem; }}
.gt-limits li {{ margin: .35rem 0; font-size: .9rem; line-height: 1.5; color: {INK}; }}
.gt-limits li::marker {{ color: {ORANGE_TEXT}; }}
.gt-legend .gt-ring {{ background: #FFFFFF; border: 2px solid #B9708A; width: 10px; height: 10px;
  box-sizing: border-box; }}

/* ---------- solicitation detail panel ---------- */
.st-key-detail-panel {{ position: sticky; top: 4.2rem; }}
.gt-facts-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: .7rem 1rem; margin: .6rem 0 .4rem; }}
.gt-fact span {{ display: block; font: 600 .7rem/1 Inter, sans-serif; text-transform: uppercase;
  letter-spacing: .06em; color: {MUTED}; margin-bottom: .3rem; }}
.gt-fact b {{ font-size: 1rem; color: {INK}; font-weight: 600; }}
.gt-detail-title {{ font-family: "Crimson Text", Georgia, serif; font-weight: 700;
  font-size: 1.45rem; line-height: 1.2; color: {INK}; }}

/* ---------- empty states (ui-ux-pro-max: Empty States) ---------- */
.gt-empty {{ text-align: center; padding: 1.8rem 1.2rem; color: {MUTED};
  border: 1px dashed #D8CDD2; border-radius: 14px; background: #FDFBFC; line-height: 1.5; }}
.gt-empty b {{ display: block; font-family: "Crimson Text", Georgia, serif; font-size: 1.3rem;
  color: {INK}; margin-bottom: .3rem; }}

/* ---------- compact lists (home) ---------- */
.gt-list-item {{ font-weight: 600; color: {INK}; line-height: 1.3; }}
.gt-list-meta {{ color: {MUTED}; font-size: .8rem; margin-top: .15rem; }}

/* ---------- footer ---------- */
.gt-footer {{ margin-top: 2.5rem; padding-top: .9rem; border-top: 3px solid {MAROON};
  color: {MUTED}; font-size: .78rem; display: flex; justify-content: space-between;
  flex-wrap: wrap; gap: .5rem; }}
.gt-footer b {{ color: {MAROON}; }}
</style>
"""


def esc(text) -> str:
    """Escape anything that came from data (grants.gov, CSVs, the LLM) before it is
    placed inside HTML — data must never become markup."""
    return html.escape(str(text if text is not None else ""), quote=True)


def apply_brand() -> None:
    """Call once at the top of every page run: logo + global CSS."""
    if LOGO_HORIZONTAL.exists():
        st.logo(str(LOGO_HORIZONTAL), size="large", link="https://science.vt.edu",
                icon_image=str(LOGO_VERTICAL) if LOGO_VERTICAL.exists() else None)
    st.html(_CSS)


def hero(title: str, subtitle: str = "", *, kicker: str = "Grant Team Builder",
         meta: list[str] | None = None, meta_html: list[str] | None = None) -> None:
    """Maroon page banner. `meta` items are escaped; `meta_html` must be trusted HTML."""
    chips = [f"<span>{esc(m)}</span>" for m in (meta or [])]
    chips += [f"<span>{m}</span>" for m in (meta_html or [])]
    st.html(f"""<div class="gt-hero">
  <div class="gt-kicker">{esc(kicker)}</div>
  <h1>{esc(title)}</h1>
  {f'<div class="gt-sub">{esc(subtitle)}</div>' if subtitle else ''}
  {f'<div class="gt-meta">{"".join(chips)}</div>' if chips else ''}
</div>""")


def section(title: str, note: str = "") -> None:
    st.html(f'<div class="gt-section">{esc(title)}'
            f'{f"<small>{esc(note)}</small>" if note else ""}</div>')


def role_pill(role: str) -> str:
    cls = {"PI": "gt-pill-pi", "Co-PI": "gt-pill-copi"}.get(role, "gt-pill-sp")
    return f'<span class="gt-pill {cls}">{esc(role)}</span>'


def initials(name: str) -> str:
    """'Park, Seongmin' -> 'SP'; 'Ya-Yun Chen' -> 'YC'."""
    if "," in name:
        last, first = [x.strip() for x in name.split(",", 1)]
        name = f"{first} {last}"
    parts = [p for p in name.replace("-", " ").split() if p[:1].isalpha()]
    return (parts[0][0] + parts[-1][0]).upper() if len(parts) >= 2 else name[:2].upper()


def avatar(name: str, role: str, small: bool = False) -> str:
    cls = {"PI": "gt-av-pi", "Co-PI": "gt-av-copi"}.get(role, "gt-av-sp")
    return (f'<span class="gt-av {cls}{" gt-av-sm" if small else ""}" aria-hidden="true">'
            f'{esc(initials(name))}</span>')


def chips(items: list[tuple[str, str]], area: bool = False) -> str:
    """[(label, value)] -> chip row HTML; value may be '' for label-only chips."""
    cls = "gt-chip gt-chip-area" if area else "gt-chip"
    return '<div class="gt-chips">' + "".join(
        f'<span class="{cls}">{esc(label)}{f" <b>{esc(value)}</b>" if value else ""}</span>'
        for label, value in items) + "</div>"


def people(rows: list[tuple[str, str, str]]) -> None:
    """[(display name, role, subtitle)] as an avatar list."""
    st.html('<div class="gt-people">' + "".join(
        f'<div class="gt-person">{avatar(n, r)}<div><b>{esc(n)}</b>'
        f'<span>{esc(r)} · {esc(sub)}</span></div></div>' for n, r, sub in rows) + "</div>")


def meter(label: str, value: int, total: int, note: str = "") -> None:
    pct = 0 if not total else round(100 * value / total)
    st.html(f'<div class="gt-glance-label">{esc(label)}</div>'
            f'<div class="gt-big">{value}<small> / {total}</small></div>'
            f'<div class="gt-meter" role="img" aria-label="{value} of {total}">'
            f'<i style="width:{pct}%"></i></div>'
            + (f'<div class="gt-note">{esc(note)}</div>' if note else ""))


def coverage_matrix(team, display) -> None:
    """Who covers what: rows = expertise areas, columns = members. Cells carry text
    (paper counts / symbols), not colour alone (ui-ux-pro-max: Color Only)."""
    head = "".join(
        f'<th scope="col">{avatar(m.candidate.name, m.role, small=True)}<br>'
        f'{esc(display(m.candidate.name).split()[-1])}<br>'
        f'<span style="font-weight:500;color:{MUTED}">{esc(m.role)}</span></th>'
        for m in team.members)
    rows = []
    for a in team.areas:
        cells = []
        for m in team.members:
            fit = m.candidate.areas.get(a)
            if fit and fit.covered:
                cells.append(f'<td><span class="gt-cell-yes" title="{fit.n_support} supporting '
                             f'papers · best match {fit.best_cosine:.2f}">● {fit.n_support}</span></td>')
            elif fit and fit.rel >= 0.25:
                cells.append('<td><span class="gt-cell-weak" title="related work, below the '
                             'evidence bar">○</span></td>')
            else:
                cells.append('<td><span class="gt-cell-no" aria-label="no evidence">–</span></td>')
        if a in team.uncovered_areas:
            status = '<span class="gt-tag gt-tag-gap">No CoS evidence</span>'
        elif a in team.team_gaps:
            status = '<span class="gt-tag gt-tag-warn">Not covered by team</span>'
        else:
            status = '<span class="gt-tag gt-tag-ok">Covered</span>'
        rows.append(f'<tr><th scope="row" style="font-weight:500">{esc(a)}</th>{"".join(cells)}'
                    f'<td>{status}</td></tr>')
    st.html(f'<div class="gt-matrix-wrap"><table class="gt-matrix"><caption>● n = covers the '
            f'area with n supporting papers (dense and keyword search agree) · ○ = related work '
            f'below the evidence bar · – = no evidence</caption><thead><tr>'
            f'<th scope="col">Expertise area</th>{head}<th scope="col">Status</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def steps(items: list[tuple[str, str]]) -> None:
    st.html('<div class="gt-steps">' + "".join(
        f'<div class="gt-step"><span class="gt-step-num">{i}</span>'
        f'<div class="gt-step-title">{esc(t)}</div><div class="gt-step-text">{esc(b)}</div></div>'
        for i, (t, b) in enumerate(items, start=1)) + "</div>")


def facts_grid(pairs: list[tuple[str, str]]) -> None:
    st.html('<div class="gt-facts-grid">' + "".join(
        f'<div class="gt-fact"><span>{esc(k)}</span><b>{esc(v)}</b></div>' for k, v in pairs)
        + "</div>")


def award_list(awards: list[dict], limit: int = 4) -> None:
    """NSF awards in the evidence-list style: NSF tag, linked title, year · role · amount."""
    rows = []
    for a in awards[:limit]:
        amt = a.get("amount") or 0
        money = f"${amt / 1e6:.1f}M" if amt >= 1e6 else f"${amt / 1e3:.0f}K" if amt else ""
        meta = " · ".join(x for x in (a.get("start", "")[:4], a.get("role", ""),
                                      f"award {a['id']}", money) if x)
        url = _safe_url(a.get("url", ""))
        title = (f'<a href="{url}" target="_blank" rel="noopener">{esc(a["title"])}</a>'
                 if url else esc(a["title"]))
        rows.append(f'<div class="gt-ev"><span class="gt-ev-id">NSF</span>'
                    f'<div><div class="gt-ev-title">{title}</div>'
                    f'<div class="gt-ev-meta">{esc(meta)}</div></div></div>')
    if len(awards) > limit:
        rows.append(f'<div class="gt-ev-meta">+ {len(awards) - limit} more NSF awards</div>')
    st.html("".join(rows))


def answer_cards(cards: list[dict]) -> None:
    """Question -> number -> what it means -> status tag (icon + text, never colour alone).
    Each card: q, value, unit, text, ok (True / False / None for neutral), tag."""
    def tag(c: dict) -> str:
        cls, icon = {True: ("gt-tag-ok", "✓"), False: ("gt-tag-gap", "✕")}.get(
            c.get("ok"), ("gt-tag-warn", "!"))
        return f'<span class="gt-tag {cls}">{icon} {esc(c["tag"])}</span>'
    st.html('<div class="gt-answers">' + "".join(
        f'<div class="gt-answer"><div class="gt-q">{esc(c["q"])}</div>'
        f'<div class="gt-a">{esc(c["value"])}<small>{esc(c.get("unit", ""))}</small></div>'
        f'<p>{esc(c["text"])}</p><div>{tag(c)}</div></div>' for c in cards) + "</div>")


def limits(items: list[str]) -> None:
    st.html('<div class="gt-limits"><ul>' + "".join(f"<li>{esc(i)}</li>" for i in items)
            + "</ul></div>")


def empty_state(title: str, body: str) -> None:
    st.html(f'<div class="gt-empty"><b>{esc(title)}</b>{esc(body)}</div>')


def member_header(role: str, name: str, affiliation: str, locked: bool = False) -> None:
    lock = '<span class="gt-pill gt-pill-lock">Kept</span>' if locked else ""
    st.html(f'<div class="gt-member">{avatar(name, role)}{role_pill(role)}'
            f'<span class="gt-name">{esc(name)}</span>'
            f'<span class="gt-aff">{esc(affiliation)}</span>{lock}</div>')


def _safe_url(url: str) -> str:
    url = (url or "").strip()
    return esc(url) if url.startswith(("https://", "http://")) else ""


def fact_list(items: list[str]) -> None:
    st.html('<ul class="gt-facts">' + "".join(f"<li>{esc(i)}</li>" for i in items) + "</ul>")


def evidence_list(evidence, links: dict[str, str]) -> None:
    rows = []
    for e in evidence:
        url = _safe_url(links.get(e.id, ""))
        title = (f'<a href="{url}" target="_blank" rel="noopener">{esc(e.title)}</a>'
                 if url else esc(e.title))
        meta = " · ".join(x for x in (str(e.year or ""), esc(e.venue), f"area: {esc(e.area)}") if x)
        rows.append(f'<div class="gt-ev"><span class="gt-ev-id">{esc(e.id)}</span>'
                    f'<div><div class="gt-ev-title">{title}</div>'
                    f'<div class="gt-ev-meta">{meta}</div></div></div>')
    st.html("".join(rows))


def description(text: str) -> None:
    """Justified, hyphenated long-form text. Justification alone opens wide gaps between
    words on wide screens; `hyphens: auto` (with lang="en") lets the browser break long
    words so spacing stays even. The text is escaped: descriptions come from grants.gov."""
    if not (text or "").strip():
        st.html('<div class="gt-desc gt-desc-empty">No description provided.</div>')
        return
    st.html(f'<div class="gt-desc" lang="en"><p>{esc(text.strip())}</p></div>')


def label(text: str) -> None:
    st.html(f'<div class="gt-label">{esc(text)}</div>')


def sidebar_unit() -> None:
    st.html('<div class="gt-side-unit">College of Science<span>Academy of Data Science · '
            'ADS 5984 mid-term project</span></div>')


def side_title(text: str) -> None:
    st.html(f'<div class="gt-side-title">{esc(text)}</div>')


def status_line(state: str, text: str) -> None:
    """state: ok | warn | bad"""
    st.html(f'<div class="gt-status"><span class="gt-dot gt-dot-{esc(state)}"></span>'
            f'<span>{esc(text)}</span></div>')


def hero_large(title: str, subtitle: str, kicker: str) -> None:
    st.html(f"""<div class="gt-hero gt-hero-lg"><div class="gt-kicker">{esc(kicker)}</div>
  <h1>{esc(title)}</h1><div class="gt-sub">{esc(subtitle)}</div></div>""")


def footer() -> None:
    st.html('<div class="gt-footer"><div><b>Grant Team Builder</b> · ADS 5984 Agentic AI in '
            'Practice · Virginia Tech College of Science</div><div>Data: grants.gov · VT '
            'Library research metrics · Scopus</div></div>')


def logo_available() -> bool:
    return Path(LOGO_HORIZONTAL).exists()
