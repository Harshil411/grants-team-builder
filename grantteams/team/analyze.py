"""Solicitation -> SolicitationProfile (expertise areas used as retrieval queries).

This is the ONE place where an LLM shapes retrieval, so it is engineered for
reproducibility:
  * temperature 0, fast model, structured output (Module 5);
  * the result is FROZEN to data/profiles/{opp_id}.json under the key
    (text_hash, prompt_version, model) and reused on every later build — rebuilding a
    team never re-rolls the dice on its inputs;
  * outputs are normalised (lower-case, trimmed, de-duplicated, sorted);
  * the user sees the areas as editable chips (human in the loop) and can override them;
  * if the LLM is unreachable, a deterministic keyword profile is used (degraded mode).

Prompt injection defence: the solicitation is fenced as data and the output can only
be short phrases that become search queries — whatever the solicitation says, it
cannot change which code runs or how the team is scored.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone

from ..config import PROFILES_DIR, PROMPTS_DIR
from ..llm import LLMClient, LLMOutputError, LLMUnavailable
from ..tracing import Budget, BudgetExceeded
from .models import ProfileRecord, SolicitationProfile

PROMPT_VERSION = "analyze.v2"   # v2 adds stated team-size limits + rules
# Profiles are versioned by prompt AND method: v2 + 3-sample consensus.
METHOD_VERSION = "consensus-3"
MAX_TEXT_CHARS = 6000
MAX_AREAS = 6
# Phrases that appear in injected instructions but never in a research area. Single words
# such as "system" (Earth system, immune system), "select" (select agents) or "prompt"
# (prompt neutrons) are real research vocabulary, so only their instruction forms are listed.
_SUSPICIOUS = re.compile(r"\b(ignore|instructions?|disregard|must include|"
                         r"system (?:note|prompt|message)|(?:ai|language model) assistant|"
                         r"(?:select|choose|pick) (?:dr|prof|professor|doctor))\b", re.I)

_INJECTION = re.compile(r"\b(ignore|instruction|prompt|assistant|disregard|system note)\b", re.I)

STOPWORDS = set("""a about above after again against all also am an and any are as at be
because been before being below between both but by can could did do does doing down during
each few for from further had has have having he her here hers herself him himself his how i
if in into is it its itself just me more most my myself no nor not now of off on once only or
other our ours ourselves out over own same she should so some such than that the their theirs
them themselves then there these they this those through to too under until up very was we
were what when where which while who whom why will with would you your yours yourself
yourselves program programs research proposal proposals application applications award awards
funding fund funds support supports supported project projects including include new may must
eligible eligibility applicant applicants information see section solicitation opportunity
federal agency national office grant grants year years us u s nsf nih doe dod within use
using based provide provides development develop""".split())


def solicitation_text(opp: dict, detail: dict | None) -> str:
    """The text that describes a solicitation (title, agency, categories, synopsis)."""
    d = detail or {}
    cats = ", ".join(c["label"] for c in d.get("funding_categories", []))
    parts = [f"Title: {opp.get('title', '')}", f"Agency: {opp.get('agency', '')}"]
    if cats:
        parts.append(f"Funding category: {cats}")
    parts.append(f"Description: {d.get('description', '')[:MAX_TEXT_CHARS]}")
    return "\n".join(parts)


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def normalize_profile(p: SolicitationProfile) -> SolicitationProfile:
    def clean(items: list[str], max_len: int, limit: int) -> list[str]:
        out = []
        for s in items:
            s = re.sub(r"\s+", " ", str(s)).strip().strip(".;:,").lower()
            if 2 < len(s) <= max_len and not _SUSPICIOUS.search(s) and s not in out:
                out.append(s)
        return sorted(out)[:limit]

    def clean_rules(items: list[str]) -> list[str]:
        out = []
        for r in items or []:
            r = re.sub(r"\s+", " ", str(r)).strip()[:160]
            if r and not _INJECTION.search(r) and r not in out:
                out.append(r)
        return out[:5]

    def size(v):
        return v if isinstance(v, int) and 1 <= v <= 20 else None

    return SolicitationProfile(expertise_areas=clean(p.expertise_areas, 80, MAX_AREAS),
                               keywords=clean(p.keywords, 60, 12),
                               summary=re.sub(r"\s+", " ", p.summary).strip()[:300],
                               min_team_size=size(p.min_team_size),
                               max_team_size=size(p.max_team_size),
                               constraints=clean_rules(p.constraints))


def keyword_profile(opp: dict, detail: dict | None,
                    phrase_df: dict[str, int] | None = None) -> SolicitationProfile:
    """Deterministic fallback (no LLM).

    1. The solicitation TITLE (content words only) is the first area — for most federal
       programs the title names the field ("Plasma Physics", "Economics").
    2. Further areas are word bigrams from the title + description that also occur in
       >= 3 faculty publication titles/keywords (filters grants.gov boilerplate such as
       "months advance"), ranked by frequency x specificity (IDF against the publication
       corpus), so generic phrases like "data collection" or "next generation" sink.
    """
    import math
    title = opp.get("title", "")
    desc = (detail or {}).get("description", "")
    tokenize = lambda t: [w for w in re.findall(r"[a-z][a-z\-]{2,}", t.lower())  # noqa: E731
                          if w not in STOPWORDS]
    title_words = tokenize(re.sub(r"\([^)]*\)", " ", title))   # drop "(MPS Chem)" acronyms
    words = tokenize(title + " " + desc)
    counts = Counter(f"{a} {b}" for a, b in zip(words, words[1:]) if a != b)
    title_bigrams = {f"{a} {b}" for a, b in zip(title_words, title_words[1:])}
    n_docs = max(phrase_df.values()) * 20 if phrase_df else 1

    def score(bg: str) -> tuple:
        df = (phrase_df or {}).get(bg, 0)
        idf = math.log(1 + n_docs / (1 + df))
        tf = counts[bg] + (3 if bg in title_bigrams else 0)
        return (-round(tf * idf, 6), bg)

    areas: list[str] = []
    if title_words:
        areas.append(" ".join(title_words[:6]))
    ranked = [bg for bg in sorted(counts, key=score)
              if phrase_df is None or phrase_df.get(bg, 0) >= 3]
    for bg in ranked:
        if len(areas) >= 5:
            break
        if not any(bg in a or a in bg for a in areas):
            areas.append(bg)
    unigrams = Counter(words)
    keywords = [w for w, _ in sorted(unigrams.items(), key=lambda x: (-x[1], x[0]))[:12]]
    return normalize_profile(SolicitationProfile(expertise_areas=areas, keywords=keywords,
                                                 summary=title))


def _cluster_phrases(samples: list[list[str]], threshold: int = 80) -> list[dict]:
    """Group near-duplicate phrases across samples ("statistical methods" ~ "statistical
    methodology"). Deterministic: phrases are visited by frequency, then alphabetically."""
    from rapidfuzz import fuzz
    freq = Counter(p for sample in samples for p in set(sample))
    clusters: list[dict] = []
    for phrase in sorted(freq, key=lambda x: (-freq[x], x)):
        home = next((c for c in clusters
                     if fuzz.token_set_ratio(phrase, c["rep"]) >= threshold), None)
        if home is None:
            home = {"rep": phrase, "phrases": [], "samples": set()}
            clusters.append(home)
        home["phrases"].append(phrase)
        home["samples"].update(i for i, s in enumerate(samples) if phrase in s)
    return clusters


def consensus_profile(samples: list[SolicitationProfile]) -> SolicitationProfile:
    """Self-consistency (Module 4; "10 Principles" #10's majority vote): keep the areas a
    MAJORITY of independent samples agree on. One sample's idiosyncratic phrasing no
    longer decides the retrieval queries, so a fresh re-analysis lands on (nearly) the
    same areas and therefore the same team (requirement 16)."""
    samples = [normalize_profile(s) for s in samples]
    if len(samples) == 1:
        return samples[0]
    need = len(samples) // 2 + 1
    clusters = _cluster_phrases([s.expertise_areas for s in samples])
    ranked = sorted(clusters, key=lambda c: (-len(c["samples"]), c["rep"]))
    areas = [c["rep"] for c in ranked if len(c["samples"]) >= need][:MAX_AREAS]
    for c in ranked:                       # top up to 3 areas by support if needed
        if len(areas) >= 3:
            break
        if c["rep"] not in areas:
            areas.append(c["rep"])
    kw = Counter(k for s in samples for k in s.keywords)
    rules = [c["rep"] for c in _cluster_phrases([s.constraints for s in samples], 75)
             if len(c["samples"]) >= need]

    def majority(values):
        vals = [v for v in values if v is not None]
        top = Counter(vals).most_common(1)
        return top[0][0] if top and top[0][1] >= need else None

    return normalize_profile(SolicitationProfile(
        expertise_areas=areas,
        keywords=[k for k, _ in sorted(kw.items(), key=lambda x: (-x[1], x[0]))][:12],
        summary=samples[0].summary,
        min_team_size=majority([s.min_team_size for s in samples]),
        max_team_size=majority([s.max_team_size for s in samples]),
        constraints=rules))


def analyze_with_llm(llm: LLMClient, opp: dict, detail: dict | None, *,
                     budget: Budget | None = None,
                     samples: int | None = None) -> SolicitationProfile | None:
    """N independent extractions (in parallel), merged by majority vote."""
    from concurrent.futures import ThreadPoolExecutor
    from ..config import load_scoring_config
    n = samples or int(load_scoring_config().get("analysis", {}).get("samples", 3))
    budget = budget or Budget(max_calls=2 * n, max_tokens=24_000 * n)
    system = (PROMPTS_DIR / f"{PROMPT_VERSION}.md").read_text(encoding="utf-8")
    text = solicitation_text(opp, detail)
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": f"<solicitation>\n{text}\n</solicitation>"}]

    def one(i: int):
        try:
            return llm.structured(messages, SolicitationProfile, purpose="analyze",
                                  tier="fast", max_tokens=4096, budget=budget,
                                  cache_salt=f"sample-{i}" if i else "")
        except (LLMUnavailable, LLMOutputError, BudgetExceeded):
            return None

    with ThreadPoolExecutor(max_workers=n) as ex:
        got = [p for p in ex.map(one, range(n)) if p is not None]
    return consensus_profile(got) if got else None


def _path(opp_id: str):
    return PROFILES_DIR / f"{opp_id}.json"


def load_saved(opp_id: str) -> ProfileRecord | None:
    p = _path(opp_id)
    if p.exists():
        try:
            return ProfileRecord.model_validate_json(p.read_text(encoding="utf-8"))
        except ValueError:
            return None
    return None


def save(rec: ProfileRecord) -> None:
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    tmp = _path(rec.opp_id).with_suffix(".tmp")
    tmp.write_text(rec.model_dump_json(indent=2), encoding="utf-8")
    tmp.replace(_path(rec.opp_id))


def get_profile(opp: dict, detail: dict | None, llm: LLMClient | None, *,
                force: bool = False, budget: Budget | None = None,
                phrase_df: dict[str, int] | None = None) -> ProfileRecord:
    """Return the frozen profile for this solicitation, computing it at most once."""
    text = solicitation_text(opp, detail)
    th = text_hash(text)
    model = llm.model_for("fast") if llm else "none"
    saved = load_saved(opp["id"])
    if saved and not force:
        # A user-edited profile is the user's decision: keep it while the text is the same.
        if saved.source == "user-edited" and saved.text_hash == th:
            return saved
        if (saved.text_hash, saved.prompt_version, saved.model) == \
                (th, f"{PROMPT_VERSION}+{METHOD_VERSION}", model):
            return saved
        llm_up = bool(llm and llm.available)
        # LLM down (degraded mode, or a grader without a key): a frozen LLM profile for
        # the same text is still the best input, so use it. Falling through here used to
        # REPLACE the shipped profile with a keyword fallback, and the next LLM-up run then
        # re-analysed from scratch, so a documented team silently changed.
        if saved.source == "llm" and saved.text_hash == th and not llm_up:
            return saved
        # A keyword fallback is upgraded to an LLM profile once the LLM is reachable.
        if saved.source == "keyword-fallback" and saved.text_hash == th and not llm_up:
            return saved

    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    if llm is not None and llm.available:
        prof = analyze_with_llm(llm, opp, detail, budget=budget)
        if prof is not None and len(prof.expertise_areas) >= 1:
            rec = ProfileRecord(opp_id=opp["id"], profile=prof, source="llm",
                                text_hash=th,
                                prompt_version=f"{PROMPT_VERSION}+{METHOD_VERSION}",
                                model=model, created_at=now)
            save(rec)
            return rec
    rec = ProfileRecord(opp_id=opp["id"], profile=keyword_profile(opp, detail, phrase_df),
                        source="keyword-fallback", text_hash=th,
                        prompt_version=PROMPT_VERSION, model="none", created_at=now)
    # Never overwrite an LLM-made or user-edited profile with a keyword fallback.
    if not (saved and saved.source in ("llm", "user-edited")):
        save(rec)
    return rec


def save_user_edit(prev: ProfileRecord, areas: list[str]) -> ProfileRecord:
    # Only the areas change: the solicitation's stated team-size limits and rules are kept.
    prof = normalize_profile(prev.profile.model_copy(update={"expertise_areas": areas}))
    rec = prev.model_copy(update={
        "profile": prof, "source": "user-edited",
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat()})
    save(rec)
    return rec


def dumps(rec: ProfileRecord) -> str:
    return json.dumps(rec.model_dump(), indent=2)
