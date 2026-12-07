# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

This repo is the ADS 5984 (*Agentic AI in Practice*) mid-term project: a Streamlit app that does two things:
- It harvests grants.gov solicitations into `data/grants.json`.
- It builds Virginia Tech College of Science faculty teams for a chosen solicitation. Users then refine the team through a chat box.

The grader unzips the project and runs it from the README. The Canvas instructions say the app must start with plain `streamlit run app.py` in a conda env installed from `requirements.txt` (kept in sync with `uv.lock` by `tests/test_requirements.py`). The required path must therefore work with nothing beyond that (or `uv`). It must not need Docker, Elsevier keys or VPN-only embeddings. If the LLM is unreachable, the app falls back to a degraded mode (a keyword profile and a template explanation) and still works.

## Commands

```bash
uv sync                                         # Python 3.12 only (requires-python <3.13)
uv run python scripts/build_index.py            # REQUIRED before eval/scripts: builds data/index/ (Chroma + BM25), ~2-3 min
uv run streamlit run app.py                     # http://localhost:8501; builds the index itself on first launch
uv export --format requirements-txt --no-hashes --no-emit-project -o requirements.txt   # after ANY dependency change
uv run pytest                                   # unit tests; no network, no LLM, no index needed
uv run pytest tests/test_select.py::test_name   # single test
uv run ruff check .                             # lint (line-length 100; E501 ignored)
uv run python scripts/run_eval.py               # eval harness -> eval/reports/eval_<ts>.json (needs index; uses LLM)
uv run python scripts/run_eval.py --no-llm      # degraded-mode eval; also --split heldout, --stability, --no-followups
uv run python scripts/query.py "area one" "area two" --team   # CLI retrieval/selection without the UI
uv run python scripts/package.py                # submission zip -> dist/; refuses to run if a secret is found
```

Scripts add the repo root to `sys.path` themselves, so run them from the root as shown.

## Architecture: the central invariant

**Code chooses the team. The LLM never does.** This is a deterministic workflow, not an agent. The README (§3) argues for this design at length, so don't add agent loops, LLM-based selection or LLM judges.

The build is a fixed sequence in `grantteams/team/pipeline.py` (`TeamPipeline.build`):

1. **analyze** (`team/analyze.py`, fast model):
   - Runs a 3-sample majority vote that turns the solicitation into 3–6 expertise areas.
   - The result is **frozen** to `data/profiles/<opp_id>.json`, keyed on (text hash, `PROMPT_VERSION+METHOD_VERSION`, model).
   - The frozen profiles ship in the zip, so the grader reproduces the documented teams.
   - Bumping `PROMPT_VERSION`/`METHOD_VERSION`, or changing the fast model, invalidates every shipped profile. The documented results in README §4 then no longer reproduce.
2. **retrieve** (`team/retrieve.py`, `faculty/index.py`):
   - Runs one query per area: dense (Chroma) + BM25, fused with RRF.
   - RRF is used **only for ordering**. All thresholds use the raw dense cosine.
3. **score** (`team/score.py`):
   - Builds per-faculty candidates: soft-OR relevance per area, strength, and coverage.
   - An area counts as "covered" only when ≥2 papers clear the cosine threshold **and** the two retrievers agree.
4. **select** (`team/select.py`):
   - Runs a lexicographic beam search: coverage first, then the objective J.
   - Enforces the hard rules: one PI-eligible PI, a department cap, locks and exclusions, size bounds.
   - Assigns roles in code.
   - The no-match guardrail returns a result with no LLM call.
   - Tie-breaks must stay deterministic: sort keys look like `(-n_covered, -round(J, 9), ids)`.
5. **narrate** (`team/narrate.py`, smart model):
   - Writes an explanation of the already-fixed team, citing `[E#]` evidence IDs.
   - Data is fenced in `<solicitation>`, `<team>` and `<evidence>` tags.
6. **verify** (`team/verify.py`):
   - Runs code checks: membership, roles, citation ownership, no numbers, no non-member names, claim-vs-abstract support.
   - Allows one repair. If the repair also fails, the template narrative is shown. **Unverified LLM text is never displayed.**

The LLM budget is `Budget(max_calls=3)` per build, covering narrate, one retry and one repair.

**Follow-ups** go through `team/router.py`:
- Regex rules run first, at zero LLM cost. The fast-model `RouterDecision` is only a fallback.
- The router's output is always a *validated* `TeamConstraints` change: names and departments are fuzzy-matched against real data, and anything ambiguous becomes a clarifying question.
- That change re-runs steps 2–6.

`TeamConstraints`, `TeamResult` and the other data models live in `team/models.py`.

### Other pieces

- **`config/scoring.yaml`** holds every number that affects who is selected. Tunables belong there, not in code or prompts.
- **`grantteams/llm.py`** is the VT ARC client:
  - It handles retries, a client-side rate limit (`VT_ARC_RPM`, default 25/min) and `temperature=0`.
  - Results go to a disk cache keyed by sha256 of model, messages, schema and max_tokens.
  - Structured output falls back from strict `.parse()` to a lenient json_schema parse.
  - `vt-arc-llm` is a reasoning model, so `max_tokens` is never set below 1024. Truncated replies are retried with a doubled budget, up to the 8k cap.
  - The client raises `LLMUnavailable` or `LLMOutputError`; callers must degrade gracefully, never crash.
- **`grantteams/config.py`** resolves every path from the repo root and loads `.env`.
  - The spec env-var names (`VT_ARC_*`) take precedence over the course-lab names (`OPEN_AI_*`); both are accepted.
- **Prompts** (`prompts/`):
  - `system.md` holds fixed rules.
  - The app auto-loads the highest-numbered `narrative.vN.md`. `scripts/optimize_prompts.py` (OPRO-style, with held-out promotion) writes new versions.
  - `analyze.vN.md` is pinned by `PROMPT_VERSION` in `analyze.py`.
- **Grants harvest** (`grants/`):
  - Change detection is incremental.
  - Records are **archived, never deleted**.
  - A safety guard skips archiving if the open count drops by more than 50% or a pull is incomplete.
- **Faculty data** (`faculty/load.py`):
  - Data is read from `data/raw/*.csv`, falling back to the shipped `.csv.zip`.
  - IDs must stay strings, because Scopus IDs break if read as floats.
  - The Gender column is dropped at load.
  - `COLLEGE` selects which faculty to use.
  - The co-authorship "graph" (`faculty/graph.py`) is just a dict of pair counts. There is no Neo4j, by design.
- **Optional external sources, never used in normal scoring:**
  - Elsevier/Scopus (`faculty/elsevier.py`) is informational only.
  - NSF Award Search (`faculty/funding.py`) is called only for "NSF experience" follow-ups. Its results are cached in `data/cache/nsf/` without expiry.
- **Sessions** (`session_store.py`):
  - Each session is persisted to `data/sessions/<id>.json` and restored from the `?session=` URL param.
  - `st.session_state` alone doesn't survive a browser refresh.
- **Every build appends a replayable record** to `data/traces/builds.jsonl` (`export.log_build`).
- **UI:**
  - Pages live in `app_pages/`, deliberately not `pages/`, which Streamlit would auto-register. They are wired up in `app.py` via the `PAGES` dict in `ui_common.py`.
  - Heavy objects use `st.cache_resource`.
  - VT branding lives in `grantteams/brand.py` and `.streamlit/config.toml`.
- **Tests** use small synthetic candidates and teams from `tests/conftest.py` (`make_candidate`, `FakePubs`), not the real index.

## Evaluation

`grantteams/evaluation.py`, driven by `scripts/run_eval.py`, runs 13 frozen solicitations from `eval/fixtures/`, split train/held-out per `eval/labels.yaml`, plus adversarial cases.

The hard invariants must all pass. They include:
- the identical team on a re-run;
- the guardrail making no LLM call;
- injections adding no person;
- the verifier catching all 8 planted error classes.

If you change selection, scoring, verify or router logic, re-run the eval and the tests. The Evaluation page shows the latest report in `eval/reports/`.

## Project rules

- **Never edit `docs/requirements_and_architecture.qmd`/`.pdf`.** It is the submitted write-up.
- **Keep `docs/requirements.md` in sync.** It maps that write-up's 23 requirements and 14 mitigations, using the same numbering, to code and tests. Update it, and the README's design write-up, when behaviour changes.
- **Keep `.env` out of the repo and the zip.** It is gitignored and excluded by `scripts/package.py`, which ships `data/profiles/`, `data/grants.json` and `data/raw/*.csv.zip` but not the index, caches, sessions or traces.
