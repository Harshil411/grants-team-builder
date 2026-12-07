# Requirements traceability

This document maps every requirement and mitigation in the submitted write-up (`requirements_and_architecture.qmd`, 23 requirements, 14 issues, 14 mitigations) to the code that implements it and the test or evaluation that checks it. The numbering follows that document.

`tests/...` is a unit test (`pytest`). "eval" is an invariant or rate in `scripts/run_eval.py`, shown on the Evaluation page.

## Requirements

| # | Requirement (short) | Implemented in | Checked by |
|---|---|---|---|
| 1 | Simple, user-friendly Streamlit UI | `app.py`, `app_pages/`, `grantteams/brand.py` (VT theme) | manual walkthrough and video |
| 2 | grants.gov `search2` + `fetchOpportunity` → local JSON DB keyed on opportunity ID; no duplicates | `grants/client.py`, `grants/harvest.py`, `grants/store.py` | `tests/test_harvest.py` |
| 3 | Archive closed solicitations, never delete; a re-harvest never removes a record silently | `grants/store.py` (archive / reactivate, history); `grants/harvest.py` safety guard; refresh report in the UI | `tests/test_harvest.py`; eval "malformed grants.gov response archives nothing" |
| 4 | Filter and sort by type, agency, category, close date, award amount, keyword | `app_pages/solicitations.py` | manual |
| 5 | "Build a team" opens a chatbot narrowed to that solicitation | `app_pages/solicitations.py` → `st.switch_page(?session=)` | manual |
| 6 | First proposal = retrieved evidence + user-editable prompt (RAG), not retrieval alone | `team/narrate.py` (template slots), `team/pipeline.py` | `tests/test_verify.py` (template validation); eval |
| 7 | Keep talking after the first proposal: change roles, swap a member, narrow by department | `team/router.py` (`op_role`, `op_people`/`op_remove`/`op_add`, `op_departments`, `op_dept_cap`, `op_resize`, start over; a question is never turned into a change by a regex match; several people changes in one message are applied as one step); role popover and buttons in `app_pages/team_builder.py` | `tests/test_router.py` |
| 8 | Faculty data from `authors.csv` / `publications.csv` with a productivity measure; Scopus API later; college as a parameter | `faculty/load.py`, `faculty/metrics.py`, `faculty/elsevier.py`, `scripts/refresh_scopus.py`; `COLLEGE` setting | `tests/test_load.py`, `tests/test_elsevier.py` |
| 9 | Every member traceable to the evidence that picked them | `team/select.py` (computed reasons + evidence packets), evidence list with DOI links | eval "grounded" |
| 10 | Ranking, filtering, tie-breaking in code, with hard rules (team size, PI eligibility, department limits, every area covered) → same inputs, same team | `team/score.py`, `team/select.py` (lexicographic coverage-first beam search that also keeps the teams with the most required departments, `max_per_department`, PI rules incl. a PI even when role changes leave none, fixed tie-breaks); `team/retrieve.py` (include/exclude filters pushed into retrieval; a restricted search for a required department only when the normal search finds no qualified candidate there); `config/scoring.yaml` | `tests/test_select.py` (incl. beam vs brute force, two required departments, coverage, cap), `tests/test_retrieve.py`; eval "reproducible", "hard team rules hold" |
| 11 | No keys in the repo; env vars; `.env.example` | `config.py`, `.env.example`, `.gitignore`, `scripts/package.py` (refuses to zip secrets) | review |
| 12 | Chat and current team saved to disk (session state does not survive a refresh) | `session_store.py`, `?session=` URL | `tests/test_session.py` |
| 13 | Metrics + publications (recency, journal prestige) feed team construction and roles | `team/score.py` (recency half-life, top-quartile share, field-year citation percentile, H5 within rank band); `assign_roles` | `tests/test_select.py` |
| 14 | Prompt improved by LLM prompt optimisation, tested on held-out solicitations | `scripts/optimize_prompts.py` → `prompts/narrative.v2.md` | `eval/reports/prompt_opt_*.json` (held-out 0.89 → 0.99) |
| 15 | Every fact traceable to source text; every member and cited paper exists in the data (checked in code) | `team/verify.py` (membership, ownership of citations, numbers, names, claim support for each contribution and for the team summary) | `tests/test_verify.py`; eval "verifier catches every planted error" |
| 16 | Same request → nearly the same results | 3-sample majority-vote analysis + frozen (shipped) profiles (`team/analyze.py`), code selection, LLM disk cache | eval "reproducible"; `run_eval.py --stability` (team Jaccard across uncached re-analysis) |
| 17 | Solicitation text and CSV content are data, never instructions | fencing + tag neutralising (`team/narrate.py`), analyze output filtered for instruction phrases (not research words such as "Earth system"), validated router arguments | eval injection cases (solicitation and CSV/evidence) |
| 18 | README: retrieval choice, how teams are chosen, how to run, `.env` keys | `README.md` | review |
| 19 | Few or no matches → say so, don't invent a team | `team/select.py` guardrail (no LLM call); gap reporting computed in code | `tests/test_select.py`; eval "guardrail" |
| 20 | Cost-effective: minimal calls, cap per build, retries within ~30 req/min, rough cost shown | `llm.py` (rate limiter, retries, cache), `tracing.py` (`Budget`: ≤ 3 explanation calls per build; analysis once per solicitation), cost lines in UI | eval rates (calls, tokens, seconds per build) |
| 21 | Abstracts in a persistent ChromaDB collection with metadata (author, department, year, journal); one embedding model; grouped by faculty | `faculty/index.py` (metadata: `faculty`, `faculty_ids`, `departments`, `journal`, `year`, …; manifest pins the embedding model); `team/score.py` soft-OR top-3 per person | index manifest; `scripts/query.py` |
| 22 | Every LLM output structured and validated; final team lists member, department, role, rationale, area covered, publication IDs | Pydantic schemas (`SolicitationProfile`, `TeamNarrative`, `RouterDecision`, `QAAnswer`); `export.py` `team_record` → JSON/CSV download and approval log | `tests/test_verify.py`; manual |
| 23 | grants.gov / Elsevier / LLM down → cached data + warning; each build logged for reproduction | harvest leaves the DB untouched on failure; degraded mode (`LLMUnavailable`); `export.log_build` → `data/traces/builds.jsonl` | `tests/test_harvest.py`; `run_eval.py --no-llm` |

## Mitigations

| # | Mitigation (short) | Implemented in |
|---|---|---|
| 1 | Cite evidence per member; reject citations not retrieved; **second check compares each claim with its cited abstract**; after one failed repair, program-written text | `team/verify.py` (checks 1–8, incl. the held-out claim-support check for each contribution and the team summary), `team/pipeline.py` (one repair, then template) |
| 2 | Guardrail: low retrieval confidence → "no strong match", skip the LLM | `team/select.py` |
| 3 | Grounding: code harvests and loads data; **UI shows when each solicitation was last refreshed**; refresh on demand | `grants/`, `faculty/`; solicitation card "last confirmed open / details fetched" |
| 4 | Team selection in code; ties broken by ID; areas extracted at temperature 0, cached and editable | `team/select.py`, `team/analyze.py` |
| 5 | Each follow-up is one bounded pass; router → fixed branches (swap, resize, explain, re-run) | `team/router.py` (rules first, LLM classifier second; `start over` branch) |
| 6 | Retrieve wide, re-rank to a small top-k per area, give the model only that evidence | `team/retrieve.py`, `team/score.py`, `assemble_evidence` (≤ 4 papers per member) |
| 7 | No critic agent; objective verifier; requested changes go through the same scoring and constraint check, with evidence shown | `team/verify.py`; `op_add` / `op_role` + eligibility checks |
| 8 | Data in tagged blocks below fixed rules; only code writes the team | `prompts/system.md`, `team/narrate.py` |
| 9 | Python does ranking, dates, counts, sums; the model gets numbers as facts and may not restate them | `team/score.py`, `team/verify.py` (number check) |
| 10 | Evaluation harness: real solicitations, constraint pass rate, run-to-run agreement; tune on train, judge on held-out | `grantteams/evaluation.py`, `scripts/run_eval.py`, `scripts/optimize_prompts.py` |
| 11 | Budgets and caching; rate-limit retries; cost per build; cached data when services are down; manual areas without the LLM; **build log** | `llm.py`, `tracing.py`, `export.py` |
| 12 | Two-stage retrieval (wide ChromaDB set → code re-rank), grouped by faculty | `faculty/index.py` (dense + BM25 → RRF), `team/score.py` |
| 13 | Structured outputs validated; retry or reject invalid output | `llm.structured` (schema, lenient repair, bounded retries) |
| 14 | State outside the chat: the solicitation and current team are re-sent each time, not the chat history | `team/narrate.py`, `team/qa.py` build prompts from the current version only |

## Additions beyond the write-up

These came out of the build and the course's "10 Principles for Reliable Multi-Agent Systems":
- **Dense and keyword retrievers must agree before an area counts as "covered"** (Principle 1/4: one model's opinion is weak evidence).
- **Planted-error tests of the verifier** (Principle 7).
- **A no-LLM baseline reported next to every rate** (Principle 10).
- **Human approval checkpoint**, with no feedback loop into scoring (Principle 10, Module 15).
- **VT eligibility warning** from applicant-type codes.
- **Gender dropped at load time**, and productivity percentiles computed within rank band.

Added after checking the full course pages (2026-10-11):
- **Role references and "NSF experience" in follow-ups.** The course's own example (Modules 8 and 14), "Swap the second co-PI for someone with NSF experience", is now handled: `team/router.py` (`match_role_ref`, `strip_nsf`, the "X instead of Y" rule) and `faculty/funding.py` (public NSF Award Search, awards at VT only, cached without expiry). Tests: `tests/test_router.py`, `tests/test_funding.py`.
- **Follow-up evaluation suite.** 15 follow-ups on real teams, judged on the rebuilt team, with two new invariants: follow-ups never break a hard rule, and ambiguous, unknown or injected requests ask instead of guessing (`Evaluator.followup_suite`).
- **Greedy vs beam search** reported per fixture, the Module 4 "earn the complexity" check (`Evaluator.greedy_vs_beam`).
- **Selection rate by career band**, a Module 15 outcome audit (`Evaluator.fairness_by_rank`). The build log records who was *considered* (`pool_ids`), not only who was chosen.
- **Scopus live check falls back** to Scopus Search when the key lacks the Author Retrieval entitlement (`ScopusClient.live_summary`).

Fixed after a code review (2026-10-15):
- **Questions never change the team.** "Why only 3 people?" used to resize it. Now a question that contains a command phrase goes to the LLM router, or is answered when there is no LLM.
- **LLM-routed swaps and removals compose.** Several people changes in one message are one step (`op_people`), so a removed person is never re-locked by a later step.
- **Two or more required departments.** The beam kept only the best-scoring teams and could prune every team with both departments, then report "no valid team". It now also keeps the teams with the most required departments. Department filters are pushed into retrieval, and a required department with no qualified candidate gets its own search before the app reports that none exists.
- **A team always has a PI.** Demoting the only PI-eligible member is refused, and selection keeps a PI if overrides would leave none.
- **The team summary is fact-checked too**, against the team's papers, its areas and the solicitation. The planted-error check now counts only errors that the clean narrative does not already have.
- **"Why is X the PI?" is answered from the role rule.** The Q&A facts now include a code-written reason for each member's role (`select.role_reasons`, with the PI scores), and possible replacements by name, plus the team-size rule and the code-written size and gap messages, so "why only 3 people?" and "why is an area uncovered?" are answerable too; before, the model could only say the facts did not explain the role.
- Also: research areas containing "system", "select" or "prompt" are no longer dropped as injections; editing the areas keeps the solicitation's stated team-size limits; a fixed team size that cannot be met says why; `nsf_lookup_pool` moved to `config/scoring.yaml`.
