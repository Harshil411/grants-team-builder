# Video run-through: shot list (about 6–8 minutes)

The spec requires the recording to show the solution end to end: refresh and filter solicitations, build a team for one, and ask a follow-up in the chatbot. Record with OBS.

**Before recording:**
- Connect to the VPN or eduroam.
- Check that `.env` has your VT ARC key.
- Run `uv run python scripts/build_index.py` (and optionally `uv run python scripts/run_eval.py`).
- Start the app with `uv run streamlit run app.py`.

| # | Show | Say (one line each) |
|---|---|---|
| 1 | Solicitations page with the metrics row | "About 1,470 open grants.gov solicitations in a local JSON DB. Closed ones are archived, never deleted, and hidden here." |
| 2 | Click **Refresh from grants.gov** and watch the progress bar | "Incremental harvest: only new or changed opportunities get a detail call. There's a safety guard against bad API responses." |
| 3 | Filters: keyword "neuroscience", type, VT eligibility, close-date range, award range; sort by award | "Filter and sort by type, date and amount. Eligibility is a code check on applicant types." |
| 4 | Select a row and expand the description; click **Build a team** | "This hands off to the chatbot, scoped to this solicitation. The session id is in the URL." |
| 5 | The first team appears; open one member card | "Code picked this team: per-area hybrid retrieval, soft-OR relevance, and beam search over a written-down objective. Here are the computed facts and the evidence papers with DOI links." |
| 6 | Point at the badge ("LLM text · verified by code") and the cost line | "The LLM only wrote the explanation, and a code fact checker verified every citation. This build cost N calls, about X tokens." |
| 7 | Expand **Expertise areas & team settings**; show the frozen-profile caption | "The solicitation was analysed once and frozen; that's why rebuilding gives the identical team. I can edit the areas." |
| 8 | Expand **Prompt template**; show the slots | "This is the user-defined template. It shapes the explanation, never who is on the team." |
| 9 | Chat: `swap <member> for someone in Chemistry` | "A follow-up is one bounded step: a rule router, a validated constraint, then re-select, re-explain and re-verify." |
| 10 | Chat: `why is <PI> the PI?` | "Questions get grounded answers from this team's evidence, with citations checked." |
| 11 | Refresh the browser | "The session is persisted to disk, so a refresh restores everything." |
| 12 | Click **Approve this team** | "Human approval checkpoint. The approval log is never fed back into scoring." |
| 13 | Optional: a no-match example (an arts solicitation) | "With no strong evidence, it says so instead of inventing a team, and makes no LLM call." |
| 14 | Evaluation page | "Hard invariants on frozen, held-out and adversarial solicitations: reproducibility, injection, malformed API." |
