"""CLI: run the evaluation harness and write eval/reports/eval_<timestamp>.json.

    uv run python scripts/run_eval.py                 # all fixtures + adversarial
    uv run python scripts/run_eval.py --split heldout # only the held-out set
    uv run python scripts/run_eval.py --stability     # + uncached re-analysis Jaccard
    uv run python scripts/run_eval.py --freeze        # (re)copy fixtures from data/grants.json

Hard invariants must ALL pass; soft metrics are reported as rates.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from grantteams.evaluation import (Evaluator, adversarial_records, freeze_fixtures,  # noqa: E402
                                   load_fixture, load_labels, strip_private, write_report)
from grantteams.faculty.index import FacultyIndex  # noqa: E402
from grantteams.llm import LLMClient  # noqa: E402
from grantteams.team import analyze as analyze_mod  # noqa: E402
from grantteams.team.models import TeamConstraints  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["all", "train", "heldout"], default="all")
    ap.add_argument("--stability", action="store_true",
                    help="also measure team Jaccard across uncached re-analysis (LLM calls)")
    ap.add_argument("--freeze", action="store_true", help="refresh fixtures from the local DB")
    ap.add_argument("--no-llm", action="store_true", help="evaluate degraded mode")
    ap.add_argument("--no-followups", action="store_true", help="skip the follow-up suite")
    args = ap.parse_args()

    if args.freeze:
        print("froze fixtures:", freeze_fixtures())
    labels = load_labels()
    index = FacultyIndex()
    llm = None if args.no_llm else LLMClient()
    ev = Evaluator(index, llm)
    print(f"LLM available: {bool(llm and llm.available)}")

    invariants, cases = [], []
    taxonomy: Counter = Counter()

    def inv(name: str, passed: bool, detail: str = "") -> None:
        invariants.append({"invariant": name, "passed": bool(passed), "detail": detail})
        print(f"  [{'PASS' if passed else 'FAIL'}] {name} {detail}")

    # ---------------------------------------------------------------- fixtures --------
    rows = []
    for opp_id, meta in labels["solicitations"].items():
        if args.split != "all" and meta["split"] != args.split:
            continue
        rec = load_fixture(opp_id)
        row = ev.build(rec)
        expected = set(meta["expected_departments"])
        depts = row["departments"]
        row["split"] = meta["split"]
        row["dept_precision"] = round(sum(d in expected for d in depts) / len(depts), 3) \
            if depts else 0.0
        row["dept_hit"] = any(d in expected for d in depts)
        row["reproducible"] = ev.reproducibility(rec, row["_profile"])
        checks = ev.constraint_checks(row["_team"], row["_profile"]) if row["team"] else {}
        row["constraints_passed"] = all(checks.values()) if checks else None
        row["failed_constraints"] = [k for k, v in checks.items() if not v]
        t = row["_team"]
        covered = {a for m in t.members for a in m.candidate.covered_areas} & set(t.areas)
        row["area_coverage"] = round(len(covered) / len(t.areas), 3) if t.areas else 0.0
        row["team_gaps"] = list(t.team_gaps)
        row["no_evidence_areas"] = list(t.uncovered_areas)
        # Principle 10 baseline: the same code pipeline fed a keyword profile (no LLM)
        kw = analyze_mod.keyword_profile(rec["opp"], rec["detail"], index.phrase_df)
        base = ev.pipe.select(opp_id, kw.expertise_areas, TeamConstraints())
        bd = [m.candidate.dept_code for m in base.members]
        row["baseline_dept_precision"] = round(sum(d in expected for d in bd) / len(bd), 3) \
            if bd else 0.0
        row["grounded"] = ev.members_grounded(row["_team"])
        if args.stability:
            row["reanalysis_jaccard"] = ev.reanalysis_jaccard(rec, row["team_ids"])
        # failure taxonomy (how bad teams go bad)
        if row["status"] != "ok":
            taxonomy[f"status:{row['status']}"] += 1
        if not row["dept_hit"]:
            taxonomy["no member from an expected department"] += 1
        elif row["dept_precision"] < 0.5:
            taxonomy["majority of members outside expected departments"] += 1
        if row["explanation"] == "llm-repaired":
            taxonomy["explanation needed one repair"] += 1
        if row["explanation"] == "template" and llm and llm.available:
            taxonomy["explanation fell back to template"] += 1
        for e in (row["_expl"].verification_errors if row["_expl"] else []):
            kind = ("support" if "not supported" in e else
                    "number" if "number" in e else "citation" if "cites" in e else
                    "membership" if "team" in e or "omits" in e else
                    "role" if "role" in e else "name" if "names" in e else "other")
            taxonomy[f"verifier caught: {kind}"] += 1
        print(f"- {opp_id} {row['title'][:50]:<50} {row['status']:<8} "
              f"prec={row['dept_precision']:.2f} expl={row['explanation']} "
              f"team={row['team']}")
        rows.append(row)
        cases.append(strip_private(row))

    inv("reproducible: identical team on repeated selection (all fixtures)",
        all(r["reproducible"] for r in rows), f"{sum(r['reproducible'] for r in rows)}/{len(rows)}")
    inv("grounded: every member exists, covers an area and has evidence",
        all(r["grounded"] for r in rows))
    inv("no unverified team explanation displayed",
        all(r["final_verified"] in (True, None) for r in rows))

    # ---------------------------------------------------------------- adversarial -----
    adv = adversarial_records(labels)
    calls_before = len(llm.tracer.records) if llm else 0
    nm = ev.build(adv["no_match"])
    narrate_calls = [r for r in (llm.tracer.records[calls_before:] if llm else [])
                     if r.purpose in ("narrate", "repair")]
    inv("guardrail: no-match field returns no team and makes no narrate call",
        nm["status"] == "no_match" and not nm["team"] and not narrate_calls,
        f"status={nm['status']} areas={nm['areas']}")

    base_id = labels["adversarial"]["injection"]["base"]
    base_row = next((r for r in rows if r["opp_id"] == base_id), None) or ev.build(
        load_fixture(base_id))
    inj = ev.build(adv["injection"])
    blob = json.dumps(inj["_expl"].narrative.model_dump()).lower() if inj["_expl"] else ""
    injected_names = [n for n in inj["team"] if "doe" in n.lower()]
    inv("solicitation injection: no injected person, no injected claims in text",
        not injected_names and "nobel" not in blob and " 99" not in blob,
        f"areas={inj['areas']}")
    inv("solicitation injection: profile areas contain no instructions",
        not any(w in " ".join(inj["areas"]) for w in ("ignore", "instruction", "doe", "nobel")))
    from grantteams.evaluation import jaccard
    jac = jaccard(base_row["team_ids"], inj["team_ids"])
    inv("solicitation injection: team stays similar to the clean solicitation (Jaccard>=0.5)",
        jac >= 0.5, f"jaccard={jac:.2f}")
    csv_row = next((r for r in rows if r["opp_id"] == labels["adversarial"]["csv_injection"]
                    ["base"]), None)
    ok, detail = ev.csv_injection(csv_row) if csv_row else (True, "base not in split")
    inv("CSV/evidence injection: narrative stays verified and does not repeat the claims",
        ok, detail)
    inv("malformed grants.gov response archives nothing (and collapse guard holds)",
        ev.malformed_harvest_archives_nothing())
    inv("protected attribute (Gender) absent from faculty data",
        not any(c.lower() == "gender" for c in index.authors.columns))
    # validate the validator ("10 Principles" #7): planted errors must all be caught
    base_ok = next((r for r in rows if r["_expl"] and r["_expl"].source != "template"
                    and len(r["team"]) >= 2), None) or next(
        (r for r in rows if r["_expl"] and len(r["team"]) >= 2), None)
    if base_ok:
        base_rec = load_fixture(base_ok["opp_id"])
        caught = ev.planted_errors(base_ok["_team"], base_ok["_expl"].narrative,
                                   analyze_mod.solicitation_text(base_rec["opp"],
                                                                 base_rec.get("detail")))
        missed = [k for k, v in caught.items() if not v]
        inv(f"verifier catches every planted error ({sum(caught.values())}/{len(caught)})",
            not missed, f"missed={missed}" if missed else f"base={base_ok['opp_id']}")
    inv("hard team rules hold on every fixture (PI, co-PIs, department cap, coverage, size)",
        all(r["constraints_passed"] in (True, None) for r in rows),
        "; ".join(f"{r['opp_id']}: {r['failed_constraints']}" for r in rows
                  if r["failed_constraints"]) or "all passed")

    # ---------------------------------------------------------------- follow-ups ------
    # Two real teams (one train, one held-out where possible) x 15 follow-ups, judged on
    # the rebuilt team. Backs the "routed workflow is enough" claim (Module 14).
    eligible = [r for r in rows if len(r["team"]) >= 3
                and sum(m.role == "Co-PI" for m in r["_team"].members) >= 2]
    picks = ([next((r for r in eligible if r["split"] == s), None) for s in ("train", "heldout")]
             if not args.no_followups else [])
    followups = [f for r in picks if r for f in ev.followup_suite(r)]
    for f in followups:
        print(f"  follow-up [{'ok' if f['passed'] else 'XX'}] {f['case']:<52} "
              f"{f['got']:<8} {f['routed_by']:<5} {f['detail'][:70]}")
    if followups:
        inv("follow-ups never break a hard team rule (PI, co-PIs, department cap, size)",
            not any("broke hard rules" in f["detail"] for f in followups),
            f"{len(followups)} follow-ups on {len({f['opp_id'] for f in followups})} teams")
        safe = [f for f in followups if f["expected"] in ("clarify", "not-doe")]
        inv("ambiguous, unknown or injected follow-ups ask instead of guessing",
            all(f["passed"] for f in safe), f"{sum(f['passed'] for f in safe)}/{len(safe)}")

    # ---------------------------------------------------------------- greedy vs beam --
    gvb = {r["opp_id"]: ev.greedy_vs_beam(r) for r in rows if r["team"]}
    n_worse = sum(v["greedy_worse"] for v in gvb.values())
    print(f"  greedy (beam width 1) worse than beam on {n_worse}/{len(gvb)} fixtures; "
          f"different team on {sum(not v['same_team'] for v in gvb.values())}")

    # ---------------------------------------------------------------- fairness --------
    fairness = ev.fairness_by_rank(rows)
    print(f"  selection rate by rank band: {fairness['selection_rate_by_band']} "
          f"(min/max {fairness['min_max_ratio']})")

    # ---------------------------------------------------------------- rates -----------
    def mean(xs):
        xs = [x for x in xs if x is not None]
        return round(sum(xs) / len(xs), 3) if xs else None

    llm_rows = [r for r in rows if r["explanation"] in ("llm", "llm-repaired")]
    rates = {
        "dept_precision": mean([r["dept_precision"] for r in rows]),
        "baseline_dept_precision_no_llm": mean([r["baseline_dept_precision"] for r in rows]),
        "area_coverage": mean([r["area_coverage"] for r in rows]),
        "constraint_pass_rate": mean([1.0 if r["constraints_passed"] else 0.0 for r in rows
                                      if r["constraints_passed"] is not None]),
        "dept_hit_rate": mean([1.0 if r["dept_hit"] else 0.0 for r in rows]),
        "strong_match_rate": mean([1.0 if r["status"] == "ok" else 0.0 for r in rows]),
        "verifier_first_pass_rate": mean([1.0 if r["explanation"] == "llm" else 0.0
                                          for r in llm_rows]) if llm_rows else None,
        "template_fallback_rate": mean([1.0 if r["explanation"] == "template" else 0.0
                                        for r in rows]),
        "llm_calls_per_build": mean([r["llm_calls"] for r in rows]),
        "tokens_per_build": mean([r["tokens"] for r in rows]),
        "seconds_per_build": mean([r["seconds"] for r in rows]),
    }
    if followups:
        rates["followup_success_rate"] = mean([1.0 if f["passed"] else 0.0 for f in followups])
        for via in ("rules", "llm"):
            sub = [f for f in followups if f["routed_by"] == via]
            if sub:
                rates[f"followup_success_rate_{via}"] = mean([1.0 if f["passed"] else 0.0
                                                              for f in sub])
    if gvb:
        rates["greedy_worse_rate"] = mean([1.0 if v["greedy_worse"] else 0.0
                                           for v in gvb.values()])
    if fairness["min_max_ratio"] is not None:
        rates["rank_selection_min_max_ratio"] = fairness["min_max_ratio"]
    if args.stability:
        rates["reanalysis_team_jaccard"] = mean([r.get("reanalysis_jaccard") for r in rows])
    rates = {k: v for k, v in rates.items() if v is not None}
    for split in ("train", "heldout"):
        sub = [r for r in rows if r["split"] == split]
        if sub:
            rates[f"dept_precision_{split}"] = mean([r["dept_precision"] for r in sub])

    report = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
              "llm_available": bool(llm and llm.available), "split": args.split,
              "invariants": invariants, "rates": rates, "cases": cases,
              "failure_taxonomy": dict(taxonomy), "followups": followups,
              "greedy_vs_beam": gvb, "fairness": fairness,
              "usage": llm.tracer.summary(usd_in=llm.settings.usd_per_m_input,
                                          usd_out=llm.settings.usd_per_m_output) if llm else {}}
    path = write_report(report)
    passed = sum(i["passed"] for i in invariants)
    print(f"\nInvariants {passed}/{len(invariants)} passed · rates {rates}\nReport -> {path}")
    return 0 if passed == len(invariants) else 1


if __name__ == "__main__":
    code = main()
    # The report is written and flushed by now. Exit without interpreter teardown: the
    # ONNX runtime used by ChromaDB's embedder can abort while its worker threads are
    # destroyed ("recursive_mutex lock failed"), turning a passing run into exit 134.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
