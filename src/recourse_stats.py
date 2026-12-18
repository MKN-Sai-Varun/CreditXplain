"""
Uncertainty and paired tests for the recourse evaluation.

For each sample (development: the default run of src/recourse_eval.py;
confirmation: its --confirm run on new applicants) and each tier:
  shares  - found, usable, holds on all held-out models, usable and holds, with
            95% Wilson intervals
  tests   - exact McNemar tests on "usable and holds", applicant by applicant
  same_applicants - ensemble-robust against standard options, only on applicants
            for whom both methods found one. Comparing the plain shares mixes the
            effect of the rule with the easier applicants it selects.

Run: python3 -m src.recourse_stats
Writes reports/recourse_statistics.json.
"""
import json
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

SAMPLES = {"development": Path("reports/recourse_evaluation_per_applicant.csv"),
           "confirmation": Path("reports/recourse_confirmation_per_applicant.csv")}
REPORT = Path("reports/recourse_statistics.json")
PAIRS = [("hybrid", "proposed_with_wait"), ("hybrid", "random"), ("hybrid", "previous"), ("hybrid", "dice"),
         ("proposed_ensemble", "proposed"), ("proposed_ensemble", "random")]
SAME = [("proposed_ensemble", "proposed"), ("proposed_ensemble_with_wait", "proposed_with_wait")]


def share(flags):
    """Share of True with a 95% Wilson interval."""
    k, n = int(flags.sum()), int(len(flags))
    if n == 0:
        return None
    ci = binomtest(k, n).proportion_ci(method="wilson")
    return {"share": round(k / n, 6), "low": round(float(ci.low), 6), "high": round(float(ci.high), 6), "n": n}


def mcnemar(a, b):
    """Exact McNemar test on paired booleans: cases only a wins, only b wins, two-sided p."""
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n = only_a + only_b
    return {"only_first": only_a, "only_second": only_b,
            "p": float(binomtest(only_a, n).pvalue) if n else 1.0}


def outcomes(rows):
    """One row per applicant with found / usable / holds / usable_holds as plain booleans."""
    r = rows.set_index("row")
    found = r["found"].astype(bool)
    usable = found & (r["plausible"] == True) & (r["robust"] == True)  # noqa: E712
    holds = found & (r["holds_own"] == r["n_models"])
    return pd.DataFrame({"found": found, "usable": usable, "holds": holds, "usable_holds": usable & holds,
                         "cost": r["cost"], "base_holds": r["base_holds_own"] == r["n_models"],
                         "base_any": r["base_holds_own"] > 0})


def analyse(df):
    out = {}
    for tier, g in df.groupby("tier"):
        m = {name: outcomes(x) for name, x in g.groupby("method")}
        any_method = next(iter(m.values()))
        out[tier] = {
            "unchanged_applicant": {"better_band_on_all_models": share(any_method["base_holds"]),
                                    "better_band_on_any_model": share(any_method["base_any"])},
            "shares": {name: {"found": share(x["found"]), "usable": share(x["usable"]),
                              "holds_of_found": share(x.loc[x["found"], "holds"]),
                              "usable_holds": share(x["usable_holds"])} for name, x in m.items()},
            "tests": {}, "same_applicants": {}}
        for a, b in PAIRS:
            if a in m and b in m:
                ids = m[a].index.intersection(m[b].index)
                out[tier]["tests"][f"{a} vs {b}"] = mcnemar(m[a].loc[ids, "usable_holds"], m[b].loc[ids, "usable_holds"])
        for a, b in SAME:
            if a in m and b in m:
                ids = m[a].index[m[a]["found"]].intersection(m[b].index[m[b]["found"]])
                x, y = m[a].loc[ids], m[b].loc[ids]
                out[tier]["same_applicants"][f"{a} vs {b}"] = {
                    "n": int(len(ids)), "holds_first": share(x["holds"]), "holds_second": share(y["holds"]),
                    "cost_first": round(float(x["cost"].mean()), 3), "cost_second": round(float(y["cost"].mean()), 3),
                    **mcnemar(x["holds"], y["holds"])}
    return out


def main():
    result = {name: analyse(pd.read_csv(path)) for name, path in SAMPLES.items() if path.exists()}
    REPORT.write_text(json.dumps(result, indent=2))
    for name, tiers in result.items():
        for tier, r in tiers.items():
            print(f"== {name} / {tier}")
            for m, s in r["shares"].items():
                u = s["usable_holds"]
                print(f"  {m:28s} found {s['found']['share']:.3f}  usable {s['usable']['share']:.3f}  "
                      f"holds {s['holds_of_found']['share']:.3f}  usable+holds {u['share']:.3f} [{u['low']:.3f}, {u['high']:.3f}]")
            for k, v in {**r["tests"], **r["same_applicants"]}.items():
                extra = f" n={v['n']} {v['holds_first']['share']:.3f} vs {v['holds_second']['share']:.3f} cost {v['cost_first']} vs {v['cost_second']}" if "n" in v else ""
                print(f"  {k}: {v['only_first']}/{v['only_second']} p={v['p']:.4g}{extra}")


if __name__ == "__main__":
    main()
