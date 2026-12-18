"""
Paired tests and shares of src/recourse_stats.py on hand-made rows. No model or data needed.
"""
import pandas as pd
import pytest

from src.recourse_stats import analyse, mcnemar, share


def test_share_and_interval():
    s = share(pd.Series([True] * 30 + [False] * 70))
    assert s["share"] == 0.3 and s["n"] == 100
    assert s["low"] < 0.3 < s["high"]
    assert share(pd.Series([], dtype=bool)) is None


def test_mcnemar_counts_only_disagreements():
    a = pd.Series([True, True, True, True, True, False, True])
    b = pd.Series([False, False, False, False, False, False, True])
    r = mcnemar(a, b)
    assert (r["only_first"], r["only_second"]) == (5, 0)
    assert r["p"] == pytest.approx(2 * 0.5 ** 5)          # exact two-sided test on 5 discordant pairs
    assert mcnemar(a, a)["p"] == 1.0


def test_same_applicants_uses_only_those_with_both_options():
    def row(i, method, found, holds, cost):
        return {"tier": "t", "row": i, "method": method, "found": found, "plausible": found, "robust": found,
                "holds_own": holds, "n_models": 5, "base_holds_own": 0, "cost": cost}
    rows = [row(1, "proposed", True, 5, .1), row(2, "proposed", True, 2, .1), row(3, "proposed", True, 1, .1),
            row(1, "proposed_ensemble", True, 5, .2), row(2, "proposed_ensemble", True, 5, .3),
            row(3, "proposed_ensemble", False, None, None)]
    r = analyse(pd.DataFrame(rows))["t"]
    same = r["same_applicants"]["proposed_ensemble vs proposed"]
    assert same["n"] == 2                                  # applicant 3 has no ensemble-robust option
    assert same["holds_first"]["share"] == 1.0 and same["holds_second"]["share"] == 0.5
    assert r["shares"]["proposed"]["holds_of_found"]["share"] == pytest.approx(1 / 3, abs=1e-4)
    assert r["shares"]["proposed_ensemble"]["usable_holds"]["share"] == pytest.approx(2 / 3, abs=1e-4)
