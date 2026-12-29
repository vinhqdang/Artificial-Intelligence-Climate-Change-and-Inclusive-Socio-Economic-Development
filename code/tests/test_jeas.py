"""Reproducibility checks for the JEAS allocation and DML results.

Definitions come from code/60_jeas_allocation.py and code/65_jeas_budget_sample.py, which are
executed up to the results tables, so the tests recompute the CSVs in results/jeas/ rather than
trusting them. The DML check (test_dml_splits) refits a split and is marked slow.
"""

import importlib.util
import os
import re
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"  # set before scikit-learn is imported

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
OUT = ROOT / "results" / "jeas"
READ = dict(keep_default_na=False, na_values=[""])
TOL = 1e-9
POP_SAMPLES = {"All 126": "full", "EMDE 86": "em", "EMDE excl. China and India": "em2"}


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def bs():
    return _load("budget_sample", CODE / "65_jeas_budget_sample.py")


@pytest.fixture(scope="module")
def g(bs):
    return bs.definitions(bs.SRC)


@pytest.fixture(scope="module")
def samples(g):
    return {"All 126, k=37": (g["full"], 37), "EMDE 86, k=25": (g["em"], 25),
            "EMDE excl. China and India, k=25": (g["em2"], 25)}


@pytest.fixture(scope="module")
def roots():
    text = (CODE / "60_jeas_allocation.py").read_text()
    ns = {"np": np, "brentq": brentq}
    exec(text[text.index("def roots("):text.index("# inequality-aversion")], ns)
    return ns["roots"]


def test_scikit_learn_version():
    import sklearn

    pin = re.search(r"^scikit-learn==(\S+)", (ROOT / "requirements-jeas.txt").read_text(), re.M).group(1)
    assert sklearn.__version__ == pin


def test_table_one(g, samples):
    tab = pd.read_csv(OUT / "alloc_rules.csv", **READ)
    bad = []
    for sn, (d, k) in samples.items():
        for eps in (0, 1):
            m = g["mass"](d, eps)
            for rule, f in g["RULES"].items():
                row = tab[(tab["sample"] == sn) & (tab["rule"] == rule)]
                assert len(row) == 1, (sn, rule)
                got = 100 * m[g["top"](f(d), k)].sum()
                want = row[f"eps{eps}"].item()
                if abs(got - want) > 1e-4:
                    bad.append((sn, rule, eps, got, want))
    assert not bad, bad


def test_table_two(g):
    tab = pd.read_csv(OUT / "alloc_population_budget.csv", **READ)
    tab = tab[np.isclose(tab["pop_share"], .3)]
    bad = []
    for sn, key in POP_SAMPLES.items():
        d = g[key]
        for eps in (0, 1):
            m = g["mass"](d, eps)
            for rule, f in g["RULES"].items():
                row = tab[(tab["sample"] == sn) & (tab["rule"] == rule)]
                assert len(row) == 1, (sn, rule)
                got = g["cov_pop"](f(d), d, m, .3)
                want = row[f"eps{eps}"].item()
                if abs(got - want) > 1e-4:
                    bad.append((sn, rule, eps, got, want))
    assert not bad, bad


def test_single_rules_dominate(bs, g):
    for sn, key in [("All 126", "full"), ("EMDE 86", "em"), ("EMDE excl. China and India", "em2")]:
        d = g[key]; n = len(d); pw = d["pop"].to_numpy(float)
        ORD = {r: bs.order(g["RULES"][r](d)) for r in bs.RES + bs.SIMPLE}
        for eps in (0, 1):
            m = g["mass"](d, eps)
            # equal cost: every number of countries k = 1..n
            workers = np.cumsum(100 * m[ORD["Agricultural-workers-first"]])
            for r in bs.RES:
                assert (workers >= np.cumsum(100 * m[ORD[r]]) - TOL).all(), (sn, eps, r)
            # population budget: every breakpoint in [0.01, 0.99]
            B = bs.breakpoints(ORD.values(), pw, .01, .99)
            agri = bs.fcov(ORD["Most-agricultural-first"], pw, m, B)
            for r in bs.RES:
                assert (bs.fcov(ORD[r], pw, m, B) - agri).max() <= TOL, (sn, eps, r)


@pytest.mark.parametrize("sample,k,expected", [("All 126", 37, 1.0627), ("All 126", 41, 0.99825),
                                               ("All 126", 42, 0.23047), ("EMDE 86", 25, 1.51519)])
def test_switching_values(g, sample, k, expected):
    d = g[POP_SAMPLES[sample]]
    tab = pd.read_csv(OUT / "alloc_threshold.csv", **READ)
    csv = tab[(tab["sample"] == sample) & (tab["k"] == k)]["eps_star"].item()
    ot = np.argsort(-d.K.to_numpy(), kind="mergesort")
    op = np.argsort(d.ln_gdppc.to_numpy(), kind="mergesort")

    def D(e):
        m = g["mass"](d, e)
        return m[ot[:k]].sum() - m[op[:k]].sum()

    recomputed = brentq(D, 0, 2)
    assert csv == pytest.approx(expected, abs=1e-4)
    assert recomputed == pytest.approx(csv, abs=1e-4)


def test_roots(roots):
    x = np.linspace(0, 2, 21)                       # contains 1.0 exactly
    assert roots(lambda e: e - 1.0, x, x - 1.0) == pytest.approx([1.0], abs=1e-12)  # grid root found once
    z = (x - 1.0) ** 2                              # tangency at 1.0: no sign change, not counted
    assert roots(lambda e: (e - 1.0) ** 2, x, z) == []
    f = lambda e: (e - .503) * (e - 1.497)          # two roots off the grid
    x = np.linspace(0, 2, 201)
    r = roots(f, x, f(x))
    assert len(r) == 2 and r == pytest.approx([.503, 1.497], abs=1e-8)


@pytest.mark.slow
def test_dml_splits():
    if not (OUT / "dml_splits.csv").exists():
        pytest.skip("results/jeas/dml_splits.csv not produced yet")
    dml = _load("dml_sensitivity", CODE / "61_dml_sensitivity.py")
    try:
        dml.check(pairs=("A", "B", "C"), seeds=(42,))
    except SystemExit as e:
        pytest.fail(f"DML split check failed: {e}")
