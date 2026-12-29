"""Variance-floor sensitivity and fully nested cross-fitting for the EW-DRPL second-stage DML estimator.

Outcome/shock pairs (always with treatment T_res, as in code 61):
  A  yields:            outcome dly,            shock hotm,  sbar hotm_sd_i
  B  yields, annual:    outcome dly,            shock shock, sbar shock_sd_i
  C  agricultural VA:   outcome agri_growth_v,  shock hotm,  sbar hotm_sd_i

Variants reported per pair (split-adjusted over 200 fold seeds, country-clustered SE per seed):
  floor=0.01, floor=0.05, floor=0.10
      v_hat is floored at max(1e-3, frac * Var_train(S)). s_hat, v_hat (unfloored), ell and e_hat
      do not depend on frac and are fitted once per seed; only the floor, psi_raw, m1, m0, psi_star
      and gamma are redone per frac. The share of observations at which the floor binds is the
      median over seeds of mean(v_unfloored < floor).
  nested
      frac = 0.05 only. For each outer country fold k, s_hat, v_hat and ell are cross-fitted again
      on the training rows only (inner country folds, K = 4, seed + 100 + k). psi_raw is formed on
      the training rows from these inner nuisances, m1 and m0 are fitted on the training rows and
      predicted for fold k, while the out-of-fold s_hat, v_hat, ell and e_hat for fold k are kept in
      psi_star and gamma.

The learners, folds, seeds and e_hat clipping are those of ewdrpl (default HistGradientBoosting
learners, K = 5 outer country folds, seeds 42 to 241, e_hat clipped to [0.1, 0.9]).

Outputs:
  results/jeas/dml_parts/floor_nested_{A,B,C}.csv   one part file per pair
  results/jeas/dml_floor_nested.csv                 merged table (--combine)

Run (one pair per process, sequentially, after code 61; each pair uses 2 joblib workers):
  OMP_NUM_THREADS=1 python code/64_dml_floor_nested.py --pair A --time-one-seed
  OMP_NUM_THREADS=1 python code/64_dml_floor_nested.py --pair A
  OMP_NUM_THREADS=1 python code/64_dml_floor_nested.py --pair B
  OMP_NUM_THREADS=1 python code/64_dml_floor_nested.py --pair C
  OMP_NUM_THREADS=1 python code/64_dml_floor_nested.py --combine
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.base import clone  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("agri", HERE / "31_application_agri.py")
agri = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agri)

from ewdrpl.inference import cluster_mean_se  # noqa: E402
from ewdrpl.nuisance import (  # noqa: E402
    crossfit_propensity,
    crossfit_regression,
    default_classifier,
    default_regressor,
    make_folds,
)
from ewdrpl.scores import dr_score  # noqa: E402

OUT = ROOT / "results" / "jeas"
PARTS = OUT / "dml_parts"
N_JOBS = 2
SKLEARN = "1.10.0"
K_OUTER = agri.K_FOLDS        # 5 country folds
K_INNER = 4                   # inner country folds in the nested variant
SEEDS = list(range(42, 242))  # 200 sample splits, as in code 61
E_CLIP = (0.1, 0.9)
V_FLOOR = 1e-3
MAIN_FRAC = 0.05
FRACS = [0.01, 0.05, 0.10]
VARIANTS = [("floor=0.01", 0.01), ("floor=0.05", 0.05), ("floor=0.10", 0.10)]
Z95 = 1.96
PAIRS = {
    "A": dict(outcome="dly", shock="hotm", sbar="hotm_sd_i"),
    "B": dict(outcome="dly", shock="shock", sbar="shock_sd_i"),
    "C": dict(outcome="agri_growth_v", shock="hotm", sbar="hotm_sd_i"),
}
CHECK_ROW = ("EW-DRPL split-adjusted", "clip lo=0.10")  # rows of dml_sensitivity.csv that frac=0.05 must reproduce
COLS = ["pair", "variant", "estimate", "se", "ci_low", "ci_high", "share_floored_median", "n_obs", "n_countries"]


def crossfit_moments(XT, S, folds, groups, seed):
    """Unfloored out-of-fold s_hat and v_hat, plus Var_train(S) of each unit's outer training set.

    Same construction as ewdrpl.nuisance.crossfit_shock_moments, without the floor, so the floor can
    be applied afterwards for any frac. The floor for a unit in fold k is max(V_FLOOR, frac * var_unit).
    """
    reg = default_regressor()
    n = len(S)
    s_hat = np.empty(n)
    v_unf = np.empty(n)
    var_unit = np.empty(n)
    for k in np.unique(folds):
        te = folds == k
        tr = ~te
        XTtr, Str = XT[tr], S[tr]
        inner = make_folds(groups[tr], K=2, seed=seed + int(k))
        resid = np.empty(tr.sum())
        for j in (0, 1):
            fit_idx = inner != j
            pred_idx = inner == j
            m = clone(reg).fit(XTtr[fit_idx], Str[fit_idx])
            resid[pred_idx] = Str[pred_idx] - m.predict(XTtr[pred_idx])
        mv = clone(reg).fit(XTtr, resid ** 2)
        ms = clone(reg).fit(XTtr, Str)
        s_hat[te] = ms.predict(XT[te])
        v_unf[te] = mv.predict(XT[te])
        var_unit[te] = np.var(Str)
    return s_hat, v_unf, var_unit


def floor_of(var_unit, frac):
    return np.maximum(V_FLOOR, frac * var_unit)


def psi_and_gamma(Y, S, T, X, folds, ell, s_hat, v, e):
    """psi_raw, preliminary m1/m0, orthogonal psi_star and AIPW gamma (same as ewdrpl.scores.compute_scores)."""
    reg = default_regressor()
    r = S - s_hat
    psi_raw = (Y - ell) * r / v
    m1 = crossfit_regression(X, psi_raw, folds, reg, train_mask=(T == 1))
    m0 = crossfit_regression(X, psi_raw, folds, reg, train_mask=(T == 0))
    m_T = T * m1 + (1 - T) * m0
    psi_star = m_T + ((Y - ell) * r - m_T * r ** 2) / v
    return dr_score(psi_star, T, m1, m0, e)


def nested_gamma(X, S, T, Y, groups, folds, seed, s_hat, ell, v, e):
    """Fully nested variant at frac = MAIN_FRAC.

    For outer fold k, the nuisances used to form psi_raw are cross-fitted on the training rows only.
    The m1/m0 models are trained on those training-row psi_raw values and predicted for fold k.
    s_hat, v, ell, e for fold k are the original out-of-fold values.
    """
    XT = np.column_stack([X, T])
    reg = default_regressor()
    n = len(Y)
    m1 = np.empty(n)
    m0 = np.empty(n)
    for k in np.unique(folds):
        te = folds == k
        tr = ~te
        s_seed = seed + 100 + int(k)
        inner = make_folds(groups[tr], K=K_INNER, seed=s_seed)
        s_in, v_in_unf, var_in = crossfit_moments(XT[tr], S[tr], inner, groups[tr], s_seed)
        v_in = np.maximum(v_in_unf, floor_of(var_in, MAIN_FRAC))
        ell_in = crossfit_regression(XT[tr], Y[tr], inner, reg)
        psi_in = (Y[tr] - ell_in) * (S[tr] - s_in) / v_in
        Ttr, Xtr = T[tr], X[tr]
        m1[te] = clone(reg).fit(Xtr[Ttr == 1], psi_in[Ttr == 1]).predict(X[te])
        m0[te] = clone(reg).fit(Xtr[Ttr == 0], psi_in[Ttr == 0]).predict(X[te])
    r = S - s_hat
    m_T = T * m1 + (1 - T) * m0
    psi_star = m_T + ((Y - ell) * r - m_T * r ** 2) / v
    return dr_score(psi_star, T, m1, m0, e)


def seed_job(X, S, T, Y, groups, seed, nested=True):
    """All nuisances for one fold seed, the score for each floor, and optionally the nested score."""
    folds = make_folds(groups, K=K_OUTER, seed=seed)
    XT = np.column_stack([X, T])
    s_hat, v_unf, var_unit = crossfit_moments(XT, S, folds, groups, seed)
    ell = crossfit_regression(XT, Y, folds, default_regressor())
    e = np.clip(crossfit_propensity(X, T, folds, default_classifier(), clip=(0.0, 1.0)), *E_CLIP)
    res = {"s_hat": s_hat, "ell": ell, "e": e}
    for frac in FRACS:
        floor = floor_of(var_unit, frac)
        v = np.maximum(v_unf, floor)
        res[f"share_{frac:.2f}"] = float(np.mean(v_unf < floor))
        res[f"gamma_{frac:.2f}"] = psi_and_gamma(Y, S, T, X, folds, ell, s_hat, v, e)
        if frac == MAIN_FRAC:
            res["v"] = v
    if nested:
        res["gamma_nested"] = nested_gamma(X, S, T, Y, groups, folds, seed, s_hat, ell, res["v"], e)
    return res


def summarise(gammas, groups):
    """Per-seed mean and country-clustered SE, then the split adjustment of ewdrpl / code 31."""
    th, se = [], []
    for g in gammas:
        m_, s_ = cluster_mean_se(g, groups)
        th.append(m_)
        se.append(s_)
    tm, sa, lo, hi = agri.split_adj(np.array(th), np.array(se))
    return tm, sa, lo, hi


def load_frame(pair):
    cfg = PAIRS[pair]
    panel = agri.load_panel()
    frame, rc = agri.make_frame(panel, outcome=cfg["outcome"], S=cfg["shock"], T="T_res", sbar=cfg["sbar"])
    assert frame["uid"].is_unique, "one row per spell expected"
    frame = frame.sort_values("uid").reset_index(drop=True)
    cov = agri.xlist(rc)
    arrays = dict(
        X=frame[cov].to_numpy(float),
        S=frame["S_spell"].to_numpy(float),
        T=frame["T"].to_numpy(float),
        Y=frame["Y"].to_numpy(float),
        groups=frame["iso3"].to_numpy(),
    )
    return frame, cov, arrays


def run_pair(pair: str, time_one: bool = False) -> None:
    frame, cov, A = load_frame(pair)
    X, S, T, Y, groups = A["X"], A["S"], A["T"], A["Y"], A["groups"]
    n_obs = len(Y)
    n_ctry = int(pd.unique(groups).size)
    print(f"[{pair}] outcome {PAIRS[pair]['outcome']}, shock {PAIRS[pair]['shock']}; rows {n_obs}, "
          f"countries {n_ctry}, seeds {len(SEEDS)}, outer folds {K_OUTER}, inner folds {K_INNER}", flush=True)

    if time_one:
        t0 = time.time()
        seed_job(X, S, T, Y, groups, SEEDS[0], nested=True)
        print(f"[{pair}] one seed (all variants incl. nested): {time.time() - t0:.1f} s", flush=True)
        return

    # ---- check 1: local nuisances and frac=0.05 floored v reproduce the EWDRPL fit for seed 42
    t0 = time.time()
    est = agri._fit_one(frame, cov, SEEDS[0], None, None, E_CLIP)
    print(f"[{pair}] EWDRPL reference fit (seed {SEEDS[0]}): {time.time() - t0:.1f} s", flush=True)
    sc = est.scores_
    assert np.array_equal(sc["unit"].to_numpy(), frame["uid"].to_numpy()), "unit order differs"

    t0 = time.time()
    results = Parallel(n_jobs=N_JOBS)(delayed(seed_job)(X, S, T, Y, groups, s, True) for s in SEEDS)
    elapsed = time.time() - t0
    print(f"[{pair}] {len(SEEDS)} seeds with {N_JOBS} workers: {elapsed:.1f} s", flush=True)

    r0 = results[0]
    dev = {
        "s_hat": np.max(np.abs(r0["s_hat"] - sc["s_hat"].to_numpy(float))),
        "v_hat(floor 0.05)": np.max(np.abs(r0["v"] - sc["v_hat"].to_numpy(float))),
        "ell": np.max(np.abs(r0["ell"] - sc["ell"].to_numpy(float))),
        "e_hat": np.max(np.abs(r0["e"] - sc["e_hat"].to_numpy(float))),
        "gamma_dr": np.max(np.abs(r0["gamma_0.05"] - sc["gamma_dr"].to_numpy(float))),
    }
    print(f"[{pair}] check vs EWDRPL fit, seed {SEEDS[0]}, max abs deviation: "
          + ", ".join(f"{k} {v:.2e}" for k, v in dev.items()), flush=True)

    # ---- check 2: frac=0.05 reproduces the existing 'clip lo=0.10' row of dml_sensitivity.csv
    rows = []
    share_main = float(np.median([r[f"share_{MAIN_FRAC:.2f}"] for r in results]))
    for label, frac in VARIANTS:
        key = f"gamma_{frac:.2f}"
        tm, sa, lo, hi = summarise([r[key] for r in results], groups)
        share = float(np.median([r[f"share_{frac:.2f}"] for r in results]))
        rows.append(dict(pair=pair, variant=label, estimate=tm, se=sa, ci_low=lo, ci_high=hi,
                         share_floored_median=share, n_obs=n_obs, n_countries=n_ctry))
        if frac == MAIN_FRAC:
            ref = pd.read_csv(OUT / "dml_sensitivity.csv")
            tgt = ref[(ref.pair == pair) & (ref.estimator == CHECK_ROW[0]) & (ref.rule == CHECK_ROW[1])].iloc[0]
            diff = max(abs(tm - tgt.estimate), abs(sa - tgt.se))
            status = "MATCH" if diff < 1e-5 else "MISMATCH"
            print(f"[{pair}] CHECK frac=0.05 vs dml_sensitivity.csv '{CHECK_ROW[0]}' '{CHECK_ROW[1]}': "
                  f"est {tm:.6f} (SE {sa:.6f}) vs {tgt.estimate:.6f} ({tgt.se:.6f}); "
                  f"max abs diff {diff:.2e}: {status}", flush=True)
            if status != "MATCH":
                raise SystemExit(1)

    tm, sa, lo, hi = summarise([r["gamma_nested"] for r in results], groups)
    rows.append(dict(pair=pair, variant="nested", estimate=tm, se=sa, ci_low=lo, ci_high=hi,
                     share_floored_median=share_main, n_obs=n_obs, n_countries=n_ctry))

    for row in rows:
        print(f"[{pair}] {row['variant']:<11} est {row['estimate']:.4f} se {row['se']:.4f} "
              f"CI [{row['ci_low']:.4f}, {row['ci_high']:.4f}] floored {row['share_floored_median']:.4f}",
              flush=True)

    PARTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dict(pair=pair, variant=v, seed=s, estimate=q[0], se=q[1])
                  for v, key in [(l, f"gamma_{f:.2f}") for l, f in VARIANTS] + [("nested", "gamma_nested")]
                  for s, r in zip(SEEDS, results) for q in [cluster_mean_se(r[key], groups)]]
                 ).to_csv(PARTS / f"floor_nested_splits_{pair}.csv", index=False, float_format="%.6f")
    pd.DataFrame(rows, columns=COLS).to_csv(PARTS / f"floor_nested_{pair}.csv", index=False, float_format="%.6f")
    print(f"[{pair}] wrote {PARTS / f'floor_nested_{pair}.csv'}", flush=True)


def combine() -> None:
    parts = []
    for p in PAIRS:
        f = PARTS / f"floor_nested_{p}.csv"
        if not f.exists():
            raise SystemExit(f"missing part file for pair {p}; run --pair {p} first")
        parts.append(pd.read_csv(f))
    df = pd.concat(parts, ignore_index=True)[COLS]
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "dml_floor_nested.csv", index=False, float_format="%.6f")
    print(f"wrote {OUT / 'dml_floor_nested.csv'} ({len(df)} rows)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--pair", choices=sorted(PAIRS), help="run one outcome/shock pair and write its part file")
    grp.add_argument("--combine", action="store_true", help="merge the part files of pairs A, B, C")
    parser.add_argument("--time-one-seed", action="store_true",
                        help="with --pair: time one fold seed (all variants) and exit without writing")
    args = parser.parse_args()
    if sklearn.__version__ != SKLEARN and not args.combine:
        raise SystemExit(f"scikit-learn {sklearn.__version__} found, {SKLEARN} required; see requirements-jeas.txt")
    if args.combine:
        combine()
    else:
        run_pair(args.pair, time_one=args.time_one_seed)
