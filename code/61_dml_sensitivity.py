"""Propensity clipping, trimming, overlap and fixed-effects sensitivity for the EW-DRPL application.

Three outcome/shock pairs, always with treatment T_res (column "T" in the frame of code 31):
  A  yields:            outcome dly,            shock hotm,  sbar hotm_sd_i
  B  yields, annual:    outcome dly,            shock shock, sbar shock_sd_i
  C  agricultural VA:   outcome agri_growth_v,  shock hotm,  sbar hotm_sd_i

Each pair is fitted once with 200 fold seeds (42 to 241) using n_jobs = 2. The slope fits
m1, m0 and the orthogonal score psi_star do not depend on the propensity, so the doubly robust
score is rebuilt for every clipping rule from the stored components:

    Gamma = m1 - m0 + T (psi_star - m1)/e - (1 - T) (psi_star - m0)/(1 - e),  e = clip(e_hat, lo, 1 - lo)

The stored e_hat in EWDRPL.scores_ is clipped at the fit's e_clip (0.01, 0.99), so the unclipped
propensity is recomputed with the same folds, learner and covariates (ewdrpl.nuisance.crossfit_propensity
with clip (0, 1)) and checked against the stored clipped value.

Outputs (repository root):
  results/jeas/dml_sensitivity.csv   estimates, SEs, CIs, sample sizes and year ranges
  results/jeas/dml_overlap.csv       clipping, trimming and effective-sample-size diagnostics
  results/jeas/dml_splits.csv        estimate and SE of every single sample split

Histogram gradient boosting gives different trees in different scikit-learn releases, so the script
stops unless the version is the one in requirements-jeas.txt (--any-version overrides this).
--check refits two splits per pair, compares them with dml_splits.csv and exits with an error if they differ.

Run (one pair per process, sequentially so that at most two joblib workers run at a time):
  OMP_NUM_THREADS=1 python code/61_dml_sensitivity.py --pair A
  OMP_NUM_THREADS=1 python code/61_dml_sensitivity.py --pair B
  OMP_NUM_THREADS=1 python code/61_dml_sensitivity.py --pair C
  OMP_NUM_THREADS=1 python code/61_dml_sensitivity.py --combine
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("agri", HERE / "31_application_agri.py")
agri = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agri)

from ewdrpl.nuisance import crossfit_propensity, default_classifier, make_folds  # noqa: E402
from ewdrpl.scores import dr_score  # noqa: E402

OUT = ROOT / "results" / "jeas"
PARTS = OUT / "dml_parts"
N_JOBS = 2
SEEDS = list(range(42, 242))   # 200 sample splits
SKLEARN = "1.10.0"
E_FIT = (0.01, 0.99)          # e_clip used in the single fit per pair (stored e_hat is clipped here)
LOS = [0.01, 0.05, 0.10]      # clipping rules lo: e = clip(e_hat, lo, 1 - lo)
TRIM = (0.1, 0.9)             # trimming rule: drop observations with e_hat outside [0.1, 0.9]
Z95 = 1.96
PAIRS = {
    "A": dict(outcome="dly", shock="hotm", sbar="hotm_sd_i"),
    "B": dict(outcome="dly", shock="shock", sbar="shock_sd_i"),
    "C": dict(outcome="agri_growth_v", shock="hotm", sbar="hotm_sd_i"),
}
CTRL = ["ln_gdppc_l1", "internet_l1", "agri_share_l1", "urban_l1", "ln_pop_l1", "readiness",
        "ln_ai_pc_lag", "precip_shock", "ln_fert_l1"]  # baseline TWFE controls in code 31 (base_temp absorbed by country FE)
SENS_COLS = ["pair", "estimator", "rule", "estimate", "se", "ci_low", "ci_high", "n_obs", "n_countries",
             "year_min", "year_max", "mc_se"]
OV_COLS = ["pair", "rule", "n_obs", "n_countries", "share_clipped_median", "countries_clipped_median",
           "n_treated", "n_control", "ess_treated_median", "ess_control_median"]


def unclipped_propensity(est) -> np.ndarray:
    """Cross-fitted P(T=1|X) before clipping, in the spell order of est.scores_."""
    T = est.scores_["T"].to_numpy(float)
    folds = make_folds(est._groups, K=est.K, seed=est.seed)
    return crossfit_propensity(est._spell_X, T, folds, default_classifier(), clip=(0.0, 1.0))


def mc_se(th, B=2000) -> float:
    """Bootstrap standard error of the median over sample splits (Monte Carlo error of the reported estimate)."""
    rng = np.random.default_rng(0)
    return float(np.std(np.median(rng.choice(th, (B, len(th))), axis=1), ddof=1))


def check(pairs=tuple(PAIRS), seeds=(42, 43), tol=1e-4) -> float:
    """Refit a few splits and compare them with the stored ones; raises SystemExit on a mismatch."""
    ref = pd.read_csv(OUT / "dml_splits.csv")
    ref = ref[ref.rule == "clip lo=0.10"].set_index(["pair", "seed"])
    worst = 0.0
    for p in pairs:
        cfg = PAIRS[p]
        frame, rc = agri.make_frame(agri.load_panel(), outcome=cfg["outcome"], S=cfg["shock"], T="T_res", sbar=cfg["sbar"])
        for s in seeds:
            sc = agri._fit_one(frame, agri.xlist(rc), s, None, None, (0.10, 0.90)).scores_
            m, se = agri.cluster_mean_se(sc["gamma_dr"].to_numpy(float), sc["country"].to_numpy())
            d = max(abs(m - ref.loc[(p, s), "estimate"]), abs(se - ref.loc[(p, s), "se"]))
            worst = max(worst, d)
            print(f"[{p}] seed {s}: {m:.6f} ({se:.6f}); max abs difference {d:.1e}", flush=True)
    if worst > tol:
        raise SystemExit(f"MISMATCH: largest difference {worst:.2e} exceeds {tol}")
    print("MATCH")
    return worst


def kish(w: np.ndarray) -> float:
    return float(w.sum() ** 2 / np.sum(w ** 2)) if len(w) else np.nan


def run_pair(pair: str) -> None:
    cfg = PAIRS[pair]
    panel = agri.load_panel()
    frame, rc = agri.make_frame(panel, outcome=cfg["outcome"], S=cfg["shock"], T="T_res", sbar=cfg["sbar"])
    X = agri.xlist(rc)
    print(f"[{pair}] outcome {cfg['outcome']}, shock {cfg['shock']}, sbar {cfg['sbar']}; "
          f"frame rows {len(frame)}, countries {frame.iso3.nunique()}, years {frame.year.min()}-{frame.year.max()}; "
          f"seeds {len(SEEDS)}", flush=True)
    ests = Parallel(n_jobs=N_JOBS)(delayed(agri._fit_one)(frame, X, s, None, None, E_FIT) for s in SEEDS)

    base = ests[0].scores_
    units = base["unit"].to_numpy()
    groups = base["country"].to_numpy()
    T = base["T"].to_numpy(float)
    years = frame.set_index("uid").loc[units, "year"].to_numpy()
    for e in ests:
        assert np.array_equal(e.scores_["unit"].to_numpy(), units), "unit order differs across seeds"
        assert e.scores_["d"].nunique() == 1, "expected one decile (scalar outcome)"

    # ---- per-seed rebuild of the doubly robust score for every rule
    gam = {lo: [] for lo in LOS}
    e_all, clipped_share = [], {lo: [] for lo in LOS}
    clipped_ctry = {lo: [] for lo in LOS}
    ess_t = {lo: [] for lo in LOS}
    ess_c = {lo: [] for lo in LOS}
    trim_gam, trim_keep, trim_share, trim_ctry, trim_ess_t, trim_ess_c = [], [], [], [], [], []
    max_dev_stored = 0.0
    max_e_dev = 0.0
    for e in ests:
        s = e.scores_
        psi, m1, m0 = s["psi_star"].to_numpy(float), s["m1"].to_numpy(float), s["m0"].to_numpy(float)
        e_un = unclipped_propensity(e)
        max_e_dev = max(max_e_dev, float(np.max(np.abs(np.clip(e_un, *E_FIT) - s["e_hat"].to_numpy(float)))))
        e_all.append(e_un)
        for lo in LOS:
            ec = np.clip(e_un, lo, 1 - lo)
            g = dr_score(psi, T, m1, m0, ec)
            gam[lo].append(g)
            out = (e_un < lo) | (e_un > 1 - lo)
            clipped_share[lo].append(float(out.mean()))
            clipped_ctry[lo].append(int(pd.Series(groups[out]).nunique()))
            ess_t[lo].append(kish(1.0 / ec[T == 1]))
            ess_c[lo].append(kish(1.0 / (1 - ec[T == 0])))
        max_dev_stored = max(max_dev_stored, float(np.max(np.abs(gam[E_FIT[0]][-1] - s["gamma_dr"].to_numpy(float)))))
        keep = (e_un >= TRIM[0]) & (e_un <= TRIM[1])
        trim_keep.append(keep)
        trim_gam.append(dr_score(psi[keep], T[keep], m1[keep], m0[keep], e_un[keep]))
        trim_share.append(float(1 - keep.mean()))
        trim_ctry.append(int(pd.Series(groups[keep]).nunique()))
        trim_ess_t.append(kish(1.0 / e_un[keep & (T == 1)]))
        trim_ess_c.append(kish(1.0 / (1 - e_un[keep & (T == 0)])))

    print(f"[{pair}] check: stored e_hat equals clip(unclipped, 0.01, 0.99) to max abs {max_e_dev:.2e}; "
          f"rebuilt gamma_dr (lo=0.01) equals stored gamma_dr to max abs {max_dev_stored:.2e}", flush=True)

    # ---- estimates
    sens = []
    n_all = len(units)
    n_ctry_all = int(pd.Series(groups).nunique())
    y_min_all, y_max_all = int(years.min()), int(years.max())
    splits = []
    for lo in LOS:
        G = np.stack(gam[lo])                       # seeds x units
        per = [agri.cluster_mean_se(G[s], groups) for s in range(G.shape[0])]
        th = np.array([p_[0] for p_ in per])
        se_s = np.array([p_[1] for p_ in per])
        tm, sa, lo_ci, hi_ci = agri.split_adj(th, se_s)
        obs = np.median(G, axis=0)
        m_obs, se_obs = agri.cluster_mean_se(obs, groups)
        rule = f"clip lo={lo:.2f}"
        splits += [dict(pair=pair, rule=rule, seed=sd, estimate=a_, se=b_) for sd, a_, b_ in zip(SEEDS, th, se_s)]
        sens.append(dict(pair=pair, estimator="EW-DRPL split-adjusted", rule=rule, estimate=tm, se=sa, mc_se=mc_se(th),
                         ci_low=lo_ci, ci_high=hi_ci, n_obs=n_all, n_countries=n_ctry_all,
                         year_min=y_min_all, year_max=y_max_all))
        sens.append(dict(pair=pair, estimator="EW-DRPL observation-level median (country-clustered SE)", rule=rule,
                         estimate=m_obs, se=se_obs, ci_low=m_obs - Z95 * se_obs, ci_high=m_obs + Z95 * se_obs,
                         n_obs=n_all, n_countries=n_ctry_all, year_min=y_min_all, year_max=y_max_all))

    # trimming: per-seed mean over kept observations, then split adjustment
    tper = [agri.cluster_mean_se(trim_gam[s], groups[trim_keep[s]]) for s in range(len(ests))]
    th_t = np.array([p_[0] for p_ in tper])
    se_t = np.array([p_[1] for p_ in tper])
    tm_t, sa_t, lo_t, hi_t = agri.split_adj(th_t, se_t)
    splits += [dict(pair=pair, rule="trim 0.10", seed=sd, estimate=a_, se=b_) for sd, a_, b_ in zip(SEEDS, th_t, se_t)]
    n_kept = np.array([k.sum() for k in trim_keep])
    c_kept = np.array(trim_ctry)
    union = np.any(np.stack(trim_keep), axis=0)
    sens.append(dict(pair=pair, estimator="EW-DRPL trimmed split-adjusted", rule=f"trim e_hat outside [{TRIM[0]}, {TRIM[1]}]",
                     estimate=tm_t, se=sa_t, mc_se=mc_se(th_t), ci_low=lo_t, ci_high=hi_t, n_obs=float(np.median(n_kept)),
                     n_countries=float(np.median(c_kept)), year_min=int(years[union].min()),
                     year_max=int(years[union].max())))
    print(f"[{pair}] trimming: median kept obs {np.median(n_kept)}, median kept countries {np.median(c_kept)}; "
          f"median share dropped {np.median(trim_share):.4f}", flush=True)

    # two-way fixed effects on the same estimation sample as the pair
    f2 = frame.assign(S_x_T=frame["S_spell"] * frame["T"])
    fe_specs = [
        ("TWFE shock alone (country + year FE)", "none (FE only)", ["S_spell"], "S_spell"),
        ("TWFE shock x T_res (country + year FE, baseline controls)", "S_x_T", ["S_spell", "S_x_T", "T"] + CTRL, "S_x_T"),
        ("TWFE shock main effect (same model as shock x T_res row)", "S_spell", ["S_spell", "S_x_T", "T"] + CTRL, "S_spell"),
    ]
    for lab, rule, regs, key in fe_specs:
        res, nobs, nct = agri.twfe(f2, cfg["outcome"], regs, fe="both")
        dd = f2.dropna(subset=[cfg["outcome"]] + regs)
        assert len(dd) == nobs, (len(dd), nobs)
        b, se, _ = res[key]
        sens.append(dict(pair=pair, estimator=lab, rule=rule, estimate=b, se=se, ci_low=b - Z95 * se,
                         ci_high=b + Z95 * se, n_obs=int(len(dd)), n_countries=int(dd["iso3"].nunique()),
                         year_min=int(dd["year"].min()), year_max=int(dd["year"].max())))
        print(f"[{pair}] {lab} [{rule}]: {b:.4f} (SE {se:.4f}), N {len(dd)}, countries {dd['iso3'].nunique()}", flush=True)

    # overlap diagnostics
    ov = []
    for lo in LOS:
        ov.append(dict(pair=pair, rule=f"clip lo={lo:.2f}", n_obs=n_all, n_countries=n_ctry_all,
                       share_clipped_median=float(np.median(clipped_share[lo])),
                       countries_clipped_median=float(np.median(clipped_ctry[lo])),
                       n_treated=int(T.sum()), n_control=int((1 - T).sum()),
                       ess_treated_median=float(np.median(ess_t[lo])),
                       ess_control_median=float(np.median(ess_c[lo]))))
    ov.append(dict(pair=pair, rule=f"trim e_hat outside [{TRIM[0]}, {TRIM[1]}]", n_obs=float(np.median(n_kept)),
                   n_countries=float(np.median(c_kept)), share_clipped_median=float(np.median(trim_share)),
                   countries_clipped_median=float("nan"), n_treated=float(np.median([(k & (T == 1)).sum() for k in trim_keep])),
                   n_control=float(np.median([(k & (T == 0)).sum() for k in trim_keep])),
                   ess_treated_median=float(np.median(trim_ess_t)), ess_control_median=float(np.median(trim_ess_c))))

    PARTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sens, columns=SENS_COLS).to_csv(PARTS / f"sensitivity_{pair}.csv", index=False, float_format="%.6f")
    pd.DataFrame(splits).to_csv(PARTS / f"splits_{pair}.csv", index=False, float_format="%.6f")
    pd.DataFrame(ov, columns=OV_COLS).to_csv(PARTS / f"overlap_{pair}.csv", index=False, float_format="%.6f")
    print(f"[{pair}] wrote part files to {PARTS}", flush=True)


def combine() -> None:
    sens, ov, spl = [], [], []
    for p in PAIRS:
        fs, fo = PARTS / f"sensitivity_{p}.csv", PARTS / f"overlap_{p}.csv"
        if not fs.exists() or not fo.exists():
            raise SystemExit(f"missing part files for pair {p}; run --pair {p} first")
        sens.append(pd.read_csv(fs))
        ov.append(pd.read_csv(fo))
        spl.append(pd.read_csv(PARTS / f"splits_{p}.csv"))
    OUT.mkdir(parents=True, exist_ok=True)
    s = pd.concat(sens, ignore_index=True)
    o = pd.concat(ov, ignore_index=True)
    pd.concat(spl, ignore_index=True).to_csv(OUT / "dml_splits.csv", index=False, float_format="%.6f")
    s.to_csv(OUT / "dml_sensitivity.csv", index=False, float_format="%.6f")
    o.to_csv(OUT / "dml_overlap.csv", index=False, float_format="%.6f")
    print(f"wrote {OUT / 'dml_sensitivity.csv'} ({len(s)} rows) and {OUT / 'dml_overlap.csv'} ({len(o)} rows)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--pair", choices=sorted(PAIRS), help="run one outcome/shock pair and write its part files")
    grp.add_argument("--combine", action="store_true", help="merge the part files of pairs A, B, C")
    grp.add_argument("--check", action="store_true", help="refit two splits per pair and compare with dml_splits.csv")
    parser.add_argument("--any-version", action="store_true", help="run with another scikit-learn version")
    args = parser.parse_args()
    if sklearn.__version__ != SKLEARN and not (args.any_version or args.combine):
        raise SystemExit(f"scikit-learn {sklearn.__version__} found, {SKLEARN} required; see requirements-jeas.txt")
    if args.check:
        check()
    elif args.combine:
        combine()
    else:
        run_pair(args.pair)
