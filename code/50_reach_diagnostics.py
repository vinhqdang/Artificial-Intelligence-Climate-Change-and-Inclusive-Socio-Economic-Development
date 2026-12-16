"""Reach diagnostics for research-based versus vulnerability-based allocation.

Uses the same country frame and exposure index as `31_application_agri.py --exposure-shares`.
Outputs (results/reach/):
  correlations.csv      Spearman rank correlations between climate-AI research capacity and
                        exposure components across policy-sample countries.
  concentration.csv     Concentration index of agricultural heat exposure across countries ranked
                        by research capacity, with country-bootstrap 95% intervals.
  coverage_excl.csv     Coverage shares at the 30% budget, full sample and excluding China and India.
  coverage_region.csv   Number of countries selected by each rule, by World Bank region.
  concentration_curve.pdf/.png  Cumulative exposure share by research rank.
Run from the repository root: python code/50_reach_diagnostics.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
spec = importlib.util.spec_from_file_location("agri", ROOT / "code" / "31_application_agri.py")
agri = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agri)

OUT = ROOT / "results" / "reach"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
K = 0.3


def exposure_mass(c: pd.DataFrame, eps: float, mode: str) -> np.ndarray:
    """Equity-weighted exposure mass per country (sums to 1), as in agri.exposure_shares."""
    w = c["pop"].to_numpy(float)
    w = w / w.sum()
    income = c[agri.DEC].to_numpy(float)
    a = c["agri"].to_numpy(float)
    if mode == "bottom":
        expo = np.clip(10 * a[:, None] - np.arange(len(agri.DEC)), 0, 1)
    else:
        expo = np.broadcast_to(a[:, None], income.shape)
    mass = agri.benefit_from_gamma(expo, agri.atkinson_weights(income, eps, w),
                                   c["s_bar"].to_numpy(float), w)
    return mass / mass.sum()


def concentration_index(x: np.ndarray, rank_var: np.ndarray) -> float:
    """Concentration index of x across units ranked by rank_var (ascending), unit weights.
    Positive: x concentrated among high-rank_var units; negative: among low-rank_var units."""
    order = np.argsort(rank_var, kind="mergesort")
    n = len(x)
    r = np.empty(n)
    r[order] = (np.arange(1, n + 1) - 0.5) / n
    return float(2 * np.cov(x, r, bias=True)[0, 1] / x.mean())


def coverage(c: pd.DataFrame, k: float) -> pd.DataFrame:
    m0 = exposure_mass(c, 0.0, "uniform")
    m1b = exposure_mass(c, 1.0, "bottom")
    m1u = exposure_mass(c, 1.0, "uniform")
    rules = {"Research-first": c["ln_kpc_lag"].to_numpy(),
             "Poorest-first": -c["ln_gdppc"].to_numpy(),
             "Most-agricultural-first": c["agri"].to_numpy(),
             "Exposure-first (epsilon=0)": m0}
    asean = ["VNM", "IDN", "PHL", "THA", "MYS", "LAO", "MMR", "KHM"]
    rows = []
    for name, rank in rules.items():
        sel = agri.topk_policy(rank, k)
        rows.append({"rule": name, "countries": int(sel.sum()), "eligible": len(c),
                     "emdes": int(c["emde"].to_numpy()[sel].sum()),
                     "eps0_pct": 100 * m0[sel].sum(), "eps1_bottom_pct": 100 * m1b[sel].sum(),
                     "eps1_uniform_pct": 100 * m1u[sel].sum(),
                     "asean_selected": " ".join(i for i in c.index[sel] if i in asean)})
    rows.append({"rule": "Random (expected)", "countries": int(np.floor(k * len(c) + 1e-9)),
                 "eligible": len(c), "emdes": np.floor(k * len(c) + 1e-9) * c["emde"].mean(),
                 "eps0_pct": 100 * np.floor(k * len(c) + 1e-9) / len(c),
                 "eps1_bottom_pct": 100 * np.floor(k * len(c) + 1e-9) / len(c),
                 "eps1_uniform_pct": 100 * np.floor(k * len(c) + 1e-9) / len(c), "asean_selected": ""})
    return pd.DataFrame(rows)


def main() -> None:
    panel = agri.load_panel()
    frame, _ = agri.make_frame(panel)
    c = agri.policy_country_frame(frame, panel)
    n = len(c)
    m0 = exposure_mass(c, 0.0, "uniform")
    m1 = exposure_mass(c, 1.0, "bottom")
    research = c["ln_kpc_lag"].to_numpy(float)

    # 1. Rank correlations
    rows = []
    for lab, v in [("Exposure share (epsilon=0)", m0), ("Exposure share (epsilon=1, bottom-first)", m1),
                   ("Agricultural employment share", c["agri"].to_numpy(float)),
                   ("Log GDP per capita", c["ln_gdppc"].to_numpy(float)),
                   ("Hottest-month variability", c["s_bar"].to_numpy(float))]:
        rho, p = spearmanr(research, v)
        rows.append({"variable": lab, "spearman_rho": rho, "p_value": p, "countries": n})
    pd.DataFrame(rows).to_csv(OUT / "correlations.csv", index=False, float_format="%.4f")

    # 2. Concentration index with country bootstrap
    rng = np.random.default_rng(SEED)
    rows = []
    for lab, v in [("epsilon=0", m0), ("epsilon=1, bottom-first", m1)]:
        ci0 = concentration_index(v, research)
        boot = []
        for _ in range(2000):
            idx = rng.integers(0, n, n)
            boot.append(concentration_index(v[idx], research[idx]))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({"exposure": lab, "concentration_index": ci0, "ci_low": lo, "ci_high": hi,
                     "countries": n})
    pd.DataFrame(rows).to_csv(OUT / "concentration.csv", index=False, float_format="%.4f")

    # 3. Coverage, full sample and excluding China and India
    full = coverage(c, K).assign(sample="All countries")
    excl = coverage(c.drop(index=[i for i in ["CHN", "IND"] if i in c.index]), K)
    excl = excl.assign(sample="Excluding China and India")
    pd.concat([full, excl]).to_csv(OUT / "coverage_excl.csv", index=False, float_format="%.2f")

    # 4. Selected countries by region
    rules = {"Research-first": research, "Poorest-first": -c["ln_gdppc"].to_numpy(),
             "Most-agricultural-first": c["agri"].to_numpy()}
    reg = pd.DataFrame({name: pd.Series(c["region"].to_numpy()[agri.topk_policy(r, K)]).value_counts()
                        for name, r in rules.items()}).fillna(0).astype(int)
    reg["Eligible"] = c["region"].value_counts()
    reg.to_csv(OUT / "coverage_region.csv")

    # 5. Concentration curve
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = np.argsort(-research, kind="mergesort")
    x = np.arange(0, n + 1) / n
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for v, lab, ls in [(m0, r"Exposure, $\epsilon=0$", "-"), (m1, r"Exposure, $\epsilon=1$ (bottom-first)", "--")]:
        ax.plot(x, np.concatenate([[0], np.cumsum(v[order])]), ls, color="black", lw=1.4, label=lab)
    ax.plot([0, 1], [0, 1], ":", color="grey", lw=1, label="Equal distribution")
    ax.axvline(agri.topk_policy(research, K).sum() / n, color="grey", lw=0.8)
    ax.set_xlabel("Cumulative share of countries, ranked by climate-AI research per person (highest first)")
    ax.set_ylabel("Cumulative share of agricultural heat exposure")
    ax.xaxis.label.set_size(8)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"concentration_curve.{ext}", dpi=300)
    print((OUT / "correlations.csv").read_text())
    print((OUT / "concentration.csv").read_text())
    print((OUT / "coverage_excl.csv").read_text())
    print((OUT / "coverage_region.csv").read_text())


if __name__ == "__main__":
    main()
