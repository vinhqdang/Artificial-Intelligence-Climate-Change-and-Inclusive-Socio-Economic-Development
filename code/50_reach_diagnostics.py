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


if __name__ == "__main__" and "--alternatives" not in sys.argv and "--robustness" not in sys.argv and "--budgets" not in sys.argv:
    main()


# ---------------------------------------------------------------------------------------------
# Alternative definitions of research capacity (added after editorial review)
# ---------------------------------------------------------------------------------------------
def total_stock(delta: float = 0.15, year: int = 2022) -> pd.Series:
    """Depreciated climate-AI publication stock (not per person) at `year`, by ISO3."""
    cy = pd.read_csv(ROOT / "data" / "processed" / "country_year_v2.csv",
                     keep_default_na=False, na_values=[""])
    cy = cy[cy["year"] <= year].sort_values(["iso3", "year"])
    def stock(g):
        w = (1 - delta) ** (year - g["year"].to_numpy())
        return float(np.nansum(g["climai_works"].to_numpy(float) * w))
    return cy.groupby("iso3")[["year", "climai_works"]].apply(stock)


def alternative_rules(k: float = K, n_perm: int = 2000) -> pd.DataFrame:
    panel = agri.load_panel()
    frame, _ = agri.make_frame(panel)
    c = agri.policy_country_frame(frame, panel)
    c["K_total"] = total_stock().reindex(c.index).fillna(0.0)
    x = c["ln_gdppc"].to_numpy(float)
    X = np.column_stack([np.ones_like(x), x, x ** 2, x ** 3])
    y = c["ln_kpc_lag"].to_numpy(float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    c["res_beyond_income"] = y - X @ beta
    r2 = 1 - np.var(c["res_beyond_income"]) / np.var(y)
    out = []
    for sample, d in [("All countries", c), ("Excluding China and India", c.drop(index=["CHN", "IND"]))]:
        m0 = exposure_mass(d, 0.0, "uniform")
        m1 = exposure_mass(d, 1.0, "bottom")
        rules = {"Research per person": d["ln_kpc_lag"], "Total research stock": d["K_total"],
                 "Research beyond income": d["res_beyond_income"],
                 "Poorest-first": -d["ln_gdppc"], "Exposure-first": pd.Series(m0, index=d.index)}
        for name, r in rules.items():
            sel = agri.topk_policy(r.to_numpy(float), k)
            out.append({"sample": sample, "rule": name, "emdes": int(d["emde"].to_numpy()[sel].sum()),
                        "eps0_pct": 100 * m0[sel].sum(), "eps1_bottom_pct": 100 * m1[sel].sum(),
                        "selected": " ".join(d.index[sel])})
        # Permutation null: research per person shuffled within income deciles
        rng = np.random.default_rng(SEED)
        dec = pd.qcut(d["ln_gdppc"], 10, labels=False).to_numpy()
        base = d["ln_kpc_lag"].to_numpy(float)
        sims0, sims1 = [], []
        for _ in range(n_perm):
            r = base.copy()
            for g in np.unique(dec):
                ix = np.where(dec == g)[0]
                r[ix] = rng.permutation(r[ix])
            sel = agri.topk_policy(r, k)
            sims0.append(100 * m0[sel].sum())
            sims1.append(100 * m1[sel].sum())
        out.append({"sample": sample, "rule": "Research per person, shuffled within income deciles (mean)",
                    "emdes": np.nan, "eps0_pct": np.mean(sims0), "eps1_bottom_pct": np.mean(sims1),
                    "selected": f"5-95 pct eps0 [{np.percentile(sims0, 5):.1f}, {np.percentile(sims0, 95):.1f}]"})
        # Rank correlations of research beyond income with exposure
        rho0 = spearmanr(d["res_beyond_income"], m0)
        rho1 = spearmanr(d["res_beyond_income"], m1)
        out.append({"sample": sample, "rule": "Spearman: research beyond income vs exposure",
                    "emdes": np.nan, "eps0_pct": rho0[0], "eps1_bottom_pct": rho1[0],
                    "selected": f"p={rho0[1]:.3f}, {rho1[1]:.3f}; income R2={r2:.3f}"})
    res = pd.DataFrame(out)
    res.to_csv(OUT / "alternative_rules.csv", index=False, float_format="%.3f")
    return res


if __name__ == "__main__" and "--alternatives" in sys.argv:
    print(alternative_rules().drop(columns="selected").to_string())


# ---------------------------------------------------------------------------------------------
# Robustness grid (JEAS revision): exposure index variants x research-stock depreciation
# ---------------------------------------------------------------------------------------------
def per_person_stock(delta: float) -> pd.Series:
    """Mean over 2000-2023 of log(1 + K_{t-1} / pop_{t-1} in millions), by ISO3."""
    cy = pd.read_csv(ROOT / "data" / "processed" / "country_year_v2.csv",
                     keep_default_na=False, na_values=[""]).sort_values(["iso3", "year"])
    out = {}
    for iso, g in cy.groupby("iso3"):
        c = g["climai_works"].to_numpy(float)
        c = np.nan_to_num(c)
        K = np.zeros_like(c)
        for t in range(len(c)):
            K[t] = c[t] + ((1 - delta) * K[t - 1] if t > 0 else 0.0)
        lagK = np.r_[np.nan, K[:-1]]
        lagpop = np.r_[np.nan, g["pop"].to_numpy(float)[:-1]] / 1e6
        v = np.log1p(lagK / lagpop)
        yr = g["year"].to_numpy()
        out[iso] = np.nanmean(v[(yr >= 2000) & (yr <= 2023)])
    return pd.Series(out)


def robustness_grid(k: float = K) -> pd.DataFrame:
    panel = agri.load_panel()
    frame, _ = agri.make_frame(panel)
    c = agri.policy_country_frame(frame, panel)
    variants = {
        "Main (temperature variability)": c["s_bar"].to_numpy(float),
        "No temperature term": np.ones(len(c)),
        "Warm-climate weighting": c["s_bar"].to_numpy(float) * np.clip(c["base_temp"].to_numpy(float), 0, None),
    }
    x = c["ln_gdppc"].to_numpy(float)
    X = np.column_stack([np.ones_like(x), x, x ** 2, x ** 3])
    rows = []
    check = spearmanr(per_person_stock(0.15).reindex(c.index), c["ln_kpc_lag"])[0]
    for vname, shock in variants.items():
        d = c.copy()
        d["s_bar"] = shock
        m0 = exposure_mass(d, 0.0, "uniform")
        m1 = exposure_mass(d, 1.0, "bottom")
        rules = {}
        for delta in (0.05, 0.15, 0.25):
            # delta=0.15 is the main measure used throughout the paper; other rates are recomputed
            pp = (c["ln_kpc_lag"].to_numpy(float) if delta == 0.15
                  else per_person_stock(delta).reindex(c.index).to_numpy(float))
            rules[f"Research per person (delta={delta})"] = pp
            rules[f"Total research output (delta={delta})"] = total_stock(delta).reindex(c.index).fillna(0).to_numpy(float)
            b, *_ = np.linalg.lstsq(X, pp, rcond=None)
            rules[f"Research beyond income (delta={delta})"] = pp - X @ b
        rules["Poorest-first"] = -x
        rules["Most-agricultural-first"] = c["agri"].to_numpy(float)
        rules["Exposure-first"] = m0
        for name, r in rules.items():
            sel = agri.topk_policy(r, k)
            rows.append({"exposure": vname, "rule": name, "eps0_pct": 100 * m0[sel].sum(),
                         "eps1_bottom_pct": 100 * m1[sel].sum()})
    res = pd.DataFrame(rows)
    res.attrs["check"] = check
    res.to_csv(OUT / "robustness_grid.csv", index=False, float_format="%.2f")
    print(f"Spearman(per_person_stock(0.15), ln_kpc_lag) = {check:.4f}")
    return res


if __name__ == "__main__" and "--robustness" in sys.argv:
    r = robustness_grid()
    print(r.pivot_table(index="rule", columns="exposure", values=["eps0_pct", "eps1_bottom_pct"],
                        sort=False).round(1).to_string())


# ---------------------------------------------------------------------------------------------
# Coverage across budgets (JEAS revision)
# ---------------------------------------------------------------------------------------------
def budget_curves() -> pd.DataFrame:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panel = agri.load_panel()
    frame, _ = agri.make_frame(panel)
    c = agri.policy_country_frame(frame, panel)
    c["K_total"] = total_stock().reindex(c.index).fillna(0.0)
    m0 = exposure_mass(c, 0.0, "uniform")
    m1 = exposure_mass(c, 1.0, "bottom")
    rules = {"Research per person": c["ln_kpc_lag"].to_numpy(float),
             "Total research output": c["K_total"].to_numpy(float),
             "Poorest-first": -c["ln_gdppc"].to_numpy(float),
             "Most-agricultural-first": c["agri"].to_numpy(float)}
    n = len(c)
    rows = []
    for m in range(1, n + 1):
        k = m / n
        for name, r in rules.items():
            sel = agri.topk_policy(r, k)
            rows.append({"countries": int(sel.sum()), "rule": name,
                         "eps0_pct": 100 * m0[sel].sum(), "eps1_bottom_pct": 100 * m1[sel].sum()})
    df = pd.DataFrame(rows).drop_duplicates(["countries", "rule"])
    df.to_csv(OUT / "budget_curves.csv", index=False, float_format="%.2f")
    styles = {"Research per person": ("-", "#999999"), "Total research output": ("--", "black"),
              "Poorest-first": ("-", "black"), "Most-agricultural-first": (":", "black")}
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), sharey=True)
    for ax, col, ttl in [(axes[0], "eps0_pct", r"A. Equal weights ($\epsilon=0$)"),
                         (axes[1], "eps1_bottom_pct", r"B. Inequality-averse weights ($\epsilon=1$)")]:
        for name, (ls, colr) in styles.items():
            s = df[df.rule == name]
            ax.plot(s["countries"], s[col], ls, color=colr, lw=1.5, label=name)
        ax.plot([0, n], [0, 100], color="grey", lw=0.6, alpha=0.6)
        ax.axvline(37, color="grey", lw=0.6)
        ax.set_title(ttl, fontsize=9)
        ax.set_xlabel("Number of countries funded", fontsize=8)
        ax.set_xlim(0, n)
        ax.set_ylim(0, 100)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("Share of exposure covered (%)", fontsize=8)
    axes[1].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"budget_curves.{ext}", dpi=300)
    return df


if __name__ == "__main__" and "--budgets" in sys.argv:
    d = budget_curves()
    print(d[d.countries.isin([13, 25, 37, 50, 63, 88])].pivot_table(index="countries", columns="rule",
          values="eps1_bottom_pct").round(1).to_string())
