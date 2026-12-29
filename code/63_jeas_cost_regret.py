"""Cost elasticity, regret and rule-by-rule dominance for the JEAS manuscript -> results/jeas/cost_*.csv, regret*.csv, fig_cost.pdf

Funding country i in full costs c_i(alpha) = pop_i^alpha. z_i in [0,1] is the funded fraction; the budget is a share b of sum_i c_i.
alpha = 0: equal cost per country; alpha = 1: cost proportional to population. The last country is funded in part at every alpha.
Reuses the definitions in 60_jeas_allocation.py (executed up to the results tables).
"""
from pathlib import Path
import contextlib, io
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
src = (ROOT / "code/60_jeas_allocation.py").read_text().split('samples = {"All 126, k=37"')[0]
g = {"__file__": str(ROOT / "code/60_jeas_allocation.py"), "__name__": "alloc"}
with contextlib.redirect_stdout(io.StringIO()): exec(compile(src, "alloc", "exec"), g)
mass, RULES, OUT = g["mass"], g["RULES"], g["OUT"]
SAMPLES = [("All 126", g["full"], 37), ("EMDE 86", g["em"], 25), ("EMDE excl. China and India", g["em2"], 25)]
RES = ["Research per person", "Income-adjusted research intensity", "Total climate-AI output", "Narrow climate-AI output (agriculture)", "Total AI output", "Total scientific output"]
SIMPLE = ["Population-first", "Agricultural-workers-first", "Poorest-first", "Most-agricultural-first"]
TOL = 1e-9

def fcov(o, cost, m, b):
    """Coverage (per cent) of ranking o with cost shares `cost`, budget share(s) b, fractional last country."""
    cs = np.r_[0, np.cumsum(cost[o])]; ms = np.r_[0, np.cumsum(m[o])]
    return 100 * np.interp(b, cs / cs[-1], ms)   # m is a share of full-reach exposure; reach factors lower the numerator only
order = lambda x: np.argsort(-np.asarray(x, float), kind="mergesort")

# 1. regret and frequency of first place over every budget, eps in {0, 1}
rows, dom = [], []
for sn, d, k in SAMPLES:
    n = len(d); pw = d["pop"].to_numpy(float); O = {r: order(RULES[r](d)) for r in RES + SIMPLE}
    for bt, cost, B in [("countries", np.ones(n), np.arange(1, n) / n), ("people", pw / pw.sum(), np.arange(1, 100) / 100)]:
        cov = {r: [] for r in O}; best = []
        for eps in (0, 1):
            m = mass(d, eps); best.append(fcov(order(m / cost), cost, m, B))
            for r in O: cov[r].append(fcov(O[r], cost, m, B))
        best = np.concatenate(best); C = {r: np.concatenate(v) for r, v in cov.items()}; top = np.max([C[r] for r in C], 0)
        for r in C:
            q = best - C[r]; assert q.min() > -1e-6
            rows.append([sn, bt, r, len(q), q.mean(), np.median(q), q.max(), 100 * (C[r] >= top - TOL).mean(), 100 * (C[r] / best).min()])
        R = np.max([C[r] for r in RES], 0)
        for s in SIMPLE:
            for r in RES: dom.append([sn, bt, s, r, 100 * (C[s] >= C[r] - TOL).mean(), (C[r] - C[s]).max()])
            dom.append([sn, bt, s, "Best research rule at each budget", 100 * (C[s] >= R - TOL).mean(), (R - C[s]).max()])
rg = pd.DataFrame(rows, columns="sample budget rule n_scenarios mean median max first_share min_ratio".split()); rg.to_csv(OUT / "regret.csv", index=False, float_format="%.5f")
dm = pd.DataFrame(dom, columns="sample budget simple research share_ge max_shortfall".split()); dm.to_csv(OUT / "regret_dominance.csv", index=False, float_format="%.5f")
print(rg.round(1).to_string()); print(dm[dm.research.str.startswith("Best")].round(2).to_string())

# 2. cost elasticity: best simple rule, regret and research comparison on an (alpha, eps) grid, budget share 0.3
A = np.round(np.arange(0, 1.0001, .01), 2); E = np.round(np.arange(0, 2.0001, .02), 2); GR, rows, lines = {}, [], []
for sn, d, k in SAMPLES:
    pw = d["pop"].to_numpy(float); O = {r: order(RULES[r](d)) for r in RES + SIMPLE}; M = [mass(d, e) for e in E]
    Z = np.array([[[fcov(O[r], pw ** a, m, .3) for r in SIMPLE + RES] for a in A] for m in M])   # eps x alpha x rule
    MX = np.array([[fcov(order(m / pw ** a), pw ** a, m, .3) for a in A] for m in M]); GR[sn] = Z, MX
    s, r = Z[:, :, :4], Z[:, :, 4:]
    print("\nGRID", sn, "research > best simple share of grid", (r.max(2) > s.max(2) + TOL).mean(), "max margin", (r.max(2) - s.max(2)).max())
    print("  best-simple shares", {n: round(float((s.argmax(2) == j).mean()), 3) for j, n in enumerate(SIMPLE)})
    for e in (0, .5, 1, 1.5, 2):
        i = int(np.argmin(abs(E - e))); w, p = Z[i, :, 1], Z[i, :, 2]; cr = np.flatnonzero((w[:-1] - p[:-1]) * (w[1:] - p[1:]) < 0)
        x = [A[j] + .01 * (w[j] - p[j]) / ((w[j] - p[j]) - (w[j + 1] - p[j + 1])) for j in cr]
        lines.append([sn, e, len(x), x[0] if x else np.nan, " ".join(f"{v:.3f}" for v in x)])
    for e in (0, 1):
        i = int(np.argmin(abs(E - e)))
        for a in np.round(np.arange(0, 1.01, .1), 1):
            j = int(np.argmin(abs(A - a)))
            for q, n in enumerate(SIMPLE + RES): rows.append([sn, e, a, n, Z[i, j, q]])
            rows.append([sn, e, a, "Maximum", MX[i, j]])
pd.DataFrame(rows, columns="sample eps alpha rule coverage".split()).to_csv(OUT / "cost_elasticity.csv", index=False, float_format="%.5f")
sw = pd.DataFrame(lines, columns="sample eps crossings alpha_star all".split()); sw.to_csv(OUT / "cost_switch.csv", index=False, float_format="%.5f"); print(sw.to_string())
t = pd.DataFrame(rows, columns="sample eps alpha rule coverage".split()); print(t[t.rule.isin(SIMPLE + ["Total climate-AI output", "Maximum"])].pivot_table(index=["sample", "eps", "rule"], columns="alpha", values="coverage", sort=False).round(1).to_string())
# where a research rule leads, and where agricultural workers stop being the best simple rule
sw2 = []
for sn, (Z, MX) in GR.items():
    b, r = Z[:, :, :4].max(2), Z[:, :, 4:]; w = np.argwhere(r.max(2) > b + TOL)
    if len(w): print("LEAD", sn, "alpha", A[w[:, 1].min()], A[w[:, 1].max()], "eps", E[w[:, 0].min()], E[w[:, 0].max()], {RES[q] for i_, j_ in w for q in [int(r[i_, j_].argmax())]})
    for e in (0, .5, 1, 1.5, 2):
        i_ = int(np.argmin(abs(E - e))); lead = Z[i_, :, 1] >= b[i_] - TOL; oth = np.array(SIMPLE)[Z[i_, :, :4].argmax(1)]
        last = A[np.flatnonzero(lead).max()] if lead.any() else np.nan
        sw2.append([sn, e, last, int(np.abs(np.diff(lead.astype(int))).sum()), oth[min(int(round(last * 100)) + 1, 100)] if lead.any() else ""])
s2 = pd.DataFrame(sw2, columns="sample eps last_alpha_workers_best switches next_rule".split()); s2.to_csv(OUT / "cost_workers_best.csv", index=False); print(s2.to_string())

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
COL = {"Most-agricultural-first": "#1baf7a", "Agricultural-workers-first": "#2a78d6", "Poorest-first": "#eda100", "Population-first": "#4a3aa7"}
NAME = {"Most-agricultural-first": "Agricultural share", "Agricultural-workers-first": "Agricultural workers", "Poorest-first": "Poorest", "Population-first": "Population"}
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.9), sharey=True, layout="constrained")
cm = ListedColormap([COL[n] for n in SIMPLE]); nm = BoundaryNorm(np.arange(-.5, 4), 4)
for a, sn, t in [(ax[0], "All 126", "A. All 126 countries"), (ax[1], "EMDE 86", "B. 86 emerging and developing economies")]:
    Z = GR[sn][0]; b = Z[:, :, :4].argmax(2); a.pcolormesh(A, E, b, cmap=cm, norm=nm, shading="nearest", rasterized=True)
    for q in range(4):
        if (b == q).any(): a.contour(A, E, (b == q).astype(float), levels=[.5], colors="white", linewidths=1.2)
    L = Z[:, :, 4:].max(2) > Z[:, :, :4].max(2) + TOL
    if L.any(): a.contourf(A, E, L.astype(float), levels=[.5, 1.5], colors="none", hatches=["xxxx"]); a.contour(A, E, L.astype(float), levels=[.5], colors="black", linewidths=.8)
    a.set_title(t, fontsize=9); a.set_xlabel(r"Cost elasticity $\alpha$ (0: equal cost per country; 1: proportional to population)", fontsize=7.5); a.tick_params(labelsize=8)
ax[0].set_ylabel(r"Inequality aversion $\epsilon$", fontsize=8)
fig.legend(handles=[Patch(color=COL[n], label=NAME[n]) for n in ["Agricultural-workers-first", "Most-agricultural-first", "Poorest-first", "Population-first"]] + [Patch(facecolor="white", edgecolor="black", hatch="xxxx", label="A research-based rule covers more")],
           loc="outside lower center", ncols=5, frameon=False, fontsize=8)
TXT = [(0, .22, .9, "Agricultural\nworkers"), (0, .8, .9, "Agricultural\nshare"), (1, .22, .9, "Agricultural\nworkers"), (1, .8, .9, "Agricultural\nshare"), (0, .9, 1.7, "Poorest"), (1, .9, 1.7, "Poorest")]
for i_, x, y, tt in TXT: ax[i_].text(x, y, tt, ha="center", va="center", fontsize=9, color="black", bbox=dict(boxstyle="round,pad=.25", fc="white", ec="none", alpha=.85))
for x in ("pdf", "png"): fig.savefig(OUT / f"fig_cost.{x}", dpi=300)

# 3. sample without China and India but with high-income countries (124 countries)
d = g["nocn"]; ot, op = order(d.K), order(-d.ln_gdppc)
for eps in (0, 1):
    m = mass(d, eps); df = 100 * (np.cumsum(m[ot]) - np.cumsum(m[op])); print("124", eps, "k with climate-AI > poorest", list(np.flatnonzero(df > TOL) + 1), "ties", list(np.flatnonzero(abs(df) <= TOL) + 1))
# 4. sign changes on a fine grid (robustness of 'at most one')
F = np.arange(0, 2.0001, .002)
for sn, d, _ in SAMPLES + [("Excl. China and India", g["nocn"], 37)]:
    ot, op = order(d.K), order(-d.ln_gdppc)
    D = np.array([np.cumsum(m[ot]) - np.cumsum(m[op]) for m in (mass(d, e) for e in F)])[:, :-1]
    same = np.abs(D).max(0) < TOL; sg = np.sign(np.where(abs(D) < 1e-12, 0, D)); ch = [(np.diff(s[s != 0]) != 0).sum() for s in sg.T]
    print("SIGN", sn, "max sign changes", max(ch), "k with change", int((np.array(ch) > 0).sum()), "identical coverage at k", list(np.flatnonzero(same) + 1), "min |D| excluding identical at eps grid ok")
# 5. exposure-weighted internet use of selected countries
d = g["em"]; m = mass(d, 1); net = d.internet_last.to_numpy() / 100
for r in SIMPLE + RES:
    s = np.zeros(len(d), bool); s[order(RULES[r](d))[:25]] = True; print("NET", r, round(100 * (m * net)[s].sum() / m[s].sum(), 1))

# 6. do the two single rules still cover at least as much as every research rule when exposure is defined differently?
vs = (ROOT / "code/60_jeas_allocation.py").read_text(); a_ = vs.index("def heat("); b_ = vs.index("rows = []", a_); exec(vs[a_:b_], g)
rows = []
for sn, d, k in SAMPLES:
    pw = d["pop"].to_numpy(float); n = len(d); O = {r: order(RULES[r](d)) for r in RES + SIMPLE}
    for vn, f in g["variants"].items():
        for bt, cost, B, s1 in [("countries", np.ones(n), np.arange(1, n) / n, "Agricultural-workers-first"), ("people", pw / pw.sum(), np.arange(1, 100) / 100, "Most-agricultural-first")]:
            for eps in (0, 1):
                m = f(d, eps); C = {r: fcov(O[r], cost, m, B) for r in O}; R = np.max([C[r] for r in RES], 0); df = R - C[s1]
                rows.append([sn, vn, bt, s1, eps, 100 * (df <= TOL).mean(), max(df.max(), 0)])
vd = pd.DataFrame(rows, columns="sample exposure budget rule eps share_ge max_shortfall".split()); vd.to_csv(OUT / "regret_variants.csv", index=False, float_format="%.5f")
print(vd.pivot_table(index=["exposure"], columns=["budget", "sample", "eps"], values="share_ge", sort=False).round(1).to_string()); print(vd.pivot_table(index=["exposure"], columns=["budget", "sample", "eps"], values="max_shortfall", sort=False).round(1).to_string())
# 7. same check with 2000-2023 averages in the rankings and the exposure measure
for sn, d, k in SAMPLES:
    a_ = d.copy(); a_["ln_gdppc"], a_["agri"], a_["ln_kpc_lag"] = d.ln_gdppc_avg, d.agri_avg, d.rpp_avg; a_["res"] = g["resid"](a_, a_.ln_kpc_lag.to_numpy(float))
    pw = a_["pop"].to_numpy(float); n = len(a_)
    for bt, cost, B, s1 in [("countries", np.ones(n), np.arange(1, n) / n, SIMPLE[1]), ("people", pw / pw.sum(), np.arange(1, 100) / 100, SIMPLE[3])]:
        for eps in (0, 1):
            m = mass(a_, eps); R = np.max([fcov(order(RULES[r](a_)), cost, m, B) for r in RES], 0); print("AVG", sn, bt, eps, "share rule >= research", (fcov(order(RULES[s1](a_)), cost, m, B) >= R - TOL).mean())
t = pd.read_csv(OUT / "alloc_rules.csv", keep_default_na=False)
for sn in ("All 126, k=37", "EMDE 86, k=25", "EMDE excl. China and India, k=25"):
    u = t[t["sample"] == sn].set_index("rule")
    for e in (0, 1): print("RATIO", sn, e, round(100 * u.loc["Agricultural-workers-first", f"eps{e}"] / u.loc[f"Exposure-first (ranked at eps={e})", f"eps{e}"], 2), "poorest", round(100 * u.loc["Poorest-first", f"eps{e}"] / u.loc[f"Exposure-first (ranked at eps={e})", f"eps{e}"], 2))
u = pd.read_csv(OUT / "alloc_population_budget.csv"); u = u[u.pop_share == .3].set_index(["sample", "rule"])
for sn, _, _ in SAMPLES: print("RATIO people eps1", sn, [(r, round(100 * u.loc[(sn, r), "eps1"] / u.loc[(sn, "Exposure per person (eps=1)"), "eps1"], 2)) for r in ("Poorest-first", "Most-agricultural-first")])
wy = pd.read_csv(ROOT / "data/processed/jeas_inputs.csv", keep_default_na=False, na_values=[""]).set_index("iso3").agri_workers_year.reindex(g["full"].index); print("worker years", wy[wy != 2023].to_dict())

# 8. single rules against research rules for eps between 0 and 2
for sn, d, k in SAMPLES:
    pw = d["pop"].to_numpy(float); n = len(d); O = {r: order(RULES[r](d)) for r in RES + SIMPLE}
    for bt, cost, B, s1 in [("countries", np.ones(n), np.arange(1, n) / n, SIMPLE[1]), ("people", pw / pw.sum(), np.arange(1, 100) / 100, SIMPLE[3])]:
        q = [(e, (np.max([fcov(O[r], cost, m, B) for r in RES], 0) - fcov(O[s1], cost, m, B)).max()) for e in np.round(np.arange(0, 2.01, .1), 1) for m in [mass(d, e)]]
        print("EPS", sn, bt, "eps with shortfall", [e for e, v in q if v > TOL], "max", round(max(v for _, v in q), 3))
