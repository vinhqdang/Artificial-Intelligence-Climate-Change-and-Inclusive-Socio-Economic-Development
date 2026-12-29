"""Allocation analyses for the JEAS revision -> results/jeas/alloc_*.csv, fig_threshold.pdf

All coverages use H_i(eps) = pop_i * s_i * (1/10) sum_d omega_id(eps) x_id (package weights).
Budget k = floor(0.3 N) unless stated. Run after 59_jeas_inputs.py.
"""
from pathlib import Path
import importlib.util, sys
import numpy as np, pandas as pd
from scipy.optimize import brentq
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "code"))
sp = importlib.util.spec_from_file_location("rd", ROOT / "code/50_reach_diagnostics.py")
rd = importlib.util.module_from_spec(sp); sp.loader.exec_module(rd); agri = rd.agri
OUT = ROOT / "results/jeas"; OUT.mkdir(parents=True, exist_ok=True)
DEC = agri.DEC

panel = agri.load_panel(); frame, _ = agri.make_frame(panel); c = agri.policy_country_frame(frame, panel)
c = c.join(pd.read_csv(ROOT / "data/processed/jeas_inputs.csv", keep_default_na=False, na_values=[""]).set_index("iso3"))
cy = pd.read_csv(ROOT / "data/processed/country_year_v2.csv", keep_default_na=False, na_values=[""])

def stock(col, delta=0.15, year=2022):
    d = cy[cy.year <= year]
    return (d[col].fillna(0) * (1 - delta) ** (year - d.year)).groupby(d.iso3).sum().reindex(c.index).fillna(0.0)

c["K"] = stock("climai_works"); c["K_ai"] = stock("ai_works"); c["K_all"] = stock("all_works")
c["pop22"] = cy[cy.year == 2022].set_index("iso3")["pop"].reindex(c.index)
recent = panel[panel.year >= 2019].groupby("iso3")
c["agri_recent"] = recent.agri_empl.mean().reindex(c.index) / 100
c["ready_last"] = panel.sort_values("year").groupby("iso3").readiness.last().reindex(c.index) / 100
c["urban_last"] = panel.sort_values("year").groupby("iso3").urban.last().reindex(c.index) / 100
# Main analysis uses the most recent values throughout; 2000-2023 averages are kept as *_avg for sensitivity
c["ln_gdppc_avg"], c["agri_avg"], c["rpp_avg"] = c.ln_gdppc, c.agri, c.ln_kpc_lag
_g = cy[cy.year <= 2022].dropna(subset=["ln_gdppc"]).sort_values("year").groupby("iso3")[["ln_gdppc", "year"]].last().reindex(c.index)
print("GDP per capita not from 2022:", _g.year[_g.year != 2022].astype(int).to_dict())
c["ln_gdppc"], c["agri"], c["ln_kpc_lag"] = _g.ln_gdppc, c.agri_recent, np.log1p(c.K / (c.pop22 / 1e6))
c["gdp"] = np.exp(c.ln_gdppc) * c["pop"]; c["welfare"] = c[DEC].mean(axis=1)
_net = panel.dropna(subset=["internet"]).sort_values("year").groupby("iso3")[["internet", "year"]].last()
MISSING_NET = {i: int(_net.year[i]) for i in c.index[c.internet_last.isna()]}   # no 2022-23 value: latest earlier year
c["internet_last"] = c.internet_last.fillna(_net.internet.reindex(c.index)); print("internet fallback years", MISSING_NET)
def resid(d, y):
    x = d.ln_gdppc.to_numpy(float); X = np.column_stack([x ** j for j in range(4)])
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
c["res"] = resid(c, c.ln_kpc_lag.to_numpy(float))
assert c[["agri_workers", "agri_recent", "ready_last", "urban_last", "internet_last", "pop22"]].notna().all().all(), \
    c[["agri_workers", "agri_recent", "ready_last", "urban_last", "internet_last", "pop22"]].isna().sum()

def mass(d, eps, shock=None, share=None, scale=1.0, bottom=True):
    """Normalised exposure. share = agricultural share by country, scale = per-country multiplier."""
    a = (d.agri if share is None else share).to_numpy(float)
    s = (d.s_bar if shock is None else shock).to_numpy(float) * np.asarray(scale, float)
    w = d["pop"].to_numpy(float); w = w / w.sum(); inc = d[DEC].to_numpy(float)
    x = np.clip(10 * a[:, None] - np.arange(10), 0, 1) if bottom else np.repeat(a[:, None], 10, 1)
    m = agri.benefit_from_gamma(x, agri.atkinson_weights(inc, eps, w), s, w)
    return m / m.sum()

RULES = {"Research per person": lambda d: d.ln_kpc_lag, "Total climate-AI output": lambda d: d.K,
         "Income-adjusted research intensity": lambda d: d.res,
         "Total AI output": lambda d: d.K_ai, "Total scientific output": lambda d: d.K_all,
         "Narrow climate-AI output (agriculture)": lambda d: d.narrow_stock,
         "Population-first": lambda d: d["pop"], "Total GDP-first": lambda d: d.gdp,
         "Agricultural-workers-first": lambda d: d.agri_workers,
         "Poorest-first": lambda d: -d.ln_gdppc, "Most-agricultural-first": lambda d: d.agri}
def top(r, k):
    o = np.argsort(-np.asarray(r, float), kind="mergesort"); s = np.zeros(len(o), bool); s[o[:k]] = True; return s

full, em = c, c[c.emde == 1].copy(); em["res"] = resid(em, em.ln_kpc_lag.to_numpy(float))
em2 = em.drop(index=["CHN", "IND"]); em2["res"] = resid(em2, em2.ln_kpc_lag.to_numpy(float))
nocn = full.drop(index=["CHN", "IND"]); nocn["res"] = resid(nocn, nocn.ln_kpc_lag.to_numpy(float))
def cov_pop(rank, d, m, share=.3):
    w = d["pop"].to_numpy(float); w = w / w.sum(); o = np.argsort(-np.asarray(rank, float), kind="mergesort")
    cw = np.cumsum(w[o]); f = np.clip((share - (cw - w[o])) / w[o], 0, 1); return 100 * (f * m[o]).sum()
samples = {"All 126, k=37": (full, 37), "Excl. China and India, k=37": (nocn, 37), "EMDE 86, k=25": (em, 25),
           "EMDE 86, k=37": (em, 37), "EMDE excl. China and India, k=25": (em2, 25)}
rows = []
for sn, (d, k) in samples.items():
    m0, m1 = mass(d, 0), mass(d, 1)
    sel = {n: top(f(d), k) for n, f in RULES.items()}
    sel["Exposure-first (ranked at eps=0)"] = top(m0, k); sel["Exposure-first (ranked at eps=1)"] = top(m1, k)
    for n, s in sel.items():
        rows.append([sn, n, len(d), k, int(d.emde[s].sum()), 100 * m0[s].sum(), 100 * m1[s].sum(), " ".join(d.index[s])])
    rows.append([sn, "Random (expected)", len(d), k, k * d.emde.mean(), 100 * k / len(d), 100 * k / len(d), ""])
tab = pd.DataFrame(rows, columns="sample rule N k emdes eps0 eps1 selected".split())
tab.to_csv(OUT / "alloc_rules.csv", index=False, float_format="%.5f")
print(tab.pivot_table(index="rule", columns="sample", values=["eps0", "eps1"], sort=False).round(1).to_string())

# permutation within income deciles (one-sided p for unusually LOW coverage) and Spearman intervals
rows = []; rng = np.random.default_rng(42); B = 10000
for sn, d, k in [("All 126", full, 37), ("EMDE 86", em, 25)]:
    dec = pd.qcut(d.ln_gdppc, 10, labels=False).to_numpy(); r = d.ln_kpc_lag.to_numpy(float)
    for eps in (0, 1):
        m = mass(d, eps); obs = m[top(r, k)].sum(); sim = np.empty(B)
        for b in range(B):
            sim[b] = m[top(r[np.lexsort((rng.random(len(r)), dec))][np.argsort(np.argsort(dec, kind="mergesort"), kind="mergesort")], k)].sum()
        rows.append([sn, eps, 100 * obs, 100 * sim.mean(), *(100 * np.percentile(sim, [5, 95])), (1 + (sim <= obs + 1e-12).sum()) / (B + 1)])
perm = pd.DataFrame(rows, columns="sample eps observed mean p5 p95 p_low".split()); perm.to_csv(OUT / "alloc_permutation.csv", index=False, float_format="%.5f")
print(perm.round(4).to_string())
rows = []
for sn, d in [("All 126", full), ("EMDE 86", em)]:
    for v in ("ln_kpc_lag", "res", "K"):
        for eps in (0, 1):
            m = mass(d, eps); x = d[v].to_numpy(float); rho, p = spearmanr(x, m)
            bs = [spearmanr(x[i], m[i])[0] for i in (rng.integers(0, len(x), len(x)) for _ in range(1000))]
            rows.append([sn, v, eps, rho, p, *np.percentile(bs, [2.5, 97.5])])
sr = pd.DataFrame(rows, columns="sample measure eps rho p lo hi".split()); sr.to_csv(OUT / "alloc_spearman.csv", index=False, float_format="%.5f"); print(sr.round(3).to_string())

# alternative exposure measures and time alignment
def heat(d, lam, t0): return d.s_bar * (1 + lam * np.maximum(0, d.base_temp - t0))
emp = lambda d: (d.agri_workers / d["pop"] / d.agri).to_numpy(float)
variants = {"Main": lambda d, e: mass(d, e), "Agricultural workers": lambda d, e: mass(d, e, scale=emp(d)),
            "Rural population": lambda d, e: mass(d, e, share=1 - d.urban_last),
            "No temperature term": lambda d, e: mass(d, e, shock=d.s_bar * 0 + 1),
            "Heat weight T0=13 lam=0.1": lambda d, e: mass(d, e, shock=heat(d, .1, 13)),
            "Heat weight T0=13 lam=0.05": lambda d, e: mass(d, e, shock=heat(d, .05, 13)),
            "Heat weight T0=20 lam=0.2": lambda d, e: mass(d, e, shock=heat(d, .2, 20)),
            "Agricultural share 2000-23": lambda d, e: mass(d, e, share=d.agri_avg),
            "Uniform across deciles": lambda d, e: mass(d, e, bottom=False),
            "Partial reach: internet use": lambda d, e: mass(d, e) * d.internet_last.to_numpy() / 100,
            "Partial reach: readiness": lambda d, e: mass(d, e) * d.ready_last.to_numpy()}
rows = []
R2 = dict(RULES); R2["Research per person, 2000-23 mean"] = lambda d: d.rpp_avg
R2["Poorest by GDP per capita, 2000-23 mean"] = lambda d: -d.ln_gdppc_avg; R2["Poorest by household welfare"] = lambda d: -d.welfare
for sn, (d, k) in [("All 126, k=37", (full, 37)), ("EMDE 86, k=25", (em, 25))]:
    for vn, f in variants.items():
        for n, g in R2.items():
            s = top(g(d), k); rows.append([sn, vn, n, 100 * f(d, 0)[s].sum(), 100 * f(d, 1)[s].sum()])
va = pd.DataFrame(rows, columns="sample exposure rule eps0 eps1".split()); va.to_csv(OUT / "alloc_exposure_variants.csv", index=False, float_format="%.5f")
keep = ["Research per person", "Research per person, 2000-23 mean", "Poorest by GDP per capita, 2000-23 mean", "Poorest by household welfare", "Total climate-AI output", "Income-adjusted research intensity", "Population-first", "Poorest-first", "Most-agricultural-first"]
for e in ("eps0", "eps1"): print(e); print(va[va.rule.isin(keep)].pivot_table(index=["sample", "exposure"], columns="rule", values=e, sort=False).round(1).to_string())

def roots(f, x, z, tol=1e-10):
    """Sign reversals of f on the grid x, where z = f(x) up to scale. A zero on a grid point counts only if the sign differs on its two sides."""
    nz = np.flatnonzero(np.abs(z) > tol); out = []
    for i, j in zip(nz[:-1], nz[1:]):
        if z[i] * z[j] < 0: out.append(brentq(f, x[i], x[j]) if j == i + 1 else float(x[(i + j) // 2]))
    return out
# inequality-aversion thresholds: D(eps,k) = coverage(total) - coverage(poorest)
G = np.round(np.arange(0, 2.0001, .02), 2); grids = {}; rows = []
for sn, d in [("All 126", full), ("EMDE 86", em), ("Excl. China and India", nocn)]:
    ot, op = np.argsort(-d.K.to_numpy(), kind="mergesort"), np.argsort(d.ln_gdppc.to_numpy(), kind="mergesort")
    D = np.array([100 * (np.cumsum(mass(d, e)[ot]) - np.cumsum(mass(d, e)[op])) for e in G]); grids[sn] = D
    for k in range(1, len(d)):
        f = lambda e, k=k: (mass(d, e)[ot[:k]].sum() - mass(d, e)[op[:k]].sum())
        z = D[:, k - 1]; cr = roots(f, G, z)
        rows.append([sn, k, z[0], z[50], len(cr), cr[0] if cr else np.nan])
th = pd.DataFrame(rows, columns="sample k D0 D1 crossings eps_star".split()); th.to_csv(OUT / "alloc_threshold.csv", index=False, float_format="%.5f")
print(th[((th["sample"] != "EMDE 86") & th.k.isin([10, 20, 26, 27, 37, 46, 47, 53])) | ((th["sample"] == "EMDE 86") & th.k.isin([10, 15, 20, 25, 30, 37, 45]))].round(3).to_string())
print("max crossings", th.groupby("sample").crossings.max().to_dict())
for sn, g in th.groupby("sample", sort=False):
    print(sn, "eps0 total>poor at k:", list(g.k[g.D0 > 0]), "\n   eps1:", list(g.k[g.D1 > 0]))

# switching value at the main k under other poverty definitions
rows = []
for sn, d, k in [("All 126", full, 37), ("EMDE 86", em, 25)]:
    for n, pv in [("GDP per capita 2022", d.ln_gdppc), ("GDP per capita 2000-23 mean", d.ln_gdppc_avg), ("Household welfare", d.welfare)]:
        a_, b_ = top(d.K, k), top(-pv, k); f = lambda e: mass(d, e)[a_].sum() - mass(d, e)[b_].sum()
        z = np.array([f(e) for e in np.arange(0, 2.01, .05)]); j = np.flatnonzero(z[:-1] * z[1:] < 0)
        rows.append([sn, n, k, 100 * mass(d, 0)[b_].sum(), 100 * mass(d, 1)[b_].sum(), len(j), brentq(f, .05 * j[0], .05 * (j[0] + 1)) if len(j) else np.nan, "IND" in d.index[b_], int(pv.rank()["IND"])])
        for sh in (.3,): rows[-1] += [cov_pop(-pv, d, mass(d, 0), sh), cov_pop(-pv, d, mass(d, 1), sh)]
pdn = pd.DataFrame(rows, columns="sample definition k eps0 eps1 crossings eps_star india_selected india_rank people_eps0 people_eps1".split()); pdn.to_csv(OUT / "alloc_poverty_definitions.csv", index=False, float_format="%.5f"); print("POVDEF"); print(pdn.round(3).to_string())
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.7), sharey=True)
for a, sn, k0 in [(ax[0], "All 126", 37), (ax[1], "EMDE 86", 25)]:
    D = grids[sn][:, :-1]; kk = np.arange(1, D.shape[1] + 1)
    im = a.pcolormesh(kk, G, D, cmap="PuOr_r", vmin=-40, vmax=40, shading="nearest", rasterized=True)
    a.contour(kk, G, D, levels=[0], colors="black", linewidths=1); a.axvline(k0, color="black", lw=.8, ls=":")
    es = float(th[(th["sample"] == sn) & (th.k == k0)].eps_star.iloc[0]); box = dict(boxstyle="round,pad=.2", fc="white", ec="none", alpha=.9)
    a.plot(k0, es, "o", ms=5, color="black", mec="white", zorder=5); a.annotate(rf"$k={k0}$: $\epsilon^*={es:.2f}$", (k0, es), (k0 + 4, es + .3), ha="left", fontsize=7.5, bbox=box, zorder=6)
    a.annotate("India enters\npoverty portfolio\n($k=42$)", (42, .3 if k0 == 37 else .8), (74 if k0 == 37 else 60, .55 if k0 == 37 else .35), ha="center", va="center", fontsize=7.5, bbox=box, arrowprops=dict(arrowstyle="->", lw=.8), zorder=6)
    a.set_title(("A. All 126 countries" if a is ax[0] else "B. 86 emerging and developing economies"), fontsize=9)
    a.set_xlabel("Number of countries funded", fontsize=8); a.tick_params(labelsize=8)
ax[0].set_ylabel(r"Inequality aversion $\epsilon$", fontsize=8)
cb = fig.colorbar(im, ax=ax, pad=.02, extend="both"); cb.set_label("Coverage difference (percentage points)", fontsize=8); cb.ax.tick_params(labelsize=8)
for x in ("pdf", "png"): fig.savefig(OUT / f"fig_threshold.{x}", dpi=300, bbox_inches="tight")

# country ranks
q = pd.DataFrame({"name": c.name if False else c["name"], "exposure": pd.Series(mass(c, 0), c.index).rank(ascending=False),
    "research_pp": c.ln_kpc_lag.rank(ascending=False), "total": c.K.rank(ascending=False), "poorest": c.ln_gdppc.rank(), "agri": c.agri.rank(ascending=False)})
q = q.astype({x: int for x in q.columns[1:]}); q["emde"] = c.emde.astype(int)
q["share0_emde"] = pd.Series(100 * mass(em, 0), em.index).reindex(q.index)
q.to_csv(OUT / "alloc_country_ranks.csv")
print(q.loc[["VNM", "THA", "IDN", "PHL", "NGA", "ETH", "KEN", "TZA", "EGY", "GHA", "CMR"]].to_string())
ci = mass(c, 0); i = c.index.isin(["CHN", "IND"]); print("CHN+IND share eps0, eps1", 100 * ci[i].sum(), 100 * mass(c, 1)[i].sum())

# Budget in people rather than countries: fund down the ranking until 30% of sample population is
# covered, with the marginal country funded in part (cost proportional to population).
rows = []
for sn, d in [("All 126", full), ("EMDE 86", em), ("EMDE excl. China and India", em2)]:
    m0, m1 = mass(d, 0), mass(d, 1); pw = d["pop"].to_numpy(float)
    R = {n: f(d) for n, f in RULES.items()}; R["Exposure per person (eps=0)"] = m0 / pw; R["Exposure per person (eps=1)"] = m1 / pw
    for n, r in R.items():
        for sh in (.1, .2, .3, .5): rows.append([sn, n, sh, cov_pop(r, d, m0, sh), cov_pop(r, d, m1, sh)])
pb = pd.DataFrame(rows, columns="sample rule pop_share eps0 eps1".split()); pb.to_csv(OUT / "alloc_population_budget.csv", index=False, float_format="%.5f")
print(pb.pivot_table(index="rule", columns=["sample", "pop_share"], values="eps1", sort=False).round(1).to_string())
print(pb[pb.pop_share == .3].pivot_table(index="rule", columns="sample", values="eps0", sort=False).round(1).to_string())

# Is any research rule ever the best rule? Every k and eps in {0, 1}, both budgets.
RES = ["Research per person", "Income-adjusted research intensity", "Total climate-AI output", "Narrow climate-AI output (agriculture)", "Total AI output", "Total scientific output"]
SIMPLE = ["Population-first", "Agricultural-workers-first", "Poorest-first", "Most-agricultural-first"]
for sn, d in [("All 126", full), ("EMDE 86", em), ("EMDE excl. China and India", em2)]:
    for eps in (0, 1):
        m = mass(d, eps); cum = {n: 100 * np.cumsum(m[np.argsort(-RULES[n](d).to_numpy(float), kind="mergesort")]) for n in RES + SIMPLE}
        br, bs = np.max([cum[n] for n in RES], 0), np.max([cum[n] for n in SIMPLE], 0)
        aw = np.max([np.cumsum(m[np.argsort(-RULES["Agricultural-workers-first"](d).to_numpy(float), kind="mergesort")])], 0) * 100
        print("ALLK", sn, eps, "research>best simple at k", list(np.flatnonzero(br > bs + 1e-9) + 1), "| >workers", list(np.flatnonzero(br > aw + 1e-9) + 1),
              "| climate-AI output>population at k", list(np.flatnonzero(cum["Total climate-AI output"] > cum["Population-first"] + 1e-9) + 1))
        sh = np.arange(.05, 1, .05); g = [(max(cov_pop(RULES[n](d), d, m, x) for n in RES), max(cov_pop(RULES[n](d), d, m, x) for n in SIMPLE)) for x in sh]
        print("   people budget research>simple at", [round(x, 2) for x, (a_, b_) in zip(sh, g) if a_ > b_ + 1e-9])

for sn, d in [("All 126", full), ("EMDE 86", em), ("EMDE excl. China and India", em2), ("Excl. China and India", nocn)]:
    for eps in (0, 1):
        m = mass(d, eps); print("PEOPLE", sn, eps, "climate-AI output > poorest at shares", [round(x, 2) for x in np.arange(.05, 1, .05) if cov_pop(d.K, d, m, x) > cov_pop(-d.ln_gdppc, d, m, x) + 1e-9])

# Same best-rule check with 2000-2023 averages for research per person, income and agricultural share
print("AVERAGES")
for sn, d, k in [("All 126", full, 37), ("EMDE 86", em, 25), ("EMDE excl. China and India", em2, 25)]:
    a_ = d.copy(); a_["ln_gdppc"], a_["agri"], a_["ln_kpc_lag"] = d.ln_gdppc_avg, d.agri_avg, d.rpp_avg
    a_["gdp"] = np.exp(a_.ln_gdppc) * a_["pop"]; a_["res"] = resid(a_, a_.ln_kpc_lag.to_numpy(float))
    for eps in (0, 1):
        m = mass(a_, eps); cum = {n: 100 * np.cumsum(m[np.argsort(-RULES[n](a_).to_numpy(float), kind="mergesort")]) for n in RES + SIMPLE}
        br, bs = np.max([cum[n] for n in RES], 0), np.max([cum[n] for n in SIMPLE], 0)
        sh = np.arange(.05, 1, .05); pv = [round(x, 2) for x in sh if max(cov_pop(RULES[n](a_), a_, m, x) for n in RES) > max(cov_pop(RULES[n](a_), a_, m, x) for n in SIMPLE) + 1e-9]
        print(sn, eps, "research>simple k:", list(np.flatnonzero(br > bs + 1e-9) + 1), "people:", pv, "output>population:", list(np.flatnonzero(cum["Total climate-AI output"] > cum["Population-first"] + 1e-9) + 1),
              {n[:18]: round(float(cum[n][k - 1]), 1) for n in ("Research per person", "Income-adjusted research intensity", "Total climate-AI output", "Population-first", "Agricultural-workers-first")})
for sn, d in [("All 126", full), ("EMDE 86", em)]: print("INDIA", sn, [round(100 * pd.Series(mass(d, e), d.index)["IND"], 1) for e in (0, 1)])
