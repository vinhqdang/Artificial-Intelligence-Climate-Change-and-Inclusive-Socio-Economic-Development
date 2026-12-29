"""Write tables/*.tex for the JEAS manuscript and supplement from results/jeas/*.csv."""
from pathlib import Path
import pandas as pd
R = Path(__file__).resolve().parents[1] / "results/jeas"; T = Path(__file__).parent / "tables"; T.mkdir(exist_ok=True)
f = lambda v, d=1: "--" if pd.isna(v) else (f"$-${abs(v):.{d}f}" if round(v, d) < 0 else f"{v:.{d}f}")
rules = pd.read_csv(R / "alloc_rules.csv", keep_default_na=False, na_values=[""]).set_index(["sample", "rule"])
pop = pd.read_csv(R / "alloc_population_budget.csv"); pop = pop[pop.pop_share == .3].set_index(["sample", "rule"])
GROUPS = [("Research capacity", ["Research per person", "Income-adjusted research intensity", "Total climate-AI output", "Narrow climate-AI output (agriculture)", "Total AI output", "Total scientific output"]),
          ("Country size", ["Population-first", "Total GDP-first"]), ("Need proxies", ["Poorest-first", "Most-agricultural-first"]),
          ("Exposure-based", ["Agricultural-workers-first"])]
LAB = {"Narrow climate-AI output (agriculture)": "Total agricultural climate-AI output", "Income-adjusted research intensity": "Income-adjusted research intensity",
       "Most-agricultural-first": "Highest agricultural share first", "Agricultural-workers-first": "Most agricultural workers first",
       "Population-first": "Most populous first", "Total GDP-first": "Largest GDP first", "Poorest-first": "Poorest first"}
def body(tab, S, mx, neutral, nl):
    L = []
    for g, rs in GROUPS:
        L.append(rf"\multicolumn{{7}}{{l}}{{\emph{{{g}}}}}\\")
        for r in rs: L.append(LAB.get(r, r) + " & " + " & ".join(f(tab.loc[(s, r), e]) for s in S for e in ("eps0", "eps1")) + r" \\")
    L.append(r"\multicolumn{7}{l}{\emph{Benchmarks}}\\")
    L.append("Maximum attainable & " + " & ".join(f(tab.loc[(s, mx[e]), e]) for s in S for e in ("eps0", "eps1")) + r" \\")
    L.append(nl + " & " + " & ".join(neutral) + r" \\"); return "\n".join(L)
HEAD = r"""\begin{table}[htbp]
\centering
\caption{%s}
\label{%s}
\small\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{2}{c}{All countries} & \multicolumn{2}{c}{EMDEs} & \multicolumn{2}{c}{EMDEs excl.\ China, India} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Selection rule & $\epsilon=0$ & $\epsilon=1$ & $\epsilon=0$ & $\epsilon=1$ & $\epsilon=0$ & $\epsilon=1$ \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{minipage}{0.95\textwidth}\footnotesize\smallskip
\emph{Notes:} %s
\emph{Source:} Author's own work.
\end{minipage}
\end{table}
"""
S = ["All 126, k=37", "EMDE 86, k=25", "EMDE excl. China and India, k=25"]
rnd = [f(rules.loc[(s, "Random (expected)"), "eps0"]) for s in S for _ in (0, 1)]
(T / "country_budget.tex").write_text(HEAD % ("Potential coverage when the budget is a number of countries (per cent)", "tab:country",
    body(rules, S, {"eps0": "Exposure-first (ranked at eps=0)", "eps1": "Exposure-first (ranked at eps=1)"}, rnd, "Random selection (expected)"),
    r"Each entry is the share of the sample's exposure located in the selected countries, Equation~\eqref{eq:coverage}. The budget is 37 of 126 countries, 25 of 86 EMDEs and 25 of 84 EMDEs. $\epsilon=1$ weights exposure inversely to household welfare. The maximum ranks countries by $H_i(\epsilon)$."))
P = ["All 126", "EMDE 86", "EMDE excl. China and India"]
(T / "people_budget.tex").write_text(HEAD % ("Potential coverage when the budget is 30 per cent of population (per cent)", "tab:people",
    body(pop, P, {"eps0": "Exposure per person (eps=0)", "eps1": "Exposure per person (eps=1)"}, ["30.0"] * 6, "Proportional to population"),
    r"Countries are funded in rank order until they contain 30 per cent of the sample's population; the marginal country is funded in part. The maximum ranks countries by $H_i(\epsilon)/\text{pop}_i$."))
v = pd.read_csv(R / "alloc_exposure_variants.csv"); v = v[v["sample"] == "EMDE 86, k=25"].pivot(index="exposure", columns="rule", values="eps1")
C = ["Research per person", "Total climate-AI output", "Population-first", "Agricultural-workers-first", "Poorest-first"]
VL = [("Main measure", "Main"), ("Number of agricultural workers", "Agricultural workers"), ("Rural population", "Rural population"), ("No temperature term", "No temperature term"),
      ("Greater weight on hot climates", "Heat weight T0=13 lam=0.1"), ("Agricultural share, 2000--2023 mean", "Agricultural share 2000-23"),
      ("Exposure uniform across deciles", "Uniform across deciles"), ("Partial reach: internet use", "Partial reach: internet use"), ("Partial reach: ND-GAIN readiness", "Partial reach: readiness")]
rows = "\n".join(l + " & " + " & ".join(f(v.loc[k, c]) for c in C) + r" \\" for l, k in VL)
(T / "variants.tex").write_text(r"""\begin{table}[htbp]
\centering
\caption{Potential coverage of 25 EMDEs under alternative exposure measures, $\epsilon=1$ (per cent)}
\label{tab:variants}
\small\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccccc}
\toprule
Exposure measure & Research & Total climate- & Most & Most agricultural & Poorest \\
 & per person & AI output & populous & workers & first \\
\midrule
""" + rows + r"""
\bottomrule
\end{tabular}
\begin{minipage}{0.95\textwidth}\footnotesize\smallskip
\emph{Notes:} Hot-climate weighting multiplies $\bar s_i$ by $1+0.1\max(0,T_i-13)$, where $T_i$ is baseline annual temperature in $^{\circ}$C. The partial-reach rows multiply the exposure of each selected country by its share of internet users or its readiness score (0--1), so they are lower for every rule.
\emph{Source:} Author's own work.
\end{minipage}
\end{table}
""")
d = R / "dml_sensitivity.csv"
if d.exists():
    d = pd.read_csv(d)
    def g(pair, est, rule):
        x = d[(d.pair == pair) & d.estimator.str.contains(est, regex=False) & d.rule.str.contains(rule, regex=False)]; assert len(x) == 1, (pair, est, rule, len(x)); return x.iloc[0]
    row = lambda l, x: f"{l} & {f(x.estimate, 2)} & {x.se:.2f} & [{f(x.ci_low, 2)}, {f(x.ci_high, 2)}] & {int(x.n_obs):,} & {int(x.n_countries)}" + r" \\"
    L = []
    for p, t in [("A", "A. Cereal yields, hottest-month anomaly"), ("B", "B. Cereal yields, annual-mean anomaly"), ("C", "C. Agricultural value added, hottest-month anomaly")]:
        L += [rf"\multicolumn{{6}}{{l}}{{\emph{{{t}}}}}\\", row("Average heat response, FE", g(p, "TWFE shock alone", "")),
              row("Difference by research capacity, FE interaction", g(p, "TWFE shock x T_res", "S_x_T")),
              row("Difference by research capacity, doubly robust", g(p, "EW-DRPL split-adjusted", "clip lo=0.10"))]
    (T / "resilience.tex").write_text(r"""\begin{table}[htbp]
\centering
\caption{Heat response of agricultural growth and its difference by research capacity}
\label{tab:resilience}
\small\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccccc}
\toprule
 & Estimate & SE & 95\% interval & Obs. & Countries \\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}
\begin{minipage}{0.95\textwidth}\footnotesize\smallskip
\emph{Notes:} Percentage points of annual growth per $^{\circ}$C, 2000--2023. FE: country and year fixed effects, standard errors clustered by country. The FE interaction adds the controls listed in Section~\ref{sec:yields}. Doubly robust: median of 200 sample splits with split-adjusted standard errors, propensities clipped to $[0.1,0.9]$. A positive difference means a smaller heat loss where research capacity is above the level predicted by income. All rows in a panel use the same observations.
\emph{Source:} Author's own work.
\end{minipage}
\end{table}
""")
    cl = "\n".join(row(f"{t}, {n}", g(p, e, r)) for p, t in [("A", "Yields, hottest month"), ("B", "Yields, annual mean"), ("C", "Value added, hottest month")]
        for n, e, r in [("clipped at 0.01", "EW-DRPL split-adjusted", "clip lo=0.01"), ("clipped at 0.05", "EW-DRPL split-adjusted", "clip lo=0.05"), ("clipped at 0.10", "EW-DRPL split-adjusted", "clip lo=0.10"),
                        ("trimmed at 0.10", "trimmed", "trim"), ("median score, clipped at 0.10", "observation-level", "clip lo=0.10")])
    (T / "s_clipping.tex").write_text(r"""\begin{table}[htbp]
\centering
\caption{Doubly robust difference in heat response under alternative overlap rules}
\label{tab:sclip}
\small\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccccc}
\toprule
Outcome, shock and rule & Estimate & SE & 95\% interval & Obs. & Countries \\
\midrule
""" + cl + r"""
\bottomrule
\end{tabular}
\end{table}
""")
rk = pd.read_csv(R / "alloc_country_ranks.csv", keep_default_na=False, na_values=["__"]).set_index("iso3")
sel = rules.loc["EMDE 86, k=25"]["selected"].dropna().str.split()
L = []
for i in ["IND", "CHN", "ETH", "NGA", "COD", "THA", "IDN", "EGY", "VNM", "TZA", "KEN", "PHL", "UGA", "MOZ"]:
    x = rk.loc[i]; m = lambda r: "Yes" if i in sel[r] else "No"
    L.append(f"{x['name'].replace(', Arab Rep.', '').replace('Congo, Dem. Rep.', 'DR Congo')} & {x.exposure} & {x.research_pp} & {x.total} & {x.poorest} & {m('Total climate-AI output')} & {m('Agricultural-workers-first')} & {m('Poorest-first')}" + r" \\")
(T / "s_countries.tex").write_text(r"""\begin{table}[htbp]
\centering
\caption{Ranks among 126 countries and selection among 86 EMDEs, illustrative countries}
\label{tab:scountries}
\small\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccccccc}
\toprule
 & \multicolumn{4}{c}{Rank among 126 countries} & \multicolumn{3}{c}{Selected ($k=25$ of 86 EMDEs)} \\
Country & Exposure & Research & Total climate- & Poorest & Total climate- & Agricultural & Poorest \\
 & & per person & AI output & & AI output & workers & first \\
\midrule
""" + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
pr = pd.read_csv(R / "alloc_permutation.csv")
L = [f"{a.sample if False else a[1]} & {a.eps} & {a.observed:.1f} & {a.mean if False else a[4]:.1f} & [{a.p5:.1f}, {a.p95:.1f}] & {a.p_low:.3f}" + r" \\" for a in pr.itertuples()]
(T / "s_permutation.tex").write_text(r"""\begin{table}[htbp]
\centering
\caption{Coverage of research per person when research is shuffled within income deciles}
\label{tab:sperm}
\small\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccccc}
\toprule
Sample & $\epsilon$ & Observed & Permutation mean & 5th--95th percentile & $p$ (lower tail) \\
\midrule
""" + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
pb = pd.read_csv(R / "alloc_population_budget.csv"); pb = pb[(pb["sample"] == "EMDE 86")].pivot(index="rule", columns="pop_share", values="eps1")
L = [LAB.get(r, r) + " & " + " & ".join(f(pb.loc[r, s]) for s in (.1, .2, .3, .5)) + r" \\" for g, rs in GROUPS for r in rs] + ["Maximum attainable & " + " & ".join(f(pb.loc["Exposure per person (eps=1)", s]) for s in (.1, .2, .3, .5)) + r" \\"]
(T / "s_people.tex").write_text(r"""\begin{table}[htbp]
\centering
\caption{Potential coverage among 86 EMDEs by share of population funded, $\epsilon=1$ (per cent)}
\label{tab:speople}
\small\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccc}
\toprule
Selection rule & 10\% & 20\% & 30\% & 50\% \\
\midrule
""" + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
print(sorted(p.name for p in T.iterdir()))

q = pd.read_csv(R / "alloc_poverty_definitions.csv")
L = [f"{'All countries' if a.sample.startswith('All') else 'EMDEs'} ($k={a.k}$) & {a.definition.replace('2000-23', '2000--2023').replace('capita', 'capita,') if 'GDP' in a.definition else a.definition} & {a.india_rank} & {a.eps0:.1f} & {a.eps1:.1f} & {'none' if pd.isna(a.eps_star) else format(a.eps_star, '.2f')} & {a.people_eps0:.1f} & {a.people_eps1:.1f}" + r" \\" for a in q.rename(columns={"sample": "smp"}).assign(sample=q["sample"]).itertuples()]
(T / "s_poverty.tex").write_text(r"""\begin{table}[htbp]
\centering
\caption{Poverty targeting under alternative definitions of poverty}
\label{tab:spoverty}
\footnotesize
\begin{tabular}{llcccccc}
\toprule
 & & India's & \multicolumn{2}{c}{Budget in countries} & Switching & \multicolumn{2}{c}{30\% of population} \\
Sample & Poverty ranking & rank & $\epsilon=0$ & $\epsilon=1$ & value $\epsilon^*$ & $\epsilon=0$ & $\epsilon=1$ \\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}
\begin{minipage}{0.95\textwidth}\footnotesize\smallskip
\emph{Notes:} $\epsilon^*$ is the inequality aversion above which poverty targeting covers more than total climate-AI output, searched between 0 and 2. ``None'' means that poverty targeting covers more throughout. India's rank is its position from the poorest within the sample. In the full sample, poverty targeting by household welfare and climate-AI output are effectively tied at $\epsilon=0$ (66.0 per cent each).
\end{minipage}
\end{table}
""")

# ---- regret, single-rule comparison, cost elasticity, 124 countries, variance floor
rg = pd.read_csv(R / "regret.csv").set_index(["sample", "budget", "rule"]); dm = pd.read_csv(R / "regret_dominance.csv")
dm = dm[dm.research.str.startswith("Best")].set_index(["sample", "budget", "simple"]).share_ge
RR = ["Research per person", "Income-adjusted research intensity", "Total climate-AI output", "Narrow climate-AI output (agriculture)", "Total AI output", "Total scientific output", "Population-first", "Poorest-first", "Most-agricultural-first", "Agricultural-workers-first"]
def regret(sn): return "\n".join(LAB.get(r, r) + " & " + " & ".join(" & ".join([f(x["mean"]), f(x["median"]), f(x["max"]), f(x.first_share, 0), f(dm[(sn, b, r)], 0) if (sn, b, r) in dm.index else "--"]) for b in ("countries", "people") for x in [rg.loc[(sn, b, r)]]) + r" \\" for r in RR)
(T / "s_regret.tex").write_text(r"""\begin{table}[htbp]
\centering
\caption{Regret of selection rules over all budgets (percentage points)}
\label{tab:sregret}
\scriptsize\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccccccccc}
\toprule
 & \multicolumn{5}{c}{Equal costs per country} & \multicolumn{5}{c}{Costs proportional to population} \\
\cmidrule(lr){2-6}\cmidrule(lr){7-11}
Selection rule & Mean & Median & Max. & First \% & $\ge$ res.\ \% & Mean & Median & Max. & First \% & $\ge$ res.\ \% \\
\midrule
\multicolumn{11}{l}{\emph{A. All 126 countries}}\\
""" + regret("All 126") + "\n" + r"\multicolumn{11}{l}{\emph{B. 86 EMDEs}}\\" + "\n" + regret("EMDE 86") + "\n" + r"\multicolumn{11}{l}{\emph{C. 84 EMDEs without China and India}}\\" + "\n" + regret("EMDE excl. China and India") + r"""
\bottomrule
\end{tabular}
\begin{minipage}{0.97\textwidth}\footnotesize\smallskip
\emph{Notes:} Regret is the maximum attainable coverage minus the coverage of the rule, for $\epsilon=0$ and $\epsilon=1$ together. Budgets are every number of countries from 1 to $N-1$, or every population share from 1 to 99 per cent. First: share of scenarios in which the rule has the highest coverage of the ten rules, ties included. $\ge$ res.: share of scenarios in which the simple rule covers at least as much as all six research-based rules.
\end{minipage}
\end{table}
""")
w = pd.read_csv(R / "cost_workers_best.csv"); c = pd.read_csv(R / "cost_switch.csv"); SN = [("All 126", "All countries"), ("EMDE 86", "EMDEs"), ("EMDE excl. China and India", "EMDEs excl.\\ China, India")]
w = w.set_index(["sample", "eps"]); c = c.set_index(["sample", "eps"])
L = [f"$\\epsilon={e:g}$ & " + " & ".join(f"{w.loc[(s, e), 'last_alpha_workers_best']:.2f} & {c.loc[(s, e), 'alpha_star']:.2f}" for s, _ in SN) + r" \\" for e in (0, .5, 1, 1.5, 2)]
(T / "s_cost.tex").write_text(r"""\begin{table}[htbp]
\centering
\caption{Highest cost elasticity at which agricultural workers are the best simple rule, and elasticity at which poverty targeting overtakes them}
\label{tab:scost}
\small\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccccc}
\toprule
 & """ + " & ".join(rf"\multicolumn{{2}}{{c}}{{{n}}}" for _, n in SN) + r""" \\
 & Any rule & Poorest & Any rule & Poorest & Any rule & Poorest \\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}
\begin{minipage}{0.95\textwidth}\footnotesize\smallskip
\emph{Notes:} Budget of 30 per cent of the cost of funding every country, with partial funding of the last country. Any rule: highest elasticity, on a grid of 0.01, at which agricultural workers cover at least as much as the other three simple rules. For EMDEs at $\epsilon=0$ the lead is not continuous: population ranks first over part of the range below 0.80. Poorest: elasticity at which poverty targeting overtakes agricultural workers.
\end{minipage}
\end{table}
""")
q = pd.read_csv(R / "budget_sensitivity.csv", keep_default_na=False, na_values=[""]).set_index(["sample", "b", "eps"])
NX = {"Poorest-first": "poverty", "Most-agricultural-first": "share", "Population-first": "population"}
def cell(s, b, e):
    a = q.loc[(s, b, e)]; star = "$^{*}$" if a.switches > 1 else ""; return f"{a.workers_lead_to:.2f}{star} & {NX[a.next_rule]}"
def lead(b, e):
    a = q.loc[("EMDE 86", b, e)]; return "-- & --" if not a.n_research else f"{a.alpha_lo:.2f}--{a.alpha_hi:.2f} & {a.research_max:.1f}"
assert (q.loc[["All 126", "EMDE excl. China and India"]].grid_share == 0).all() and set(q.research_rule.dropna()) == {"Narrow climate-AI output (agriculture)"}
L = [f"{100 * b:.0f}\\% & {e} & " + " & ".join([cell("All 126", b, e), cell("EMDE 86", b, e), lead(b, e), cell("EMDE excl. China and India", b, e)]) + r" \\" for e in (0, 1) for b in (.1, .2, .3, .4, .5)]
(T / "s_budget.tex").write_text(r"""\begin{table}[htbp]
\centering
\caption{Cost elasticity up to which agricultural workers are the best simple rule, by budget share}
\label{tab:sbudget}
\footnotesize\setlength{\tabcolsep}{4pt}
\begin{tabular}{llcccccccc}
\toprule
 & & \multicolumn{2}{c}{All countries} & \multicolumn{4}{c}{EMDEs} & \multicolumn{2}{c}{Excl.\ China, India} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-8}\cmidrule(lr){9-10}
Budget & $\epsilon$ & Up to & Next & Up to & Next & Research leads & Points & Up to & Next \\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}
\begin{minipage}{0.95\textwidth}\footnotesize\smallskip
\emph{Notes:} Up to: highest elasticity, on a grid of 0.01, up to which agricultural workers cover at least as much as the other three simple rules without interruption from zero. $^{*}$: they lead again at some higher elasticity. Next: the simple rule that then leads (share: agricultural share of employment). Research leads: lowest and highest elasticity at which total agricultural climate-AI output covers more than all four simple rules, with the largest difference in percentage points. This does not occur in the other two samples.
\end{minipage}
\end{table}
""")
x = rules.loc["Excl. China and India, k=37"]
L = [LAB.get(r, r) + f" & {f(x.loc[r, 'eps0'])} & {f(x.loc[r, 'eps1'])}" + r" \\" for g_, rs in GROUPS for r in rs] + [f"Maximum attainable & {f(x.loc['Exposure-first (ranked at eps=0)', 'eps0'])} & {f(x.loc['Exposure-first (ranked at eps=1)', 'eps1'])}" + r" \\"]
(T / "s_124.tex").write_text(r"""\begin{table}[htbp]
\centering
\caption{Potential coverage of 37 countries in the sample of 124 countries without China and India, equal costs per country (per cent)}
\label{tab:s124}
\small
\begin{tabular}{lcc}
\toprule
Selection rule & $\epsilon=0$ & $\epsilon=1$ \\
\midrule
""" + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
fl = R / "dml_floor_nested.csv"
if fl.exists():
    fl = pd.read_csv(fl); L = []
    for p, t in [("A", "Yields, hottest month"), ("B", "Yields, annual mean"), ("C", "Value added, hottest month")]:
        for v_, n in [("floor=0.01", "floor at 1 per cent"), ("floor=0.05", "floor at 5 per cent (main)"), ("floor=0.10", "floor at 10 per cent"), ("nested", "fully nested cross-fitting")]:
            a = fl[(fl.pair == p) & (fl.variant == v_)]; assert len(a) == 1; a = a.iloc[0]
            L.append(f"{t}, {n} & {f(a.estimate, 2)} & {a.se:.2f} & [{f(a.ci_low, 2)}, {f(a.ci_high, 2)}] & " + (f"{100 * a.share_floored_median:.1f}" if v_ != "nested" else "--") + r" \\")
    (T / "s_floor.tex").write_text(r"""\begin{table}[htbp]
\centering
\caption{Doubly robust difference in heat response: variance floor and nested cross-fitting}
\label{tab:sfloor}
\small\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccc}
\toprule
Outcome, shock and variant & Estimate & SE & 95\% interval & Floored (\%) \\
\midrule
""" + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

vr = pd.read_csv(R / "regret_variants.csv").set_index(["exposure", "budget", "sample", "eps"])
NM = {"Main": "Main measure", "Rural population": "Rural population", "Partial reach: internet use": "Partial reach: internet use", "Partial reach: readiness": "Partial reach: ND-GAIN readiness"}
SX = ["All 126", "EMDE 86", "EMDE excl. China and India"]
same = [e for e in vr.index.get_level_values(0).unique() if vr.loc[e].max_shortfall.max() < 1e-6 and e != "Main"]; print("no shortfall:", same)
L = [NM[e] + " & " + " & ".join(f(vr.loc[(e, b_, s, ep), "max_shortfall"]) for b_ in ("countries", "people") for s in SX for ep in (0, 1)) + r" \\" for e in NM] + [f"{len(same)} other measures & " + " & ".join(["0.0"] * 12) + r" \\"]
(T / "s_variants_regret.tex").write_text(r"""\begin{table}[htbp]
\centering
\caption{Largest shortfall of the single rule against any research-based rule, by exposure measure (percentage points)}
\label{tab:svariantsregret}
\footnotesize\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{lcccccccccccc}
\toprule
 & \multicolumn{6}{c}{Equal costs: agricultural workers} & \multicolumn{6}{c}{Proportional costs: agricultural share} \\
\cmidrule(lr){2-7}\cmidrule(lr){8-13}
 & \multicolumn{2}{c}{All} & \multicolumn{2}{c}{EMDEs} & \multicolumn{2}{c}{Excl.\ CN, IN} & \multicolumn{2}{c}{All} & \multicolumn{2}{c}{EMDEs} & \multicolumn{2}{c}{Excl.\ CN, IN} \\
Exposure measure, $\epsilon=$ & 0 & 1 & 0 & 1 & 0 & 1 & 0 & 1 & 0 & 1 & 0 & 1 \\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}
\begin{minipage}{0.97\textwidth}\footnotesize\smallskip
\emph{Notes:} Largest amount, over all budgets, by which a research-based rule covers more than the single rule. Zero means that the single rule covers at least as much at every budget. Excl.\ CN, IN: 84 EMDEs without China and India. The other measures are the number of agricultural workers, no temperature term, three hot-climate weightings, the 2000--2023 agricultural share, and exposure uniform across deciles.
\end{minipage}
\end{table}
""")
