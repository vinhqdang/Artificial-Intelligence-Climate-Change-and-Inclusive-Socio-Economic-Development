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
\emph{Notes:} Percentage points of annual growth per $^{\circ}$C, 2000--2023. FE: country and year fixed effects, standard errors clustered by country. The FE interaction adds the controls listed in Section~\ref{sec:yields}. Doubly robust: median of 20 sample splits with split-adjusted standard errors, propensities clipped to $[0.1,0.9]$. A positive difference means a smaller heat loss where research capacity is above the level predicted by income. All rows in a panel use the same observations.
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
\emph{Notes:} $\epsilon^*$ is the inequality aversion above which poverty targeting covers more than total climate-AI output, searched between 0 and 3. ``None'' means that poverty targeting covers more throughout. India's rank is its position from the poorest within the sample. In the full sample, poverty targeting by household welfare and climate-AI output are effectively tied at $\epsilon=0$ (66.0 per cent each).
\end{minipage}
\end{table}
""")
