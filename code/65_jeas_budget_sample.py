"""Budget sensitivity, continuous-budget dominance and sample restriction for the JEAS manuscript.

  results/jeas/budget_sensitivity.csv    preferred rule and research-rule lead by budget share b and cost elasticity alpha
  results/jeas/budget_breakpoints.csv    dominance over every population share from 1 to 99 per cent, checked at breakpoints
  results/jeas/sample_extended.csv       main quantities when countries outside the cereal-yield panel are added

Reuses the definitions of 60_jeas_allocation.py (executed up to the results tables).
"""
from pathlib import Path
import contextlib, io
import numpy as np, pandas as pd
from scipy.optimize import brentq
ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "code/60_jeas_allocation.py").read_text().split('samples = {"All 126, k=37"')[0]
RES = ["Research per person", "Income-adjusted research intensity", "Total climate-AI output", "Narrow climate-AI output (agriculture)", "Total AI output", "Total scientific output"]
SIMPLE = ["Agricultural-workers-first", "Population-first", "Poorest-first", "Most-agricultural-first"]
TOL = 1e-9
order = lambda x: np.argsort(-np.asarray(x, float), kind="mergesort")

def definitions(source):
    g = {"__file__": str(ROOT / "code/60_jeas_allocation.py"), "__name__": "alloc"}
    with contextlib.redirect_stdout(io.StringIO()): exec(compile(source, "alloc", "exec"), g)
    return g

def fcov(o, cost, m, b):
    cs = np.r_[0, np.cumsum(cost[o])]; ms = np.r_[0, np.cumsum(m[o])]
    return 100 * np.interp(b, cs / cs[-1], ms)

def breakpoints(orders, cost, lo, hi):
    """Budget shares at which some ranking changes slope. Coverage is linear in the budget between them."""
    x = np.concatenate([np.cumsum(cost[o]) / cost.sum() for o in orders]); return np.unique(np.r_[lo, x[(x > lo) & (x < hi)], hi])

def main():
    g = definitions(SRC); mass, RULES, OUT = g["mass"], g["RULES"], g["OUT"]
    samples = [("All 126", g["full"]), ("EMDE 86", g["em"]), ("EMDE excl. China and India", g["em2"])]
    A, E = np.round(np.arange(0, 1.0001, .01), 2), np.round(np.arange(0, 2.0001, .02), 2)

    # 1. budget share b
    rows = []
    for sn, d in samples:
        pw = d["pop"].to_numpy(float); O = {r: order(RULES[r](d)) for r in SIMPLE + RES}; M = {e: mass(d, e) for e in E}
        for b in (.1, .2, .3, .4, .5):
            Z = np.array([[[fcov(O[r], pw ** a, M[e], b) for r in SIMPLE + RES] for a in A] for e in E])
            lead = Z[:, :, 4:].max(2) - Z[:, :, :4].max(2)
            for eps in (0, 1):
                z = Z[int(np.argmin(abs(E - eps)))]; w = z[:, 0] >= z[:, :4].max(1) - TOL; stop = int(np.argmin(w)) if not w.all() else len(A)
                r = z[:, 4:].max(1) - z[:, :4].max(1); pos = np.flatnonzero(r > TOL); j = int(r.argmax())
                rows.append([sn, b, eps, A[stop - 1] if stop else np.nan, SIMPLE[int(z[stop, :4].argmax())] if stop < len(A) else "", A[np.flatnonzero(w).max()] if w.any() else np.nan,
                             int(np.abs(np.diff(w.astype(int))).sum()), len(pos), A[pos.min()] if len(pos) else np.nan, A[pos.max()] if len(pos) else np.nan,
                             max(r[j], 0), RES[int(z[j, 4:].argmax())] if len(pos) else "", 100 * (lead > TOL).mean(), max(lead.max(), 0)])
    t = pd.DataFrame(rows, columns="sample b eps workers_lead_to next_rule workers_last_lead switches n_research alpha_lo alpha_hi research_max research_rule grid_share grid_max".split())
    t.to_csv(OUT / "budget_sensitivity.csv", index=False, float_format="%.5f"); print(t.round(3).to_string())

    # 2. every population share in [0.01, 0.99]: differences are piecewise linear, so extrema lie at breakpoints
    rows = []
    for sn, d in samples + [("Excl. China and India", g["nocn"])]:
        cost = d["pop"].to_numpy(float); O = {r: order(RULES[r](d)) for r in RES + SIMPLE}
        for eps in (0, 1):
            m = mass(d, eps); B = breakpoints(O.values(), cost, .01, .99); s = fcov(O["Most-agricultural-first"], cost, m, B)
            for r in RES: rows.append([sn, eps, "Most-agricultural-first", r, .01, .99, len(B), (fcov(O[r], cost, m, B) - s).max()])
            for lo, hi in ((.05, .95), (.01, .99)):
                B = breakpoints([O["Total climate-AI output"], O["Poorest-first"]], cost, lo, hi)
                rows.append([sn, eps, "Poorest-first", "Total climate-AI output", lo, hi, len(B), (fcov(O["Total climate-AI output"], cost, m, B) - fcov(O["Poorest-first"], cost, m, B)).max()])
    t = pd.DataFrame(rows, columns="sample eps simple research lo hi n_breakpoints max_difference".split()); t.to_csv(OUT / "budget_breakpoints.csv", index=False, float_format="%.5f")
    print(t.groupby(["sample", "simple", "lo", "eps"], sort=False).max_difference.max().round(4).to_string())

    # 3. countries with complete allocation data but no eligible observation in the cereal-yield panel
    a_, b_ = "c = agri.policy_country_frame(frame, panel)", "c = agri.policy_country_frame(EXT(panel, frame), panel)"; assert SRC.count(a_) == 1
    ext = '''
def EXT(panel, frame):
    f = panel[~panel.iso3.isin(frame.iso3)].dropna(subset=["ln_gdppc_l1", "ln_kpc_lag", "base_temp"])
    return pd.concat([frame, f])
'''
    chk = '"ready_last", "urban_last", "internet_last", "pop22"]].notna'; assert SRC.count(chk) == 1   # readiness is used only in a partial-reach test
    h = definitions(SRC.replace(chk, chk.replace('"ready_last", ', "")).replace("panel = agri.load_panel()", ext + "panel = agri.load_panel()", 1).replace(a_, b_)); rows = []
    new = [i for i in h["full"].index if i not in g["full"].index]; print("added:", new, [h["full"].name[i] for i in new])
    for lab, q in (("main", g), ("extended", h)):
        for sn, d in [("All countries", q["full"]), ("EMDEs", q["em"]), ("EMDEs excl. China and India", q["em2"])]:
            n = len(d); k = int(np.floor(.3 * n)); pw = d["pop"].to_numpy(float); O = {r: order(RULES[r](d)) for r in RES + SIMPLE}
            D = lambda e: (lambda m: m[O["Total climate-AI output"][:k]].sum() - m[O["Poorest-first"][:k]].sum())(mass(d, e))
            rec = dict(sample=sn, version=lab, N=n, k=k, eps_star=brentq(D, 0, 2) if D(0) * D(2) < 0 else np.nan)
            for eps in (0, 1):
                m = mass(d, eps); mx = np.sort(m)[::-1][:k].sum()
                for r, s in (("Agricultural-workers-first", "workers"), ("Total climate-AI output", "climai"), ("Poorest-first", "poorest")): rec[f"{s}_eps{eps}"] = 100 * m[O[r][:k]].sum()
                rec[f"workers_ratio_eps{eps}"] = rec[f"workers_eps{eps}"] / mx
                rec[f"poorest_people_eps{eps}"] = fcov(O["Poorest-first"], pw, m, .3); rec[f"share_people_eps{eps}"] = fcov(O["Most-agricultural-first"], pw, m, .3)
                B = np.arange(1, n) / n; one = np.ones(n); rec[f"workers_gap_eps{eps}"] = max(np.max(fcov(O[r], one, m, B) - fcov(O["Agricultural-workers-first"], one, m, B)) for r in RES)
                B = breakpoints(O.values(), pw, .01, .99); rec[f"share_gap_eps{eps}"] = max(np.max(fcov(O[r], pw, m, B) - fcov(O["Most-agricultural-first"], pw, m, B)) for r in RES)
            rows.append(rec)
    t = pd.DataFrame(rows); t["added"] = ["" if v == "main" else " ".join(new) for v in t.version]; t.to_csv(OUT / "sample_extended.csv", index=False, float_format="%.5f"); print(t.T.to_string())

if __name__ == "__main__": main()
