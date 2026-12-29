"""Figure 1 of the JEAS manuscript: exposure and the countries chosen by three rules among 86 EMDEs (k = 25)."""
from pathlib import Path
import importlib.util, sys
import pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "code"))
sp = importlib.util.spec_from_file_location("mf", ROOT / "code/43_manuscript_figures.py")
mf = importlib.util.module_from_spec(sp); sp.loader.exec_module(mf)
t = pd.read_csv(ROOT / "results/jeas/alloc_rules.csv", keep_default_na=False)
sel = t[t["sample"] == "EMDE 86, k=25"].set_index("rule")["selected"].str.split()
r = pd.read_csv(ROOT / "results/jeas/alloc_country_ranks.csv").set_index("iso3")
emde = r.index[r.emde == 1]
feats = mf.boundaries(ROOT / "data/raw/natural_earth/ne_50m_admin_0_countries_v5.1.2.geojson")
paths = mf.country_paths(feats, r.index)
fig, ax = plt.subplots(2, 2, figsize=(11.5, 6.0), layout="constrained"); ax = ax.ravel()
bins = [(0, .1, "#dce6ee", "<0.1%"), (.1, .5, "#9fc0d8", "0.1–0.5%"), (.5, 2, "#4d86ad", "0.5–2%"), (2, 10, "#1f5a85", "2–10%"), (10, 101, "#0a2438", "≥10%")]
col = lambda v: next(c for a, b, c, _ in bins if a <= v < b)
mf.world_map(ax[0], paths, {i: col(r.share0_emde[i]) for i in emde})
ax[0].set_title("A   Share of EMDE agricultural heat exposure (equal weights)", loc="left", weight="bold", fontsize=9)
ax[0].legend(handles=[Patch(color=c, label=l) for *_, c, l in bins] + [Patch(color=mf.OUT, label="Outside EMDE sample")],
             frameon=False, ncols=6, loc="upper center", bbox_to_anchor=(.5, .06), fontsize=7, columnspacing=1.0, handlelength=1.4)
LABEL = {"Total climate-AI output": "Total climate-AI output", "Poorest-first": "Poorest first", "Agricultural-workers-first": "Most agricultural workers first"}
for a, tag, rule in [(ax[1], "B", "Total climate-AI output"), (ax[2], "C", "Poorest-first"), (ax[3], "D", "Agricultural-workers-first")]:
    s = set(sel[rule]); assert len(s) == 25
    mf.world_map(a, paths, {i: ("#b5651d" if i in s else "#a9cbe3") for i in emde})
    a.set_title(f"{tag}   {LABEL[rule]}: 25 countries selected", loc="left", weight="bold", fontsize=9)
    a.legend(handles=[Patch(color="#b5651d", label="Selected"), Patch(color="#a9cbe3", label="Eligible, not selected"), Patch(color=mf.OUT, label="Outside EMDE sample")],
             frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(.5, .06), fontsize=7)
for x in ("pdf", "png"): fig.savefig(ROOT / f"results/jeas/fig_map.{x}", dpi=200, bbox_inches="tight")
