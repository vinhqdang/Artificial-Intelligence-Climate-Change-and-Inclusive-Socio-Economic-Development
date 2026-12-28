"""Extra inputs for the JEAS revision -> data/processed/jeas_inputs.csv (one row per ISO3).

agri_workers   people employed in agriculture, latest year <= 2023 (ILO modelled, via Our World in Data)
internet_last  individuals using the internet, % of population, latest of 2022-2023 (WDI IT.NET.USER.ZS)
narrow_stock   depreciated stock in 2022 (delta = 0.15) of works 1998-2022 whose title or abstract
               combines AI terms, climate, and agriculture / drought / early-warning terms
               (OpenAlex text search; independent of the deprecated OpenAlex Concepts tags)
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json, time
import pandas as pd, requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "jeas"; RAW.mkdir(parents=True, exist_ok=True)
QUERY = ('("machine learning" OR "deep learning" OR "artificial intelligence" OR "neural network") AND '
         '(agriculture OR crop OR drought OR irrigation OR farmer OR "early warning") AND climate')

def get(url, path, params=None):
    if not path.exists():
        for a in range(4):
            try:
                r = requests.get(url, params=params, timeout=40); r.raise_for_status()
                path.write_bytes(r.content); break
            except requests.RequestException:
                if a == 3: raise
                time.sleep(2 ** a)
    return path

def narrow(y):
    d = json.loads(get("https://api.openalex.org/works", RAW / f"narrow_{y}.json",
        {"filter": f"title_and_abstract.search:{QUERY},publication_year:{y}",
         "group_by": "authorships.countries", "per_page": 200}).read_text())
    assert d["meta"]["groups_count"] < 200
    return [(g["key"].rsplit("/", 1)[-1], y, g["count"]) for g in d["group_by"]]

cy = pd.read_csv(ROOT / "data/processed/country_year_v2.csv", keep_default_na=False, na_values=[""])
iso = cy.drop_duplicates("iso2").set_index("iso2")["iso3"]
with ThreadPoolExecutor(5) as ex:
    n = pd.DataFrame(sum(ex.map(narrow, range(1998, 2023)), []), columns=["iso2", "year", "n"])
n["iso3"] = n.iso2.map(iso); n = n.dropna(subset=["iso3"])
narrow_stock = (n.n * 0.85 ** (2022 - n.year)).groupby(n.iso3).sum()

w = pd.read_csv(get("https://ourworldindata.org/grapher/number-of-people-employed-in-agriculture.csv", RAW / "agri_workers.csv"))
w = w[w.Year <= 2023].dropna(subset=["Code"]).sort_values("Year").groupby("Code").last()
net = []
for y in (2022, 2023):
    for r in json.loads(get("https://api.worldbank.org/v2/country/all/indicator/IT.NET.USER.ZS", RAW / f"net_{y}.json",
                            {"format": "json", "per_page": 400, "date": y}).read_text())[1]:
        if r["value"] is not None: net.append((r["countryiso3code"], y, r["value"]))
net = pd.DataFrame(net, columns=["iso3", "year", "v"]).sort_values("year").groupby("iso3").v.last()
out = pd.DataFrame(index=sorted(cy.iso3.unique()))
out["agri_workers"] = w["Agriculture"]; out["agri_workers_year"] = w["Year"]
out["internet_last"] = net; out["narrow_stock"] = narrow_stock.reindex(out.index).fillna(0.0)
out.rename_axis("iso3").to_csv(ROOT / "data/processed/jeas_inputs.csv", float_format="%.4f")
print(out.notna().sum().to_dict(), out.agri_workers_year.value_counts().to_dict())
print(out.narrow_stock.sort_values(ascending=False).head(12).round(0).to_dict())
