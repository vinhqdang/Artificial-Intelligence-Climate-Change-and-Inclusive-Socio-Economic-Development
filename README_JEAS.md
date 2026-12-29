# Replication guide: JEAS manuscript

Manuscript: "Whose climate exposure would AI adaptation funding reach? Research capacity, income and inclusive allocation in agriculture" (`paper_jeas/`).

The submission files in `paper_jeas/submission/` were built at commit `dd93b62`.

## 1. Environment

Python 3.13 with the versions in `requirements-jeas.txt`.

```bash
python3.13 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements-jeas.txt
```

The version of scikit-learn matters. The doubly robust estimates use histogram gradient boosting, which grows slightly different trees in different releases. The results in the paper use scikit-learn 1.10.0. Scripts 61 and 64 stop with an error under any other version. The versions of Python, NumPy and pandas did not change the estimates in our tests, and the allocation and fixed-effects results do not use scikit-learn.

## 2. Replication from processed data

The processed data are in `data/processed/`. No download is needed. Run the commands from the repository root with the environment activated, for example:

```bash
source .venv/bin/activate
```

```bash
OMP_NUM_THREADS=1 python code/60_jeas_allocation.py
```

| Script | Purpose | Time on 4 cores |
|---|---|---|
| `code/60_jeas_allocation.py` | Main allocation results | 1 min |
| `code/62_jeas_map.py` | Country maps (after 60) | 10 s |
| `code/63_jeas_cost_regret.py` | Regret, dominance and cost elasticity | 1 min |
| `code/65_jeas_budget_sample.py` | Budget sensitivity, continuous budgets, extended sample | 1 min |
| `code/61_dml_sensitivity.py --pair A` (then `B`, `C`, `--combine`) | Fixed effects and doubly robust estimates, 200 sample splits | about 10 min per pair |
| `code/64_dml_floor_nested.py --pair A` (then `B`, `C`, `--combine`; after 61) | Variance floor and nested cross-fitting | about 25 min per pair |
| `paper_jeas/build_tables.py` | LaTeX tables from `results/jeas/` | 2 s |

`paper_jeas/build.sh` rebuilds the PDF files (needs `pdflatex`), and `paper_jeas/make_submission.py` the Word files (needs `pandoc`, `pdftoppm` and `python-docx`).

## 3. Automated checks

```bash
.venv/bin/python -m pytest code/tests/test_jeas.py
```

The tests recompute Tables I and II, the dominance results, the switching values and one sample split of each doubly robust estimate, and fail if a stored result is not reproduced. Add `-m "not slow"` to skip the doubly robust check. `code/61_dml_sensitivity.py --check` refits two splits per outcome.

## 4. Where each result comes from

| Manuscript | Script | File in `results/jeas/` |
|---|---|---|
| Table I | 60 | `alloc_rules.csv` |
| Table II | 60 | `alloc_population_budget.csv` |
| Table III | 61 | `dml_sensitivity.csv` |
| Figure 1 | 62 | `fig_map.pdf` |
| Figure 2 | 63 | `fig_cost.pdf` |
| Figure 3 | 60 | `fig_threshold.pdf`, `alloc_threshold.csv` |
| Table S1 | 61 | `dml_sensitivity.csv`, `dml_overlap.csv` |
| Table S2 | 64 | `dml_floor_nested.csv` |
| Tables S3, S4 | 63 | `regret.csv`, `regret_dominance.csv`, `regret_variants.csv` |
| Table S5 | 63 | `cost_workers_best.csv`, `cost_switch.csv` |
| Table S6 | 65 | `budget_sensitivity.csv` |
| Table S7 | 60 | `alloc_rules.csv` |
| Table S8 | 60 | `alloc_exposure_variants.csv` |
| Table S9 | 60 | `alloc_poverty_definitions.csv` |
| Table S10 | 60 | `alloc_permutation.csv` |
| Table S11 | 60 | `alloc_population_budget.csv` |
| Table S12 | 60 | `alloc_country_ranks.csv`, `alloc_rules.csv` |
| Continuous budgets and extended sample (Section S5) | 65 | `budget_breakpoints.csv`, `sample_extended.csv` |

`dml_splits.csv` holds the estimate and standard error of every sample split. `dml_splits_sklearn_1.8.0.csv` holds the same splits under scikit-learn 1.8.0, for comparison.

## 5. Reconstruction from raw data

`code/10_download_v2.py`, `11_build_v2.py`, `12_build_agri.py` and `59_jeas_inputs.py` download the sources and build `data/processed/`. This needs network access. OpenAlex, the World Bank and Our World in Data revise their data, so a new download can give slightly different values from the ones used in the paper.

## 6. Other material in this repository

`paper/`, `paper_ijse/` and scripts `01` to `03`, `20`, `40`, `41` and `42` belong to earlier versions and are not used in this manuscript. Scripts `30`, `31`, `43` and `50` come from those versions, but the scripts above import functions from some of them.
