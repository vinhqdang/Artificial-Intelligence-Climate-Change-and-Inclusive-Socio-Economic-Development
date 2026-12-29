# Submission log

## Current status

Submitted to the *Journal of Economic and Administrative Sciences* (JEAS, Emerald). Submission reported complete on 29 December 2026 (UTC). Waiting for the editor.

| Item | Value |
|---|---|
| Title | Whose climate exposure would AI adaptation funding reach? Research capacity, income and inclusive allocation in agriculture |
| JEAS manuscript number | To be added from the confirmation email |
| Route | Transfer from the *International Journal of Social Economics* (IJSE-12-2026-1643) |
| Submitted files | `paper_jeas/submission/` at commit `dd93b62` |
| Length | About 7,980 words, counting 280 for each of 3 figures and 3 tables (limit 8,000) |
| Funding | None |
| Competing interests | None |

## History

| Manuscript | Journal | Outcome |
|---|---|---|
| IJSE-11-2026-1536 | IJSE | Declined (earlier, longer version) |
| AIA-D-26-02349 | AIA | Declined |
| IJSE-12-2026-1643 | IJSE | Transfer to JEAS recommended by the editor |
| Number pending | JEAS | Submitted |

## Main points to remember for a revision

- Doubly robust estimates depend on the scikit-learn version. The paper uses 1.10.0 and 200 sample splits; version 1.8.0 gives similar values (`results/jeas/dml_splits_sklearn_1.8.0.csv`).
- The switching cost elasticity of about one half holds for a budget of 30 per cent with inverse-welfare weights. It changes with the budget and the sample (Table S6).
- Agricultural climate-AI output leads all simple rules in some cells among EMDEs at budgets of 10 to 30 per cent.
- With reach limited to internet users, research-based rules can lead by up to 6.5 points when exposed people are weighted equally.

## Not done, and likely reviewer requests

- Fractional counting of publications with authors in several countries.
- Heat measured in the growing season instead of the hottest calendar month.
- Actual programme cost data.
- An anonymous replication archive. The public repository shows the author's name.

## Next steps

1. Add the JEAS manuscript number.
2. Do not submit the paper elsewhere while JEAS is considering it.
3. If a revision is invited, start from commit `dd93b62` and `README_JEAS.md`.
4. On acceptance, deposit code and processed data in a public repository, as the data availability statement promises.
