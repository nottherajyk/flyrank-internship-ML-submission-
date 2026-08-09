# Finding the Pages Worth Fixing

A reproducible FlyRank Search Intelligence capstone for **Refresh / Content Opportunity Scoring**.

## Research question

> Can a leakage-safe model rank content pages that deserve review better than a transparent decline heuristic?

The project turns search-performance features into:

**page → opportunity score → reason codes → recommended action**

## Data

The project is designed for the FlyRank Internship Warehouse release `v20260703`. The warehouse contains approximately 81.8M rows across content, daily performance, and query-level tables.

For immediate development and validation, the repository also supports FlyRank's public 30k starter dataset. The starter release contains anonymized content-performance rows and a published reference benchmark of approximately:

- Rule baseline Precision@50: 0.26
- Random Forest Precision@50: 0.74

These numbers are **FlyRank-published reference results**, not represented as an independent reproduction by this repository until the pipeline is executed locally.

## Safety

- No client names, domains, URLs, private queries, credentials, or raw exports.
- Never commit the gated warehouse.
- Do not use `trend_direction`, `trend_pct`, `health_score`, or product recommendation flags as model features when they define or leak the target.
- Public outputs should remain anonymized and aggregate.
- This work supports content decisions; it does not establish causality or prove Google's ranking algorithm.

## Run

### Starter dataset

```bash
python -m pip install -r requirements.txt
python src/run_starter.py
```

The script downloads the public starter dataset through Hugging Face `datasets`, creates a client-holdout split, trains a Random Forest, compares it with a decline-based baseline, produces ranking metrics and charts, and writes a ranked recommendation table.

### Full warehouse

Accept the FlyRank warehouse terms and use a Hugging Face read token. Do not put the token in this repository.

The intended full-release workflow uses DuckDB over `hf://datasets/FlyRank/internship-warehouse` and engineers features from the warehouse rather than copying product flags.

## Paper

The GitHub Pages paper lives in `paper/index.html`.

Set the final deployed URL in:

`submission/paper_url.txt`

The file must contain exactly one URL.

## Reproducibility

See:

- `work/01_data_audit.ipynb`
- `work/02_feature_engineering.ipynb`
- `work/03_baseline_vs_model.ipynb`
- `work/04_validation.ipynb`
- `work/05_capstone.ipynb`

