"""
Full warehouse capstone template.

This file intentionally does not contain a token and does not download the
gated warehouse. Run it after accepting FlyRank's terms and configuring a
Hugging Face read token locally.

Core design:
1. Aggregate daily performance up to an observation cutoff.
2. Build a strictly future outcome window.
3. Join content attributes.
4. Never use future-derived columns as features.
5. Hold out clients or use a time-aware split.
"""

import duckdb

con = duckdb.connect()
# Locally, configure your token without committing it:
# con.execute("CREATE SECRET (TYPE huggingface, TOKEN ?)", [token])

REL = "hf://datasets/FlyRank/internship-warehouse"

QUERY = f"""
WITH daily AS (
    SELECT
        client_id,
        content_id,
        report_date,
        SUM(impressions) AS impressions,
        SUM(clicks) AS clicks
    FROM read_parquet(
        '{REL}/fact_content_daily_performance/**/*.parquet'
    )
    GROUP BY 1,2,3
),
observation AS (
    SELECT
        client_id,
        content_id,
        SUM(CASE WHEN report_date BETWEEN DATE '2026-01-01' AND DATE '2026-03-31'
                 THEN impressions ELSE 0 END) AS impressions_obs,
        SUM(CASE WHEN report_date BETWEEN DATE '2026-01-01' AND DATE '2026-03-31'
                 THEN clicks ELSE 0 END) AS clicks_obs
    FROM daily
    GROUP BY 1,2
),
future AS (
    SELECT
        client_id,
        content_id,
        SUM(CASE WHEN report_date BETWEEN DATE '2026-04-01' AND DATE '2026-04-30'
                 THEN impressions ELSE 0 END) AS impressions_future,
        SUM(CASE WHEN report_date BETWEEN DATE '2026-04-01' AND DATE '2026-04-30'
                 THEN clicks ELSE 0 END) AS clicks_future
    FROM daily
    GROUP BY 1,2
)
SELECT *
FROM observation
JOIN future USING (client_id, content_id)
"""

# Adapt column names after inspecting the actual warehouse data dictionary.
# The important property is the temporal boundary: features <= cutoff,
# label > cutoff.
