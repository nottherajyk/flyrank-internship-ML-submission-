"""
FlyRank starter-data capstone runner.

Important:
The starter dataset exposes `trend_direction`, so this is a benchmark/pilot
workflow. For the final warehouse capstone, define the target from a future
window and remove all future-derived fields from features.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd

from datasets import load_dataset
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
CHARTS = OUT / "charts"
OUT.mkdir(exist_ok=True)
CHARTS.mkdir(exist_ok=True)

df = load_dataset("FlyRank/internship-starter", split="train").to_pandas()

# Target: starter release's decline state. The full warehouse version should
# replace this with a genuinely forward-looking label.
df["target"] = (df["trend_direction"].astype(str).str.lower() == "down").astype(int)

# Safe feature set. Deliberately exclude identifiers, trend fields, and
# FlyRank product flags that encode the outcome.
numeric = [
    "search_volume", "competition", "cpc", "word_count", "char_count",
    "impressions_90d", "clicks_90d", "pageviews_90d", "sessions_90d",
    "users_90d", "engaged_sessions_90d", "ai_sessions_90d", "scroll_events_90d",
    "days_with_impressions", "days_with_sessions",
    "impressions_last_30d", "clicks_last_30d", "sessions_last_30d",
    "impressions_prev_30d", "clicks_prev_30d", "sessions_prev_30d",
    "content_age_days", "age_tier_order", "days_since_last_update",
    "ctr", "avg_position", "engagement_rate", "scroll_rate", "ai_traffic_pct"
]
categorical = [
    "competition_level", "content_type", "main_intent",
    "provider_used", "model_used", "age_tier", "freshness_tier",
    "word_count_tier", "char_count_tier", "impression_tier", "position_tier"
]
numeric = [c for c in numeric if c in df.columns]
categorical = [c for c in categorical if c in df.columns]

X = df[numeric + categorical].copy()
y = df["target"]
groups = df["client_id"]

splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
train_idx, test_idx = next(splitter.split(X, y, groups=groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

pre = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numeric),
    ("cat", Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical)
])

model = Pipeline([
    ("pre", pre),
    ("rf", RandomForestClassifier(
        n_estimators=500,
        min_samples_leaf=4,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ))
])

model.fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]

# Transparent baseline: recent click decline, with a modest scale term.
test_raw = df.iloc[test_idx].copy()
eps = 1.0
decline = 1 - (
    (test_raw["clicks_last_30d"] + eps) /
    (test_raw["clicks_prev_30d"] + eps)
)
scale = np.log1p(test_raw["impressions_90d"])
baseline_score = decline * scale
baseline_score = baseline_score.replace([np.inf, -np.inf], np.nan).fillna(0)

def precision_at_k(scores, labels, k):
    order = np.argsort(-np.asarray(scores))[:k]
    return float(np.asarray(labels)[order].mean())

def recall_at_k(scores, labels, k):
    labels = np.asarray(labels)
    positives = labels.sum()
    if positives == 0:
        return float("nan")
    order = np.argsort(-np.asarray(scores))[:k]
    return float(labels[order].sum() / positives)

metrics = {}
for k in (10, 25, 50, 100):
    metrics[f"model_precision_at_{k}"] = precision_at_k(proba, y_test, k)
    metrics[f"model_recall_at_{k}"] = recall_at_k(proba, y_test, k)
    metrics[f"baseline_precision_at_{k}"] = precision_at_k(baseline_score, y_test, k)
    metrics[f"baseline_recall_at_{k}"] = recall_at_k(baseline_score, y_test, k)

metrics["model_pr_auc"] = float(average_precision_score(y_test, proba))
metrics["model_roc_auc"] = float(roc_auc_score(y_test, proba))

# Ranked action queue.
ranked = test_raw[[
    "content_id", "client_id", "content_type", "main_intent",
    "impressions_90d", "clicks_90d", "clicks_last_30d",
    "clicks_prev_30d", "ctr", "avg_position", "days_since_last_update"
]].copy()
ranked["model_score"] = proba
ranked["baseline_score"] = baseline_score.values
ranked["rank"] = ranked["model_score"].rank(method="first", ascending=False).astype(int)

def reason(row):
    reasons = []
    if row["clicks_prev_30d"] > 0 and row["clicks_last_30d"] < row["clicks_prev_30d"]:
        reasons.append("recent click decline")
    if pd.notna(row["avg_position"]) and row["avg_position"] <= 20:
        reasons.append("visible in search")
    if pd.notna(row["days_since_last_update"]) and row["days_since_last_update"] > 180:
        reasons.append("stale update interval")
    if row["impressions_90d"] >= df["impressions_90d"].median():
        reasons.append("meaningful impression volume")
    return "; ".join(reasons[:3]) or "model-ranked opportunity"

def action(row):
    if row["avg_position"] <= 10 and row["clicks_last_30d"] < row["clicks_prev_30d"]:
        return "CTR/content review"
    if row["days_since_last_update"] > 180:
        return "Refresh"
    return "Investigate"

ranked["reason_codes"] = ranked.apply(reason, axis=1)
ranked["recommended_action"] = ranked.apply(action, axis=1)
ranked = ranked.sort_values("model_score", ascending=False)
ranked.to_csv(OUT / "ranked_recommendations.csv", index=False)

with open(OUT / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print(json.dumps(metrics, indent=2))
print(f"\nWrote: {OUT / 'ranked_recommendations.csv'}")
