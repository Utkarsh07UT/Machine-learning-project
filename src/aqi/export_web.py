"""Export trained ML tree models and EDA/benchmark analytics to compact web JSON."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor

from src.aqi.config import AQI_BUCKETS, CITY_COORDS, CORE_POLLUTANTS, POLLUTANT_COLS, SEASON_ORDER, get_indian_season


def _parse_base_score(raw_bs: Any, n_classes: int = 1) -> list[float]:
    """Parse XGBoost learner_model_param.base_score string into floats."""
    if isinstance(raw_bs, (int, float)):
        return [float(raw_bs)] * n_classes
    s = str(raw_bs).strip()
    nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)]
    if not nums:
        return [0.5] * n_classes
    if len(nums) == 1 and n_classes > 1:
        return nums * n_classes
    return nums


def _export_sklearn_tree(tree_obj: Any, is_classifier: bool) -> list[list[Any]]:
    """Serialize a scikit-learn DecisionTree into compact flat node rows.

    Node format: [feat_idx, threshold, left_idx, right_idx, leaf_val]
    For internal nodes leaf_val is 0; for leaf nodes feat_idx is -1.
    """
    t = tree_obj.tree_
    nodes: list[list[Any]] = []
    for i in range(t.node_count):
        left = int(t.children_left[i])
        right = int(t.children_right[i])
        if left == -1:  # leaf
            if is_classifier:
                probs = t.value[i, 0, :]
                total = float(probs.sum()) or 1.0
                val = [round(float(p / total), 5) for p in probs]
            else:
                val = round(float(t.value[i, 0, 0]), 4)
            nodes.append([-1, 0, -1, -1, val])
        else:
            nodes.append([int(t.feature[i]), float(t.threshold[i]), left, right, 0])
    return nodes


def _export_xgb_tree(xgb_json_str: str) -> list[list[Any]]:
    """Convert one XGBoost JSON tree dump into flat node rows.

    XGBoost splits as: val < split_condition -> yes (left), else -> no (right).
    """
    root = json.loads(xgb_json_str)
    flat_nodes: list[list[Any]] = []

    def visit(node: dict[str, Any]) -> int:
        idx = len(flat_nodes)
        flat_nodes.append([])  # placeholder
        if "leaf" in node:
            flat_nodes[idx] = [-1, 0, -1, -1, round(float(node["leaf"]), 6)]
            return idx
        split_str = str(node["split"])
        feat_idx = int(split_str[1:]) if split_str.startswith("f") else int(split_str)
        thresh = float(node["split_condition"])
        children_by_id = {c["nodeid"]: c for c in node["children"]}
        left_idx = visit(children_by_id[node["yes"]])
        right_idx = visit(children_by_id[node["no"]])
        flat_nodes[idx] = [feat_idx, thresh, left_idx, right_idx, 0]
        return idx

    visit(root)
    return flat_nodes


def export_model_bundle(
    reg_pipeline: Any,
    clf_pipeline: Any,
    reg_name: str,
    clf_name: str,
    numeric_features: list[str],
    categorical_features: list[str],
    cleaned_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Serialize preprocessor metadata + trained regressor/classifier trees for TypeScript."""
    prep = reg_pipeline.named_steps["prep"]
    num_imputer = prep.named_transformers_["num"].named_steps["imputer"]
    cat_ohe = prep.named_transformers_["cat"]
    cat_categories = [cats.tolist() for cats in cat_ohe.categories_]

    reg_model = reg_pipeline.named_steps["model"]
    if isinstance(reg_model, RandomForestRegressor):
        reg_payload: dict[str, Any] = {
            "kind": "random_forest_reg",
            "name": reg_name,
            "trees": [_export_sklearn_tree(est, is_classifier=False) for est in reg_model.estimators_],
        }
    elif isinstance(reg_model, XGBRegressor):
        booster = reg_model.get_booster()
        cfg = json.loads(booster.save_config())
        bs = _parse_base_score(cfg["learner"]["learner_model_param"]["base_score"], 1)[0]
        reg_payload = {
            "kind": "xgboost_reg",
            "name": reg_name,
            "base_score": bs,
            "trees": [_export_xgb_tree(s) for s in booster.get_dump(dump_format="json")],
        }
    else:
        raise ValueError(f"Unsupported web export regressor type: {type(reg_model)}")

    clf_model = clf_pipeline.named_steps["model"]
    if isinstance(clf_model, RandomForestClassifier):
        clf_payload: dict[str, Any] = {
            "kind": "random_forest_clf",
            "name": clf_name,
            "n_classes": len(AQI_BUCKETS),
            "trees": [_export_sklearn_tree(est, is_classifier=True) for est in clf_model.estimators_],
        }
    elif isinstance(clf_model, XGBClassifier):
        booster = clf_model.get_booster()
        cfg = json.loads(booster.save_config())
        bs_list = _parse_base_score(cfg["learner"]["learner_model_param"]["base_score"], len(AQI_BUCKETS))
        clf_payload = {
            "kind": "xgboost_clf",
            "name": clf_name,
            "n_classes": len(AQI_BUCKETS),
            "base_scores": bs_list,
            "trees": [_export_xgb_tree(s) for s in booster.get_dump(dump_format="json")],
        }
    else:
        raise ValueError(f"Unsupported web export classifier type: {type(clf_model)}")

    # City baselines (median pollutants & AQI + latest known city snapshot from Dec 2026)
    city_medians = cleaned_df.groupby("City")[POLLUTANT_COLS + ["AQI"]].median().round(2)
    city_means = cleaned_df.groupby("City")["AQI"].mean().round(2)
    baselines = {}
    valid_cleaned = cleaned_df[cleaned_df["AQI"].notna()].sort_values(["City", "Date"])
    for city, row in city_medians.iterrows():
        c_str = str(city)
        entry: dict[str, Any] = {col: float(row[col]) for col in POLLUTANT_COLS + ["AQI"]}
        entry["expanding_mean_aqi"] = float(city_means.loc[city])
        city_hist = valid_cleaned[valid_cleaned["City"] == c_str]
        if len(city_hist) >= 7:
            last = city_hist.iloc[-1]
            entry["latest_date"] = last["Date"].strftime("%Y-%m-%d")
            entry["latest_aqi"] = round(float(last["AQI"]), 1)
            entry["latest_lags"] = {
                "lag1": round(float(city_hist.iloc[-1]["AQI"]), 1),
                "lag2": round(float(city_hist.iloc[-2]["AQI"]), 1),
                "lag3": round(float(city_hist.iloc[-3]["AQI"]), 1),
                "lag7": round(float(city_hist.iloc[-7]["AQI"]), 1),
            }
            entry["latest_pollutants"] = {
                col: (float(row[col]) if pd.isna(last[col]) else round(float(last[col]), 2))
                for col in POLLUTANT_COLS
            }
        baselines[c_str] = entry

    # Per-city monthly seasonal climatology (1..12) for multi-step horizon forecasting
    valid_cleaned = valid_cleaned.copy()
    valid_cleaned["_Month"] = valid_cleaned["Date"].dt.month
    monthly_clim_df = (
        valid_cleaned.groupby(["City", "_Month"])[POLLUTANT_COLS + ["AQI"]]
        .median()
        .round(2)
    )
    monthly_climatology: dict[str, dict[str, dict[str, float]]] = {}
    for (city_k, month_k), mrow in monthly_clim_df.iterrows():
        c_str = str(city_k)
        monthly_climatology.setdefault(c_str, {})[str(int(month_k))] = {
            col: float(mrow[col]) for col in POLLUTANT_COLS + ["AQI"]
        }

    bundle = {
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "numeric_medians": [round(float(x), 5) for x in num_imputer.statistics_],
        "categorical_categories": cat_categories,
        "aqi_buckets": AQI_BUCKETS,
        "cities": sorted(baselines.keys()),
        "city_coords": CITY_COORDS,
        "city_baselines": baselines,
        "monthly_climatology": monthly_climatology,
        "regressor": reg_payload,
        "classifier": clf_payload,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, separators=(",", ":"))


def export_analytics_bundle(
    raw_df: pd.DataFrame,
    test_df: pd.DataFrame,
    reg_preds: dict[str, np.ndarray],
    summary: dict[str, Any],
    imp_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Export curated historical EDA, model comparison, and forecast series for Recharts."""
    valid = raw_df.dropna(subset=["AQI"]).copy()
    valid["Month"] = valid["Date"].dt.month
    valid["Season"] = valid["Month"].map(get_indian_season)

    city_rankings = [
        {"city": city, "meanAqi": round(float(val), 1)}
        for city, val in valid.groupby("City")["AQI"].mean().sort_values(ascending=False).items()
    ]

    # Monthly historical AQI per city for interactive selector
    monthly_series: dict[str, list[dict[str, Any]]] = {}
    monthly_grouped = (
        valid.assign(ym=lambda d: d["Date"].dt.strftime("%Y-%m"))
        .groupby(["City", "ym"])["AQI"]
        .mean()
        .reset_index()
    )
    for city, grp in monthly_grouped.groupby("City"):
        monthly_series[str(city)] = [
            {"month": str(r["ym"]), "aqi": round(float(r["AQI"]), 1)}
            for _, r in grp.sort_values("ym").iterrows()
        ]

    seasonal_stats = []
    for s in SEASON_ORDER:
        sub = valid[valid["Season"] == s]["AQI"]
        seasonal_stats.append(
            {
                "season": s,
                "mean": round(float(sub.mean()), 1),
                "median": round(float(sub.median()), 1),
                "p90": round(float(sub.quantile(0.90)), 1),
            }
        )

    monthly_cycle = [
        {"month": int(m), "meanAqi": round(float(v), 1)}
        for m, v in valid.groupby("Month")["AQI"].mean().items()
    ]

    corr_series = (
        valid[CORE_POLLUTANTS + ["NO", "NOx", "NH3", "Benzene", "Toluene", "AQI"]]
        .corr()["AQI"]
        .drop("AQI")
        .sort_values(ascending=False)
    )
    aqi_correlations = [
        {"pollutant": str(k), "corr": round(float(v), 3)} for k, v in corr_series.items()
    ]

    # Delhi test forecast series (Actual vs Best Regressor)
    best_reg_name = summary["error_analysis"]["best_regressor"]
    delhi_mask = test_df["City"] == "Delhi"
    delhi_test = test_df.loc[delhi_mask, ["Date", "AQI", "Season"]].copy()
    delhi_test["Pred"] = reg_preds[best_reg_name][delhi_mask]
    delhi_forecast = [
        {
            "date": d.strftime("%Y-%m-%d"),
            "actual": round(float(a), 1),
            "predicted": round(float(p), 1),
            "season": str(s),
        }
        for d, a, p, s in zip(delhi_test["Date"], delhi_test["AQI"], delhi_test["Pred"], delhi_test["Season"])
    ]

    payload = {
        "summary": summary,
        "imputation_overall": imp_df[imp_df["Pollutant"] == "OVERALL"].to_dict(orient="records"),
        "city_rankings": city_rankings,
        "monthly_series": monthly_series,
        "seasonal_stats": seasonal_stats,
        "monthly_cycle": monthly_cycle,
        "aqi_correlations": aqi_correlations,
        "delhi_test_forecast": delhi_forecast,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))


def export_history_archive(cleaned_df: pd.DataFrame, out_path: Path) -> None:
    """Export compact per-city daily archive for server-side /api/historical backtesting."""
    cols = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]
    valid = cleaned_df[cleaned_df["AQI"].notna()].sort_values(["City", "Date"])
    cities_map: dict[str, list[list[Any]]] = {}
    for city, grp in valid.groupby("City", sort=False):
        rows: list[list[Any]] = []
        for _, r in grp.iterrows():
            rows.append(
                [
                    r["Date"].strftime("%Y-%m-%d"),
                    round(float(r["AQI"]), 1),
                    *[None if pd.isna(r[c]) else round(float(r[c]), 2) for c in cols],
                ]
            )
        cities_map[str(city)] = rows

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"pollutants": cols, "cities": cities_map}, f, separators=(",", ":"), allow_nan=False)
