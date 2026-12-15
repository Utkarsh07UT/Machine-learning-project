"""CLI entrypoint orchestrating the optimized AQI forecasting pipeline."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib

from src.aqi.config import SPLIT_DATE
from src.aqi.export_web import export_analytics_bundle, export_history_archive, export_model_bundle
from src.aqi.features import engineer_features
from src.aqi.modeling import (
    generate_eda_plots,
    generate_evaluation_plots_and_error_analysis,
    train_and_evaluate_classification,
    train_and_evaluate_regression,
)
from src.aqi.preprocessing import benchmark_imputation_methods, impute_and_clean, load_dataset


def run_pipeline(base_dir: str | Path = ".") -> dict[str, Any]:
    """Run data audit, preprocessing, training, evaluation, and web bundle export."""
    base = Path(base_dir)
    latest_path = base / "data" / "india_aqi_2015_2026.csv"
    data_path = latest_path if latest_path.exists() else (base / "data" / "city_day.csv")
    out_dir = base / "outputs"
    plots_dir = out_dir / "plots"
    models_dir = base / "models"
    web_data_dir = base / "web" / "src" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_dataset(data_path)
    print(f"Loaded dataset: {raw_df.shape[0]} rows x {raw_df.shape[1]} cols across {raw_df['City'].nunique()} cities.", flush=True)

    imp_df, imp_winner = benchmark_imputation_methods(raw_df)
    imp_df.to_csv(out_dir / "imputation_comparison.csv", index=False)
    print(f"Imputation benchmark winner: {imp_winner}", flush=True)

    cleaned_df, outlier_info = impute_and_clean(raw_df)
    generate_eda_plots(raw_df, plots_dir)

    model_df, num_feats, cat_feats = engineer_features(cleaned_df)
    train_df = model_df[model_df["Date"] < SPLIT_DATE].copy()
    test_df = model_df[model_df["Date"] >= SPLIT_DATE].copy()
    print(
        f"Engineered dataset: {len(model_df)} rows ({len(num_feats)} numeric + {len(cat_feats)} cat features) | "
        f"Train (< {SPLIT_DATE}): {len(train_df)} | Test (>= {SPLIT_DATE}): {len(test_df)}",
        flush=True,
    )

    reg_results, reg_models, reg_preds = train_and_evaluate_regression(train_df, test_df, num_feats, cat_feats)
    reg_results.to_csv(out_dir / "regression_results.csv", index=False)

    clf_results, clf_models, clf_preds, bucket_classes = train_and_evaluate_classification(train_df, test_df, num_feats, cat_feats)
    clf_results.to_csv(out_dir / "classification_results.csv", index=False)

    error_summary = generate_evaluation_plots_and_error_analysis(
        test_df, reg_results, reg_models, reg_preds, clf_results, clf_preds, bucket_classes, plots_dir
    )

    best_reg_name = str(reg_results.iloc[0]["Model"])
    best_clf_name = str(clf_results.iloc[0]["Model"])
    joblib.dump(reg_models[best_reg_name], models_dir / "best_regressor.joblib")
    joblib.dump(clf_models[best_clf_name], models_dir / "best_classifier.joblib")
    joblib.dump(bucket_classes, models_dir / "label_encoder.joblib")
    joblib.dump(
        {
            "numeric_features": num_feats,
            "categorical_features": cat_feats,
            "best_regressor_name": best_reg_name,
            "best_classifier_name": best_clf_name,
            "cities": sorted(model_df["City"].unique().tolist()),
        },
        models_dir / "feature_metadata.joblib",
    )

    summary = {
        "dataset_rows_raw": int(len(raw_df)),
        "dataset_cols_raw": int(raw_df.shape[1]),
        "cities_count": int(raw_df["City"].nunique()),
        "date_min": str(raw_df["Date"].min().date()),
        "date_max": str(raw_df["Date"].max().date()),
        "split_date": SPLIT_DATE,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "num_features_count": len(num_feats),
        "imputation_winner": imp_winner,
        "outlier_info": outlier_info,
        "regression_results": reg_results.to_dict(orient="records"),
        "classification_results": clf_results.to_dict(orient="records"),
        "error_analysis": error_summary,
    }
    with open(out_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    export_model_bundle(
        reg_models[best_reg_name],
        clf_models[best_clf_name],
        best_reg_name,
        best_clf_name,
        num_feats,
        cat_feats,
        cleaned_df,
        web_data_dir / "model_bundle.json",
    )
    export_analytics_bundle(raw_df, test_df, reg_preds, summary, imp_df, web_data_dir / "analytics_bundle.json")
    export_history_archive(cleaned_df, web_data_dir / "history_archive.json")
    print("Exported compact web bundles to web/src/data/", flush=True)

    print("\n=== REGRESSION RESULTS ===")
    print(reg_results[["Model", "MAE", "RMSE", "R2"]].to_string(index=False))
    print("\n=== CLASSIFICATION RESULTS ===")
    print(clf_results[["Model", "Accuracy", "F1_Weighted", "F1_Macro"]].to_string(index=False))
    return summary


if __name__ == "__main__":
    run_pipeline(".")
