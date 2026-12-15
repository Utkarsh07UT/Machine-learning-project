"""Model training, TimeSeriesSplit tuning, EDA/evaluation plotting, and error analysis."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

from src.aqi.config import (
    AQI_BUCKETS,
    CORE_POLLUTANTS,
    RANDOM_STATE,
    SEASON_ORDER,
    get_indian_season,
)


def build_preprocessor(
    numeric_features: list[str], categorical_features: list[str], scale_numeric: bool
) -> ColumnTransformer:
    """Build ColumnTransformer with median imputation and optional StandardScaler."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
        ]
    )


def generate_eda_plots(raw_df: pd.DataFrame, out_dir: Path) -> None:
    """Generate the 4 EDA plots saved to outputs/plots/."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    valid = raw_df.dropna(subset=["AQI"]).copy()
    valid["Month"] = valid["Date"].dt.month
    valid["Season"] = valid["Month"].map(get_indian_season)

    # 1. City-wise AQI trends
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    city_means = valid.groupby("City")["AQI"].mean().sort_values(ascending=False)
    sns.barplot(
        x=city_means.head(12).values,
        y=city_means.head(12).index,
        hue=city_means.head(12).index,
        palette="flare",
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title(
        f"Top 12 Indian Cities by Average AQI ({int(valid['Date'].dt.year.min())}–{int(valid['Date'].dt.year.max())})"
    )
    axes[0].set_xlabel("Mean AQI")
    axes[0].set_ylabel("City")

    focus_cities = ["Delhi", "Kolkata", "Mumbai", "Bengaluru"]
    monthly_city = (
        valid[valid["City"].isin(focus_cities)]
        .assign(YearMonth=lambda d: d["Date"].dt.to_period("M").dt.to_timestamp())
        .groupby(["YearMonth", "City"])["AQI"]
        .mean()
        .reset_index()
    )
    sns.lineplot(data=monthly_city, x="YearMonth", y="AQI", hue="City", linewidth=1.8, ax=axes[1])
    axes[1].set_title("Monthly AQI Trends Across Major Metro Cities")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Monthly Mean AQI")
    fig.tight_layout()
    fig.savefig(out_dir / "eda_city_trends.png", dpi=180)
    plt.close(fig)

    # 2. Seasonal and Monthly AQI Patterns
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    sns.boxplot(
        data=valid,
        x="Season",
        y="AQI",
        order=SEASON_ORDER,
        hue="Season",
        palette="Set2",
        legend=False,
        showfliers=False,
        ax=axes[0],
    )
    axes[0].set_title("Seasonal AQI Distribution Across India (Fliers Hidden)")
    axes[0].set_ylabel("AQI")

    month_avg = valid.groupby("Month")["AQI"].mean().reset_index()
    sns.lineplot(data=month_avg, x="Month", y="AQI", marker="o", color="#d95f02", linewidth=2.3, ax=axes[1])
    axes[1].set_xticks(range(1, 13))
    axes[1].set_title("Average Monthly AQI Cycle (Winter & Post-Monsoon Peak)")
    axes[1].set_ylabel("Mean AQI")
    fig.tight_layout()
    fig.savefig(out_dir / "eda_seasonal_monthly.png", dpi=180)
    plt.close(fig)

    # 3. Correlation Heatmap
    corr_cols = CORE_POLLUTANTS + ["NO", "NOx", "NH3", "Benzene", "Toluene", "AQI"]
    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    sns.heatmap(valid[corr_cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True, linewidths=0.4, ax=ax)
    ax.set_title("Correlation Heatmap of Pollutants and AQI")
    fig.tight_layout()
    fig.savefig(out_dir / "eda_correlation_heatmap.png", dpi=180)
    plt.close(fig)

    # 4. Pollutant Contributions by AQI Category
    bucket_means = valid.groupby("AQI_Bucket")[CORE_POLLUTANTS].mean().reindex(AQI_BUCKETS).dropna()
    fig, ax = plt.subplots(figsize=(11, 5.5))
    (bucket_means / bucket_means.max()).plot(kind="bar", ax=ax, width=0.78)
    ax.set_title("Normalized Pollutant Levels Across AQI Categories")
    ax.set_xlabel("AQI Category")
    ax.set_ylabel("Normalized Mean Concentration (0–1)")
    ax.legend(title="Pollutant", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.xticks(rotation=20)
    fig.tight_layout()
    fig.savefig(out_dir / "eda_pollutant_contributions.png", dpi=180)
    plt.close(fig)


def train_and_evaluate_regression(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, np.ndarray]]:
    """Train, tune via TimeSeriesSplit, and evaluate all 6 regression models."""
    X_train = train_df[numeric_features + categorical_features]
    y_train = train_df["AQI"].to_numpy()
    X_test = test_df[numeric_features + categorical_features]
    y_test = test_df["AQI"].to_numpy()

    tscv = TimeSeriesSplit(n_splits=5)
    tscv_fast = TimeSeriesSplit(n_splits=3)

    specs: list[tuple[str, Any, dict[str, list[Any]], int]] = [
        (
            "Linear Regression",
            Pipeline([("prep", build_preprocessor(numeric_features, categorical_features, True)), ("model", LinearRegression())]),
            {},
            0,
        ),
        (
            "Decision Tree",
            Pipeline([("prep", build_preprocessor(numeric_features, categorical_features, False)), ("model", DecisionTreeRegressor(random_state=RANDOM_STATE))]),
            {"model__max_depth": [6, 8, 10, 14], "model__min_samples_leaf": [5, 10, 20]},
            0,
        ),
        (
            "Random Forest",
            Pipeline([("prep", build_preprocessor(numeric_features, categorical_features, False)), ("model", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=4))]),
            {
                "model__n_estimators": [120, 160],
                "model__max_depth": [10, 14],
                "model__min_samples_leaf": [4, 8],
                "model__max_features": [0.4, 0.6],
            },
            4,
        ),
        (
            "KNN",
            Pipeline([("prep", build_preprocessor(numeric_features, categorical_features, True)), ("model", KNeighborsRegressor(n_jobs=4))]),
            {"model__n_neighbors": [5, 11, 21, 31], "model__weights": ["uniform", "distance"]},
            0,
        ),
        (
            "SVR (SVM)",
            Pipeline([("prep", build_preprocessor(numeric_features, categorical_features, True)), ("model", SVR(kernel="rbf", cache_size=500))]),
            {"model__C": [25.0, 50.0, 100.0], "model__epsilon": [5.0, 10.0], "model__gamma": ["scale"]},
            3,
        ),
        (
            "XGBoost",
            Pipeline([("prep", build_preprocessor(numeric_features, categorical_features, False)), ("model", XGBRegressor(random_state=RANDOM_STATE, n_jobs=4, objective="reg:squarederror", tree_method="hist"))]),
            {
                "model__n_estimators": [200, 350, 450],
                "model__max_depth": [4, 5, 6],
                "model__learning_rate": [0.02, 0.04, 0.06],
                "model__min_child_weight": [3, 6],
                "model__subsample": [0.8, 0.9],
                "model__colsample_bytree": [0.7, 0.9],
                "model__reg_lambda": [1.0, 5.0],
            },
            12,
        ),
    ]

    results, fitted_models, predictions = [], {}, {}
    for name, pipe, param_grid, n_iter in specs:
        t0 = time.time()
        print(f"[Regression] Training & tuning: {name} ...", flush=True)
        # RBF SVR is O(n^2-n^3); use latest 15,000 chronological rows for tractable scaling
        X_fit = X_train.iloc[-15000:] if ("SVR" in name and len(X_train) > 15000) else X_train
        y_fit = y_train[-15000:] if ("SVR" in name and len(X_train) > 15000) else y_train
        if not param_grid:
            pipe.fit(X_fit, y_fit)
            best_est, best_params = pipe, "default"
        elif n_iter > 0:
            cv_obj = tscv_fast if ("SVR" in name or "Random Forest" in name or ("XGBoost" in name and len(X_train) > 25000)) else tscv
            eff_iter = 6 if ("XGBoost" in name and len(X_train) > 25000) else n_iter
            search = RandomizedSearchCV(
                pipe, param_distributions=param_grid, n_iter=eff_iter, cv=cv_obj,
                scoring="neg_root_mean_squared_error", random_state=RANDOM_STATE, n_jobs=1,
            )
            search.fit(X_fit, y_fit)
            best_est, best_params = search.best_estimator_, json.dumps(search.best_params_)
        else:
            search = GridSearchCV(pipe, param_grid=param_grid, cv=tscv, scoring="neg_root_mean_squared_error", n_jobs=1)
            search.fit(X_fit, y_fit)
            best_est, best_params = search.best_estimator_, json.dumps(search.best_params_)

        y_pred = best_est.predict(X_test)
        mae = float(mean_absolute_error(y_test, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        r2 = float(r2_score(y_test, y_pred))
        print(f"  -> {name} done in {time.time() - t0:.1f}s | MAE={mae:.3f}, RMSE={rmse:.3f}, R2={r2:.4f}", flush=True)

        results.append({"Model": name, "MAE": round(mae, 3), "RMSE": round(rmse, 3), "R2": round(r2, 4), "Best_Params": best_params})
        fitted_models[name] = best_est
        predictions[name] = y_pred

    return pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True), fitted_models, predictions


def train_and_evaluate_classification(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, np.ndarray], list[str]]:
    """Train, tune via TimeSeriesSplit, and evaluate 6 classification models."""
    bucket_to_idx = {b: i for i, b in enumerate(AQI_BUCKETS)}
    X_train = train_df[numeric_features + categorical_features]
    y_train = train_df["AQI_Bucket"].map(bucket_to_idx).to_numpy()
    X_test = test_df[numeric_features + categorical_features]
    y_test = test_df["AQI_Bucket"].map(bucket_to_idx).to_numpy()

    tscv = TimeSeriesSplit(n_splits=5)
    tscv_fast = TimeSeriesSplit(n_splits=3)

    specs: list[tuple[str, Any, dict[str, list[Any]], int]] = [
        (
            "Logistic Regression",
            Pipeline([("prep", build_preprocessor(numeric_features, categorical_features, True)), ("model", LogisticRegression(max_iter=300, tol=1e-3, random_state=RANDOM_STATE))]),
            {"model__C": [0.1, 1.0, 5.0]},
            0,
        ),
        (
            "Decision Tree",
            Pipeline([("prep", build_preprocessor(numeric_features, categorical_features, False)), ("model", DecisionTreeClassifier(random_state=RANDOM_STATE))]),
            {"model__max_depth": [6, 8, 12], "model__min_samples_leaf": [5, 15]},
            0,
        ),
        (
            "Random Forest",
            Pipeline([("prep", build_preprocessor(numeric_features, categorical_features, False)), ("model", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=4))]),
            {
                "model__n_estimators": [120, 160],
                "model__max_depth": [12, 16],
                "model__min_samples_leaf": [3, 6],
                "model__max_features": ["sqrt", 0.5],
            },
            4,
        ),
        (
            "KNN",
            Pipeline([("prep", build_preprocessor(numeric_features, categorical_features, True)), ("model", KNeighborsClassifier(n_jobs=4))]),
            {"model__n_neighbors": [7, 15, 25], "model__weights": ["uniform", "distance"]},
            0,
        ),
        (
            "SVC (SVM)",
            Pipeline([("prep", build_preprocessor(numeric_features, categorical_features, True)), ("model", SVC(kernel="rbf", cache_size=500, random_state=RANDOM_STATE))]),
            {"model__C": [1.0, 5.0, 10.0], "model__gamma": ["scale"]},
            3,
        ),
        (
            "XGBoost",
            Pipeline([("prep", build_preprocessor(numeric_features, categorical_features, False)), ("model", XGBClassifier(random_state=RANDOM_STATE, n_jobs=4, eval_metric="mlogloss", tree_method="hist"))]),
            {
                "model__n_estimators": [180, 260],
                "model__max_depth": [4, 5, 6],
                "model__learning_rate": [0.03, 0.06],
                "model__min_child_weight": [2, 5],
                "model__subsample": [0.8, 0.9],
                "model__colsample_bytree": [0.7, 0.9],
            },
            8,
        ),
    ]

    results, fitted_models, predictions = [], {}, {}
    for name, pipe, param_grid, n_iter in specs:
        t0 = time.time()
        print(f"[Classification] Training & tuning: {name} ...", flush=True)
        X_fit = X_train.iloc[-15000:] if ("SVC" in name and len(X_train) > 15000) else X_train
        y_fit = y_train[-15000:] if ("SVC" in name and len(X_train) > 15000) else y_train
        if n_iter > 0:
            cv_obj = tscv_fast if ("SVC" in name or "Random Forest" in name or ("XGBoost" in name and len(X_train) > 25000)) else tscv
            eff_iter = 5 if ("XGBoost" in name and len(X_train) > 25000) else n_iter
            search = RandomizedSearchCV(
                pipe, param_distributions=param_grid, n_iter=eff_iter, cv=cv_obj,
                scoring="f1_weighted", random_state=RANDOM_STATE, n_jobs=1,
            )
        else:
            search = GridSearchCV(pipe, param_grid=param_grid, cv=tscv, scoring="f1_weighted", n_jobs=1)
        search.fit(X_fit, y_fit)
        best_est = search.best_estimator_
        y_pred = best_est.predict(X_test)

        acc = float(accuracy_score(y_test, y_pred))
        f1_w = float(f1_score(y_test, y_pred, average="weighted"))
        f1_m = float(f1_score(y_test, y_pred, average="macro"))
        print(f"  -> {name} done in {time.time() - t0:.1f}s | Acc={acc:.4f}, F1_w={f1_w:.4f}", flush=True)

        results.append(
            {
                "Model": name,
                "Accuracy": round(acc, 4),
                "F1_Weighted": round(f1_w, 4),
                "F1_Macro": round(f1_m, 4),
                "Best_Params": json.dumps(search.best_params_),
            }
        )
        fitted_models[name] = best_est
        predictions[name] = y_pred

    return pd.DataFrame(results).sort_values("F1_Weighted", ascending=False).reset_index(drop=True), fitted_models, predictions, AQI_BUCKETS


def generate_evaluation_plots_and_error_analysis(
    test_df: pd.DataFrame,
    reg_results: pd.DataFrame,
    reg_models: dict[str, Any],
    reg_preds: dict[str, np.ndarray],
    clf_results: pd.DataFrame,
    clf_preds: dict[str, np.ndarray],
    bucket_classes: list[str],
    out_dir: Path,
) -> dict[str, Any]:
    """Create evaluation plots and detailed seasonal/city error diagnostics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    best_reg_name = str(reg_results.iloc[0]["Model"])
    best_reg = reg_models[best_reg_name]
    y_true = test_df["AQI"].to_numpy()
    y_pred = reg_preds[best_reg_name]
    residuals = y_true - y_pred

    # 1. Actual vs. Predicted + Delhi zoom
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    axes[0].scatter(y_true, y_pred, alpha=0.35, s=16, color="#1f77b4")
    max_val = max(float(y_true.max()), float(y_pred.max()))
    axes[0].plot([0, max_val], [0, max_val], "r--", linewidth=1.8, label="Ideal Fit (y = x)")
    axes[0].set_title(f"Actual vs. Predicted AQI ({best_reg_name})")
    axes[0].set_xlabel("Actual AQI")
    axes[0].set_ylabel("Predicted AQI")
    axes[0].legend()

    delhi_mask = test_df["City"] == "Delhi"
    axes[1].plot(test_df.loc[delhi_mask, "Date"], y_true[delhi_mask], label="Actual Delhi AQI", linewidth=1.6)
    axes[1].plot(test_df.loc[delhi_mask, "Date"], y_pred[delhi_mask], label=f"Predicted ({best_reg_name})", linewidth=1.5, alpha=0.85)
    axes[1].set_title("Delhi Test Forecast (Highlighting Oct–Jan Winter Spikes)")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("AQI")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "eval_actual_vs_predicted.png", dpi=180)
    plt.close(fig)

    # 2. Feature Importance
    tree_name = best_reg_name if hasattr(best_reg.named_steps["model"], "feature_importances_") else "XGBoost"
    tree_pipe = reg_models[tree_name]
    feature_names = tree_pipe.named_steps["prep"].get_feature_names_out()
    importances = tree_pipe.named_steps["model"].feature_importances_
    fi_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .assign(Feature=lambda d: d["Feature"].str.replace("num__", "").str.replace("cat__", ""))
        .sort_values("Importance", ascending=False)
        .head(15)
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=fi_df, x="Importance", y="Feature", hue="Feature", palette="viridis", legend=False, ax=ax)
    ax.set_title(f"Top 15 Feature Importances ({tree_name})")
    fig.tight_layout()
    fig.savefig(out_dir / "eval_feature_importance.png", dpi=180)
    plt.close(fig)

    # 3. Residual Plot + Season RMSE
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    axes[0].scatter(y_pred, residuals, alpha=0.35, s=16, color="#2ca02c")
    axes[0].axhline(0, color="red", linestyle="--", linewidth=1.5)
    axes[0].set_title(f"Residual Plot ({best_reg_name})")
    axes[0].set_xlabel("Predicted AQI")
    axes[0].set_ylabel("Residual (Actual - Predicted)")

    err_df = test_df[["City", "Season", "AQI"]].copy()
    err_df["Pred"] = y_pred
    err_df["AbsError"] = np.abs(residuals)
    err_df["SqError"] = residuals**2
    season_rmse = err_df.groupby("Season")["SqError"].mean().apply(np.sqrt).reindex(SEASON_ORDER).dropna()
    sns.barplot(x=season_rmse.index, y=season_rmse.values, hue=season_rmse.index, palette="magma", legend=False, ax=axes[1])
    axes[1].set_title(f"Test RMSE by Season ({best_reg_name})")
    axes[1].set_ylabel("RMSE")
    fig.tight_layout()
    fig.savefig(out_dir / "eval_residuals.png", dpi=180)
    plt.close(fig)

    # 4. Confusion Matrix
    best_clf_name = str(clf_results.iloc[0]["Model"])
    bucket_to_idx = {b: i for i, b in enumerate(bucket_classes)}
    y_true_cls = test_df["AQI_Bucket"].map(bucket_to_idx).to_numpy()
    y_pred_cls = clf_preds[best_clf_name]
    cm = confusion_matrix(y_true_cls, y_pred_cls, labels=range(len(bucket_classes)))
    fig, ax = plt.subplots(figsize=(8.5, 6.8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=bucket_classes, yticklabels=bucket_classes, ax=ax)
    ax.set_title(f"AQI Category Confusion Matrix ({best_clf_name})")
    ax.set_xlabel("Predicted Category")
    ax.set_ylabel("Actual Category")
    fig.tight_layout()
    fig.savefig(out_dir / "eval_confusion_matrix.png", dpi=180)
    plt.close(fig)

    city_rmse = err_df.groupby("City")["SqError"].mean().apply(np.sqrt).sort_values(ascending=False)
    delhi_winter = err_df[(err_df["City"] == "Delhi") & (err_df["Season"].isin(["Winter", "Post-Monsoon"]))]
    delhi_severe = err_df[(err_df["City"] == "Delhi") & (err_df["AQI"] > 400)]

    cls_report = classification_report(
        y_true_cls, y_pred_cls, labels=range(len(bucket_classes)), target_names=bucket_classes, output_dict=True, zero_division=0
    )

    return {
        "best_regressor": best_reg_name,
        "best_classifier": best_clf_name,
        "top_10_features": [
            {"Feature": str(r["Feature"]), "Importance": round(float(r["Importance"]), 5)}
            for r in fi_df.head(10).to_dict(orient="records")
        ],
        "season_rmse": {k: round(float(v), 3) for k, v in season_rmse.items()},
        "top_5_hardest_cities_rmse": {k: round(float(v), 3) for k, v in city_rmse.head(5).items()},
        "top_5_easiest_cities_rmse": {k: round(float(v), 3) for k, v in city_rmse.tail(5).items()},
        "delhi_postmonsoon_winter_rmse": round(float(np.sqrt(delhi_winter["SqError"].mean())), 3) if len(delhi_winter) else None,
        "delhi_severe_aqi_gt_400_mae": round(float(delhi_severe["AbsError"].mean()), 3) if len(delhi_severe) else None,
        "confusion_matrix": cm.tolist(),
        "best_classifier_per_class_report": cls_report,
    }
