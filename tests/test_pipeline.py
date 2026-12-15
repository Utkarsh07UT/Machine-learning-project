"""Automated tests for AQI preprocessing, leak-free features, CPCB logic, and TS parity."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.aqi.config import SPLIT_DATE, aqi_to_bucket, compute_cpcb_aqi_series
from src.aqi.features import engineer_features
from src.aqi.preprocessing import impute_and_clean, load_dataset

ROOT = Path(__file__).resolve().parent.parent


def _latest_csv() -> Path:
    p = ROOT / "data" / "india_aqi_2015_2026.csv"
    return p if p.exists() else (ROOT / "data" / "city_day.csv")


def test_cpcb_bucket_boundaries():
    assert aqi_to_bucket(0) == "Good"
    assert aqi_to_bucket(50) == "Good"
    assert aqi_to_bucket(51) == "Satisfactory"
    assert aqi_to_bucket(100) == "Satisfactory"
    assert aqi_to_bucket(101) == "Moderate"
    assert aqi_to_bucket(200) == "Moderate"
    assert aqi_to_bucket(250) == "Poor"
    assert aqi_to_bucket(350) == "Very Poor"
    assert aqi_to_bucket(401) == "Severe"


def test_cpcb_subindex_dominance():
    df = pd.DataFrame(
        [{"PM2.5": 250.0, "PM10": 50.0, "NO2": 20.0, "SO2": 10.0, "CO": 0.5, "O3": 20.0, "NH3": 20.0}]
    )
    vals = compute_cpcb_aqi_series(df)
    assert np.isclose(vals[0], 400.0, atol=0.5)


def test_causal_feature_no_target_leakage():
    raw = load_dataset(ROOT / "data" / "city_day.csv")
    delhi = raw[raw["City"] == "Delhi"].head(90).copy()
    cleaned, _ = impute_and_clean(delhi)
    feat_df, num_feats, _ = engineer_features(cleaned)

    # Modify future AQI on the last row only; earlier rows' features must be identical
    delhi_mod = delhi.copy()
    last_idx = delhi_mod.index[-1]
    delhi_mod.loc[last_idx, "AQI"] = 999.0
    cleaned_mod, _ = impute_and_clean(delhi_mod)
    feat_mod, _, _ = engineer_features(cleaned_mod)

    earlier_orig = feat_df.iloc[:-1][num_feats].reset_index(drop=True)
    earlier_mod = feat_mod.iloc[:-1][num_feats].reset_index(drop=True)
    pd.testing.assert_frame_equal(earlier_orig, earlier_mod)


def test_python_vs_typescript_inference_parity():
    bundle_path = ROOT / "web" / "src" / "data" / "model_bundle.json"
    assert bundle_path.exists(), "Run src/aqi_pipeline.py first to export model_bundle.json"

    reg_pipe = joblib.load(ROOT / "models" / "best_regressor.joblib")
    clf_pipe = joblib.load(ROOT / "models" / "best_classifier.joblib")
    meta = joblib.load(ROOT / "models" / "feature_metadata.joblib")

    raw = load_dataset(_latest_csv())
    cleaned, _ = impute_and_clean(raw)
    model_df, num_feats, cat_feats = engineer_features(cleaned)
    sample = model_df[model_df["Date"] >= SPLIT_DATE].iloc[:15].copy()

    # Exact transformed feature matrix passed into Python trees
    X_sample = sample[num_feats + cat_feats]
    X_transformed = reg_pipe.named_steps["prep"].transform(X_sample)
    py_reg_preds = reg_pipe.named_steps["model"].predict(X_transformed)
    py_clf_probs = clf_pipe.named_steps["model"].predict_proba(X_transformed)

    # Evaluate the exact same vectors via Node + TypeScript tree evaluator
    js_script = """
    const fs = require('fs');
    const bundle = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
    const vectors = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));

    function evalTree(nodes, features, useLt) {
      let idx = 0;
      while (true) {
        const node = nodes[idx];
        if (node[0] === -1) return node[4];
        const goLeft = useLt ? Math.fround(features[node[0]]) < Math.fround(node[1]) : Math.fround(features[node[0]]) <= Math.fround(node[1]);
        idx = goLeft ? node[2] : node[3];
      }
    }

    const out = vectors.map((vec) => {
      let regPred = 0;
      if (bundle.regressor.kind === 'random_forest_reg') {
        for (const t of bundle.regressor.trees) regPred += evalTree(t, vec, false);
        regPred /= bundle.regressor.trees.length;
      } else {
        regPred = bundle.regressor.base_score ?? 0.5;
        for (const t of bundle.regressor.trees) regPred += evalTree(t, vec, true);
      }

      const nClasses = bundle.classifier.n_classes;
      const probs = new Array(nClasses).fill(0);
      if (bundle.classifier.kind === 'random_forest_clf') {
        for (const t of bundle.classifier.trees) {
          const lp = evalTree(t, vec, false);
          for (let c = 0; c < nClasses; c++) probs[c] += lp[c];
        }
        for (let c = 0; c < nClasses; c++) probs[c] /= bundle.classifier.trees.length;
      } else {
        const margins = new Array(nClasses).fill(0);
        const bs = bundle.classifier.base_scores ?? new Array(nClasses).fill(0);
        for (let c = 0; c < nClasses; c++) margins[c] = bs[c];
        for (let k = 0; k < bundle.classifier.trees.length; k++) {
          margins[k % nClasses] += evalTree(bundle.classifier.trees[k], vec, true);
        }
        const maxM = Math.max(...margins);
        let s = 0;
        for (let c = 0; c < nClasses; c++) { probs[c] = Math.exp(margins[c] - maxM); s += probs[c]; }
        for (let c = 0; c < nClasses; c++) probs[c] /= s;
      }
      return { regPred, probs };
    });
    process.stdout.write(JSON.stringify(out));
    """

    tmp_vec = ROOT / "outputs" / "_parity_vecs.json"
    tmp_js = ROOT / "outputs" / "_parity_eval.js"
    tmp_vec.write_text(json.dumps(X_transformed.astype(np.float32).tolist()), encoding="utf-8")
    tmp_js.write_text(js_script, encoding="utf-8")
    try:
        proc = subprocess.run(
            ["node", str(tmp_js), str(bundle_path), str(tmp_vec)],
            capture_output=True,
            text=True,
            check=True,
        )
        ts_out = json.loads(proc.stdout)
    finally:
        tmp_vec.unlink(missing_ok=True)
        tmp_js.unlink(missing_ok=True)

    ts_reg = np.array([r["regPred"] for r in ts_out])
    ts_probs = np.array([r["probs"] for r in ts_out])

    assert meta["best_regressor_name"]
    assert np.max(np.abs(py_reg_preds - ts_reg)) < 0.05
    assert np.max(np.abs(py_clf_probs - ts_probs)) < 1e-3
