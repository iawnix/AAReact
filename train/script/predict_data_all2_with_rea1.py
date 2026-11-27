#!/usr/bin/env python3
"""Predict all Data_All2 candidates with the fixed Data_All3 REA-1 model."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[2]
DATA2 = ROOT / "DataSet/Data_All2"
MODEL = ROOT / "train/output/Data_All3/rea1_train_rea234_test/model_xgb_rdkit_xtb_acsf.pkl"
LABELS = ROOT / "DataSet/Data_All3/3_data_for_train/ddg/rea1_train_rea234_test/rdkit_xtb_acsf/train_x_label.pkl"
LABELED = ROOT / "DataSet/Data_Raw/2026-10-28/data.csv"
OUT = ROOT / "train/output/Data_All2/rea1_model_prediction"
DDG_R_KCAL = 0.001987
CELSIUS_TO_KELVIN = 273.15


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with LABELS.open("rb") as f:
        label_groups = pickle.load(f)
    ordered_labels = [label for key in sorted(label_groups) for label in label_groups[key]]

    target = pd.read_csv(DATA2 / "full_data_918-20260723.csv", low_memory=False)
    # Data_All2 stores these columns as empty placeholders; fill them from the
    # later labeled file below while preserving the original candidate batch.
    target = target.drop(columns=["EE", "DDG", "CONV"], errors="ignore")
    feature_frames = []
    for filename, group in (
        ("rdkit_desc_features.csv", "label1_rdkit"),
        ("xtb_features.csv", "label2_xtb"),
        ("acsf_features.csv", "label3_acsf"),
    ):
        frame = pd.read_csv(DATA2 / "2_raw_features" / filename, low_memory=False)
        selected = [label for label in label_groups[group] if label in frame.columns and label not in {"TEMP", "PRESSURE"}]
        missing = sorted(set(label_groups[group]) - set(selected) - {"TEMP", "PRESSURE"})
        if missing:
            raise ValueError(f"{filename} missing Data_All3 features: {missing[:5]}")
        feature_frames.append(frame[["DATA_ID", *selected]])

    data = target.copy()
    for frame in feature_frames:
        data = data.merge(frame, on="DATA_ID", how="left", validate="one_to_one")
    # TEMP and PRESSURE are part of the old Data_All3 feature contract.
    X = data[ordered_labels].to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise ValueError("Data_All2 contains missing/non-finite values in the old 398-feature contract")

    with MODEL.open("rb") as f:
        saved = pickle.load(f)
    model = saved["model"] if isinstance(saved, dict) and "model" in saved else saved
    prediction = np.asarray(model.predict(X), dtype=float)

    labels = pd.read_csv(LABELED, low_memory=False)
    label_cols = ["DATA_ID", "EE", "DDG", "CONV", "BATCH"]
    label_cols = [c for c in label_cols if c in labels.columns]
    data = data.merge(labels[label_cols].rename(columns={"BATCH": "LABEL_BATCH"}), on="DATA_ID", how="left", validate="one_to_one")
    data["PRED_DDG"] = prediction
    data["ERROR"] = data["PRED_DDG"] - data["DDG"]
    data["ABS_ERROR"] = data["ERROR"].abs()
    temp_k = data["TEMP"].astype(float).to_numpy() + CELSIUS_TO_KELVIN
    if np.any(temp_k <= 0):
        raise ValueError("Temperature in Kelvin must be positive")
    data["PRED_EE"] = np.tanh(data["PRED_DDG"].to_numpy(float) / (2.0 * DDG_R_KCAL * temp_k))
    data["EE_ERROR"] = data["PRED_EE"] - data["EE"]
    data["ABS_EE_ERROR"] = data["EE_ERROR"].abs()
    data["LABEL_STATUS"] = np.where(data["DDG"].notna(), "labeled", "unlabeled")
    # Keep the full diagnostic table separately; the main result table is
    # intentionally limited to identifiers, conditions, labels and predictions.
    data.to_csv(OUT / "predictions_with_features.csv", index=False)
    result_columns = [
        "DATA_ID", "CAT_NAME", "SOL_NAME", "PRO_R_NAME", "PRO_S_NAME", "REA_NAME",
        "TEMP", "PRESSURE", "BATCH", "LABEL_BATCH", "EE", "DDG", "CONV",
        "PRED_DDG", "ERROR", "ABS_ERROR", "PRED_EE", "EE_ERROR", "ABS_EE_ERROR", "LABEL_STATUS",
    ]
    data[result_columns].to_csv(OUT / "predictions.csv", index=False)

    labeled = data[data["DDG"].notna()].copy()
    metrics = []
    groups = [("all_labeled", labeled)]
    groups.extend((f"{rea}", labeled[labeled["REA_NAME"] == rea]) for rea in sorted(labeled["REA_NAME"].unique()))
    for scope, frame in groups:
        if frame.empty:
            continue
        y = frame["DDG"].to_numpy(float)
        p = frame["PRED_DDG"].to_numpy(float)
        metrics.append({
            "scope": scope,
            "n": len(frame),
            "rmse": mean_squared_error(y, p) ** 0.5,
            "mae": mean_absolute_error(y, p),
            "r2": r2_score(y, p) if len(frame) > 1 else np.nan,
            "pearson": pd.Series(y).corr(pd.Series(p)) if len(frame) > 1 else np.nan,
        })
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(OUT / "metrics.csv", index=False)

    ee_metrics = []
    ee_labeled = data[data["EE"].notna()].copy()
    ee_groups = [("all_labeled", ee_labeled)]
    ee_groups.extend((f"{rea}", ee_labeled[ee_labeled["REA_NAME"] == rea]) for rea in sorted(ee_labeled["REA_NAME"].unique()))
    for scope, frame in ee_groups:
        if frame.empty:
            continue
        y = frame["EE"].to_numpy(float)
        p = frame["PRED_EE"].to_numpy(float)
        ee_metrics.append({
            "scope": scope,
            "n": len(frame),
            "rmse": mean_squared_error(y, p) ** 0.5,
            "mae": mean_absolute_error(y, p),
            "r2": r2_score(y, p) if len(frame) > 1 else np.nan,
            "pearson": pd.Series(y).corr(pd.Series(p)) if len(frame) > 1 else np.nan,
        })
    pd.DataFrame(ee_metrics).to_csv(OUT / "ee_metrics.csv", index=False)

    with (OUT / "manifest.json").open("w") as f:
        json.dump({
            "kind": "Data_All2_predicted_by_Data_All3_REA1_model",
            "source_data": str(DATA2 / "full_data_918-20260723.csv"),
            "model": str(MODEL),
            "feature_contract": "Data_All3 398 columns",
            "rows": len(data),
            "substrates": sorted(data["REA_NAME"].unique()),
            "labeled_rows": int(labeled.shape[0]),
            "unlabeled_rows": int(data["DDG"].isna().sum()),
        }, f, ensure_ascii=False, indent=2)
    print(metrics_df.to_string(index=False))
    print(f"rows={len(data)} labeled={len(labeled)} unlabeled={data['DDG'].isna().sum()}")


if __name__ == "__main__":
    main()
