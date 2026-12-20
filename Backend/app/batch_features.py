"""Vectorised feature engineering for whole time-sorted frames (offline evaluation and monitoring).

Same features as the notebook and as `services.FeatureBuilder` (which builds them one live
transaction at a time). `monitoring/common.py` imports these functions, so offline tracking,
monitoring and the dashboard all measure the same thing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

TOP_V = ["V17", "V14", "V12", "V10"]
# V1..V28 as float32 halves the dataset's memory (it must fit a 512 MB instance); XGBoost scores in
# float32 anyway, so the model sees the same values. Time and Amount stay float64 for exact totals.
DATASET_DTYPES = {**{f"V{i}": "float32" for i in range(1, 29)}, "Class": "int8"}


def read_dataset(path) -> pd.DataFrame:
    """Labelled creditcard.csv, sorted by Time (stable, as in the notebook)."""
    df = pd.read_csv(path, dtype=DATASET_DTYPES)
    df.sort_values("Time", kind="mergesort", inplace=True, ignore_index=True)
    return df


def build_features(df: pd.DataFrame, default_mean: float = config.DEFAULT_AMOUNT_MEDIAN) -> pd.DataFrame:
    """Notebook features for a time-sorted frame. `Amount_scaled` is added by `scale_amount`
    so the scaler can be fitted on the training split only."""
    out = df.copy()
    out["Amount_log"] = np.log1p(out["Amount"])
    hour = (out["Time"] // 3600) % 24
    out["Hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["Hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["Time_days"] = out["Time"] / 86400

    ts = pd.to_datetime(out["Time"], unit="s")
    amt = pd.Series(out["Amount"].to_numpy(), index=ts)
    for w in ["10min", "1h"]:
        roll = amt.rolling(w, closed="left")
        out[f"Amount_mean_{w}"] = roll.mean().fillna(default_mean).to_numpy()
        out[f"Amount_std_{w}"] = roll.std().fillna(0).to_numpy()
    out["Amount_ratio_1h"] = out["Amount"] / (out["Amount_mean_1h"] + 1)
    out["Amount_zscore_1h"] = (out["Amount"] - out["Amount_mean_1h"]) / (out["Amount_std_1h"] + 1)

    ones = pd.Series(1.0, index=ts)
    out["Txn_count_1min"] = ones.rolling("1min", closed="left").count().fillna(0).to_numpy()
    out["Txn_count_10min"] = ones.rolling("10min", closed="left").count().fillna(0).to_numpy()
    out["Secs_since_prev"] = out["Time"].diff().fillna(0)

    out["V14_x_V17"] = out["V14"] * out["V17"]
    out["V12_x_V14"] = out["V12"] * out["V14"]
    out["V10_x_V17"] = out["V10"] * out["V17"]
    out["TopV_sum"] = out[TOP_V].sum(axis=1, min_count=1)
    out["TopV_abs_mag"] = out[TOP_V].abs().sum(axis=1, min_count=1)
    return out


def scale_amount(df: pd.DataFrame, scaler, copy: bool = True) -> pd.DataFrame:
    if copy:
        df = df.copy()
    df["Amount_scaled"] = np.asarray(scaler.transform(df[["Amount_log"]])).ravel()
    return df
