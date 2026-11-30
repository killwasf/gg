#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RZ-TRADER IQ v0.3 research validation module.
Python 3.8+. Research / paper evaluation only; never submits orders.

Key safeguards:
- strict timestamp/OHLC validation; duplicate timestamps are errors
- split data into contiguous candle segments; indicators restart per segment
- labels require an exact timestamp match for the expiry candle
- entry proxy is next candle OPEN; expiry proxy is the close of the candle
  whose interval ends at the requested expiry time
- chronological expanding walk-forward with label-end purging
- A/B/C ablation: traditional, traditional+zeta, traditional+random frequencies
- no class_weight balancing; report uncalibrated probabilities honestly
"""
import argparse
import json
import math
from datetime import date, datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

VERSION = "0.3.0"
ZETA_GAMMAS = np.array([
    14.134725141734694, 21.022039638771555, 25.010857580145688,
    30.424876125859513, 32.93506158773919, 37.58617815882567,
    40.918719012147495, 43.327073280915
], dtype=float)

TRADITIONAL = [
    "ret_1", "ret_2", "ret_3", "ret_5", "ret_10",
    "vol_5", "vol_10", "vol_20", "range_1", "body_1",
    "rsi_14", "ema_gap", "fft_peak_ratio"
]
ZETA = ["zeta_cos", "zeta_sin", "zeta_energy"]
RANDOM = ["rand_cos", "rand_sin", "rand_energy"]


def validate_candles(candles: pd.DataFrame, interval_seconds: int) -> pd.DataFrame:
    required = {"timestamp", "open", "high", "low", "close"}
    missing = required.difference(candles.columns)
    if missing:
        raise ValueError("Missing candle columns: %s" % sorted(missing))
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive")
    d = candles.copy()
    raw_ts = d["timestamp"]
    # Preserve actual datetime values before attempting numeric conversion.
    # In pandas 2/3, pd.to_numeric(datetime_series) may expose nanosecond
    # integers; interpreting those again as epoch input can corrupt dates,
    # especially synthetic/unit-test datetimes near 1970.
    is_datetime = pd.api.types.is_datetime64_any_dtype(raw_ts.dtype)
    if not is_datetime and raw_ts.dtype == object:
        first_value = next((v for v in raw_ts.tolist() if pd.notna(v)), None)
        is_datetime = isinstance(first_value, (pd.Timestamp, datetime, date, np.datetime64))
    if is_datetime:
        d["timestamp"] = pd.to_datetime(raw_ts, utc=True, errors="coerce")
    else:
        numeric_ts = pd.to_numeric(raw_ts, errors="coerce")
        if numeric_ts.notna().all():
            magnitude = float(numeric_ts.abs().median()) if len(numeric_ts) else 0.0
            if magnitude >= 1e17:
                epoch_unit = "ns"
            elif magnitude >= 1e14:
                epoch_unit = "us"
            elif magnitude >= 1e11:
                epoch_unit = "ms"
            elif magnitude >= 1e8:
                epoch_unit = "s"
            else:
                raise ValueError(
                    "Numeric timestamps are too small to identify as Unix epoch; "
                    "provide ISO-8601 timestamps or Unix seconds/milliseconds."
                )
            d["timestamp"] = pd.to_datetime(numeric_ts, unit=epoch_unit, utc=True, errors="coerce")
        else:
            d["timestamp"] = pd.to_datetime(raw_ts, utc=True, errors="coerce")
    if d["timestamp"].isna().any():
        raise ValueError("Invalid candle timestamp(s); expected ISO-8601 or Unix epoch timestamps")
    if d["timestamp"].duplicated().any():
        dup = d.loc[d["timestamp"].duplicated(), "timestamp"].astype(str).tolist()[:5]
        raise ValueError("Duplicate candle timestamps: %s" % dup)
    for col in ["open", "high", "low", "close"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    if d[["open", "high", "low", "close"]].isna().any().any():
        raise ValueError("Non-numeric or missing OHLC values")
    if (d[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be positive")
    bad = (d["high"] < d[["open", "close", "low"]].max(axis=1)) | (
        d["low"] > d[["open", "close", "high"]].min(axis=1))
    if bad.any():
        raise ValueError("Invalid OHLC geometry in %d row(s)" % int(bad.sum()))
    d = d.sort_values("timestamp").reset_index(drop=True)
    # Use a NumPy array to avoid chained/datetimelike Series assignment warnings.
    gap_seconds = d["timestamp"].diff().dt.total_seconds().to_numpy(dtype=float)
    if len(gap_seconds):
        gap_seconds[0] = float(interval_seconds)
    d["segment_id"] = np.cumsum(gap_seconds != float(interval_seconds)).astype(int)
    d["timestamp_unix"] = (d["timestamp"].astype("int64") // 10**9).astype("int64")
    return d


def _spectral_projection(values: np.ndarray, frequencies: np.ndarray) -> Tuple[float, float, float]:
    x = np.asarray(values, dtype=float)
    if len(x) < 16 or not np.isfinite(x).all():
        return np.nan, np.nan, np.nan
    sd = float(np.std(x))
    if sd < 1e-12:
        return 0.0, 0.0, 0.0
    x = (x - np.mean(x)) / sd
    t = np.arange(len(x), dtype=float)
    weights = 1.0 / np.sqrt(np.arange(1, len(frequencies) + 1, dtype=float))
    c = np.array([np.mean(x * np.cos(w * t)) for w in frequencies])
    s = np.array([np.mean(x * np.sin(w * t)) for w in frequencies])
    return (float(np.dot(weights, c) / weights.sum()),
            float(np.dot(weights, s) / weights.sum()),
            float(np.dot(weights, c*c + s*s) / weights.sum()))


def build_segment_features(segment: pd.DataFrame, window: int = 64,
                           random_seed: int = 20261130) -> pd.DataFrame:
    """Features are computed only inside one uninterrupted segment."""
    d = segment.reset_index(drop=True)
    close = d["close"].astype(float)
    op, high, low = d["open"].astype(float), d["high"].astype(float), d["low"].astype(float)
    ret = np.log(close / close.shift(1))
    f = pd.DataFrame(index=d.index)
    for k in [1, 2, 3, 5, 10]:
        f["ret_%d" % k] = np.log(close / close.shift(k))
    for k in [5, 10, 20]:
        f["vol_%d" % k] = ret.rolling(k, min_periods=k).std()
    f["range_1"] = (high - low) / close
    f["body_1"] = (close - op) / close
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1/14.0, adjust=False, min_periods=14).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1/14.0, adjust=False, min_periods=14).mean()
    f["rsi_14"] = (100 - 100/(1 + up/(down + 1e-12))) / 100.0
    fast = close.ewm(span=8, adjust=False).mean()
    slow = close.ewm(span=21, adjust=False).mean()
    f["ema_gap"] = (fast - slow) / close

    vals = ret.to_numpy(dtype=float)
    fft, zc, zs, ze, rc, rs, re = [], [], [], [], [], [], []
    rng = np.random.RandomState(random_seed)
    random_freq = np.sort(rng.uniform(0.0, 2*np.pi*0.8, size=8))
    zeta_freq = 2*np.pi*(ZETA_GAMMAS/100.0)
    for i in range(len(d)):
        lo_i = max(0, i-window+1)
        x = vals[lo_i:i+1]
        # Require a complete feature window. This makes the warm-up policy
        # explicit and identical for FFT, zeta and random-frequency features.
        if len(x) >= window and np.isfinite(x).all():
            centered = x - np.mean(x)
            power = np.abs(np.fft.rfft(centered))**2
            fft.append(float(np.max(power[1:])/(np.sum(power[1:])+1e-12)) if len(power)>2 else np.nan)
            a = _spectral_projection(x, zeta_freq)
            b = _spectral_projection(x, random_freq)
        else:
            fft.append(np.nan)
            a = (np.nan, np.nan, np.nan)
            b = (np.nan, np.nan, np.nan)
        zc.append(a[0]); zs.append(a[1]); ze.append(a[2])
        rc.append(b[0]); rs.append(b[1]); re.append(b[2])
    f["fft_peak_ratio"] = fft
    f["zeta_cos"], f["zeta_sin"], f["zeta_energy"] = zc, zs, ze
    f["rand_cos"], f["rand_sin"], f["rand_energy"] = rc, rs, re
    return f.replace([np.inf, -np.inf], np.nan)


def build_features(candles: pd.DataFrame, interval_seconds: int,
                   window: int = 64, random_seed: int = 20261130) -> pd.DataFrame:
    d = validate_candles(candles, interval_seconds)
    parts = []
    for _, seg in d.groupby("segment_id", sort=True):
        feat = build_segment_features(seg, window, random_seed)
        feat.index = seg.index
        parts.append(feat)
    return pd.concat(parts).sort_index() if parts else pd.DataFrame(index=d.index)


def make_execution_labels(candles: pd.DataFrame, interval_seconds: int,
                          expiry_seconds: int) -> pd.DataFrame:
    """
    At candle close t, signal becomes available at t+interval.
    Entry proxy: OPEN of candle starting at decision time.
    Expiry proxy: CLOSE of candle ending exactly expiry_seconds after entry.
    Rows crossing a gap or lacking exact timestamps are discarded.
    """
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive")
    if expiry_seconds <= 0 or expiry_seconds % interval_seconds:
        raise ValueError("expiry_seconds must be a positive multiple of interval_seconds")
    d = validate_candles(candles, interval_seconds)
    lookup = {int(ts): i for i, ts in enumerate(d["timestamp_unix"])}
    rows = []
    output_columns = [
        "source_index", "decision_timestamp", "entry_timestamp",
        "expiry_timestamp", "entry_price_proxy", "expiry_price_proxy",
        "label_up", "label_end_unix"
    ]
    for i, row in d.iterrows():
        decision_ts = int(row["timestamp_unix"]) + interval_seconds
        expiry_bar_start = decision_ts + expiry_seconds - interval_seconds
        entry_i = lookup.get(decision_ts)
        expiry_i = lookup.get(expiry_bar_start)
        if entry_i is None or expiry_i is None:
            continue
        if int(d.loc[entry_i, "segment_id"]) != int(row["segment_id"]):
            continue
        if int(d.loc[expiry_i, "segment_id"]) != int(row["segment_id"]):
            continue
        entry = float(d.loc[entry_i, "open"])
        exit_price = float(d.loc[expiry_i, "close"])
        rows.append({
            "source_index": int(i),
            "decision_timestamp": pd.Timestamp(decision_ts, unit="s", tz="UTC"),
            "entry_timestamp": d.loc[entry_i, "timestamp"],
            "expiry_timestamp": pd.Timestamp(expiry_bar_start + interval_seconds, unit="s", tz="UTC"),
            "entry_price_proxy": entry,
            "expiry_price_proxy": exit_price,
            "label_up": int(exit_price > entry),
            "label_end_unix": expiry_bar_start + interval_seconds
        })
    return pd.DataFrame(rows, columns=output_columns)


def prepare_dataset(candles: pd.DataFrame, interval_seconds: int,
                    expiry_seconds: int, window: int = 64,
                    random_seed: int = 20261130) -> Tuple[pd.DataFrame, pd.DataFrame]:
    d = validate_candles(candles, interval_seconds)
    feat = build_features(d, interval_seconds, window, random_seed)
    labels = make_execution_labels(d, interval_seconds, expiry_seconds)
    if labels.empty:
        raise ValueError("No valid labels: check timestamps, gaps and expiry horizon")
    labels = labels.join(feat, on="source_index")
    columns = TRADITIONAL + ZETA + RANDOM
    labels = labels.replace([np.inf, -np.inf], np.nan)
    # A full warm-up is required: all selected feature columns must exist.
    labels = labels.dropna(subset=columns).reset_index(drop=True)
    if labels.empty:
        raise ValueError("No rows remain after feature warm-up")
    return labels[columns].copy(), labels.copy()


def _model():
    # No class balancing: probabilities should not be artificially reweighted.
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1500, class_weight=None, random_state=7))
    ])


def _metrics(y: np.ndarray, p: np.ndarray) -> Dict:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1-1e-6)
    y = np.asarray(y, dtype=int)
    return {
        "rows": int(len(y)),
        "accuracy_0_5": float(accuracy_score(y, p >= 0.5)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else None,
        "observed_up_rate": float(np.mean(y))
    }


def walk_forward_ablation(X: pd.DataFrame, meta: pd.DataFrame,
                          min_train: int = 500, test_size: int = 200,
                          purge_seconds: int = 60, payout: float = 0.80,
                          threshold: float = 0.58) -> Tuple[pd.DataFrame, Dict]:
    if not (0 < payout <= 1):
        raise ValueError("payout must be in (0, 1]")
    if len(X) < min_train + 30:
        raise ValueError("Insufficient valid rows for walk-forward evaluation")
    variants = {
        "A_traditional": TRADITIONAL,
        "B_traditional_plus_zeta": TRADITIONAL + ZETA,
        "C_traditional_plus_random": TRADITIONAL + RANDOM
    }
    all_predictions = []
    for name, cols in variants.items():
        start = min_train
        while start < len(X):
            test_end = min(start + test_size, len(X))
            first_decision = meta.iloc[start]["decision_timestamp"]
            cutoff = int(first_decision.timestamp()) - int(purge_seconds)
            train_mask = meta.iloc[:start]["label_end_unix"].astype("int64") < cutoff
            train_idx = np.flatnonzero(train_mask.to_numpy())
            if len(train_idx) < max(100, min_train//2):
                start = test_end
                continue
            model = _model()
            model.fit(X.iloc[train_idx][cols], meta.iloc[train_idx]["label_up"])
            probs = model.predict_proba(X.iloc[start:test_end][cols])[:, 1]
            for j, prob in enumerate(probs, start=start):
                m = meta.iloc[j]
                pu = float(prob)
                pdn = 1.0 - pu
                evc = pu*payout - (1-pu)
                evp = pdn*payout - (1-pdn)
                action = "WAIT"
                if pu >= threshold and evc > 0:
                    action = "CALL"
                elif pdn >= threshold and evp > 0:
                    action = "PUT"
                win = ((action == "CALL" and int(m["label_up"]) == 1) or
                       (action == "PUT" and int(m["label_up"]) == 0))
                net = (payout if win else -1.0) if action != "WAIT" else 0.0
                all_predictions.append({
                    "model": name, "row": int(j),
                    "decision_timestamp": str(m["decision_timestamp"]),
                    "entry_timestamp": str(m["entry_timestamp"]),
                    "expiry_timestamp": str(m["expiry_timestamp"]),
                    "entry_price_proxy": float(m["entry_price_proxy"]),
                    "expiry_price_proxy": float(m["expiry_price_proxy"]),
                    "p_up_uncalibrated": pu, "action": action,
                    "label_up": int(m["label_up"]),
                    "win": int(bool(win)) if action != "WAIT" else None,
                    "net_units": float(net)
                })
            start = test_end
    pred = pd.DataFrame(all_predictions)
    summaries = {}
    for name in variants:
        sub = pred[pred["model"] == name]
        summaries[name] = {"probability_metrics": _metrics(
            sub["label_up"].to_numpy(), sub["p_up_uncalibrated"].to_numpy()) if len(sub) else None}
        traded = sub[sub["action"] != "WAIT"]
        if len(traded):
            equity = traded["net_units"].cumsum()
            peak = equity.cummax()
            summaries[name]["paper_trading"] = {
                "signals": int(len(traded)),
                "win_rate": float(traded["win"].mean()),
                "net_units": float(traded["net_units"].sum()),
                "max_drawdown_units": float((peak-equity).max()),
                "mean_model_probability_is_not_calibrated": float(
                    traded.apply(lambda r: r["p_up_uncalibrated"] if r["action"]=="CALL"
                                 else 1-r["p_up_uncalibrated"], axis=1).mean())
            }
        else:
            summaries[name]["paper_trading"] = {"signals": 0, "net_units": 0.0}
    report = {
        "version": VERSION,
        "evaluation": "chronological expanding walk-forward; training labels purged by label_end timestamp",
        "probabilities": "uncalibrated; EV gates are exploratory, not a validated trading edge",
        "payout_assumption": float(payout),
        "signal_threshold": float(threshold),
        "purge_seconds": int(purge_seconds),
        "models": summaries,
        "warning": "OHLC entry/expiry prices are proxies. Real binary contracts require actual quote, expiry and payout records. No orders are sent."
    }
    return pred, report


def run_validation(candles: pd.DataFrame, interval_seconds: int = 60,
                   expiry_seconds: int = 60, payout: float = 0.80,
                   threshold: float = 0.58, min_train: int = 500,
                   test_size: int = 200, window: int = 64) -> Tuple[pd.DataFrame, Dict]:
    d = validate_candles(candles, interval_seconds)
    X, meta = prepare_dataset(d, interval_seconds, expiry_seconds, window)
    pred, report = walk_forward_ablation(
        X, meta, min_train=min_train, test_size=test_size,
        purge_seconds=expiry_seconds, payout=payout, threshold=threshold)
    report.update({
        "candles": int(len(d)),
        "segments": int(d["segment_id"].nunique()),
        "gaps": int((d["timestamp"].diff().dt.total_seconds().dropna() != interval_seconds).sum()),
        "valid_samples": int(len(meta)),
        "interval_seconds": int(interval_seconds),
        "expiry_seconds": int(expiry_seconds),
        "feature_window": int(window),
        "feature_warmup_policy": "features restart at each contiguous segment; incomplete rolling windows are discarded"
    })
    return pred, report


def main():
    p = argparse.ArgumentParser(description="RZ-TRADER IQ v0.3 research validator (paper only)")
    p.add_argument("--candles", default="rz_iq_candles.csv")
    p.add_argument("--interval", type=int, default=60)
    p.add_argument("--expiry", type=int, default=60)
    p.add_argument("--payout", type=float, default=0.80)
    p.add_argument("--threshold", type=float, default=0.58)
    p.add_argument("--min-train", type=int, default=500)
    p.add_argument("--test-size", type=int, default=200)
    p.add_argument("--predictions", default="rz_iq_v03_predictions.csv")
    p.add_argument("--report", default="rz_iq_v03_report.json")
    args = p.parse_args()
    candles = pd.read_csv(args.candles)
    pred, report = run_validation(candles, args.interval, args.expiry, args.payout,
                                  args.threshold, args.min_train, args.test_size)
    pred.to_csv(args.predictions, index=False)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("PAPER/RESEARCH ONLY: no orders have been submitted.")


if __name__ == "__main__":
    main()
