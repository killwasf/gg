#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RZ-TRADER IQ v0.2 — research + paper-trading prototype
Python 3.8+

Unofficial IQ Option community API adapter:
https://github.com/Lu-Yi-Hsun/iqoptionapi

SAFE DEFAULT: this program NEVER sends an order. It downloads candles,
builds causal features, performs a chronological walk-forward evaluation,
and simulates CALL/PUT outcomes in memory/CSV.

Required:
    pip install numpy pandas scikit-learn mpmath
    pip install git+https://github.com/Lu-Yi-Hsun/iqoptionapi.git

No credentials are stored in this file. In Colab, use getpass().
"""

import argparse
import getpass
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss, roc_auc_score

VERSION = "0.2.0"

# First 20 non-trivial zero ordinates of zeta(s), stored as constants.
# They are experimental feature parameters, NOT proven market cycles.
ZETA_GAMMAS = np.array([
    14.134725141734693790, 21.022039638771554993,
    25.010857580145688763, 30.424876125859513210,
    32.935061587739189691, 37.586178158825671257,
    40.918719012147495187, 43.327073280914999519,
    48.005150881167159728, 49.773832477672302181,
    52.970321477714460644, 56.446247697063394804,
    59.347044002602353079, 60.831778524609809844,
    65.112544048081606660, 67.079810529494173714,
    69.546401711173979252, 72.067157674481907582,
    75.704690699083933168, 77.144840068874805373
], dtype=float)

FEATURE_COLUMNS = [
    "ret_1", "ret_2", "ret_3", "ret_5", "ret_10",
    "vol_5", "vol_10", "vol_20", "range_1", "body_1",
    "rsi_14", "ema_gap", "zeta_cos", "zeta_sin",
    "zeta_energy", "fft_peak_ratio"
]


def _safe_div(a, b, eps=1e-12):
    return a / (b + eps)


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1.0 / period, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1.0 / period, adjust=False).mean()
    rs = up / (down + 1e-12)
    return 100.0 - (100.0 / (1.0 + rs))


def zeta_spectral_features(returns: np.ndarray) -> Tuple[float, float, float]:
    """
    Project a trailing, demeaned return window onto a small bank of
    frequencies derived from zeta-zero ordinates. Frequency scaling is
    fixed and documented; it is not a theorem about financial prices.
    """
    x = np.asarray(returns, dtype=float)
    if len(x) < 16 or not np.all(np.isfinite(x)):
        return 0.0, 0.0, 0.0
    x = x - np.mean(x)
    scale = np.std(x)
    if scale < 1e-12:
        return 0.0, 0.0, 0.0
    x = x / scale
    n = len(x)
    t = np.arange(n, dtype=float)
    # Map gamma to bounded angular frequencies; fixed before evaluation.
    omega = 2.0 * np.pi * (ZETA_GAMMAS[:8] / 100.0)
    weights = 1.0 / np.sqrt(np.arange(1, len(omega) + 1, dtype=float))
    c = np.array([np.mean(x * np.cos(w * t)) for w in omega])
    s = np.array([np.mean(x * np.sin(w * t)) for w in omega])
    zc = float(np.dot(weights, c) / np.sum(weights))
    zs = float(np.dot(weights, s) / np.sum(weights))
    energy = float(np.dot(weights, c*c + s*s) / np.sum(weights))
    return zc, zs, energy


def build_features(candles: pd.DataFrame, window: int = 64) -> pd.DataFrame:
    """Create strictly trailing/causal features from OHLC candles."""
    d = candles.copy().sort_values("timestamp").reset_index(drop=True)
    close = d["close"].astype(float)
    op = d["open"].astype(float)
    high = d["high"].astype(float)
    low = d["low"].astype(float)
    ret = np.log(close / close.shift(1))
    f = pd.DataFrame(index=d.index)
    for k in [1, 2, 3, 5, 10]:
        f["ret_%d" % k] = np.log(close / close.shift(k))
    for k in [5, 10, 20]:
        f["vol_%d" % k] = ret.rolling(k).std()
    f["range_1"] = _safe_div(high - low, close)
    f["body_1"] = _safe_div(close - op, close)
    f["rsi_14"] = _rsi(close, 14) / 100.0
    ema_fast = close.ewm(span=8, adjust=False).mean()
    ema_slow = close.ewm(span=21, adjust=False).mean()
    f["ema_gap"] = _safe_div(ema_fast - ema_slow, close)

    zc, zs, ze = [], [], []
    values = ret.fillna(0).to_numpy()
    for i in range(len(d)):
        lo = max(0, i - window + 1)
        a, b, c = zeta_spectral_features(values[lo:i+1])
        zc.append(a); zs.append(b); ze.append(c)
    f["zeta_cos"] = zc
    f["zeta_sin"] = zs
    f["zeta_energy"] = ze

    fft_ratio = np.zeros(len(d), dtype=float)
    for i in range(len(d)):
        lo = max(0, i - window + 1)
        x = values[lo:i+1]
        if len(x) >= 16:
            x = x - np.mean(x)
            p = np.abs(np.fft.rfft(x)) ** 2
            if len(p) > 2:
                fft_ratio[i] = float(np.max(p[1:]) / (np.sum(p[1:]) + 1e-12))
    f["fft_peak_ratio"] = fft_ratio
    return f.replace([np.inf, -np.inf], np.nan)


def make_labels(candles: pd.DataFrame, expiry_candles: int) -> pd.Series:
    """1 if expiry close > current close, else 0. Ties are labelled 0."""
    c = candles["close"].astype(float)
    future = c.shift(-int(expiry_candles))
    return (future > c).astype(float).where(future.notna())


def prepare_dataset(candles: pd.DataFrame, expiry_candles: int):
    x = build_features(candles)
    y = make_labels(candles, expiry_candles)
    valid = y.notna() & x.notna().all(axis=1)
    return x.loc[valid, FEATURE_COLUMNS].reset_index(drop=True), y.loc[valid].astype(int).reset_index(drop=True), candles.loc[valid].reset_index(drop=True)


def chronological_walk_forward(X, y, candles, payout=0.80, min_train=500,
                               test_size=200, threshold=0.58, purge_gap=0):
    """
    Expanding-window evaluation. The model only sees rows before each test
    block. A small gap equal to expiry horizon should be added by caller for
    strict overlapping-label purging; this function assumes pre-purged rows.
    """
    if len(X) < min_train + 30:
        raise ValueError("Not enough rows. Need more candles or smaller min_train.")
    records = []
    start = min_train + int(purge_gap)
    while start < len(X):
        end = min(start + test_size, len(X))
        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))
        ])
        train_end = max(0, start - int(purge_gap))
        if train_end < min_train:
            start += test_size
            continue
        model.fit(X.iloc[:train_end], y.iloc[:train_end])
        prob = model.predict_proba(X.iloc[start:end])[:, 1]
        block_y = y.iloc[start:end].to_numpy()
        block_c = candles.iloc[start:end]
        for j, p_up in enumerate(prob):
            p_down = 1.0 - float(p_up)
            # Binary payout convention: profit on win = payout * stake,
            # loss on loss = -stake. EV per unit stake.
            ev_call = p_up * payout - (1.0 - p_up)
            ev_put = p_down * payout - (1.0 - p_down)
            action, p, ev = "WAIT", max(p_up, p_down), max(ev_call, ev_put)
            if ev_call > 0 and p_up >= threshold:
                action, p, ev = "CALL", p_up, ev_call
            elif ev_put > 0 and p_down >= threshold:
                action, p, ev = "PUT", p_down, ev_put
            idx = start + j
            records.append({
                "row": int(idx),
                "timestamp": block_c.iloc[j]["timestamp"],
                "close": float(block_c.iloc[j]["close"]),
                "p_up": float(p_up),
                "action": action,
                "ev_per_unit": float(ev),
                "label_up": int(block_y[j])
            })
        start = end

    out = pd.DataFrame(records)
    traded = out[out["action"] != "WAIT"].copy()
    if len(traded):
        traded["win"] = np.where(
            ((traded["action"] == "CALL") & (traded["label_up"] == 1)) |
            ((traded["action"] == "PUT") & (traded["label_up"] == 0)), 1, 0)
        traded["net_unit"] = np.where(traded["win"] == 1, payout, -1.0)
        wins = int(traded["win"].sum())
        summary = {
            "signals": int(len(traded)),
            "win_rate": float(wins / len(traded)),
            "net_units": float(traded["net_unit"].sum()),
            "mean_ev_at_entry": float(traded["ev_per_unit"].mean()),
        }
    else:
        summary = {"signals": 0, "win_rate": None, "net_units": 0.0, "mean_ev_at_entry": None}

    y_true = out["label_up"].to_numpy()
    p_pred = out["p_up"].to_numpy()
    summary.update({
        "evaluated_rows": int(len(out)),
        "accuracy": float(accuracy_score(y_true, (p_pred >= 0.5).astype(int))),
        "brier_score": float(brier_score_loss(y_true, p_pred)),
        "log_loss": float(log_loss(y_true, np.clip(p_pred, 1e-6, 1-1e-6), labels=[0, 1])),
        "auc": float(roc_auc_score(y_true, p_pred)) if len(np.unique(y_true)) > 1 else None,
        "payout": float(payout),
        "threshold": float(threshold),
        "warning": "Research estimate only; no costs, latency, OTC regime shifts, or payout variation modeled."
    })
    return out, summary


def normalize_iq_candles(raw: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for c in raw:
        # iqoptionapi candles commonly use from, open, close, min, max, volume, to
        rows.append({
            "timestamp": int(c.get("from", c.get("to", 0))),
            "open": float(c.get("open")),
            "high": float(c.get("max", c.get("high"))),
            "low": float(c.get("min", c.get("low"))),
            "close": float(c.get("close")),
            "volume": float(c.get("volume", 0) or 0)
        })
    d = pd.DataFrame(rows)
    if d.empty:
        raise RuntimeError("IQ Option returned no candles.")
    d = d.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    return d


def connect_iq(email: str, password: str, account: str = "PRACTICE"):
    """Connect through the community-maintained unofficial wrapper."""
    from iqoptionapi.stable_api import IQ_Option
    api = IQ_Option(email, password)
    ok, reason = api.connect()
    if not ok:
        raise ConnectionError("IQ Option connection failed: %s" % reason)
    # PRACTICE/REAL selection is explicit. No trade method is called here.
    try:
        api.change_balance(account.upper())
    except Exception as exc:
        print("Balance selection warning:", repr(exc))
    return api


def fetch_iq_candles(api, active: str, interval: int = 60,
                     count: int = 3000, batch_size: int = 1000,
                     pause: float = 0.35) -> pd.DataFrame:
    """Paginate backwards using the first candle's timestamp."""
    endtime = int(time.time())
    all_rows = []
    remaining = int(count)
    while remaining > 0:
        n = min(int(batch_size), remaining)
        batch = api.get_candles(active, int(interval), n, endtime)
        if not batch:
            break
        batch = sorted(batch, key=lambda x: int(x.get("from", 0)))
        all_rows = batch + all_rows
        first_ts = int(batch[0].get("from", 0))
        if first_ts <= 0 or len(batch) == 0:
            break
        endtime = first_ts - 1
        remaining -= len(batch)
        if len(batch) < n:
            break
        time.sleep(pause)
    return normalize_iq_candles(all_rows)


def run_research(candles: pd.DataFrame, expiry_seconds: int = 60,
                 payout: float = 0.80, threshold: float = 0.58,
                 min_train: int = 500, test_size: int = 200):
    interval = int(candles["timestamp"].diff().dropna().median())
    if interval <= 0:
        raise ValueError("Invalid candle timestamps.")
    if expiry_seconds % interval != 0:
        raise ValueError(
            "Expiry (%ss) must be a multiple of candle interval (%ss). "
            "Use finer candles for 30-second contracts." % (expiry_seconds, interval))
    horizon = expiry_seconds // interval
    X, y, used = prepare_dataset(candles, horizon)
    # Purge at least one full expiry horizon between training labels and
    # the first test observation to reduce overlapping-label leakage.
    preds, summary = chronological_walk_forward(
        X, y, used, payout=payout, min_train=min_train,
        test_size=test_size, threshold=threshold, purge_gap=horizon)
    summary["candle_interval_seconds"] = interval
    summary["expiry_seconds"] = expiry_seconds
    summary["feature_count"] = len(FEATURE_COLUMNS)
    summary["features"] = FEATURE_COLUMNS
    return preds, summary


def main():
    p = argparse.ArgumentParser(description="RZ-TRADER IQ research / paper bot")
    p.add_argument("--active", default="EURUSD")
    p.add_argument("--interval", type=int, default=60)
    p.add_argument("--count", type=int, default=3000)
    p.add_argument("--expiry", type=int, default=60)
    p.add_argument("--payout", type=float, default=0.80)
    p.add_argument("--threshold", type=float, default=0.58)
    p.add_argument("--account", choices=["PRACTICE", "REAL"], default="PRACTICE")
    p.add_argument("--out", default="rz_iq_candles.csv")
    p.add_argument("--predictions", default="rz_iq_predictions.csv")
    p.add_argument("--report", default="rz_iq_report.json")
    args = p.parse_args()

    if not (0.0 < args.payout <= 1.0):
        raise ValueError("payout must be in (0, 1].")
    email = os.environ.get("IQ_EMAIL") or input("IQ Option email: ").strip()
    password = os.environ.get("IQ_PASSWORD") or getpass.getpass("IQ Option password: ")
    print("Connecting to IQ Option (read-only data workflow)...")
    api = connect_iq(email, password, args.account)
    print("Connected. Downloading candles...")
    candles = fetch_iq_candles(api, args.active, args.interval, args.count)
    candles.to_csv(args.out, index=False)
    print("Saved", len(candles), "candles to", args.out)
    preds, report = run_research(candles, args.expiry, args.payout, args.threshold)
    preds.to_csv(args.predictions, index=False)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("PAPER/RESEARCH ONLY: no orders have been submitted.")
    try:
        api.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()
