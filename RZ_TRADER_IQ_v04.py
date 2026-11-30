#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RZ-TRADER IQ v0.4 — offline data audit and expiry-horizon discovery.

This first v0.4 milestone is deliberately read-only. It does not connect to
IQ Option, authenticate, place orders, or claim contract profitability.
Python 3.8+, standard library only.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

VERSION = "0.4.0"
MARKET_CLASSES = {"OTC", "REGULAR", "UNKNOWN"}
ALIASES = {
    "timestamp": ("timestamp_utc", "timestamp", "time", "from", "date"),
    "asset": ("asset", "symbol", "instrument", "active"),
    "market_class": ("market_class", "market_type", "session_type"),
    "interval": ("candle_interval_seconds", "interval_seconds", "timeframe_seconds"),
    "open": ("open", "o"),
    "high": ("high", "h"),
    "low": ("low", "l"),
    "close": ("close", "c"),
    "volume": ("volume", "vol"),
}


def _pick(row: Dict[str, str], names: Sequence[str]) -> Optional[str]:
    lower = {str(k).strip().lower(): v for k, v in row.items()}
    for name in names:
        value = lower.get(name)
        if value is not None and str(value).strip() != "":
            return str(value).strip()
    return None


def parse_timestamp(value: str) -> int:
    """Return UTC epoch seconds. Numeric values are interpreted as epoch seconds."""
    raw = str(value).strip()
    try:
        number = float(raw)
        if not math.isfinite(number):
            raise ValueError("timestamp is not finite")
        # Millisecond epoch values are common in exported market data.
        if abs(number) >= 100_000_000_000:
            number /= 1000.0
        return int(number)
    except ValueError:
        pass

    normalized = raw.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        # Common IQ-style date strings without timezone information.
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S"):
            try:
                parsed = datetime.strptime(raw, fmt)
                break
            except ValueError:
                continue
        else:
            raise ValueError("unsupported timestamp: {!r}".format(raw))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.astimezone(timezone.utc).timestamp())


def _positive_int(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    try:
        result = int(float(value))
    except (TypeError, ValueError):
        return None
    return result if result > 0 else None


def normalize_market_class(value: Optional[str]) -> str:
    if not value:
        return "UNKNOWN"
    text = value.strip().upper().replace("-", "_").replace(" ", "_")
    if text in {"OTC", "OVER_THE_COUNTER", "OVERCOUNTER"}:
        return "OTC"
    if text in {"REGULAR", "NORMAL", "LIVE", "NON_OTC"}:
        return "REGULAR"
    return "UNKNOWN"


def load_candles(path: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Load and normalize OHLC rows; preserve unknown metadata as UNKNOWN."""
    rows: List[Dict[str, Any]] = []
    issues: List[str] = []
    with open(path, "r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("CSV has no header")
        for line_number, raw in enumerate(reader, start=2):
            try:
                ts_value = _pick(raw, ALIASES["timestamp"])
                if ts_value is None:
                    raise ValueError("missing timestamp")
                ts = parse_timestamp(ts_value)
                prices: Dict[str, float] = {}
                for field in ("open", "high", "low", "close"):
                    value = _pick(raw, ALIASES[field])
                    if value is None:
                        raise ValueError("missing {}".format(field))
                    prices[field] = float(value)
                    if not math.isfinite(prices[field]):
                        raise ValueError("{} is not finite".format(field))
                if prices["high"] < max(prices["open"], prices["close"], prices["low"]):
                    raise ValueError("high is below an OHLC value")
                if prices["low"] > min(prices["open"], prices["close"], prices["high"]):
                    raise ValueError("low is above an OHLC value")

                interval = _positive_int(_pick(raw, ALIASES["interval"]))
                asset = (_pick(raw, ALIASES["asset"]) or "UNKNOWN").upper()
                market_class = normalize_market_class(_pick(raw, ALIASES["market_class"]))
                volume_raw = _pick(raw, ALIASES["volume"])
                volume = None if volume_raw is None else float(volume_raw)
                if volume is not None and (not math.isfinite(volume) or volume < 0):
                    raise ValueError("volume must be finite and non-negative")

                rows.append({
                    "timestamp_utc": ts,
                    "asset": asset,
                    "market_class": market_class,
                    "candle_interval_seconds": interval,
                    "open": prices["open"],
                    "high": prices["high"],
                    "low": prices["low"],
                    "close": prices["close"],
                    "volume": volume,
                    "source_row": line_number,
                })
            except (ValueError, TypeError) as exc:
                issues.append("line {}: {}".format(line_number, exc))

    rows.sort(key=lambda item: (
        item["market_class"], item["asset"], item["timestamp_utc"]
    ))
    return rows, issues


def infer_interval_seconds(rows: Sequence[Dict[str, Any]]) -> Optional[int]:
    declared = [r["candle_interval_seconds"] for r in rows
                if r["candle_interval_seconds"] is not None]
    if declared:
        counts = Counter(declared)
        return counts.most_common(1)[0][0]
    timestamps = sorted(set(r["timestamp_utc"] for r in rows))
    deltas = [b - a for a, b in zip(timestamps, timestamps[1:]) if b > a]
    if not deltas:
        return None
    # Infer the modal positive spacing, not the largest gap.
    return Counter(deltas).most_common(1)[0][0]


def _segments(timestamps: Sequence[int], interval: int) -> List[List[int]]:
    if not timestamps:
        return []
    result: List[List[int]] = [[timestamps[0]]]
    for ts in timestamps[1:]:
        if ts - result[-1][-1] == interval:
            result[-1].append(ts)
        else:
            result.append([ts])
    return result


def audit_partition(rows: Sequence[Dict[str, Any]],
                    max_expiry_bars: int = 10) -> Dict[str, Any]:
    if max_expiry_bars < 1:
        raise ValueError("max_expiry_bars must be >= 1")
    ordered = sorted(rows, key=lambda item: item["timestamp_utc"])
    timestamps = [r["timestamp_utc"] for r in ordered]
    duplicates = len(timestamps) - len(set(timestamps))
    unique_timestamps = sorted(set(timestamps))
    interval = infer_interval_seconds(ordered)

    if interval is None:
        segments = [unique_timestamps] if unique_timestamps else []
        gaps: List[Dict[str, int]] = []
    else:
        segments = _segments(unique_timestamps, interval)
        gaps = [
            {"from_timestamp_utc": a, "to_timestamp_utc": b,
             "delta_seconds": b - a}
            for a, b in zip(unique_timestamps, unique_timestamps[1:])
            if b - a != interval
        ]

    malformed_ohlc = 0  # Invalid rows are excluded during ingestion and counted separately.
    expiries = []
    for bars in range(1, max_expiry_bars + 1):
        possible_windows = sum(max(0, len(segment) - bars)
                               for segment in segments)
        expiries.append({
            "bars": bars,
            "expiry_seconds_proxy": None if interval is None else bars * interval,
            "possible_price_windows": possible_windows,
            "basis": "candle_bar_proxy_not_verified_binary_contract",
        })

    first = unique_timestamps[0] if unique_timestamps else None
    last = unique_timestamps[-1] if unique_timestamps else None
    return {
        "rows": len(ordered),
        "unique_timestamps": len(unique_timestamps),
        "duplicate_timestamps": duplicates,
        "interval_seconds_inferred_or_declared": interval,
        "first_timestamp_utc": first,
        "last_timestamp_utc": last,
        "span_seconds": None if first is None or last is None else last - first,
        "segment_count": len(segments),
        "segment_lengths": [len(s) for s in segments],
        "gap_count": len(gaps),
        "gaps": gaps,
        "expiry_candidates": expiries,
        "ohlc_validation": "passed_for_ingested_rows",
        "malformed_ohlc_rows": malformed_ohlc,
    }


def build_report(rows: Sequence[Dict[str, Any]], ingest_issues: Sequence[str],
                 max_expiry_bars: int = 10) -> Dict[str, Any]:
    partitions: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        interval = row["candle_interval_seconds"]
        partitions[(row["market_class"], row["asset"], interval or 0)].append(row)

    results = []
    for (market_class, asset, declared_interval), part_rows in sorted(partitions.items()):
        audit = audit_partition(part_rows, max_expiry_bars=max_expiry_bars)
        results.append({
            "market_class": market_class,
            "asset": asset,
            "declared_interval_seconds": declared_interval or None,
            "audit": audit,
        })

    return {
        "schema_version": "rz-iq-v04-audit-1",
        "software_version": VERSION,
        "scope": "IQ_OPTION_BINARY_RESEARCH_ONLY",
        "execution_mode": "OFFLINE_READ_ONLY",
        "market_classes": ["OTC", "REGULAR"],
        "unknown_market_class_rows_are_not_attributed": True,
        "input_rows_accepted": len(rows),
        "input_rows_rejected": len(ingest_issues),
        "ingest_issues": list(ingest_issues),
        "partitions": results,
        "limitations": [
            "UNKNOWN asset or market class cannot support OTC/REGULAR-specific conclusions.",
            "Expiry candidates are candle-bar price-proxy horizons, not verified IQ Option contract durations.",
            "OHLC data alone cannot establish actual Binary entry quote, settlement, payout, tie/refund rule, or profitability.",
            "No prediction model or Zeta feature is trained in this milestone.",
            "No account login, order placement, or live trading is implemented.",
        ],
    }


def write_expiry_csv(report: Dict[str, Any], path: str) -> None:
    fields = [
        "market_class", "asset", "declared_interval_seconds",
        "inferred_interval_seconds", "bars", "expiry_seconds_proxy",
        "possible_price_windows", "basis",
    ]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for part in report["partitions"]:
            audit = part["audit"]
            for item in audit["expiry_candidates"]:
                writer.writerow({
                    "market_class": part["market_class"],
                    "asset": part["asset"],
                    "declared_interval_seconds": part["declared_interval_seconds"],
                    "inferred_interval_seconds": audit["interval_seconds_inferred_or_declared"],
                    **item,
                })


def run_audit(input_path: str, output_path: str,
              max_expiry_bars: int = 10,
              expiry_csv_path: Optional[str] = None) -> Dict[str, Any]:
    rows, issues = load_candles(input_path)
    report = build_report(rows, issues, max_expiry_bars=max_expiry_bars)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if expiry_csv_path:
        expiry_out = Path(expiry_csv_path)
        expiry_out.parent.mkdir(parents=True, exist_ok=True)
        write_expiry_csv(report, str(expiry_out))
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="RZ-TRADER IQ v0.4 offline data audit (no live trading)."
    )
    parser.add_argument("input_csv", help="CSV file containing OHLC candles")
    parser.add_argument("--output", default="rz_iq_v04_audit.json",
                        help="JSON report output path")
    parser.add_argument("--expiry-csv", default="rz_iq_v04_expiry_candidates.csv",
                        help="CSV output for candle-bar proxy horizons")
    parser.add_argument("--max-expiry-bars", type=int, default=10,
                        help="maximum candle-bar horizons to enumerate")
    args = parser.parse_args(argv)
    try:
        report = run_audit(args.input_csv, args.output,
                           args.max_expiry_bars, args.expiry_csv)
    except (OSError, ValueError) as exc:
        print("ERROR: {}".format(exc), file=sys.stderr)
        return 2

    print("RZ-TRADER IQ v{} — offline audit complete".format(VERSION))
    print("Accepted rows: {}".format(report["input_rows_accepted"]))
    print("Rejected rows: {}".format(report["input_rows_rejected"]))
    print("Partitions: {}".format(len(report["partitions"])))
    print("JSON report: {}".format(args.output))
    print("Expiry proxy CSV: {}".format(args.expiry_csv))
    print("Note: expiry horizons are candle proxies, not verified Binary contracts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
