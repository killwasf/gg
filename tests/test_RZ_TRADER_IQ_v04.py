# -*- coding: utf-8 -*-
import csv
import json
import os
import tempfile
import unittest

from RZ_TRADER_IQ_v04 import (
    audit_partition, build_report, load_candles, normalize_market_class,
    parse_timestamp, run_audit,
)


class V04DataAuditTests(unittest.TestCase):
    def test_parse_epoch_seconds_and_milliseconds(self):
        self.assertEqual(parse_timestamp("1700000000"), 1700000000)
        self.assertEqual(parse_timestamp("1700000000000"), 1700000000)

    def test_parse_iso_utc(self):
        self.assertEqual(parse_timestamp("2023-11-14T22:13:20Z"), 1700000000)

    def test_market_class_normalization(self):
        self.assertEqual(normalize_market_class("otc"), "OTC")
        self.assertEqual(normalize_market_class("regular"), "REGULAR")
        self.assertEqual(normalize_market_class("unknown-value"), "UNKNOWN")

    def test_gap_splits_segments_and_expiry_windows_do_not_cross_gap(self):
        rows = []
        for ts in (0, 60, 120, 3600, 3660):
            rows.append({
                "timestamp_utc": ts, "open": 1.0, "high": 2.0,
                "low": 0.5, "close": 1.5,
                "candle_interval_seconds": 60,
            })
        result = audit_partition(rows, max_expiry_bars=2)
        self.assertEqual(result["segment_count"], 2)
        self.assertEqual(result["gap_count"], 1)
        # 1-bar expiry: (3-1) + (2-1), never across the gap.
        self.assertEqual(result["expiry_candidates"][0]["possible_price_windows"], 3)

    def test_legacy_csv_missing_market_metadata_is_unknown(self):
        with tempfile.TemporaryDirectory() as temp:
            path = os.path.join(temp, "legacy.csv")
            with open(path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["timestamp", "open", "high", "low", "close"])
                writer.writerow([1700000000, 1, 2, 0.5, 1.5])
                writer.writerow([1700000060, 1.5, 2, 1, 1.8])
            rows, issues = load_candles(path)
            self.assertEqual(len(rows), 2)
            self.assertEqual(issues, [])
            self.assertEqual(rows[0]["market_class"], "UNKNOWN")
            self.assertEqual(rows[0]["asset"], "UNKNOWN")

    def test_invalid_ohlc_row_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = os.path.join(temp, "bad.csv")
            with open(path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["timestamp", "open", "high", "low", "close"])
                writer.writerow([1700000000, 1, 0.8, 0.5, 1.2])
            rows, issues = load_candles(path)
            self.assertEqual(rows, [])
            self.assertEqual(len(issues), 1)

    def test_partition_separation_otc_regular(self):
        base = {
            "timestamp_utc": 100, "candle_interval_seconds": 60,
            "open": 1, "high": 2, "low": 0.5, "close": 1.5,
        }
        rows = [
            dict(base, asset="EURUSD", market_class="OTC"),
            dict(base, asset="EURUSD", market_class="REGULAR"),
        ]
        report = build_report(rows, [])
        self.assertEqual(len(report["partitions"]), 2)
        self.assertEqual(
            {p["market_class"] for p in report["partitions"]},
            {"OTC", "REGULAR"},
        )

    def test_run_audit_writes_json_and_expiry_csv(self):
        with tempfile.TemporaryDirectory() as temp:
            source = os.path.join(temp, "candles.csv")
            output = os.path.join(temp, "out", "report.json")
            expiry = os.path.join(temp, "out", "expiry.csv")
            with open(source, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow([
                    "timestamp_utc", "asset", "market_class",
                    "candle_interval_seconds", "open", "high", "low", "close",
                ])
                for i in range(4):
                    writer.writerow([
                        1700000000 + i * 60, "EURUSD", "OTC", 60,
                        1, 2, 0.5, 1.5,
                    ])
            report = run_audit(source, output, 2, expiry)
            self.assertEqual(report["input_rows_accepted"], 4)
            self.assertTrue(os.path.isfile(output))
            self.assertTrue(os.path.isfile(expiry))
            with open(output, encoding="utf-8") as handle:
                loaded = json.load(handle)
            self.assertEqual(loaded["scope"], "IQ_OPTION_BINARY_RESEARCH_ONLY")


if __name__ == "__main__":
    unittest.main()
