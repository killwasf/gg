# -*- coding: utf-8 -*-
"""Unit tests for RZ-TRADER IQ v0.3; run: python -m unittest -v"""
import unittest
import numpy as np
import pandas as pd
import RZ_TRADER_IQ_v03 as rz


def candles_from_times(times):
    n = len(times)
    close = 1.10 + np.arange(n) * 0.00001
    return pd.DataFrame({
        "timestamp": pd.to_datetime(times, unit="s", utc=True),
        "open": close - 0.000002,
        "high": close + 0.00001,
        "low": close - 0.00001,
        "close": close,
        "volume": np.ones(n)
    })


class DataIntegrityTests(unittest.TestCase):
    def test_unix_epoch_seconds_are_parsed_as_seconds(self):
        # Regression: numeric Unix seconds must not be interpreted as nanoseconds.
        epoch = 1795717440
        d = pd.DataFrame({
            "timestamp": [epoch, epoch + 60, epoch + 120, epoch + 180],
            "open": [1.1, 1.101, 1.102, 1.103],
            "high": [1.101, 1.102, 1.103, 1.104],
            "low": [1.099, 1.100, 1.101, 1.102],
            "close": [1.1005, 1.1015, 1.1025, 1.1035]
        })
        clean = rz.validate_candles(d, 60)
        self.assertEqual(clean["timestamp"].iloc[0], pd.Timestamp(epoch, unit="s", tz="UTC"))
        self.assertEqual(clean["segment_id"].nunique(), 1)
        labels = rz.make_execution_labels(d, 60, 60)
        self.assertEqual(len(labels), 3)

    def test_duplicate_timestamps_rejected(self):
        d = candles_from_times([0, 60, 60, 180])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            rz.validate_candles(d, 60)

    def test_gap_splits_segments_and_resets_warmup(self):
        times = list(range(0, 60*90, 60)) + list(range(60*200, 60*290, 60))
        d = candles_from_times(times)
        clean = rz.validate_candles(d, 60)
        self.assertEqual(clean["segment_id"].nunique(), 2)
        feat = rz.build_features(d, 60, window=64)
        second_start = 90
        self.assertTrue(feat.loc[second_start:second_start+9, "ret_10"].isna().all())
        self.assertTrue(feat.loc[second_start:second_start+63, "zeta_energy"].isna().all())

    def test_label_does_not_cross_gap(self):
        # Missing candle at t=120; a one-minute label from t=60 must be omitted.
        d = candles_from_times([0, 60, 180, 240, 300])
        labels = rz.make_execution_labels(d, 60, 60)
        source_rows = set(labels["source_index"].tolist())
        self.assertNotIn(1, source_rows)

    def test_entry_and_expiry_proxy_timestamps(self):
        d = candles_from_times(list(range(0, 600, 60)))
        labels = rz.make_execution_labels(d, 60, 120)
        row = labels[labels["source_index"] == 0].iloc[0]
        self.assertEqual(row["entry_timestamp"], d.loc[1, "timestamp"])
        self.assertEqual(row["expiry_timestamp"], d.loc[2, "timestamp"] + pd.Timedelta(seconds=60))

    def test_invalid_ohlc_rejected(self):
        d = candles_from_times([0, 60, 120])
        d.loc[1, "high"] = 0.5
        with self.assertRaisesRegex(ValueError, "OHLC"):
            rz.validate_candles(d, 60)


    def test_empty_label_result_keeps_expected_columns(self):
        # An isolated candle cannot form an entry/expiry pair, but the schema
        # remains stable so callers can inspect len(labels) safely.
        d = candles_from_times([0])
        labels = rz.make_execution_labels(d, 60, 60)
        self.assertEqual(len(labels), 0)
        self.assertIn("source_index", labels.columns)
        self.assertIn("label_up", labels.columns)

    def test_iso_timestamp_strings_are_supported(self):
        d = candles_from_times([0, 60, 120, 180])
        d["timestamp"] = d["timestamp"].astype(str)
        clean = rz.validate_candles(d, 60)
        self.assertEqual(len(clean), 4)
        self.assertEqual(clean["segment_id"].nunique(), 1)



if __name__ == "__main__":
    unittest.main()
