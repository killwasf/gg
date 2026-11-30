# RZ-TRADER IQ

**Research branch:** `v0.3-research-fixes`  
**Python:** 3.8+  
**Status:** offline research and paper evaluation only. No order execution.

RZ-TRADER tests whether experimental features derived from Riemann-zeta zero ordinates add out-of-sample information beyond ordinary price/volatility features. The Riemann Hypothesis is not a market theory; no market relationship is implied by the mathematics.

## Files

- `RZ_TRADER_IQ.py`: original v0.2 prototype, retained for reproducibility.
- `RZ_TRADER_IQ_v03.py`: stricter data validation, contiguous-segment features, execution-time proxy labels, purged walk-forward and A/B/C ablation.
- `test_RZ_TRADER_IQ_v03.py`: unit tests for gaps, labels, timestamps and OHLC.
- `RZ_TRADER_SCIENTIFIC_PAPER.md`: research protocol and limitations.
- `RZ_TRADER_Colab.ipynb`: original v0.2 notebook; use the v0.3 commands below for the new validator.

## Install

```bash
python -m pip install numpy pandas scikit-learn
```

## Run on existing candle CSV

CSV must contain `timestamp,open,high,low,close`; timestamp may be Unix seconds or a parseable datetime.

```bash
python RZ_TRADER_IQ_v03.py --candles rz_iq_candles.csv --interval 60 --expiry 60
python -m unittest -v test_RZ_TRADER_IQ_v03.py
```

Outputs:
- `rz_iq_v03_predictions.csv`
- `rz_iq_v03_report.json`

## A/B/C experiment

- **A:** traditional market features.
- **B:** A + fixed zeta-zero-inspired projections.
- **C:** A + fixed-seed random-frequency projections.

All variants share the same samples and chronological folds. Frequencies are fixed before evaluation. Probabilities are not calibrated in v0.3; do not interpret the EV filter or a high model score as a validated edge.

## Important data and execution assumptions

Features restart after any non-exact candle interval. Labels are retained only when entry and expiry timestamps exist exactly and remain in the same uninterrupted segment. Entry uses next-candle OPEN and expiry uses the close of the candle ending at the requested expiry time. These are OHLC proxies, not actual binary-contract quotes. Real contract research requires tick/quote timestamps, actual expiry settlement, payout at entry, ties/refunds, latency and rejected-order records.

The walk-forward splitter purges training observations whose label end is not strictly earlier than the test decision time minus the configured purge duration. It is a conservative timestamp-based exclusion, not a claim that all market dependence has disappeared.

## Safety

- The v0.3 validator reads local CSV files only.
- No login, password, API session or trading endpoint is used.
- No orders are submitted.
- Do not use REAL funds based on these exploratory results.
