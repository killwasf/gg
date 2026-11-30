# RZ-TRADER IQ v0.4 — File Architecture

هذا الهيكل مقترح للتنفيذ على الفرع `v0.4-iq-binary`. لا يُنشأ محرك تداول حي؛ جميع الوحدات بحثية/قراءة فقط.

```text
RZ_TRADER_IQ_v04.py                 # CLI entry point / experiment orchestration
requirements-v04.txt                # Python 3.8-compatible pinned dependency ranges
README_v04.md                       # Arabic setup, data requirements, commands, limitations
RZ_TRADER_V04_RESEARCH_DESIGN.md    # scientific protocol (root or docs copy)
docs/
  V04_FILE_ARCHITECTURE.md          # this file
  V04_DATA_DICTIONARY.md            # field definitions, units, timestamps, provenance
  V04_EXPERIMENT_REGISTRY.md        # preregistered hypotheses, variants, seeds, test lock
rz_trader_v04/
  __init__.py
  config.py                         # immutable experiment configuration and validation
  data/
    __init__.py
    schema.py                       # canonical candle/contract schemas
    ingest_csv.py                   # offline CSV import
    iqoption_readonly.py            # optional read-only adapter; no order methods
    quality.py                      # timestamp/OHLC/gap/coverage checks
    partition.py                    # OTC/Regular × asset × interval partitions
    expiry_discovery.py             # discover data-supported candidate horizons
  labels/
    __init__.py
    direction.py                    # contract outcome or clearly tagged price proxy
    regime.py                       # future regime targets; no future inputs
  features/
    __init__.py
    traditional.py                  # returns, volatility, momentum, candle geometry
    zeta_function.py                # Z1: zeta values/kernels on locked tau grids
    zeta_zeros.py                   # Z2: zero-ordinate frequency projections
    zero_spacing.py                 # Z3: unfolded spacing statistics/kernels
    spectral.py                     # FFT and spectral baselines
    random_controls.py              # matched random-frequency ensemble
    regime_state.py                 # current-state features, past-only
  validation/
    __init__.py
    splits.py                       # chronological walk-forward, purge and embargo
    leakage.py                      # feature/label timestamp assertions
    calibration.py                  # temporal Platt/isotonic calibration
  models/
    __init__.py
    direction.py                    # direction estimators
    regime.py                       # multiclass regime estimators
    combined.py                     # regime-to-direction experiment
  evaluation/
    __init__.py
    direction_metrics.py
    regime_metrics.py
    paired_tests.py
    block_bootstrap.py
    multiple_testing.py
    baselines.py
  reporting/
    __init__.py
    manifest.py                     # code/data/config hashes and seeds
    report.py                       # JSON + Markdown report generation
tests/
  test_data_schema.py
  test_timestamp_and_gaps.py
  test_expiry_discovery.py
  test_tie_handling.py
  test_no_lookahead.py
  test_zeta_function_features.py
  test_zero_frequency_bounds.py
  test_spacing_features.py
  test_random_control_matching.py
  test_regime_labels.py
  test_walk_forward_purge.py
  test_calibration_isolation.py
  test_paired_statistics.py
  test_reproducibility.py
configs/
  research_defaults.yaml
  preregistered_experiment.yaml
data/
  raw/                              # ignored by git; user-supplied data
  processed/                        # ignored by git
artifacts/
  <run_id>/
    manifest.json
    coverage_report.json
    expiry_candidates.csv
    direction_predictions.csv
    regime_predictions.csv
    direction_metrics.json
    regime_metrics.json
    paired_tests.json
    report.md
```

## Module boundaries

- `iqoption_readonly.py` may collect market/candle/quote data only if the user explicitly configures it. It must not expose order placement, balance mutation, or live execution.
- `expiry_discovery.py` enumerates horizons from timestamps/quotes and sample counts, not from model scores.
- `zeta_function.py`, `zeta_zeros.py`, and `zero_spacing.py` remain separate so each mathematical hypothesis is independently testable.
- `random_controls.py` creates a reproducible ensemble matched to the exact numerical frequency domain and count used by the zeta branch.
- `labels/regime.py` may inspect future bars only to construct the training target. No future-derived field may enter feature tables.
- `validation/splits.py` owns time splits and purging. All models receive identical fold definitions.
- `evaluation/` owns inference; model training code must not decide statistical significance.
- `manifest.py` stores immutable data/code/config hashes, package versions, seeds, partition metadata, and evaluation timestamps.

## Output naming

Every report and artifact must include:
`market_class / asset / candle_interval / expiry_seconds / run_id`.

OTC and REGULAR must never be combined into one aggregate score. Aggregate summaries may be displayed side by side only after per-partition evaluation.

## Git hygiene

- `data/raw/`, `data/processed/`, `artifacts/`, credentials and session files are git-ignored.
- Never overwrite the historical v0.2/v0.3 reports.
- All v0.4 changes are made on `v0.4-iq-binary`; do not push commits to `main`.
