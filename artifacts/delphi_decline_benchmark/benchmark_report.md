# FluSight benchmark report

- Run mode: **full**
- Created (UTC): 2026-12-18T11:24:42.662586+00:00
- Primary model: `epimech_fm`
- Quantiles: 23 (0.010 through 0.990)

## Data provenance

- NPZ: `D:\biological\传染病模型\artifacts\delphi_flu_decline_data.npz`
- NPZ SHA-256: `61f04205060d40bd63abf5186aa5e372a0c6b0bf8325c393fe041fe6e0ae2d46`
- DOI: not supplied
- License: Public API; subject to CDC/HHS and Delphi terms
- Target unit: hospitalizations_per_100000_per_week
- Official baseline directory: `D:\biological\传染病模型\data\raw\flusight\extracted\cdcepi-Flusight-forecast-data-c42804d\data-forecasts\Flusight-baseline`
- Official baseline manifest SHA-256: `0c770b6dab5de802e4982edd60bd58254e3f940290ad8caa38488fa573b5795f`

## Leakage-controlled protocol

1. Fit history/target normalization on `train` only; reuse it unchanged for every other split.
2. Run masked reconstruction pretraining on deterministic FluSight-shaped synthetic data.
3. Fine-tune on `train`; select the checkpoint and stopping epoch on `validation` only.
4. Fit split-conformal CQR corrections on `calibration`, grouped by horizon and symmetric quantile pair.
5. Freeze both pretrained and no-pretrain models, then score `test` once. No test-driven tuning is performed.

| Split | Windows | Cells | Forecast-date range | Target-end range |
|---|---:|---:|---|---|
| train | 64 | 13568 | 2021-10-04 to 2022-12-19 | 2021-10-09 to 2023-01-14 |
| validation | 14 | 2968 | 2023-02-13 to 2023-05-15 | 2023-02-18 to 2023-06-10 |
| calibration | 6 | 1272 | 2024-01-01 to 2024-02-05 | 2024-01-06 to 2024-03-02 |
| test | 8 | 1696 | 2024-02-12 to 2024-04-01 | 2024-02-17 to 2024-04-27 |

## Model and reproducibility

- Seed: `42`
- Synthetic seed: `42`
- Device: `cuda`
- Ensemble enabled: `False`
- Validation-selected model weights: `{}`
- Scoring backend: `epifoundation.evaluation.scoring` (60 external calls)
- Model configuration:

```json
{
  "input_dim": 5,
  "static_dim": 14,
  "n_controls": 1,
  "horizon": 4,
  "d_model": 64,
  "n_heads": 4,
  "n_layers": 2,
  "patch_len": 4,
  "dropout": 0.1,
  "quantiles": [
    0.01,
    0.025,
    0.05,
    0.1,
    0.15,
    0.2,
    0.25,
    0.3,
    0.35,
    0.4,
    0.45,
    0.5,
    0.55,
    0.6,
    0.65,
    0.7,
    0.75,
    0.8,
    0.85,
    0.9,
    0.95,
    0.975,
    0.99
  ],
  "residual_scale": 0.35,
  "anchor_to_persistence": false,
  "anchor_weight": 0.0
}
```

## Test metrics

| Model | WIS | Relative WIS vs official | Coverage 50% | Coverage 90% | Coverage 95% | MAE |
|---|---:|---:|---:|---:|---:|---:|
| epimech_fm | 121.4338 | n/a | 0.8196 | 0.9764 | 0.9906 | 107.0778 |
| epimech_fm_no_pretrain | 121.5667 | 1.0011 | 0.8190 | 0.9764 | 0.9906 | 101.7497 |
| persistence | 65.4752 | n/a | 0.0189 | 0.0189 | 0.0189 | 65.4752 |
| seasonal_naive | 97.5584 | n/a | 0.0189 | 0.0189 | 0.0189 | 97.5584 |

Official baseline alignment uses **0** common test origin/location/horizon cells. Relative WIS is the model WIS divided by official-baseline WIS on exactly those cells; values below 1 are better.

## Baselines and ablation

- Persistence repeats the latest observed weekly hospitalization count.
- Seasonal naive uses the corresponding week from the 52-week history.
- The official `Flusight-baseline` distribution is read from CSV and aligned on common test keys.
- `epimech_fm_no_pretrain` uses the same initial weights, normalizer, fine-tuning budget, validation early stopping, and calibration protocol without synthetic pretraining.

## Calibration

- Method: `split_conformal_cqr`
- Grouping: horizon, quantile_pair
- Calibration windows: 6
- Quantile-pair corrections: 44

## Artifacts

- `predictions.csv`: primary model in official FluSight long format (23 quantile rows per cell).
- `predictions_no_pretrain.csv`: no-pretrain ablation in the same format.
- `metrics.json`: overall, horizon-grouped, aligned-baseline, and provenance metrics.
- `forecast.png`: location-mean test forecast for the earliest test origin.
- `checkpoints/`: pretraining, primary, and ablation checkpoints with scaler and calibration state.

## Limitations

This benchmark is a research forecasting evaluation, not clinical guidance. Final revised truth is not a complete as-of archive; the data adapter's reporting-delay and embargo choices remain relevant. A smoke run uses a capped synthetic fixture and must not be interpreted as real-world FluSight performance.
