# FluSight benchmark report

- Run mode: **full**
- Created (UTC): 2026-12-18T06:13:54.621720+00:00
- Primary model: `epimech_fm`
- Quantiles: 23 (0.010 through 0.990)

## Data provenance

- NPZ: `D:\biological\传染病模型\artifacts\flusight_data.npz`
- NPZ SHA-256: `a7fa9ec06b417cdb3d6c9ff54ad3b8f24206890e60a822bc72e244c047dc35e0`
- DOI: 10.5281/zenodo.12686773
- License: CC BY 4.0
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
| train | 24 | 5088 | 2022-01-10 to 2022-06-20 | 2022-01-15 to 2022-07-16 |
| validation | 12 | 2544 | 2022-10-17 to 2023-01-02 | 2022-10-22 to 2023-01-28 |
| calibration | 5 | 1060 | 2023-01-09 to 2023-02-06 | 2023-01-14 to 2023-03-04 |
| test | 14 | 2968 | 2023-02-13 to 2023-05-15 | 2023-02-18 to 2023-06-10 |

## Model and reproducibility

- Seed: `42`
- Synthetic seed: `42`
- Device: `cuda`
- Scoring backend: `epifoundation.evaluation.scoring` (66 external calls)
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
| epimech_fm | 38.7220 | 1.2350 | 0.2537 | 0.8531 | 0.9545 | 36.2166 |
| epimech_fm_no_pretrain | 37.5242 | 0.9691 | 0.2716 | 0.8575 | 0.9586 | 33.8928 |
| persistence | 8.7305 | n/a | 0.0000 | 0.0000 | 0.0000 | 8.7305 |
| seasonal_naive | 37.6769 | n/a | 0.0000 | 0.0000 | 0.0000 | 37.6769 |
| flusight_baseline | 31.3536 | n/a | 0.8902 | 0.9987 | 1.0000 | 7.3807 |

Official baseline alignment uses **2968** common test origin/location/horizon cells. Relative WIS is the model WIS divided by official-baseline WIS on exactly those cells; values below 1 are better.

## Baselines and ablation

- Persistence repeats the latest observed weekly hospitalization count.
- Seasonal naive uses the corresponding week from the 52-week history.
- The official `Flusight-baseline` distribution is read from CSV and aligned on common test keys.
- `epimech_fm_no_pretrain` uses the same initial weights, normalizer, fine-tuning budget, validation early stopping, and calibration protocol without synthetic pretraining.

## Calibration

- Method: `split_conformal_cqr`
- Grouping: horizon, quantile_pair
- Calibration windows: 5
- Quantile-pair corrections: 44

## Artifacts

- `predictions.csv`: primary model in official FluSight long format (23 quantile rows per cell).
- `predictions_no_pretrain.csv`: no-pretrain ablation in the same format.
- `metrics.json`: overall, horizon-grouped, aligned-baseline, and provenance metrics.
- `forecast.png`: location-mean test forecast for the earliest test origin.
- `checkpoints/`: pretraining, primary, and ablation checkpoints with scaler and calibration state.

## Limitations

This benchmark is a research forecasting evaluation, not clinical guidance. Final revised truth is not a complete as-of archive; the data adapter's reporting-delay and embargo choices remain relevant. A smoke run uses a capped synthetic fixture and must not be interpreted as real-world FluSight performance.
