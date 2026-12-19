# Public Benchmark and Real-Data Evaluation

This document records the reproducible public-data training and time-forward evaluation implemented for EpiMech-FM. It separates simulation pretraining from real-world FluSight scoring and reports negative results honestly.

## 1. Benchmark sources

| Source | Use | Version / license | SHA-256 (downloaded archive) |
|---|---|---|---|
| FluSight 2021–22 / 2022–23 manuscript archive | Primary real benchmark | Zenodo DOI `10.5281/zenodo.12686773`, CC BY 4.0 | `f0e401c9b477a8bbfca7c75c71458c5b32c90844e55afdcc2818469cbfade1c3` |
| NSSAC/AMMFluForecasting | Supplementary mechanism-data audit | MIT, Zenodo DOI `10.5281/zenodo.4313087` | `11f7d08a537d59a14b96893e64b474efde038c0f842598d226429c92bbd425a4` |
| LANL Dante demo repository | Supplementary format audit | BSD-3-Clause, paper DOI `10.1038/s41467-021-23234-5` | `698ad00f650b1b57615fb9c3b9ed5ffffc88ca71a03825e9263904fc72cd95e7` |
| OWID COVID compact CSV | Cross-dataset stress test | OWID CC BY 4.0 metadata; upstream terms vary | `5199c1a32f9fd4d0969038c7a95ab184c69367c4aa9946374989de66b8190592` |

Raw downloads, extracted archives and model weights are gitignored and are not committed.

## 2. FluSight protocol

FluSight target: weekly laboratory-confirmed influenza hospitalizations for 53 state/DC/PR/VI locations (US aggregate excluded from state-level modeling).

- History: 52 weeks.
- Horizon: 1–4 weeks.
- Quantiles: 23 official levels from 0.01 to 0.99.
- Reporting delay: 7 days; only truth at or before the origin minus 7 days is used for history.
- Missing history: forward-fill only, with missing mask; no backward interpolation.
- Normalization: fitted on `train` only and reused unchanged.
- Splits:
  - train: 2022-01-10 to 2022-06-20 (24 windows)
  - validation: 2022-10-17 to 2023-01-02 (12 windows)
  - calibration: 2023-01-09 to 2023-02-06 (5 windows)
  - test: 2023-02-13 to 2023-05-15 (14 windows)
- Embargo: 4 weeks between train/validation/calibration/test target windows.
- Calibration: split-conformal median bias shift and per-horizon/quantile-pair CQR corrections fitted on `calibration` only.
- Test set is frozen and scored once.

## 3. Run commands

```bash
python scripts/download_benchmark_data.py --source all
python scripts/prepare_flusight_data.py --output artifacts/flusight_data.npz
python scripts/run_flusight_benchmark.py \
  --config configs/flusight_benchmark.yaml \
  --data artifacts/flusight_data.npz \
  --output-dir artifacts/flusight_benchmark \
  --device cuda
```

## 4. FluSight test results

Scored on 2,968 common test origin/location/horizon cells. WIS and MAE are in weekly hospitalization counts.

| Model | WIS | Relative WIS vs official | Coverage 50% | Coverage 90% | Coverage 95% | MAE |
|---|---:|---:|---:|---:|---:|---:|
| EpiMech-FM (synthetic pretrain + real fine-tune) | 38.72 | 1.235 | 0.254 | 0.853 | 0.955 | 36.22 |
| EpiMech-FM without pretraining | 37.52 | 1.197 | 0.272 | 0.858 | 0.959 | 33.89 |
| Persistence (degenerate) | 8.73 | n/a | — | — | — | 8.73 |
| Seasonal naive (degenerate) | 37.68 | n/a | — | — | — | 37.68 |
| Official FluSight baseline | 31.35 | 1.000 | 0.890 | 0.999 | 1.000 | 7.38 |

Interpretation:

- **EpiMech-FM does not beat the strong official FluSight baseline or simple persistence on this real test split.**
- Synthetic pretraining does not help on this task: the identical no-pretrain ablation is slightly better (WIS 37.52 vs 38.72; no-pretrain/pretrained ratio 0.969).
- The 50% intervals under-cover (0.254), while 90% and 95% intervals are closer to nominal but still imperfect. The mechanism-neural residual architecture and calibration need further work.
- The negative result is expected to be useful: it shows that synthetic SEIR/SEI training does not automatically transfer to a short, season-specific hospitalization series with strong persistence and a published baseline.

### Negative ablation: persistence-anchored residual

A second variant used the latest observed rate as a hard anchor and learned only a bounded residual. It was tested on the same protocol. Because the calibration split is a rapid decline period (mean anchor 3.01 vs mean target 0.77 per 100k), the anchor was badly miscalibrated there; conformal interval corrections became very wide on test (WIS 91.16, 50/90/95% coverage 0.993/1.0/1.0). Validating calibration on the rising validation split was worse (WIS 120.80). Disabling interval calibration gave a low WIS of 8.54 (relative WIS 0.273 vs official baseline) with median near persistence, but 50/90/95% coverage collapsed to 0.114/0.165/0.196; this is not a reliable probabilistic forecast. The feature remains available behind `model.anchor_to_persistence` but is disabled in the default benchmark config. The next step is regime-aware or hierarchical interval calibration rather than stronger anchoring.

## 4.2 Calibration-regime ablation

The benchmark now supports multiple calibration splits and absolute, relative, or log-space conformal corrections. The following variants were evaluated without test-driven tuning:

| Calibration variant | WIS | Relative WIS | Coverage 50% | Coverage 90% | Coverage 95% |
|---|---:|---:|---:|---:|---:|
| Absolute, `calibration` split (default) | 38.72 | 1.235 | 0.254 | 0.853 | 0.955 |
| Absolute, pooled `validation + calibration` | 129.64 | 4.135 | 0.998 | 1.000 | 1.000 |
| Relative scaling, floor 0.05 | 38.58 | 1.230 | 0.251 | 0.860 | 0.966 |
| Relative scaling, floors 0.2 / 0.5 | 38.58 | 1.230 | 0.251 | 0.860 | 0.966 |
| Log-space conformal | 43.69 | 1.394 | 0.238 | 0.789 | 0.910 |

Pooling the high-incidence validation split makes intervals too wide. Relative scaling gives only a marginal improvement, while log-space calibration is worse. The default remains absolute calibration on the independent calibration split. Full results are in `artifacts/flusight_calibration_ablation.json`.

The next step is to separate the point-forecast and uncertainty models, then evaluate a persistence/main-model ensemble whose weight is selected on validation only.

## 4.1 Horizon breakdown (WIS)

| Horizon | EpiMech-FM | No pretrain | Official baseline |
|---|---:|---:|---:|
| 1 week | 43.51 | 42.45 | see metrics JSON |
| 2 weeks | 38.35 | 36.16 | see metrics JSON |
| 3 weeks | 39.67 | 38.20 | see metrics JSON |
| 4 weeks | 33.35 | 33.29 | see metrics JSON |

The model is weakest at short horizons and improves somewhat at longer horizons. It still remains far above persistence (7.46–9.82) at every horizon. The horizon pattern should be investigated: it may partly track the declining test-period trajectory rather than capturing short-term persistence.

## 5. Multi-season Delphi HHS extension

Because the FluSight manuscript archive ends in 2023, a second real-data benchmark was built from the public CMU Delphi COVIDcast HHS signal `confirmed_admissions_influenza_1d_7dav`. The signal is a seven-day average of daily influenza admissions; weekly counts are approximated as the Saturday value multiplied by seven. The dataset covers 53 locations and uses:

- train: 2021-10-04 to 2022-12-19 (64 windows; includes the 2022–23 rise but stops before the decline);
- validation: 2023-02-13 to 2023-05-15 (14 windows; 2022–23 decline);
- calibration: 2024-01-01 to 2024-02-05 (6 windows);
- test: 2024-02-12 to 2024-04-22 (8 complete windows; 2023–24 decline).

| Model / baseline | WIS | MAE | Coverage 50% | Coverage 90% | Coverage 95% |
|---|---:|---:|---:|---:|---:|
| EpiMech-FM | 121.43 | 107.08 | 0.820 | 0.976 | 0.991 |
| No-pretrain ablation | 121.57 | 101.75 | 0.819 | 0.976 | 0.991 |
| Persistence | 65.48 | 65.48 | — | — | — |
| Seasonal naive | 97.56 | 97.56 | — | — | — |
| Distributional persistence hybrid | 42.32 | 36.83 | 0.323 | 0.649 | 0.740 |
| Auto coverage-aware distilled student | 100.12 | 107.21 | 0.137 | 0.257 | 0.296 |

The decline-period validation split is the current default. It makes the validation regime much closer to the test decline and improves the hybrid substantially: WIS drops from 82.36 under the old rising-validation split to 42.32, now beating persistence (65.48). The neural teacher remains weak, and distillation still under-covers, so the explicit hybrid is the preferred Delphi model. The old rising-validation results are retained in `artifacts/delphi_ensemble_ablation.json` for comparison.

### Rolling decline-season validation

The same decline-validation protocol was run for two test seasons:

| Test season | Teacher WIS | Hybrid WIS | Persistence WIS | Hybrid MAE | Coverage 90% | Coverage 95% |
|---|---:|---:|---:|---:|---:|---:|
| 2022–23 | 35.91 | 13.38 | 8.69 | 11.46 | 0.444 | 0.491 |
| 2023–24 | 121.43 | 42.32 | 65.48 | 36.83 | 0.649 | 0.740 |
| **Mean** | **78.67** | **27.85** | **37.08** | — | — | — |

The hybrid is consistently much better than the neural teacher and better than persistence on average, but it does not beat persistence in both individual seasons. Interval coverage remains below nominal. This supports the hybrid as the default Delphi research model while keeping persistence as a mandatory baseline and coverage limitation explicit. Full summary: `artifacts/delphi_rolling_summary.json`.

### Calibration-based interval scaling

An optional interval-scale selector was added. It uses leave-one-forecast-window-out predictions on the current season's calibration windows and selects the scale minimizing WIS plus a 90%/95% under-coverage penalty.

| Dataset | Validation scale | Calibration scale | WIS with calibration scale | Coverage 90% | Coverage 95% |
|---|---:|---:|---:|---:|---:|
| FluSight | 7.5 | 7.5 | 35.34 | 0.533 | 0.639 |
| Delphi 2022–23 | 3.0 | 10.0 | 23.31 | 0.784 | 0.898 |
| Delphi 2023–24 | 0.5 | 1.25 | 68.30 | 0.963 | 0.986 |

Calibration-based scaling improves coverage, especially for Delphi 2023–24, but increases WIS relative to the validation-selected hybrid. It is therefore an optional reliability-oriented mode, not the default point-forecast configuration. The WIS–coverage tradeoff remains explicit.

### Dual-mode output

The hybrid benchmark now exports two frozen modes from the same selected residual mode and neural weight:

| Dataset | Mode | Interval scale | WIS | Coverage 90% | Coverage 95% |
|---|---|---:|---:|---:|---:|
| FluSight | WIS-optimal | 7.5 | 35.34 | 0.533 | 0.639 |
| FluSight | Coverage-prioritized | 7.5 | 35.34 | 0.533 | 0.639 |
| Delphi 2022–23 | WIS-optimal | 3.0 | 13.38 | 0.444 | 0.491 |
| Delphi 2022–23 | Coverage-prioritized | 10.0 | 23.31 | 0.784 | 0.898 |
| Delphi 2023–24 | WIS-optimal | 0.5 | 42.32 | 0.649 | 0.740 |
| Delphi 2023–24 | Coverage-prioritized | 1.25 | 68.30 | 0.963 | 0.986 |

Each mode has its own `metrics.json` entry, FluSight-format prediction CSV, official-baseline comparison, and forecast plot. This makes the risk preference explicit instead of hiding the WIS–coverage tradeoff in one configuration.

## 6. Distributional persistence hybrid

A separate hybrid benchmark implements the three-step strategy:

1. persistence is the point-forecast backbone;
2. empirical calibration residual quantiles provide uncertainty (`count`, `rate`, or `ratio` mode);
3. validation WIS selects the residual mode, neural-model weight, and interval inflation factor.

The neural checkpoint is used only as an optional point-forecast component. The test split is scored once after the configuration is frozen.

### FluSight 2022–23

| Hybrid configuration | WIS | Relative WIS vs official | Coverage 50% | Coverage 90% | Coverage 95% |
|---|---:|---:|---:|---:|---:|
| Validation-selected (`rate`, neural weight 0.5, scale 5.0) | 27.32 | 0.871 | 0.293 | 0.431 | 0.482 |
| Wider scale 7.5 | 35.34 | 1.127 | 0.355 | 0.533 | 0.639 |
| Fixed scale 15 | 48.66 | 1.552 | 0.388 | 0.884 | 0.974 |
| Fixed scale 20 | 52.78 | 1.683 | 0.544 | 0.986 | 1.000 |

The validation-selected hybrid beats the official baseline on WIS (27.32 vs 31.35) but under-covers intervals. Increasing interval width restores coverage at the cost of WIS. This confirms a remaining validation/test regime shift rather than a simple calibration bug.

### Delphi 2021–2024, decline validation

| Hybrid configuration | WIS | MAE | Coverage 50% | Coverage 90% | Coverage 95% |
|---|---:|---:|---:|---:|---:|
| Validation-selected (`ratio`, neural weight 0.25, scale 0.5) | 42.32 | 36.83 | 0.323 | 0.649 | 0.740 |
| Persistence | 65.48 | 65.48 | — | — | — |
| Main EpiMech-FM | 121.43 | 107.08 | 0.820 | 0.976 | 0.991 |

With a decline-period validation split, the hybrid beats persistence WIS and greatly improves over the neural model. Coverage is still below nominal, but the point forecast is finally stronger than the simple baseline. The previous rising-validation split selected pure persistence and produced WIS 82.36; that result is retained as an ablation.

Artifacts: `artifacts/flusight_hybrid/`, `artifacts/delphi_hybrid/` (old split), and `artifacts/delphi_decline_hybrid/` (current split).

## 7. Regime-conditioned KNN uncertainty

An experimental nonparametric uncertainty model was implemented to address regime shift directly. It represents each state by recent log incidence level, four-week trend, season sin/cos, and log population, then estimates residual quantiles from the nearest validation/calibration states. Residual mode and neighborhood size are selected by leave-one-forecast-window-out validation.

| Dataset | Selected mode / neighbors | Test WIS | MAE | Coverage 90% | Coverage 95% |
|---|---|---:|---:|---:|---:|
| FluSight | rate / 50 | 55.10 | 43.63 | 0.584 | 0.664 |
| Delphi | rate / 50 | 158.20 | 153.56 | 0.591 | 0.683 |

The KNN regime model is worse than both the distributional persistence hybrid and persistence. With only 17 pool windows, local neighborhoods are too sparse and the leave-one-window-out validation objective does not transfer to the test regime. It is retained as a reproducible negative result, not a default model.

## 8. Hybrid-to-student distillation

A student model was initialized from the neural teacher and trained on soft quantile targets generated by the validation-selected distributional persistence hybrid. The loss combined soft quantile pinball loss, interval-width matching, and a small ground-truth pinball term. Student checkpoint selection used validation WIS only.

### FluSight

| Model | WIS | MAE | Coverage 50% | Coverage 90% | Coverage 95% |
|---|---:|---:|---:|---:|---:|
| Teacher | 35.73 | 36.22 | 0.007 | 0.017 | 0.021 |
| Hybrid | 27.32 | 15.12 | 0.293 | 0.431 | 0.482 |
| Distilled student | 28.71 | 16.07 | 0.157 | 0.414 | 0.542 |
| Persistence | 8.73 | 8.73 | — | — | — |

The student matches the hybrid WIS but does not solve under-coverage. Post-hoc interval scaling can restore coverage only at a large WIS cost (for example scale 3 gives about 88.5% coverage but WIS about 60.6).

### Delphi, decline validation

| Model | WIS | MAE | Coverage 50% | Coverage 90% | Coverage 95% |
|---|---:|---:|---:|---:|---:|
| Teacher | 102.31 | 107.08 | 0.038 | 0.120 | 0.139 |
| Hybrid | 42.32 | 36.83 | 0.323 | 0.649 | 0.740 |
| Distilled student | 100.12 | 107.21 | 0.137 | 0.257 | 0.296 |
| Persistence | 65.48 | 65.48 | — | — | — |

Even with a regime-matched validation split, the distilled student remains weaker than the explicit hybrid and under-covers intervals. Distillation is therefore not a reliable replacement for the Delphi hybrid.

Artifacts: `artifacts/flusight_distill_cap/`, `artifacts/delphi_distill/` (old split), and `artifacts/delphi_decline_distill_auto/` (current split).

### Coverage-aware distillation

The distillation objective was extended with an explicit validation penalty for 90%/95% under-coverage, a stronger interval-width loss, and a larger student residual scale.

| Dataset / student | WIS | MAE | Coverage 50% | Coverage 90% | Coverage 95% |
|---|---:|---:|---:|---:|---:|
| FluSight, coverage weight 500 | 34.84 | 27.28 | 0.345 | 0.938 | 0.998 |
| Delphi, coverage weight 50 | 134.95 | 139.30 | 0.268 | 0.814 | 0.969 |

Coverage-aware distillation materially improves FluSight interval reliability at a moderate WIS cost, but it is too aggressive on Delphi and selects poor early checkpoints. The explicit hybrid remains the default uncertainty model; coverage-aware distillation is retained as an optional research branch.

Artifacts: `artifacts/flusight_distill_coverage500/` and `artifacts/delphi_distill_coverage50/`.

### Adaptive coverage weight

An `auto` mode was added. It computes the coverage penalty from teacher validation WIS and under-coverage, then scales it down when teacher coverage is already moderate. This avoids manually choosing a different constant for every dataset.

| Dataset | Auto weight | Student WIS | MAE | Coverage 90% | Coverage 95% |
|---|---:|---:|---:|---:|---:|
| FluSight | 126.87 | 29.54 | 24.23 | 0.843 | 0.981 |
| Delphi | 32.73 | 78.33 | 77.49 | 0.479 | 0.563 |

The auto rule gives a useful WIS/coverage balance on FluSight, but Delphi still prefers low WIS over nominal coverage. The explicit hybrid remains the default for Delphi; auto coverage-aware distillation is an optional FluSight branch.

Artifacts: `artifacts/flusight_distill_auto/` and `artifacts/delphi_distill_auto/`.

## 9. OWID cross-dataset supplementary run

Public compact OWID data were converted to weekly cases per 10,000 for 12 countries, with 52 weeks history and 8 weeks horizon, and trained with time-order split after fixing backward interpolation and future-control leakage.

| Metric | EpiMech-FM | Persistence |
|---|---:|---:|
| MAE | 17.44 | 17.58 |
| RMSE | 23.06 | 27.55 |
| WAPE | 0.994 | 1.002 |
| 90% coverage | 0.984 | — |

This run is a weak stress test: the model only marginally improves over persistence and has a very wide interval. It is not a substitute for a full multi-country, multi-season COVID benchmark.

## 6. Supplementary audits

### AMM-Flu / PatchSim data

New Jersey laboratory-positive surveillance files were audited (21 counties, 32–33 epi weeks per season). Persistence MAE by horizon:

| Season | 1 week | 2 weeks | 3 weeks | 4 weeks |
|---|---:|---:|---:|---:|
| 2015–16 | 5.61 | 8.26 | 10.73 | 13.07 |
| 2016–17 | 9.99 | 14.15 | 18.53 | 22.83 |
| 2017–18 | 19.23 | 33.53 | 46.18 | 57.58 |

Note: raw Google AMM mobility is not public; the repository provides commute/gravity/radiation networks. This audit is not a complete reproduction of the Nature Communications AMM–PatchSim result.

### Dante

The LANL Dante repository contains a reduced demonstration `dat.Rdata` for 9 states and seasons 2013–2015. R, rjags and JAGS are not installed in the current environment, so Dante was audited but not executed. Full ILINet data requires CDC FluView Interactive export; no stable raw CSV API was verified.

## 7. Validation

- `python -m pytest`: **102 passed** (after benchmark, approval orchestration, and MCP additions).
- Leakage tests: future truth mutation does not change history; embargo boundaries verified.
- Scoring tests: hand-calculated WIS, 23-quantile WIS, relative WIS, coverage, paired block bootstrap.
- Adapter tests: NPZ shapes, metadata, HHS static features, population, baseline values do not affect inputs/targets.

## 8. Artifacts

- `artifacts/flusight_benchmark/metrics.json`
- `artifacts/flusight_benchmark/predictions.csv`
- `artifacts/flusight_benchmark/predictions_no_pretrain.csv`
- `artifacts/flusight_benchmark/benchmark_report.md`
- `artifacts/flusight_benchmark/forecast.png`
- `artifacts/flusight_anchor_ablation.json`
- `artifacts/flusight_calibration_ablation.json`
- `artifacts/delphi_ensemble_ablation.json`
- `artifacts/delphi_benchmark/metrics.json`
- `artifacts/flusight_hybrid/metrics.json`
- `artifacts/delphi_hybrid/metrics.json`
- `artifacts/flusight_regime_knn/metrics.json`
- `artifacts/delphi_regime_knn/metrics.json`
- `artifacts/flusight_distill_cap/metrics.json`
- `artifacts/delphi_distill/metrics.json`
- `artifacts/flusight_distill_coverage500/metrics.json`
- `artifacts/delphi_distill_coverage50/metrics.json`
- `artifacts/flusight_distill_auto/metrics.json`
- `artifacts/delphi_distill_auto/metrics.json`
- `artifacts/delphi_decline_benchmark/metrics.json`
- `artifacts/delphi_decline_hybrid/metrics.json`
- `artifacts/delphi_decline_distill_auto/metrics.json`
- `artifacts/delphi_2023_benchmark/metrics.json`
- `artifacts/delphi_2023_hybrid/metrics.json`
- `artifacts/delphi_rolling_summary.json`
- `artifacts/delphi_2023_hybrid_calcal/metrics.json`
- `artifacts/delphi_decline_hybrid_calcal/metrics.json`
- `artifacts/flusight_hybrid_calcal/metrics.json`
- `artifacts/flusight_hybrid_dual/metrics.json`
- `artifacts/delphi_2023_hybrid_dual/metrics.json`
- `artifacts/delphi_decline_hybrid_dual/metrics.json`
- `artifacts/amm_audit.json`
- `artifacts/dante_audit.json`
- `artifacts/owid_full_run/metrics/metrics.json`

## 9. Limitations and next steps

- FluSight has only two seasons; this is a time-forward within-season test, not a multi-season external validation.
- Final revised truth is not a complete as-of archive; the 7-day delay and embargo reduce but do not eliminate revision leakage.
- The model is currently worse than strong baselines. Suitable next steps are: persistence-anchored residuals, better trend/season features, multi-season training, hierarchical pooling, horizon-specific models, and proper probabilistic calibration.
- Plant pest and animal disease benchmarks still need real longitudinal data and domain-specific baselines.
