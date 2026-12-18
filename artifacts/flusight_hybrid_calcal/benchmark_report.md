# Distributional persistence hybrid benchmark

## Validation-selected configuration

- Residual mode: `rate`
- Neural model weight: 0.5
- Interval scale selection: `calibration_leave_one_window_out`
- Interval scale: 7.5

## Test metrics

- WIS: 35.3425
- MAE: 15.1192
- Coverage 50/90/95%: 0.3555 / 0.5334 / 0.6392
- Persistence WIS: 8.7305
- Seasonal naive WIS: 37.6769
- Relative WIS vs official baseline: 1.1272248627786428

Test data were scored once after freezing the selected configuration.
