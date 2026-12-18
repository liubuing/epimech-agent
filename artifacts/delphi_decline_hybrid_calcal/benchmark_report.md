# Distributional persistence hybrid benchmark

## Validation-selected configuration

- Residual mode: `ratio`
- Neural model weight: 0.25
- Interval scale selection: `calibration_leave_one_window_out`
- Interval scale: 1.25

## Test metrics

- WIS: 68.2952
- MAE: 36.8308
- Coverage 50/90/95%: 0.6604 / 0.9629 / 0.9864
- Persistence WIS: 65.4752
- Seasonal naive WIS: 97.5584
- Relative WIS vs official baseline: None

Test data were scored once after freezing the selected configuration.
