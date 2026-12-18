# Distributional persistence hybrid benchmark

## Validation-selected configuration

- Residual mode: `count`
- Neural model weight: 0.75
- Interval scale selection: `calibration_leave_one_window_out`
- Interval scale: 10.0

## Test metrics

- WIS: 23.3085
- MAE: 11.4589
- Coverage 50/90/95%: 0.4660 / 0.7844 / 0.8982
- Persistence WIS: 8.6904
- Seasonal naive WIS: 38.1240
- Relative WIS vs official baseline: 0.7427533902806576

Test data were scored once after freezing the selected configuration.
