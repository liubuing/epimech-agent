# Distributional persistence hybrid benchmark

## Shared configuration

- Residual mode: `ratio`
- Neural model weight: 0.25

## WIS-optimal mode

- Interval scale: 0.5
- WIS: 42.3217
- MAE: 36.8308
- Coverage 50/90/95%: 0.3231 / 0.6492 / 0.7400
- Relative WIS vs official baseline: None

## Coverage-prioritized mode

- Interval scale: 1.25
- WIS: 68.2952
- MAE: 36.8308
- Coverage 50/90/95%: 0.6604 / 0.9629 / 0.9864
- Relative WIS vs official baseline: None

- Persistence WIS: 65.4752
- Seasonal naive WIS: 97.5584

Test data were scored once after freezing the selected configuration(s).
