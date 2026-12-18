# Distributional persistence hybrid benchmark

## Shared configuration

- Residual mode: `count`
- Neural model weight: 0.75

## WIS-optimal mode

- Interval scale: 3.0
- WIS: 13.3826
- MAE: 11.4589
- Coverage 50/90/95%: 0.2348 / 0.4444 / 0.4909
- Relative WIS vs official baseline: 0.42645419561847425

## Coverage-prioritized mode

- Interval scale: 10.0
- WIS: 23.3085
- MAE: 11.4589
- Coverage 50/90/95%: 0.4660 / 0.7844 / 0.8982
- Relative WIS vs official baseline: 0.7427533902806576

- Persistence WIS: 8.6904
- Seasonal naive WIS: 38.1240

Test data were scored once after freezing the selected configuration(s).
