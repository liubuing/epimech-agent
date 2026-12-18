# Hybrid distillation benchmark

- Hybrid mode: `rate`
- Hybrid neural weight: 0.5
- Hybrid interval scale: 5.0
- Best distillation epoch: 1

| Model | WIS | MAE | Coverage 50% | Coverage 90% | Coverage 95% |
|---|---:|---:|---:|---:|---:|
| student | 34.8378 | 27.2779 | 0.3450 | 0.9377 | 0.9983 |
| teacher | 35.7345 | 36.2166 | 0.0067 | 0.0168 | 0.0209 |
| hybrid | 27.3171 | 15.1192 | 0.2935 | 0.4309 | 0.4818 |
| persistence | 8.7305 | 8.7305 | 0.0987 | 0.0987 | 0.0987 |

Student selection used a validation objective combining WIS and 90%/95% coverage penalties; the test split was scored once.
