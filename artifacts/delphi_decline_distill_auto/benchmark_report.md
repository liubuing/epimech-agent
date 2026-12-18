# Hybrid distillation benchmark

- Hybrid mode: `ratio`
- Hybrid neural weight: 0.25
- Hybrid interval scale: 0.5
- Best distillation epoch: 3

| Model | WIS | MAE | Coverage 50% | Coverage 90% | Coverage 95% |
|---|---:|---:|---:|---:|---:|
| student | 100.1217 | 107.2117 | 0.1368 | 0.2571 | 0.2960 |
| teacher | 102.3118 | 107.0778 | 0.0383 | 0.1203 | 0.1392 |
| hybrid | 42.3217 | 36.8308 | 0.3231 | 0.6492 | 0.7400 |
| persistence | 65.4752 | 65.4752 | 0.0283 | 0.0283 | 0.0283 |

Student selection used a validation objective combining WIS and 90%/95% coverage penalties; the test split was scored once.
