# Hybrid distillation benchmark

- Hybrid mode: `ratio`
- Hybrid neural weight: 0.0
- Hybrid interval scale: 1.25
- Best distillation epoch: 4

| Model | WIS | MAE | Coverage 50% | Coverage 90% | Coverage 95% |
|---|---:|---:|---:|---:|---:|
| student | 134.9532 | 139.3049 | 0.2677 | 0.8143 | 0.9688 |
| teacher | 80.6953 | 94.0729 | 0.2459 | 0.4688 | 0.4746 |
| hybrid | 82.3604 | 40.3628 | 0.6739 | 0.9788 | 0.9923 |
| persistence | 65.4752 | 65.4752 | 0.0283 | 0.0283 | 0.0283 |

Student selection used a validation objective combining WIS and 90%/95% coverage penalties; the test split was scored once.
