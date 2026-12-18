# Hybrid distillation benchmark

- Hybrid mode: `ratio`
- Hybrid neural weight: 0.0
- Hybrid interval scale: 1.25
- Best distillation epoch: 5

| Model | WIS | MAE | Coverage 50% | Coverage 90% | Coverage 95% |
|---|---:|---:|---:|---:|---:|
| student | 70.9496 | 74.3350 | 0.1816 | 0.3797 | 0.4481 |
| teacher | 80.6953 | 94.0729 | 0.2459 | 0.4688 | 0.4746 |
| hybrid | 82.3604 | 40.3628 | 0.6739 | 0.9788 | 0.9923 |
| persistence | 65.4752 | 65.4752 | 0.0283 | 0.0283 | 0.0283 |

Student selection used validation WIS only; the test split was scored once.
