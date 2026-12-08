# Dependency-Based Relocation Planner — experiment summary

All nine saved candidates were independently replayed from the original ESA initial configuration. Every movement was accepted; replay positions matched the saved positions; official `udp.fitness()` matched the saved fitness. No run improved the verified warm-start match count.

## Best per scenario

| Scenario | Baseline | Best new | Change | Match rate | Fitness (ESA) | Commands | Proposals / run | Time (s) | Replay | Full target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| ISS | 132 | 132 | +0 | 89.19% | -0.853504409171 | 897 | 2400 | 4.2 | PASS | False |
| JWST | 385 | 385 | +0 | 59.88% | -0.475488585185 | 1787 | 3000 | 17.2 | PASS | False |
| Enterprise | 782 | 782 | +0 | 53.12% | -0.389688701095 | 2026 | 2500 | 71.4 | PASS | False |

## Reproducibility and accounting

- Seeds: 52123, 12345, 2026 for each scenario.
- Budgets: ISS 2,400 proposals / 45 s; JWST 3,000 / 75 s; Enterprise 2,500 / 90 s. All runs stopped at the proposal limit.
- All runs used the same warm-start candidate per scenario and the same per-scenario parameters across seeds.
- Search proposal count excludes simulator inverse calls used to restore probe state; both are reported separately in the audit CSV. Official fitness calls in each run: 2 (empty baseline + final result); independent audit added one `udp.fitness()` call per result.
- This is a bounded experimental comparison, not proof that targets are unreachable or that any result is optimal.

## Per-run dependency-search diagnostics

| Scenario | Seed | Edges | Cycles | Plans tried | States expanded | Accepted improving plans | Proposals | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Enterprise | 12345 | 5 | 0 | 30 | 11 | 0 | 2500 | 71.4 |
| Enterprise | 2026 | 0 | 0 | 30 | 13 | 0 | 2500 | 86.6 |
| Enterprise | 52123 | 0 | 0 | 30 | 13 | 0 | 2500 | 48.7 |
| ISS | 12345 | 6 | 0 | 14 | 2 | 0 | 2400 | 4.2 |
| ISS | 2026 | 8 | 0 | 16 | 5 | 0 | 2400 | 3.9 |
| ISS | 52123 | 6 | 0 | 16 | 3 | 0 | 2400 | 3.8 |
| JWST | 12345 | 0 | 0 | 40 | 9 | 0 | 3000 | 17.2 |
| JWST | 2026 | 0 | 0 | 38 | 10 | 0 | 3000 | 24.2 |
| JWST | 52123 | 5 | 0 | 22 | 5 | 0 | 3000 | 11.8 |

See `independent_replay_audit.json` for per-type counts and failure reasons, and `independent_replay_audit.csv` for all run metrics.
