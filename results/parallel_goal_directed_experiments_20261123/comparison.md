# Parallel Goal-Directed Planner — Verified experiment report

All nine final candidates passed an independent replay from the original ESA Initial configuration. Every command was accepted, replayed positions matched saved positions, and a separate official `udp.fitness()` replay matched saved fitness. Exact placements count both position and cube type.

## Best result per scenario

| Scenario | Previous best | New best | Change | Correct | Incorrect | Match | ESA fitness | Commands | Proposals (legal/rejected) | Time (s) | Seed | Replay | Full target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| ISS | 132 | 132 | +0 | 132/148 | 16 | 89.19% | -0.853504409171 | 897 | 2400 (1705/695) | 3.04 | 12345 | PASS | False |
| JWST | 385 | 385 | +0 | 385/643 | 258 | 59.88% | -0.475479059259 | 1789 | 3000 (1831/1169) | 8.11 | 12345 | PASS | False |
| Enterprise | 782 | 782 | +0 | 782/1472 | 690 | 53.12% | -0.389688701095 | 2026 | 2500 (907/1593) | 26.08 | 12345 | PASS | False |

## Reproducible budgets

- Seeds per scenario: 52123, 12345, 2026.
- ISS: 2,400 proposal cap and 90-second cap per run.
- JWST: 3,000 proposal cap and 120-second cap per run.
- Enterprise: 2,500 proposal cap and 150-second cap per run.
- Beam settings: initial width 6, maximum width 12, at most 40 generations; focus 4 goals, route cap 18 nodes / depth 6, macro depth 2, up to 5 blockers and 12 macros per expanded state.
- Search proposal counts exclude internal inverse/path-traversal calls; these are reported separately in the audit CSV. The reset-based simulator initialization count and cached state clone loads are also recorded.
- Each run uses two `udp.fitness()` calls (empty baseline and final official score); the independent audit adds one fresh official fitness replay for each saved result.

## Per-seed outcomes

| Scenario | Seed | Correct / total | Change | Fitness | Commands | Proposals legal/rejected | Time (s) | Replay | Generations | Beam states expanded | Macros generated |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| Enterprise | 12345 | 782/1472 | +0 | -0.389688701095 | 2026 | 2500 907/1593 | 26.08 | PASS | 2 | 2 | 18 |
| Enterprise | 2026 | 782/1472 | +0 | -0.389688701095 | 2026 | 2500 907/1593 | 24.47 | PASS | 2 | 2 | 18 |
| Enterprise | 52123 | 782/1472 | +0 | -0.389688701095 | 2026 | 2500 907/1593 | 25.51 | PASS | 2 | 2 | 18 |
| ISS | 12345 | 132/148 | +0 | -0.853504409171 | 897 | 2400 1705/695 | 3.04 | PASS | 1 | 1 | 9 |
| ISS | 2026 | 132/148 | +0 | -0.853504409171 | 897 | 2400 1705/695 | 4.33 | PASS | 1 | 1 | 9 |
| ISS | 52123 | 132/148 | +0 | -0.853504409171 | 897 | 2400 1705/695 | 2.87 | PASS | 1 | 1 | 9 |
| JWST | 12345 | 385/643 | +0 | -0.475479059259 | 1789 | 3000 1831/1169 | 8.11 | PASS | 1 | 1 | 12 |
| JWST | 2026 | 385/643 | +0 | -0.475479059259 | 1789 | 3000 1831/1169 | 6.56 | PASS | 1 | 1 | 12 |
| JWST | 52123 | 385/643 | +0 | -0.475479059259 | 1789 | 3000 1831/1169 | 9.42 | PASS | 1 | 1 | 12 |

## Result interpretation

The planner did not improve exact cube placements in any of the three scenarios; all best results tie the supplied historical baselines. It found a JWST sequence with the same 385 exact matches and two additional commands, whose official ESA fitness is slightly different, but that is not a structural improvement. No full target configuration was reached. These bounded runs do not prove that a full configuration is unreachable.

See `independent_replay_audit.json` for exact per-type placements and full run metrics, and `independent_replay_audit.csv` for proposal/simulator bookkeeping.
