# Parallel Goal-Directed Planner — verified results

The planner preserves a diverse beam of independent legal simulator states. Macro actions either move a selected cube to its assigned same-type target or temporarily relocate a candidate blocker, then test target accessibility and global assignment cost. Candidate branches are bounded by proposal slices per beam node. Simulator state snapshots copy positions, surroundings, and neighbors; they do not share mutable simulator lists.

All 13 saved candidates in the final and intensification experiment folders were independently replayed from the official Initial configurations. Every command was accepted, final positions matched the saved JSON, type-aware placement counts matched, and a fresh official `udp.fitness()` call reproduced the saved fitness. No full Target Configuration was reached.

## Fair equal-budget comparison

| Scenario | Baseline | New best | Improvement | Correct | Incorrect | Match | ESA fitness | Commands | Proposals (legal/rejected) | Time | Seed | Replay | Full target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| ISS | 132 | 132 | +0 | 132/148 | 16 | 89.19% | -0.853504409171 | 897 | 2400 (1698/702) | 5.8s | 12345 | PASS | False |
| JWST | 385 | 386 | +1 | 386/643 | 257 | 60.03% | -0.477474296296 | 1790 | 3000 (1807/1193) | 18.8s | 12345 | PASS | False |
| Enterprise | 782 | 782 | +0 | 782/1472 | 690 | 53.12% | -0.389688701095 | 2026 | 2500 (925/1575) | 76.0s | 12345 | PASS | False |

The equal-budget comparison used the same warm-start result for each scenario and seeds 52123, 12345, and 2026. Per run: ISS 2,400 proposal cap / 90 s; JWST 3,000 / 120 s; Enterprise 2,500 / 150 s. All seed runs reached their proposal cap. Search parameters were beam width 6 (adaptive max 12), 1,000 proposals per expanded state, max 40 generations, four focus goals, route depth/nodes 6/18, relocation macro depth 2, up to five blockers and 12 macros per state.

## Separate intensification runs

| Scenario | Equal-budget best | Extended best | Gain vs baseline | Gain vs equal-budget | Fitness | Commands | Proposals | Time | Seed | Replay |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ISS | 132 | 132 | +0 | +0 | -0.853504409171 | 897 | 2400 | 5.8s | 12345 (equal_budget) | PASS |
| JWST | 386 | 387 | +2 | +1 | -0.479445718519 | 1796 | 6000 | 26.8s | 52123 (intensification) | PASS |
| Enterprise | 782 | 782 | +0 | +0 | -0.389688701095 | 2026 | 2500 | 76.0s | 12345 (equal_budget) | PASS |

The separate JWST sequence found 387/643 at 6,000 proposals (+2 vs the historical 385 baseline, +1 vs the equal-budget run). A 12,000-proposal continuation stayed at 387, and a 30,000 cap ended early after 2,400 proposals with no new macro available. Enterprise intensification ended at 782/1472 after 14,400/30,000 proposals, with no structural gain. The slight changes in official fitness are reported separately and do not count as more cubes placed.

## Per-run diagnostics

- All equal-budget runs used the full scenario proposal cap. Each run evaluated `udp.fitness()` twice (empty baseline and final); the independent audit made a further official fitness call for each of the 13 result files.
- Proposal counts include proposed movement checks. `legal_proposals + rejected_proposals = proposals`. Internal inverse and path-traversal simulator calls are separately recorded in `independent_replay_audit.csv`.
- Equal-budget search wall times (including final replay and official fitness) were approximately 3–6 seconds for ISS, 19 seconds for JWST, and 49–90 seconds for Enterprise.
- The search expands several independent beam alternatives but processes them sequentially. The ESA simulator mutates Numba-typed neighbor lists; each candidate gets a copied snapshot to prevent shared mutable state. Multiprocessing was not used.
- Snapshot copies were checked for all three ensemble sizes: copied positions, surroundings and neighbors matched a freshly initialized official simulator, and a sample legal move produced matching state updates.
- The runs do not prove that remaining target positions are unreachable or that any result is optimal.

Detailed type-by-type counts and every audited JSON path are in `independent_replay_audit.json` and `independent_replay_audit.csv`.
