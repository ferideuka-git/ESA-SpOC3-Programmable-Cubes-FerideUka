# Global Configuration MCTS: verified results and diagnostics

## Outcome

The new `global_configuration_mcts.py` planner ran on all three official scenarios. Each saved best chromosome replayed from the original Initial configuration, every command was accepted by the ESA simulator, replayed positions matched the JSON, and `udp.fitness()` reproduced the reported value. None of the scenarios reached the complete Target configuration.

| Scenario | Previous best | MCTS best | Change | ESA fitness, previous → MCTS | Commands | Runtime | Proposals (legal / rejected) | Replay |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| ISS | 132/148 | 132/148 | 0 | -0.853504409171 → -0.853373897707 | 903 | 18.8 s | 12,600 (4,528 / 8,072) | PASS |
| JWST | 387/643 | 388/643 | +1 | -0.479445718519 → -0.481388562963 | 1,808 | 51.1 s | 11,920 (2,744 / 9,176) | PASS |
| Enterprise | 782/1472 | 784/1472 | +2 | -0.389688701095 → -0.391420469484 | 2,046 | 181.1 s | 11,952 (2,678 / 9,274) | PASS |

ESA fitness is negative and is minimized. The ISS MCTS run had the same number of exact type-aware placements and a slightly worse official fitness because the selected chromosome used more commands. JWST and Enterprise improved by only one and two cubes respectively. Those are partial results, not project success.

The scenario command limits are 6,000 (ISS), 30,000 (JWST), and 100,000 (Enterprise). The final command counts are below them. A Manhattan-based optimistic lower bound for the warm prefix plus remaining placement work was 954, 2,385, and 3,550 commands. These bounds do not rule out the budgets, but they do not prove a legal completion fits either.

## Current-state causes of difficulty

The official simulator permits a cube pivot only if removing that cube does not disconnect the current assembly and the pivot pattern is collision-free. A cube with no legal move in the current state may become movable after another cube moves; these counts describe snapshots, not permanent locks.

| Scenario | Current legal moves out of 6 per cube | Connectivity rejections | Pivot/collision rejections | Misplaced cubes with no current legal move | Misplaced cubes with at least one legal move | All-six connectivity-locked cubes |
|---|---:|---:|---:|---:|---:|---:|
| ISS | 352/888 | 144 | 392 | 7/16 | 9/16 | 24 |
| JWST | 965/3858 | 1,122 | 1,771 | 130/255 | 125/255 | 187 |
| Enterprise | 2,221/8832 | 3,024 | 3,587 | 366/688 | 322/688 | 504 |

Only 0 of 16 ISS mismatches, 1 of 255 JWST mismatches, and 8 of 688 Enterprise mismatches could reach an assigned same-type target within a depth-2 route search while all other cubes stayed fixed. That result demonstrates strong coupling between cube motions. It does not establish that the remaining cubes are unreachable.

Wrong-type cubes currently occupy 1 ISS target cell, 9 JWST target cells, and 45 Enterprise target cells. Those cells must be vacated before their intended types can occupy them. At the same time, many currently correct cubes are articulation points in the current connectivity graph: 39 ISS, 180 JWST, and 343 Enterprise correctly placed cubes have no legal move in the snapshot. The search must create alternate support paths before relocating such cubes.

The bounded blocker probes on the final MCTS states found:

- ISS: 47 legal blocker relocations among 192 proposals; no tested relocation opened a depth-4 route or improved the measured frontier.
- JWST: 35 legal relocations; none opened a depth-4 target route. One legal move by correctly placed cube 298 (type 3), move 5 to `[8, 11, 7]`, improved the route frontier for type-1 cube 435's target `[8, 10, 4]`, but no route was found within the probe depth.
- Enterprise: 36 legal relocations; no tested relocation opened a depth-4 route or improved the measured frontier.

This is direct evidence of one temporary blocker effect in JWST, not a complete dependency chain. A prior ISS snapshot also showed a legal temporary relocation of a correctly placed cube opening a short route; that was a different saved state and is not counted as an MCTS-final-state finding.

## Type-wise exact placements

- ISS: type 0, 58/66; type 1, 19/22; type 2, 55/60.
- JWST: type 0, 2/4; type 1, 302/473; type 2, 10/24; type 3, 51/93; type 4, 21/47; type 5, 2/2.
- Enterprise: type 0, 739/1269; type 1, 2/2; type 2, 1/10; type 3, 11/60; type 4, 2/4; type 5, 4/24; type 6, 20/60; type 7, 1/12; type 8, 3/25; type 9, 1/6.

## Why this search did not finish

MCTS preserved alternative complete configurations and sampled short legal macros, including temporarily moving currently correct cubes. It still evaluates most progress at macro endpoints and samples only a small set of moves at each macro step. The diagnostics show that many needed moves are blocked by current connectivity or pivot geometry, while most mismatched cubes cannot move to their assigned target in isolation. Resolving those cases likely requires longer, explicitly linked dependency chains that move several support cubes and then revisit the target cube. This run did not discover those chains at useful scale.

The search rejected 64.1% of proposals for ISS, 77.0% for JWST, and 77.6% for Enterprise. Enterprise also took 181 seconds for 11,952 proposals, so its per-state evaluation cost is material. Improving only the proposal budget would be inefficient without improving dependency-chain generation and cost control.

All route searches here are bounded (depth 2 for single-cube routes and depth 4 after selected blocker moves). “Not found” means unknown beyond that bound; it is not a proof of structural impossibility. No mathematical proof of reachability or unreachability was established.

## Detailed files

- `unplaced_cube_targets.csv`: every mismatched cube ID, type, actual position, assigned same-type Target position, and bounded route-screen result.
- `all_cube_mobility.csv`: every cube, exact-match status, target assignment, legal moves, and connectivity versus pivot/collision rejection counts.
- `bounded_blocker_probe_evidence.csv`: individual tested blocker moves and their bounded route/frontier effects.
- `diagnostics_summary.json`: replay-verified scenario totals and command-bound analysis.
