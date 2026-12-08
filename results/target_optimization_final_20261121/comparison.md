# Final target optimization comparison

The baseline is the best independently replayed `beam_destroy_repair` result per scenario from the existing matched-budget audit (maximize exact type-aware placements, then choose the lowest official ESA fitness). New runs use the separate type-aware route planner with `any_unoccupied` same-type target goals. New runs were warm-started from earlier route-planner bests (118/148, 377/643, 779/1472); gains against the beam baseline are cumulative. This any-target variant itself added +4, +2, and +2 cubes respectively.

| Scenario | Cubes | Baseline correct | New correct | New incorrect | Gain (cubes) | Relative count gain | Match gain | Fitness (baseline → new) | New commands | Probes (rejects) | New run time | Replay | Full target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| ISS | 148 | 113/148 (76.35%) | 122/148 (82.43%) | 26 | +9 | +7.96% | +6.08 pp | -0.708627278072 → -0.778946502058 | 676 | 10000 (3447) | 17.28s | PASS | No |
| JWST | 643 | 374/643 (58.16%) | 379/643 (58.94%) | 264 | +5 | +1.34% | +0.78 pp | -0.454469755556 → -0.464279237037 | 1621 | 10000 (8214) | 60.37s | PASS | No |
| Enterprise | 1472 | 777/1472 (52.79%) | 781/1472 (53.06%) | 691 | +4 | +0.51% | +0.27 pp | -0.385339123631 → -0.388831455399 | 2010 | 500 (209) | 32.49s | PASS | No |

## Cube types

Original initial and target cube-type counts match for every type.
- **ISS (148):** type 0: 66, type 1: 22, type 2: 60
- **JWST (643):** type 0: 4, type 1: 473, type 2: 24, type 3: 93, type 4: 47, type 5: 2
- **Enterprise (1472):** type 0: 1269, type 1: 2, type 2: 10, type 3: 60, type 4: 4, type 5: 24, type 6: 60, type 7: 12, type 8: 25, type 9: 6

## Search effort and limitations

- The run-time column records only the final warm-started run shown in the table, not the total cost of creating its warm start and preceding search results.
- ISS and JWST each used 10,000 proposals per run for seeds 52123, 12345, and 2026. All three seeds reached the same best match count in each scenario; the table reports the fastest tied result (seed 2026).
- Enterprise started from a verified 779-cube route result. The 500-proposal any-target run reached 781/1472 in 32.49s. Three further 1,000-proposal seeds and hierarchical destroy-and-repair runs with 5,000 and 10,000 proposals did not improve 781.
- An earlier Enterprise 779 warm-start run recorded 5,124.57s despite its configured 120s limit. Its chromosome independently replayed correctly, but its runtime is anomalous and it is not reported as a within-budget result. The chosen Enterprise 781 result has a separately verified 32.49s run.
- The route planner searches bounded paths for one cube while holding the other cube positions fixed, with legal blocker parking. This limits coordinated multi-cube maneuvers. Partial scores do not prove that the full target is unreachable.
- `accepted_commands` counts the final chromosome. `proposals` counts movement legality probes, including rejected probes; these are different metrics. All proposed transitions use the official simulator.


## Search diagnosis

- The existing `target_optimizer.py` uses a nearest same-type Manhattan-distance heuristic. It can guide a cube toward a geometrically close target that is not legally reachable in the current structure, and independent nearest-target distances can fail to account for the one-to-one global assignment between cubes and target cells. Legal paths can also require temporary moves that worsen the distance score.
- The new route planner uses Hungarian assignment for unique same-type target goals and can instead route a cube to any currently empty target of its type. The selected runs attempted 147/682/10 route plans and found 12/3/2 paths for ISS/JWST/Enterprise respectively; they also found 9/23/0 parking plans. This shows that blocker parking was used for ISS and JWST, while Enterprise's winning run reached its extra matches through target routes.
- The selected runs rejected 3,447/10,000 ISS proposals (34.47%), 8,214/10,000 JWST proposals (82.14%), and 209/500 Enterprise proposals (41.80%). These are probe acceptance rates, not proportions of final chromosome commands.
- Neither the saved optimizer JSON nor `apply_single_update_step()` records a per-move rejection reason. The simulator returns `0` for either a connectivity failure (removing the cube would split the ensemble) or an invalid pivot pattern (no supported, collision-free maneuver). Therefore the current results cannot establish which of move IDs 0–5 is rejected most often or split rejections by cause; doing so would require a separate instrumented diagnostic run.
- The original `target_optimizer.py` does not keep a global visited-state set, so revisiting a configuration is possible. Its saved files do not retain state hashes, so actual repeat frequency cannot be recovered. The new route planner has a tabu set; the selected saved runs report zero tabu states skipped.
- The search is not proof of reachability or optimality. In particular, single-cube A* holds all other cube positions fixed except for explicit blocker parking, and all routes have depth/node limits. Coordinated multi-cube movements can be necessary, so none of the partial scores proves the target is unreachable.

## Independently verified outputs

- Replay audit: `independent_replay_audit.json`
- Best-result copies: `best_results/ISS_best_seed_2026.json`, `best_results/JWST_best_seed_2026.json`, `best_results/Enterprise_best_seed_12345.json` (SHA-256 checked against the audited source files).
- Visual comparisons: `visualizations/ISS_best.png`, `visualizations/JWST_best.png`, and `visualizations/Enterprise_best.png`
- Interactive movement replay: `visualize_cubes.py --problem <ISS|JWST|Enterprise> --result <result.json> --animate`.
