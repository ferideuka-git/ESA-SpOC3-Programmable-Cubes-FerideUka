# Cooperative optimization experiment report

## Summary

The cooperative search variants were tested on the original ESA configurations with only simulator-accepted movements. The main objective was the type-aware number of cubes occupying target positions. The official ESA fitness was still computed for the saved chromosome and independently checked; lower fitness is better, but it does not replace the exact match count.

The existing verified bests before this batch were **132/148 ISS**, **385/643 JWST**, and **782/1472 Enterprise**. None of the three cooperative variants exceeded those exact-match counts. No full target configuration was found.

## Best exact-match comparison

| Scenario | Previous target-guided route planner | Existing group-route LNS best | Cooperative ALNS (3 seeds) | Bounded-action beam (3 seeds) | Match-stratified beam (3 seeds) | Change vs existing best | Remaining misplaced | Full Target? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| ISS | 122/148 | 132/148 (89.19%) | 132/148 | 132/148 | 132/148 | +0 | 16 | No |
| JWST | 379/643 | 385/643 (59.88%) | 385/643 | 385/643 | 385/643 | +0 | 258 | No |
| Enterprise | 781/1472 | 782/1472 (53.12%) | 782/1472 | 782/1472 | 782/1472 | +0 | 690 | No |

The three previous approaches are shown for context, but their evaluation budgets differ. For the cooperative variants, the best official fitness did not beat the existing group-route best: in some runs it tied, and in others it was slightly worse because the chromosome used extra commands. Fitness values are only compared within the same scenario. The controlled cooperative variants used the same proposal budget for each problem across the three seeds: ISS 1,200; JWST 4,800; Enterprise 2,400. The fitness values are scenario-specific and are not compared across problems.

## What was tested

- **Group-size sweep (seed 52123):** neighborhoods of 12, 24 and 48 cubes on JWST and Enterprise. The type-balanced version rotated attention among cube types. All sizes retained the same best exact counts: JWST 385 and Enterprise 782. The group of 48 produced more legal movement tests, but not more correct target placements.
- **Cooperative ALNS with archive and simulated annealing (3 seeds):** agents alternated type/region tasks; operators targeted wrong-type target blockers, correct cubes near missing targets, or type-region bundles. Each macro used a bounded coordinated beam. There were no exact-match improvement events.
- **Bounded-action beam (3 seeds):** kept the 48-cube neighborhood but limited the beam to an 8-cube action pool so the same proposal budget could expand multiple beam nodes. This raised beam node expansions substantially, but did not increase target matches.
- **Match-stratified beam (3 seeds):** reserved some beam slots for states with temporarily fewer correct cubes, to preserve possible unblocking sequences. It also failed to increase exact matches.
- **Earlier strategies:** Random Search, Hill Climbing and CEM were only run on ISS and their best type-aware matches were 26/148, 25/148 and 27/148 respectively. The earlier target optimizer and beam destroy-and-repair runs peaked at 110/372/775 and 113/374/777; the later any-same-type target route planner reached 122/379/781; group-route LNS reached the current best 132/385/782. The older methods had different budgets and are contextual, not controlled head-to-head comparisons.

### Group-size sweep details

| Scenario | Group size | Correct | Proposals | Legal / rejected | Legal rate | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| Enterprise | 12 | 782/1472 | 2400 | 279 / 2121 | 11.6% | 60.6 |
| Enterprise | 24 | 782/1472 | 2400 | 454 / 1946 | 18.9% | 80.0 |
| Enterprise | 48 | 782/1472 | 2400 | 481 / 1919 | 20.0% | 75.9 |
| JWST | 12 | 385/643 | 4800 | 771 / 4029 | 16.1% | 26.5 |
| JWST | 24 | 385/643 | 4800 | 930 / 3870 | 19.4% | 25.6 |
| JWST | 48 | 385/643 | 4800 | 1083 / 3717 | 22.6% | 27.8 |

This one-seed group-size sweep shows that larger groups broaden legal-move discovery, but they did not increase the number of correct placements. The comparison is exploratory, not a multi-seed estimate.
## Multi-seed cooperative results

| Scenario | Variant | Seeds completed | Best / mean / worst correct | Mean legal proposal rate | Mean seconds/run | Beam nodes expanded | Repeated states | Exact-match improvements |
|---|---|---:|---|---:|---:|---:|---:|---:|
| Enterprise | Cooperative ALNS / SA, 48-cube group, full action beam | 3 | 782 / 782.0 / 782 | 19.0% | 103.2 | 30 total | 3 | 0 |
| ISS | Cooperative ALNS / SA, 48-cube group, full action beam | 3 | 132 / 132.0 / 132 | 30.6% | 9.8 | 24 total | 2 | 0 |
| JWST | Cooperative ALNS / SA, 48-cube group, full action beam | 3 | 385 / 385.0 / 385 | 20.6% | 58.6 | 48 total | 3 | 0 |
| Enterprise | Cooperative bounded-action beam, pool 8 | 3 | 782 / 782.0 / 782 | 12.5% | 69.0 | 141 total | 9 | 0 |
| ISS | Cooperative bounded-action beam, pool 8 | 3 | 132 / 132.0 / 132 | 31.7% | 7.0 | 72 total | 3 | 0 |
| JWST | Cooperative bounded-action beam, pool 8 | 3 | 385 / 385.0 / 385 | 21.4% | 51.3 | 286 total | 5 | 0 |
| Enterprise | Cooperative match-stratified beam, pool 8 | 3 | 782 / 782.0 / 782 | 12.5% | 65.0 | 141 total | 9 | 0 |
| ISS | Cooperative match-stratified beam, pool 8 | 3 | 132 / 132.0 / 132 | 31.7% | 4.7 | 72 total | 3 | 0 |
| JWST | Cooperative match-stratified beam, pool 8 | 3 | 385 / 385.0 / 385 | 21.4% | 46.9 | 286 total | 5 | 0 |

The run histories and operator usage are in the per-run `progress.csv` files and summarized in `experiment_comparison.csv` and `strategy_summary.csv`. The match-improvement counters are zero for all completed cooperative runs. Some `global_best_updates` in the JSON refer to the optimizer’s secondary rank (wrong-type blockers and assignment distance), not to a higher number of correctly placed cubes; the final report therefore uses the exact match counter.

### Operator outcomes

| Operator | Uses | Secondary-rank improvements | Exact cube-match improvements | Reward per use (proxy only) |
|---|---:|---:|---:|---:|
| target_blockers | 66 | 8 | 0 | 1.57 |
| release_correct_shell | 67 | 6 | 0 | 0.82 |
| type_region_bundle | 83 | 12 | 0 | 1.26 |

`target_blockers` had the highest average proxy reward per use; `type_region_bundle` produced the most secondary-rank improvements. None of the operators increased the global exact-match count. Proxy reward is not proof of better cube placement.
## Cube-type and movement diagnosis

The existing best configuration still has these difficult groups:

- **JWST:** type 1 is 301/473 (172 misplaced), type 3 is 50/93 (43 misplaced), and type 4 is 21/47 (26 misplaced). In local probes, most missing target cells for these types were empty rather than occupied by a wrong type (type 1: 164/172 empty; type 3: 42/43; type 4: 25/26). This points to access/connectivity/collision constraints, not simply a wrong cube sitting on every target.
- **Enterprise:** type 0 is 737/1269 (532 misplaced), type 3 is 11/60 (49 misplaced), and type 6 is 20/60 (40 misplaced). Most missing target cells were empty for these groups too (type 0: 509/532; type 3: 39/49; type 6: 37/40). Type 3 also has 10/49 missing target cells occupied by another type, so wrong-type blocking matters for part of that group.
- In the sampled official move probes, invalid moves were rejected for connectivity failures and collision/pivot failures. For example, the local JWST samples for type 1 had 36 connectivity rejects and 53 collision rejects out of 120 proposals; Enterprise type 0 had 54 connectivity and 70 collision rejects out of 144. These are local samples around selected cubes, not global frequencies and not proof of unreachability.
- The balanced neighborhood search saw only a few repeated whole configurations (0–3 per 1,200–4,800 proposals in the multi-seed runs), so repeated-state cycling was not the main bottleneck. The more important issue is that a legal sequence must create temporary space while preserving connectivity, and the current one-cube edge expansions do not reliably construct long relocation-and-restore chains.

## Fitness and verification

- Each completed optimizer run made 2 official `udp.fitness()` calls: the empty-chromosome baseline and final best-chromosome verification. Candidate ranking used exact type-aware match count plus blocker/assignment proxies; it did not call official fitness for every proposal.
- An additional independent audit replayed **43 saved result files** from the cooperative experiments. **43/43 replays passed**: all commands were accepted, final positions matched the JSON, type-aware counts matched, and the replayed official fitness matched the saved fitness. One file was an interrupted Enterprise seed 2026 run with zero search proposals; it is marked `NO_PROPOSALS_TIME_LIMIT` and excluded from completed-search summaries. Its isolated retry completed normally.
- Full target was false for every saved result. The final audit contains 42 runs that actually spent proposals and 1 zero-proposal interruption.

## Why the search still stalls

The experiments do not show that the targets are unreachable. They show that these search operators do not discover the necessary sequences within the tested budgets. The beam is a local sequence search over selected cubes; even with larger neighborhoods, its transition sequence is short and it keeps the other cubes fixed. Moving a correct cube can help, but it can also lower the immediate exact-match count, increase blocking, and be pruned before a later move restores it. The assignment-distance proxy is not a proof that a target is physically reachable, and the fixed assignment inside a beam layer cannot adapt to every temporary rearrangement.

A next algorithmic step should search **relocation plans** rather than isolated one-cube moves: construct explicit legal routes to temporary parking cells, build a dependency graph for target cells and their current blockers, move a coordinated blocker chain, then plan restoration. Keep several partial plans with different temporary match losses and recompute type assignments after each macro. This is a concrete direction, not a claim that the full target is feasible.

## Files and reproducibility

- New optimizer: [`cooperative_type_region_search.py`](C:/Users/Lenovo/Desktop/AlgoritmeProjekti/cooperative_type_region_search.py)
- Extended beam helper: [`group_route_lns.py`](C:/Users/Lenovo/Desktop/AlgoritmeProjekti/group_route_lns.py); its new diversity option defaults off, so existing group-route behavior stays the same.
- Independent replay audit: [`independent_replay_audit.json`](C:/Users/Lenovo/Desktop/AlgoritmeProjekti/results/cooperative_type_region_final_20261122/independent_replay_audit.json) and [`independent_replay_audit.csv`](C:/Users/Lenovo/Desktop/AlgoritmeProjekti/results/cooperative_type_region_final_20261122/independent_replay_audit.csv)
- Group-size sweep: [`group_size_comparison.csv`](results/cooperative_type_region_final_20261122/group_size_comparison.csv)
- Seed-level table: [`experiment_comparison.csv`](C:/Users/Lenovo/Desktop/AlgoritmeProjekti/results/cooperative_type_region_final_20261122/experiment_comparison.csv)
- Operator summary: [`operator_summary.csv`](C:/Users/Lenovo/Desktop/AlgoritmeProjekti/results/cooperative_type_region_final_20261122/operator_summary.csv)
- Aggregate table: [`strategy_summary.csv`](C:/Users/Lenovo/Desktop/AlgoritmeProjekti/results/cooperative_type_region_final_20261122/strategy_summary.csv)

The simulator, `CubeMoveset.py`, scenario arrays, Random Search, Hill Climbing and CEM were not modified. Previous result directories were not overwritten.
