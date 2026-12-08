# Coordinated group LNS comparison

Type-aware match counts use the original Initial and Target arrays. ESA fitness is reported separately. The “prior in request” values are the original comparison baseline; “best before this task” records the higher verified project results already saved before this optimization round. The pre-deep column records the best after the first coordinated-group batch. All final selected results passed the independent replay audit.

| Scenario | Seed | Cubes | Prior in request | Best before this task | Best before deep batch | New correct | Incorrect | Correct % | Gain vs request | Gain vs prior task best | Gain vs pre-deep | Relative gain vs request | ESA fitness | Commands | Proposals (legal/rejected) | Time (s) | Replay | Full target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ISS | 99999 | 148 | 113 | 124 | 128 | 132 | 16 | 89.19% | +19 | +8 | +4 | 16.81% | -0.853504409171 | 897 | 8000 (3817/4183) | 32.77 | PASS | No |
| JWST | 99999 | 643 | 374 | 380 | 383 | 385 | 258 | 59.88% | +11 | +5 | +2 | 2.94% | -0.475488585185 | 1787 | 4000 (781/3219) | 36.16 | PASS | No |
| Enterprise | 77777 | 1472 | 777 | 781 | 781 | 782 | 690 | 53.12% | +5 | +1 | +1 | 0.64% | -0.389688701095 | 2026 | 4000 (593/3407) | 93.45 | PASS | No |

Gains are absolute cube counts. Relative-gain columns compare counts with the requested earlier baseline; they are not fitness changes.

## Verified correct placements by cube type

### ISS

| Type | Correct / cubes | Incorrect |
|---:|---:|---:|
| 0 | 58/66 | 8 |
| 1 | 19/22 | 3 |
| 2 | 55/60 | 5 |

### JWST

| Type | Correct / cubes | Incorrect |
|---:|---:|---:|
| 0 | 2/4 | 2 |
| 1 | 301/473 | 172 |
| 2 | 9/24 | 15 |
| 3 | 50/93 | 43 |
| 4 | 21/47 | 26 |
| 5 | 2/2 | 0 |

### Enterprise

| Type | Correct / cubes | Incorrect |
|---:|---:|---:|
| 0 | 737/1269 | 532 |
| 1 | 2/2 | 0 |
| 2 | 1/10 | 9 |
| 3 | 11/60 | 49 |
| 4 | 2/4 | 2 |
| 5 | 4/24 | 20 |
| 6 | 20/60 | 40 |
| 7 | 1/12 | 11 |
| 8 | 3/25 | 22 |
| 9 | 1/6 | 5 |

## Experimental scope

The search ran multiple seeds on all three scenarios. It used a proposal cap per neighborhood so one repair search could not consume the entire run. The final deep ISS/JWST runs used 8,000/4,000 movement proposals; the targeted Enterprise run used 4,000. For Enterprise, group selection prioritized target zones with many missing cells and wrong-type occupants. The remaining command and proposal details are recorded in the selected run JSONs and `independent_replay_audit.json`.

No scenario reached `all_positions_and_types_match_target == true`. The best partial results are not full solutions, and they do not establish that a full solution is unreachable.