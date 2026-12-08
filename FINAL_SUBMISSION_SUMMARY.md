# ESA SpOC-3 Programmable Cubes — Final Project Summary

Audit date: December 8, 2026  
Project root: `C:\Users\Lenovo\Desktop\AlgoritmeProjekti`  
Official source folder: `SpOC3-main/Challenge 3 Programmable Cubes/`

## Project objective

The task is to find legal move sequences that place each cube at a Target coordinate whose required cube type matches the cube’s type. A scenario is complete only when every cube satisfies the exact typed-Target condition. The ESA simulator and UDP fitness evaluator are the authority for moves and official scores.

## Authoritative independently replay-verified results

| Scenario | Total cubes | Correct | Misplaced | Match | Commands / official limit | Official UDP fitness | Replay | Exact target complete |
|---|---:|---:|---:|---:|---:|---:|---|---|
| ISS | 148 | **148** | 0 | 100.0% | 1,058 / 6,000 | -0.9769864785420341 | PASS | **Yes** |
| JWST | 643 | **553** | 90 | 86.0% | 26,580 / 30,000 | -0.6934004444444444 | PASS | No |
| Enterprise | 1,472 | **1,236** | 236 | 84.0% | 4,536 / 100,000 | -0.7857228169014084 | PASS | No |

Fitness values are scenario-specific and are not a cross-scenario ranking. Replay PASS is distinct from exact Target completion. JWST and Enterprise remain incomplete.

### Exact authoritative result files

- **ISS:** `results/occupied_target_chain_planner_resumable/occupied_target_chain_ISS_seed_2026_148_verified_20261124T171921_501414Z/iss_result.json`
- **JWST:** `results/single_cube_route_sweep/JWST_548_deadline_audited/single_cube_route_sweep_JWST_seed_2026_20261208T191504_317630Z/jwst_seed_2026_result.json`
- **Enterprise:** `results/exact_target_placement/Enterprise/macro_search/enterprise_1236_verified_20261207T154728_685599Z.json`

The current result-candidate inventory scanned 2,160 JSON files (97 checkpoint/large files skipped; no JSON parse errors) and recognized 874 result records. No explicitly replay-marked result exceeded ISS 148, JWST 553, or Enterprise 1,236. Inventory: `results/final_submission_preparation_20261208/result_candidate_inventory.json`.

## Verification

The official `verify_results.py` logic replayed each authoritative chromosome from that scenario’s official Initial configuration. For all three:

- All saved commands were accepted by the ESA simulator.
- Replayed final positions matched the saved positions and UDP final positions.
- Fresh exact typed-Target counts matched the saved counts.
- Recomputed UDP fitness matched the saved fitness.
- Command counts stayed within the official limits.

The exact condition `all_positions_and_types_match_target == true` was true for ISS and false for JWST and Enterprise. The generated interactive viewer also replay-verifies its selected result files before embedding their positions. Machine-readable report: `results/final_submission_preparation_20261208/independent_result_verification.json`.

## What was implemented

### Student-developed algorithms and tools

- `random_search.py`: Random Search with simulator-validated legal moves.
- `hill_climbing.py`: first-improvement Hill Climbing with restarts.
- `cem.py`: Cross-Entropy Method with categorical action and sequence-length distributions.
- Additional target-directed planners: `target_optimizer.py`, `single_cube_route_sweep.py`, `single_cube_helper_route_sweep.py`, `exact_target_placement_planner.py`, `occupied_target_chain_planner.py`, `coordinated_target_beam.py`, and multiple group, dependency, region, beam, LNS, annealing, MCTS, and bidirectional search modules.
- `verify_results.py`: independent Initial-to-final replay and target/fitness audit.
- `interactive_cube_viewer.py`: builds the offline 3D viewer and static comparison images.

### Official ESA-provided components

`programmable_cubes_UDP.py`, `CubeMoveset.py`, scenario JSON files, Initial/Target arrays, the official README, and tutorial notebooks come from ESA’s SpOC-3 Challenge 3 bundle. They are not claimed as student-authored algorithms. All 22 archived official files were SHA-256 compared against `SpOC3-main.zip`; no missing file or mismatch was found.

## Optimization experiments and actual outcomes

- Random Search, Hill Climbing, and CEM were implemented as separate ISS baselines.
- Target-directed search, beam search, LNS, annealing, MCTS, dependency-group planning, scaffold/helper relocation, occupied-target sequences, direct routes, and connector searches were tested. Many bounded runs produced no net placement gain; a failed bounded search is not proof that a Target is unreachable.
- JWST path reconstruction was the useful recent change because the 544-placement path was close to its command limit. A simulator-state exact partial-order reducer removed reversible command cycles while retaining exact boundary simulator states. Four passes saved 3,400 commands without changing the 544 placement count, reducing 29,918 commands to 26,518. The rewritten path was independently replayed and had the same final positions.
- A direct legal route sweep from that shortened 544 state added four placements and reached 548. A fresh sweep from the changed 548 state was then run with a 120-second end-to-end limit; it stopped at its 8,000-proposal cap after 65.80 seconds, with zero deadline overrun. It independently replay-verified five route macros:

| Cube | Target coordinate | Route commands | Net exact placement |
|---:|---|---:|---:|
| 473 | (9, 18, 3) | 9 | +1 |
| 102 | (9, 8, 1) | 8 | +1 |
| 223 | (9, 1, 1) | 11 | +1 |
| 294 | (9, 5, 1) | 11 | +1 |
| 362 | (12, 5, 1) | 11 | +1 |

This produced the verified 553/643 result, adding 50 accepted commands to the shortened path. Its fitness is the official UDP value; the route sweep did not claim completion.
- Enterprise remains 1,236. Scaffold, macro-restoration, and cube-181/cube-772 articulation-unblocking experiments found useful prerequisites but no net additional placement. A documented helper move could restore some pivot/connectivity legality, but tested route sequences displaced a correctly placed cube and ended at the same net count. This is a concrete limitation of those bounded sequences, not proof of a deadlock or impossibility.
- ISS 148/148 was not changed during this final preparation phase.

## Deadline and timeout audit

A historical Enterprise two-scaffold JSON records a configured 150-second limit, an elapsed value of 20,165.53 seconds, only 50 root proposals, no second-stage or route tests, and stop reason `time_limit`. The old runner’s deadline scope did not include all setup/warm-start/preprocessing operations even though its elapsed timer did. That scope mismatch was fixed in the current search code by creating a dual-clock `SearchDeadline` at entry and passing bounded child deadlines through route searches and candidate verification. The saved historic record lacks phase timing and a monotonic elapsed field, so it cannot identify which pre-search operation accounted for the full excess; it is not valid to call those 20,165 seconds of active search.

The audit also found a concrete stale check in `single_cube_route_sweep.py` that compared `perf_counter()` directly to a `SearchDeadline` object. It now uses the shared expiry predicate, checks route generation and simulator construction, reserves time for full replay/fitness, and writes a partial result on timeout.

Timeout tests:

- Nested JWST BFS with a 50 ms deadline stopped at 25 expanded states, 147 proposals, 85 legal and 62 rejected transitions; it returned cleanly.
- End-to-end CLI test with a 50 ms budget terminated during warm-start replay, exited with code 0, and saved a partial JSON. The measured 99 ms includes cooperative setup/partial-write overhead; simulator calls and file output are not forcibly interruptible mid-operation.
- The 120-second JWST sweep ended at 65.80 seconds due to the proposal cap, with `deadline_overrun_seconds: 0.0`.

## Interactive visualizer

- Combined offline viewer: `visualizations/final_submission_20261208/interactive_cube_viewer.html`.
- Screenshots: `visualizations/final_submission_20261208/screenshots/{iss,jwst,enterprise}_initial_target_verified_final.png`.
- It renders individual unit cubes with scenario-specific official type colors, ID/coordinate/type hover, Target outlines, type filtering, cube search, correct/misplaced filters, camera controls, and verified command/fitness statistics. The stage selector distinguishes Initial, Target reference, and Verified final. It does not invent a move history or move any cube visually to its Target.
- Viewer JS passed Node syntax and mock-DOM interaction checks for all three scenarios, all three stages, type filtering, cube-ID search, and pointer handling. Static PNG screenshots were opened and visually inspected. A native browser UI could not be launched by the bundled computer-use helper in this environment; its Node kernel initialization failed with a missing kernel-assets path. The HTML remains standalone and has no external network dependencies.

## Environment and reproducibility

- Tested with CPython 3.11.4 on Windows x64.
- Pinned dependencies are in `requirements.txt`; the browser HTML requires no browser library or server.
- Direct simulator use must run from `SpOC3-main/Challenge 3 Programmable Cubes`, because the official UDP resolves `problems/<scenario>.json` from the current directory. Project scripts handle this path.
- Final result-verification commands are in `README.md`; each exits nonzero on a failed replay check.
- Syntax checks are run on root Python source without writing bytecode caches; `pip check` is part of the final quality pass.

## GitHub and project-integrity audit

- Current repository root is `C:\Users\Lenovo\Desktop\AlgoritmeProjekti`, branch `main`. It has no commits and no remote configured. The existing staged files are preserved; no commit, push, or upload was made.
- At final check, 3,438 files remain staged; three tracked files have worktree modifications (`README.md`, `FINAL_SUBMISSION_SUMMARY.md`, and `single_cube_route_sweep.py`), and 189 files are untracked. This includes the new JWST 553 result, viewer script/HTML/screenshots, and audit reports. A `git add -A` attempt was denied because this workspace mounts `.git` read-only; no index lock was created and no existing staged state was changed. These worktree additions must be staged later in an environment where Git metadata is writable.
- The worktree includes 3,625 files and is about 1.817 GiB; `results/` contains 3,522 files / about 1.776 GiB. `results/` is not ignored. `.gitignore` excludes `.venv`, Python/Numba caches, and local `.env` files.
- The Git object database contained 3,331 loose objects totaling about 709.61 MiB; no pack has been generated. No included file exceeds 50 MiB or 100 MiB. No Git LFS is needed for individual files in this snapshot. A secret-shaped-pattern scan of 2,553 text files found no private-key, AWS, GitHub-token, Slack-token, or OpenAI-key-shaped matches. This is a pattern scan, not a guarantee that arbitrary secrets cannot exist.
- GitHub’s current documentation warns above 50 MiB per file, blocks regular Git files above 100 MiB, recommends repositories remain under 1 GiB, and enforces a 2 GiB limit per push. The local Git object store is below that push limit, but the actual pack has not been generated. Sources: [large file guidance](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github) and [repository limits](https://docs.github.com/en/repositories/creating-and-managing-repositories/repository-limits).
- The repository content and checks are prepared locally, but GitHub publication is **not ready** until the unstaged/untracked work is staged, the current changes are reviewed, a commit is created, and a remote destination is configured. Staging was blocked by the read-only `.git` mount. Nothing was committed or published.

## Submission manifest

Submit the project directory `C:\Users\Lenovo\Desktop\AlgoritmeProjekti` with:

1. All root-level Python source files, including the baseline algorithms, planner modules, `verify_results.py`, `interactive_cube_viewer.py`, and `single_cube_route_sweep.py`.
2. `README.md`, `FINAL_SUBMISSION_SUMMARY.md`, `.gitignore`, and `requirements.txt`.
3. The full `SpOC3-main/Challenge 3 Programmable Cubes/` directory, including official simulator/move-set sources, problem definitions, scenario Initial/Target/type arrays, README, and notebooks. Keep the source attribution and license.
4. The complete `results/` archive with historical experiments/checkpoints, plus the three authoritative JSONs listed above and `results/final_submission_preparation_20261208/` audits. Do not prune history for size without a separately approved packaging plan.
5. `visualizations/final_submission_20261208/interactive_cube_viewer.html` and all three screenshot PNGs.

Do not submit `.venv/`, `__pycache__/`, `.numba_cache/`, `.pyc`, or `.env` files. `SpOC3-main.zip` is an optional integrity-reference copy; the extracted official folder is required for reproducibility.

## Remaining work

- JWST has 90 misplaced cubes and Enterprise has 236. Neither exact Target was reached.
- Continue with new dependency/sequence strategies only if there is time after submission; avoid calling these results complete or claiming the bounded searches prove impossibility.
- Before publishing, choose a destination repository, inspect the entire staged and untracked diff, create the intended initial commit, and verify the actual Git pack size. No GitHub account/repository destination was supplied, so those actions were not performed.
