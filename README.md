# ESA SpOC-3 Programmable Cubes

This university project investigates the ESA SpOC-3 Challenge 3, **Programmable Cubes**. It uses the official ESA move set, simulator, initial/target data, and UDP fitness evaluator. The simulator and official scenario data are preserved unchanged.

## Final verified status

| Scenario | Exact typed Targets | Misplaced | Commands / limit | Official UDP fitness | Replay | Exact Target complete |
|---|---:|---:|---:|---:|---|---|
| ISS | **148/148** | 0 | 1,058 / 6,000 | -0.9769864785420341 | PASS | **Yes** |
| JWST | **553/643** | 90 | 26,580 / 30,000 | -0.6934004444444444 | PASS | No |
| Enterprise | **1,236/1,472** | 236 | 4,536 / 100,000 | -0.7857228169014084 | PASS | No |

“Replay PASS” means every command was accepted, saved positions matched an independent replay and the UDP positions, and the saved fitness matched the official evaluator. It does **not** mean the Target was completed. Only ISS satisfies `all_positions_and_types_match_target == true`. Fitness values belong to different scenario objectives and should not be compared across scenarios.

The exact verified result files are:

- ISS: [`iss_result.json`](results/occupied_target_chain_planner_resumable/occupied_target_chain_ISS_seed_2026_148_verified_20261124T171921_501414Z/iss_result.json)
- JWST: [`jwst_seed_2026_result.json`](results/single_cube_route_sweep/JWST_548_deadline_audited/single_cube_route_sweep_JWST_seed_2026_20261208T191504_317630Z/jwst_seed_2026_result.json)
- Enterprise: [`enterprise_1236_verified_20261207T154728_685599Z.json`](results/exact_target_placement/Enterprise/macro_search/enterprise_1236_verified_20261207T154728_685599Z.json)

## Problem model

Each cube has an integer coordinate `(x, y, z)` and a cube type. Initial positions and cube types are stored in parallel arrays in the official scenario `data/` folders. The Target configuration is another coordinate array with a corresponding Target-type array. A cube is counted as correctly placed if its final coordinate is a Target coordinate requiring that same cube type; cube identities of one type are interchangeable for this check.

A command is a `(cube_id, move_id)` pair. The official simulator decides whether it is legal, including its connectivity and pivot-pattern rules. The project never substitutes geometric guesses for simulator validation. Each scenario also has its own official command limit.

The objective used to report Target progress is the number of exact typed placements. The official UDP fitness is recorded separately and is not treated as proof of full Target completion.

## Algorithms and project contributions

The student-developed code is separate from the ESA code.

### Baseline algorithms

- [`random_search.py`](random_search.py): samples sequences of legal moves and retains the best fitness found.
- [`hill_climbing.py`](hill_climbing.py): first-improvement local search with restarts.
- [`cem.py`](cem.py): a Cross-Entropy Method implementation with learned action/sequence-length distributions.

These baselines were originally exercised on ISS. The ISS completion is from target-directed planning, not a claim that the three baselines independently solve all scenarios.

### Target-directed and experimental planners

The project also contains target optimization, direct route sweeps, helper/shuttle macros, group and dependency planners, diverse beam search, Large Neighborhood Search, annealed search, MCTS, vacancy-chain search, and bidirectional connector experiments. Representative source files include `target_optimizer.py`, `single_cube_route_sweep.py`, `exact_target_placement_planner.py`, `occupied_target_chain_planner.py`, `coordinated_target_beam.py`, and `dependency_closure_group_planner.py`. The full experiment history remains under `results/`.

The latest verified JWST gain came from a fresh legal single-cube route sweep starting at 548/643. Five route macros placed cubes 473, 102, 223, 294, and 362 on compatible Targets, adding five net placements with 50 accepted commands. Each proposed result was replayed from Initial before it was committed. The final result is 553/643 at 26,580 commands.

A separate JWST partial-order path reducer removed simulator-state-equivalent command cycles and saved 3,400 commands without changing the 544-placement configuration. That shorter path provided room for later target-route searches. This was a command reduction, not a placement gain by itself.

Enterprise remains at 1,236/1,472. Recent bounded scaffold, helper-restoration, and articulation-unblocking experiments did not increase its verified placement count. These experiments do not prove that the remaining Targets are unreachable.

### Official ESA components

`SpOC3-main/Challenge 3 Programmable Cubes/` contains ESA-provided `programmable_cubes_UDP.py`, `CubeMoveset.py`, problem definitions, scenario arrays, README, and tutorials. These are reference components, not student-authored algorithms. The official repository is [esa/SpOC3](https://github.com/esa/SpOC3); preserve its license and attribution.

## Interactive visualization

Open or download the standalone viewer:

[`interactive_cube_viewer.html`](visualizations/final_submission_20261208/interactive_cube_viewer.html)

The HTML embeds all three official scenarios and the replay-verified result data. It has no CDN or runtime server dependency. Download the file and open it in a modern browser if GitHub does not render the HTML interactively.

The viewer includes a scenario selector; Initial, Target-reference, and Verified-final views; unit-cube voxels; official type colors; cube-ID hover/search; exact-placement status; Target outlines; type filtering; correct/misplaced toggles; rotate, pan, zoom, and reset controls; command count, limit, fitness, and replay status. The Target view is explicitly labeled as a reference layout, not a simulated result. A command-history slider is omitted; the long JWST chromosome would add substantial browser work without being needed for the final comparison.

Static PNG comparisons for reports:

- ![ISS Initial, Target, and verified Final](visualizations/final_submission_20261208/screenshots/iss_initial_target_verified_final.png)
- ![JWST Initial, Target, and verified Final](visualizations/final_submission_20261208/screenshots/jwst_initial_target_verified_final.png)
- ![Enterprise Initial, Target, and verified Final](visualizations/final_submission_20261208/screenshots/enterprise_initial_target_verified_final.png)

Regenerate the viewer and screenshots from the current default authoritative results with:

```powershell
.\.venv\Scripts\python.exe interactive_cube_viewer.py
```

The builder independently replays each chosen result before embedding it. To use other result JSONs, see `interactive_cube_viewer.py --help` for `--iss-result`, `--jwst-result`, and `--enterprise-result`.

## Independent verification

`verify_results.py` starts from each official Initial configuration and checks command legality, command limit, final-position equality among replay/saved/UDP states, official fitness, and exact typed-Target count. A partial result may pass verification while remaining incomplete.

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe verify_results.py --problem ISS --result results\occupied_target_chain_planner_resumable\occupied_target_chain_ISS_seed_2026_148_verified_20261124T171921_501414Z\iss_result.json
.\.venv\Scripts\python.exe verify_results.py --problem JWST --result results\single_cube_route_sweep\JWST_548_deadline_audited\single_cube_route_sweep_JWST_seed_2026_20261208T191504_317630Z\jwst_seed_2026_result.json
.\.venv\Scripts\python.exe verify_results.py --problem Enterprise --result results\exact_target_placement\Enterprise\macro_search\enterprise_1236_verified_20261207T154728_685599Z.json
```

The audit outputs for the final three files are preserved at [`independent_result_verification.json`](results/final_submission_preparation_20261208/independent_result_verification.json). The full result-candidate scan is at [`result_candidate_inventory.json`](results/final_submission_preparation_20261208/result_candidate_inventory.json).

## Environment and reproduction

The tested environment is CPython 3.11.4 on Windows x64. Install the pinned direct dependencies from PowerShell at the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

For direct simulator use, change into `SpOC3-main/Challenge 3 Programmable Cubes`, because the official UDP reads `problems/<scenario>.json` relative to the current directory. The project wrappers configure that path themselves. Use each algorithm’s `--help` before running it. The random, Hill Climbing, and CEM example commands are in `FINAL_SUBMISSION_SUMMARY.md` and are not required to verify the saved target results.

## Repository layout

- Root `*.py`: student algorithms, planners, result verification, and visualization builder.
- `SpOC3-main/Challenge 3 Programmable Cubes/`: official simulator, move set, three scenario definitions and datasets, documentation, and tutorials.
- `results/`: verified results, full historical experiments, checkpoints, and audits. It is intentionally not ignored.
- `visualizations/final_submission_20261208/`: the standalone HTML viewer and report PNGs.
- `requirements.txt`: pinned runtime dependencies; the browser viewer itself uses no external JavaScript library.
- `FINAL_SUBMISSION_SUMMARY.md`: detailed final technical and GitHub-preparation report.

## Limitations and GitHub preparation

ISS is complete. JWST is still 90 cubes short and Enterprise 236 cubes short; neither partial result is described as a complete solution. No proof of unreachability was established.

The retained results archive is large. The current worktree contains about 1.82 GiB of included files, while the local Git object database is about 710 MiB. The audit found no individual included file above 50 MiB; the `.gitignore` excludes `.venv`, Python/Numba caches, and `.env` files, but intentionally keeps `results/`. GitHub warns for files above 50 MiB, blocks regular Git files above 100 MiB, recommends repositories under 1 GiB, and enforces a 2 GiB maximum for a single push; check the actual pack before publishing. This local checkout currently has no Git remote or commits, so it has not been published.
