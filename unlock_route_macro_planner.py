"""Long helper-macro search followed by official single-cube route planning.

The planner tests coordinated helper sequences of increasing length around a
missing target and then asks the official simulator-backed route BFS whether a
misplaced same-type cube can reach that target. A macro is committed only if
the combined helper-plus-route sequence improves the global type-aware target
count after full replay from the original Initial configuration.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
ESA_DIR = ROOT / "SpOC3-main" / "Challenge 3 Programmable Cubes"
PROBLEMS = ("ISS", "JWST", "Enterprise")
START_RESULTS = {
    "ISS": ROOT / "results/single_cube_route_sweep/single_cube_route_sweep_ISS_seed_12345_20261123T223324_913298Z/iss_seed_12345_result.json",
    "JWST": ROOT / "results/single_cube_route_sweep/single_cube_route_sweep_JWST_seed_99999_20261123T224108_508344Z/jwst_seed_99999_result.json",
    "Enterprise": ROOT / "results/single_cube_route_sweep/single_cube_route_sweep_Enterprise_seed_99999_20261123T224127_825137Z/enterprise_seed_99999_result.json",
}
sys.path.insert(0, str(ESA_DIR))
sys.path.insert(0, str(ROOT))
from programmable_cubes_UDP import ProgrammableCubes, programmable_cubes_UDP  # noqa: E402
from single_cube_route_sweep import (  # noqa: E402
    _chromosome,
    _matches,
    _missing_targets,
    _moves_from_chromosome,
    _replay,
    _route_for_cube,
)


def _state_key(positions: np.ndarray) -> bytes:
    """Hash the complete ordered position array; cube types are immutable."""
    return np.ascontiguousarray(positions, dtype=np.int64).tobytes()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search long helper macros that unlock legal target routes.")
    parser.add_argument("--problem", choices=PROBLEMS, required=True)
    parser.add_argument("--seed", type=int, default=52123)
    parser.add_argument("--start-result", type=Path, default=None)
    parser.add_argument("--max-proposals", type=int, default=8000)
    parser.add_argument("--time-limit-seconds", type=float, default=60.0)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--max-macro-depth", type=int, default=64)
    parser.add_argument("--route-check-nodes", type=int, default=150)
    parser.add_argument("--route-check-budget", type=int, default=450)
    parser.add_argument("--sources-per-goal", type=int, default=5)
    parser.add_argument("--active-radius", type=int, default=2)
    parser.add_argument("--max-active-cubes", type=int, default=64)
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "unlock_route_macro_planner")
    args = parser.parse_args(argv)
    if min(args.max_proposals, args.trials, args.max_macro_depth,
           args.route_check_nodes, args.route_check_budget,
           args.sources_per_goal, args.max_active_cubes) < 1:
        parser.error("proposal, trial, depth, route, source and active-cube limits must be positive")
    if args.time_limit_seconds <= 0 or args.active_radius < 0:
        parser.error("time limit must be positive and active radius nonnegative")
    return args


def _target_sets(targets: np.ndarray, target_types: np.ndarray, type_count: int) -> list[set[tuple[int, int, int]]]:
    return [{tuple(map(int, p)) for p in targets[target_types == t]} for t in range(type_count)]


def _focus_problem(positions: np.ndarray, cube_types: np.ndarray,
                   missing: dict[int, set[tuple[int, int, int]]],
                   target_sets: list[set[tuple[int, int, int]]],
                   sources_per_goal: int, radius: int, active_limit: int) -> tuple[int, tuple[int, int, int], list[int], list[int]] | None:
    """Pick the closest wrong-source/goal pair and a corridor helper group."""
    candidates = []
    wrong_by_type: dict[int, list[int]] = {}
    for i, p in enumerate(positions):
        t = int(cube_types[i])
        if tuple(map(int, p)) not in target_sets[t]:
            wrong_by_type.setdefault(t, []).append(i)
    for t, goals in missing.items():
        for goal in goals:
            sources = sorted(wrong_by_type.get(t, []),
                             key=lambda i: (int(np.abs(positions[i] - np.asarray(goal)).sum()), i))
            for cube_id in sources[: max(8, sources_per_goal * 4)]:
                distance = int(np.abs(positions[cube_id] - np.asarray(goal)).sum())
                candidates.append((distance, t, goal, cube_id))
    if not candidates:
        return None
    candidates.sort(key=lambda row: (row[0], row[1], row[2], row[3]))
    distance, cube_type, goal, _seed_source = candidates[0]
    sources = [cube_id for d, t, g, cube_id in candidates
               if t == cube_type and g == goal][:sources_per_goal]
    if not sources:
        sources = [_seed_source]
    goal_array = np.asarray(goal, dtype=np.int64)
    corridors = [(np.minimum(positions[i], goal_array) - radius,
                  np.maximum(positions[i], goal_array) + radius) for i in sources]
    active = set(sources)
    ranked = []
    for i, point in enumerate(positions):
        outside = min(int(np.maximum(0, np.maximum(low - point, point - high)).sum())
                      for low, high in corridors)
        if outside <= max(1, radius):
            ranked.append((outside, i))
    for _outside, cube_id in sorted(ranked):
        if cube_id not in active:
            active.add(cube_id)
    active_ids = sorted(active)
    if len(active_ids) > active_limit:
        active_ids = (sources + [i for i in active_ids if i not in sources])[:active_limit]
    return cube_type, goal, sources, active_ids


def _run(args: argparse.Namespace) -> Path:
    overall_start = perf_counter()
    os.chdir(ESA_DIR)
    rng = np.random.default_rng(args.seed)
    udp = programmable_cubes_UDP(args.problem)
    data_dir = Path(udp.setup["path"])
    initial = np.asarray(np.load(data_dir / "Initial_Config.npy"), dtype=np.int64)
    cube_types = np.asarray(np.load(data_dir / "Initial_Cube_Types.npy"), dtype=np.int64)
    targets = np.asarray(np.load(data_dir / "Target_Config.npy"), dtype=np.int64)
    target_types = np.asarray(np.load(data_dir / "Target_Cube_Types.npy"), dtype=np.int64)
    command_limit = int(udp.setup["max_cmds"])
    type_count = int(max(cube_types.max(), target_types.max())) + 1
    target_sets = _target_sets(targets, target_types, type_count)

    source_path = args.start_result or START_RESULTS[args.problem]
    if not source_path.is_absolute():
        source_path = ROOT / source_path
    source = json.loads(source_path.read_text(encoding="utf-8"))
    source_best = source.get("best", source.get("best_verified_official_result"))
    if str(source.get("scenario", "")).lower() != args.problem.lower() or not isinstance(source_best, dict):
        raise ValueError("Warm-start scenario is incorrect or has no best-result object.")
    moves = _moves_from_chromosome(source_best["chromosome"], command_limit)
    positions = _replay(initial, moves)
    if not np.array_equal(positions, np.asarray(source_best["final_positions"], dtype=np.int64)):
        raise RuntimeError("Warm-start replay differs from saved positions.")
    baseline_positions = positions.copy()
    baseline_matches = _matches(positions, cube_types, target_sets)
    baseline_fitness = float(udp.fitness(_chromosome(moves))[0])
    if not np.array_equal(np.asarray(udp.final_cube_positions, dtype=np.int64), positions):
        raise RuntimeError("UDP baseline positions disagree with independent replay.")

    proposals = accepted = rejected = route_proposals = route_accepted = route_rejected = 0
    trials_completed = route_checks = 0
    best_temporary_matches = baseline_matches
    attempts: list[dict[str, Any]] = []
    deadline = perf_counter() + args.time_limit_seconds
    stop_reason = "trial_or_time_budget"
    checkpoints = [1, 2, 4, 8, 16, 32, args.max_macro_depth]
    checkpoints = sorted(set(min(args.max_macro_depth, value) for value in checkpoints if value > 0))

    for trial in range(args.trials):
        if proposals + route_proposals >= args.max_proposals or perf_counter() >= deadline or len(moves) >= command_limit:
            stop_reason = "proposal_time_or_command_limit"
            break
        missing = _missing_targets(positions, cube_types, targets, target_types)
        focus_data = _focus_problem(positions, cube_types, missing, target_sets,
                                    args.sources_per_goal, args.active_radius,
                                    args.max_active_cubes)
        if focus_data is None:
            stop_reason = "complete_target_reached"
            break
        cube_type, goal, source_ids, active_ids = focus_data
        root_positions = positions.copy()
        simulator = ProgrammableCubes(root_positions.copy())
        helper_moves: list[tuple[int, int]] = []
        seen = {_state_key(root_positions)}
        trial_depth = int(rng.choice(checkpoints))
        trial_record: dict[str, Any] = {
            "trial": trial + 1,
            "focus_target": list(goal),
            "cube_type": cube_type,
            "source_cube_ids": source_ids,
            "active_cube_count": len(active_ids),
            "planned_macro_depth": trial_depth,
            "route_checks": [],
        }
        checkpoint_set = set(checkpoints)
        committed = False

        for step in range(1, trial_depth + 1):
            if proposals + route_proposals >= args.max_proposals or perf_counter() >= deadline:
                break
            cube_id = int(rng.choice(active_ids))
            move_id = int(rng.integers(0, 6))
            proposals += 1
            status = simulator.apply_single_update_step(cube_id, move_id)
            if status == 0:
                rejected += 1
                continue
            if status != 1:
                raise RuntimeError(f"Unexpected simulator result {status!r} in helper macro.")
            accepted += 1
            helper_moves.append((cube_id, move_id))
            current_positions = simulator.cube_position.copy()
            current_matches = _matches(current_positions, cube_types, target_sets)
            best_temporary_matches = max(best_temporary_matches, current_matches)
            key = _state_key(current_positions)
            if key in seen:
                undo = simulator.apply_single_update_step(cube_id, move_id ^ 1)
                if undo != 1 or not np.array_equal(simulator.cube_position, root_positions):
                    simulator.reset(root_positions.copy())
                helper_moves.clear()
                seen = {_state_key(root_positions)}
                continue
            seen.add(key)

            if step not in checkpoint_set:
                continue
            # Try to complete the target with each misplaced same-type source
            # while all helper positions are held fixed for the route BFS.
            for source_id in source_ids:
                if tuple(map(int, current_positions[source_id])) in target_sets[cube_type]:
                    continue
                if proposals + route_proposals >= args.max_proposals or perf_counter() >= deadline:
                    break
                route_checks += 1
                missing_now = _missing_targets(current_positions, cube_types, targets, target_types)
                goal_set = missing_now.get(cube_type, set())
                if goal not in goal_set:
                    break
                route, route_final, route_stats = _route_for_cube(
                    current_positions, source_id, {goal}, args.route_check_nodes,
                    args.max_macro_depth,
                    min(args.route_check_budget, args.max_proposals - proposals - route_proposals),
                    deadline,
                )
                route_proposals += route_stats["proposals"]
                route_accepted += route_stats["accepted"]
                route_rejected += route_stats["rejected"]
                trial_record["route_checks"].append({"source_cube_id": source_id, **route_stats,
                                                     "route_found": route is not None})
                if route is None or route_final is None:
                    continue
                combined = moves + helper_moves + route
                if len(combined) > command_limit:
                    continue
                replay = _replay(initial, combined)
                if not np.array_equal(replay, route_final):
                    raise RuntimeError("Helper-plus-route macro failed full replay.")
                final_score = _matches(replay, cube_types, target_sets)
                if final_score <= baseline_matches:
                    continue
                old_score = baseline_matches
                moves = combined
                positions = replay
                baseline_matches = final_score
                trial_record.update({
                    "status": "verified_macro_committed",
                    "helper_moves": [list(m) for m in helper_moves],
                    "route_moves": [list(m) for m in route],
                    "route_source_cube_id": source_id,
                    "matches_before": old_score,
                    "matches_after": final_score,
                    "commands_added": len(helper_moves) + len(route),
                    "replay_status": "PASS",
                })
                committed = True
                print(f"{args.problem} trial={trial+1} target={goal} helper_depth={len(helper_moves)} "
                      f"matches={final_score}/{len(initial)} commands={len(moves)}", flush=True)
                break
            if committed:
                break

        if not committed:
            trial_record.setdefault("status", "no_improving_helper_route_found")
        trials_completed += 1
        attempts.append(trial_record)
        if committed and baseline_matches == len(initial):
            stop_reason = "complete_target_reached"
            break

    final_positions = _replay(initial, moves)
    final_matches = _matches(final_positions, cube_types, target_sets)
    if not np.array_equal(final_positions, positions):
        raise RuntimeError("Final independent replay differs from helper search state.")
    fitness = float(udp.fitness(_chromosome(moves))[0])
    if not np.array_equal(np.asarray(udp.final_cube_positions, dtype=np.int64), final_positions):
        raise RuntimeError("Official UDP positions disagree with final replay.")
    complete = final_matches == len(initial)

    output_root = args.output_root if args.output_root.is_absolute() else ROOT / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out_dir = output_root / f"unlock_route_macro_{args.problem}_seed_{args.seed}_{stamp}"
    out_dir.mkdir()
    result = {
        "algorithm": "randomized long helper macros with simulator-backed source-route checks",
        "scenario": args.problem,
        "seed": args.seed,
        "cube_count": len(initial),
        "official_command_limit": command_limit,
        "baseline": {"source_result": str(source_path.resolve()),
                     "correct_cubes": _matches(baseline_positions, cube_types, target_sets),
                     "commands": len(_moves_from_chromosome(source_best["chromosome"], command_limit)),
                     "fitness": baseline_fitness},
        "parameters": {"max_proposals": args.max_proposals,
                       "time_limit_seconds": args.time_limit_seconds,
                       "trials": args.trials,
                       "max_macro_depth": args.max_macro_depth,
                       "route_check_nodes": args.route_check_nodes,
                       "route_check_budget": args.route_check_budget,
                       "sources_per_goal": args.sources_per_goal,
                       "active_radius": args.active_radius,
                       "max_active_cubes": args.max_active_cubes,
                       "macro_depth_checkpoints": checkpoints},
        "search": {"stop_reason": stop_reason,
                   "helper_proposals": proposals,
                   "helper_accepted": accepted,
                   "helper_rejected": rejected,
                   "route_proposals": route_proposals,
                   "route_accepted": route_accepted,
                   "route_rejected": route_rejected,
                   "total_simulator_proposals": proposals + route_proposals,
                   "route_checks": route_checks,
                   "trials_completed": trials_completed,
                   "best_temporary_matches": best_temporary_matches,
                   "attempts": attempts,
                   "elapsed_seconds": perf_counter() - overall_start},
        "best_verified_official_result": {
            "correct_cubes": final_matches,
            "incorrect_cubes": len(initial) - final_matches,
            "match_percent": 100.0 * final_matches / len(initial),
            "all_positions_and_types_match_target": complete,
            "commands": len(moves),
            "fitness": fitness,
            "chromosome": _chromosome(moves).tolist(),
            "final_positions": final_positions.tolist(),
            "replay_status": "PASS",
        },
        "verification": {"all_commands_accepted": True,
                          "full_replay_from_initial": "PASS",
                          "udp_positions_match_replay": True,
                          "official_fitness": fitness,
                          "command_limit_respected": len(moves) <= command_limit},
    }
    result_file = out_dir / f"{args.problem.lower()}_seed_{args.seed}_result.json"
    result_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{args.problem}: {final_matches}/{len(initial)}, commands={len(moves)}, "
          f"fitness={fitness:.12f}, complete={complete}, replay=PASS, result={result_file}", flush=True)
    return out_dir


def main(argv: list[str] | None = None) -> int:
    _run(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
