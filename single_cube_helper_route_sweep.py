"""Bounded one-helper macro search built on the official ESA move checker.

For a misplaced focus cube, try one legal move of a nearby helper, route the
focus to an empty same-type target while holding all other cubes fixed, and
optionally route the helper to an empty target of its own type. A macro is
kept only when the final exact typed-placement count increases.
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
sys.path.insert(0, str(ESA_DIR))

import single_cube_route_sweep as routes  # noqa: E402
from programmable_cubes_UDP import ProgrammableCubes, programmable_cubes_UDP  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Try bounded one-helper legal macros.")
    parser.add_argument("--problem", choices=("ISS", "JWST", "Enterprise"), required=True)
    parser.add_argument("--start-result", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=52123)
    parser.add_argument("--time-limit-seconds", type=float, default=120.0)
    parser.add_argument("--max-proposals", type=int, default=30000)
    parser.add_argument("--focus-candidates", type=int, default=8)
    parser.add_argument("--focus-offset", type=int, default=0,
                        help="Skip this many ranked focus cubes to resume without repeating them.")
    parser.add_argument("--helpers-per-focus", type=int, default=24)
    parser.add_argument("--helper-offset", type=int, default=0,
                        help="Skip this many local helper cubes for each focus cube.")
    parser.add_argument("--helper-radius", type=float, default=3.0,
                        help="Manhattan radius around a focus or its missing targets for helper candidates.")
    parser.add_argument("--max-route-nodes", type=int, default=120)
    parser.add_argument("--max-route-depth", type=int, default=60)
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "single_cube_helper_route_sweep")
    args = parser.parse_args()
    if (args.time_limit_seconds <= 0 or args.max_proposals < 1 or args.focus_candidates < 1
            or args.focus_offset < 0 or args.helpers_per_focus < 1 or args.helper_offset < 0
            or args.helper_radius <= 0
            or args.max_route_nodes < 1 or args.max_route_depth < 1):
        parser.error("all search limits must be positive")
    return args


def _ranked_focuses(
    positions: np.ndarray,
    cube_types: np.ndarray,
    missing: dict[int, set[tuple[int, int, int]]],
    target_sets: list[set[tuple[int, int, int]]],
) -> list[tuple[int, int, set[tuple[int, int, int]]]]:
    ranked: list[tuple[int, int, int, set[tuple[int, int, int]]]] = []
    for cube_type, goals in missing.items():
        goal_array = np.asarray(list(goals), dtype=np.int64)
        for cube_id, position in enumerate(positions):
            if int(cube_types[cube_id]) != cube_type:
                continue
            if tuple(map(int, position)) in target_sets[cube_type]:
                continue
            distance = int(np.abs(goal_array - position).sum(axis=1).min())
            ranked.append((distance, cube_id, cube_type, goals))
    ranked.sort(key=lambda row: (row[0], row[1]))
    return [(cube_id, cube_type, goals) for _distance, cube_id, cube_type, goals in ranked]


def _nearby_helpers(
    positions: np.ndarray,
    cube_types: np.ndarray,
    focus_id: int,
    goals: set[tuple[int, int, int]],
    target_sets: list[set[tuple[int, int, int]]],
    simulator: ProgrammableCubes,
    limit: int,
    radius: float,
    offset: int,
) -> list[int]:
    goal_array = np.asarray(list(goals), dtype=np.int64)
    focus_position = positions[focus_id]
    current_distance = np.abs(positions - focus_position).sum(axis=1)
    goal_distance = np.abs(positions[:, None, :] - goal_array[None, :, :]).sum(axis=2).min(axis=1)
    surroundings = {int(value) for value in simulator.cube_surroundings[focus_id]}
    candidates = []
    for helper_id in range(len(positions)):
        if helper_id == focus_id:
            continue
        near_focus_or_goal = current_distance[helper_id] <= radius or goal_distance[helper_id] <= radius
        if helper_id not in surroundings and not near_focus_or_goal:
            continue
        helper_type = int(cube_types[helper_id])
        already_correct = tuple(map(int, positions[helper_id])) in target_sets[helper_type]
        locality = min(int(current_distance[helper_id]), int(goal_distance[helper_id]))
        candidates.append((already_correct, locality, helper_id))
    candidates.sort(key=lambda row: (row[0], row[1], row[2]))
    ranked_ids = [helper_id for _already_correct, _locality, helper_id in candidates]
    return ranked_ids[offset:offset + limit]


def _run(args: argparse.Namespace) -> Path:
    start_time = perf_counter()
    os.chdir(ESA_DIR)
    udp = programmable_cubes_UDP(args.problem)
    data_dir = Path(udp.setup["path"])
    initial = np.asarray(np.load(data_dir / "Initial_Config.npy"), dtype=np.int64)
    cube_types = np.asarray(np.load(data_dir / "Initial_Cube_Types.npy"), dtype=np.int64)
    targets = np.asarray(np.load(data_dir / "Target_Config.npy"), dtype=np.int64)
    target_types = np.asarray(np.load(data_dir / "Target_Cube_Types.npy"), dtype=np.int64)
    command_limit = int(udp.setup["max_cmds"])
    type_count = int(max(cube_types.max(), target_types.max())) + 1
    target_sets = [{tuple(map(int, point)) for point in targets[target_types == t]} for t in range(type_count)]

    source_path = args.start_result if args.start_result.is_absolute() else ROOT / args.start_result
    source = json.loads(source_path.read_text(encoding="utf-8"))
    best_source = source.get("best_verified_official_result", source.get("best"))
    if str(source.get("scenario", "")).lower() != args.problem.lower() or not isinstance(best_source, dict):
        raise ValueError("Start result is for the wrong scenario or has no best-result data.")
    moves = routes._moves_from_chromosome(best_source["chromosome"], command_limit)
    positions = routes._replay(initial, moves)
    if not np.array_equal(positions, np.asarray(best_source["final_positions"], dtype=np.int64)):
        raise RuntimeError("Warm-start replay does not match its saved positions.")
    baseline_matches = routes._matches(positions, cube_types, target_sets)
    baseline_fitness = float(udp.fitness(routes._chromosome(moves))[0])
    if not np.array_equal(np.asarray(udp.final_cube_positions, dtype=np.int64), positions):
        raise RuntimeError("Warm-start replay disagrees with udp.fitness().")

    search_start = perf_counter()
    deadline = search_start + args.time_limit_seconds
    proposals = accepted = rejected = route_nodes = routes_tested = helper_candidates = 0
    candidate_generation_seconds = 0.0
    simulator_initialization_seconds = 0.0
    path_reposition_moves = reset_fallbacks = 0
    committed: dict[str, Any] | None = None
    final_moves = list(moves)
    final_positions = positions.copy()
    final_matches = baseline_matches
    stop_reason = "candidate_limit"

    missing = routes._missing_targets(positions, cube_types, targets, target_types)
    focus_generation_start = perf_counter()
    ranked_focuses = _ranked_focuses(positions, cube_types, missing, target_sets)
    focuses = ranked_focuses[args.focus_offset:args.focus_offset + args.focus_candidates]
    candidate_generation_seconds += perf_counter() - focus_generation_start
    simulator_init_start = perf_counter()
    base_simulator = ProgrammableCubes(positions.copy())
    simulator_initialization_seconds += perf_counter() - simulator_init_start

    for focus_id, focus_type, focus_goals in focuses:
        if perf_counter() >= deadline or proposals >= args.max_proposals:
            stop_reason = "time_limit" if perf_counter() >= deadline else "proposal_limit"
            break
        helpers_start = perf_counter()
        helpers = _nearby_helpers(positions, cube_types, focus_id, focus_goals,
                                  target_sets, base_simulator, args.helpers_per_focus,
                                  args.helper_radius, args.helper_offset)
        candidate_generation_seconds += perf_counter() - helpers_start
        helper_candidates += len(helpers)
        for helper_id in helpers:
            for helper_move in range(6):
                if perf_counter() >= deadline or proposals >= args.max_proposals:
                    stop_reason = "time_limit" if perf_counter() >= deadline else "proposal_limit"
                    break
                proposals += 1
                helper_status = base_simulator.apply_single_update_step(helper_id, helper_move)
                if helper_status == 0:
                    rejected += 1
                    continue
                if helper_status != 1:
                    raise RuntimeError(f"Unexpected simulator status {helper_status!r} for helper move.")
                accepted += 1
                helper_state = base_simulator.cube_position.copy()

                remaining = args.max_proposals - proposals
                if remaining <= 0 or perf_counter() >= deadline:
                    route = None
                    route_state = None
                    stats = {"nodes": 0, "proposals": 0, "accepted": 0, "rejected": 0,
                             "simulator_initialization_seconds": 0.0,
                             "path_reposition_moves": 0, "reset_fallbacks": 0}
                else:
                    route, route_state, stats = routes._route_for_cube(
                        helper_state, focus_id, focus_goals, args.max_route_nodes,
                        args.max_route_depth, min(remaining, 1800), deadline,
                    )
                proposals += stats["proposals"]
                accepted += stats["accepted"]
                rejected += stats["rejected"]
                route_nodes += stats["nodes"]
                simulator_initialization_seconds += float(stats.get("simulator_initialization_seconds", 0.0))
                path_reposition_moves += int(stats.get("path_reposition_moves", 0))
                reset_fallbacks += int(stats.get("reset_fallbacks", 0))
                routes_tested += 1

                if route is not None and route_state is not None:
                    macro = [(helper_id, helper_move)] + route
                    interim_state = route_state
                    interim_matches = routes._matches(interim_state, cube_types, target_sets)
                    restore_route: list[tuple[int, int]] = []
                    helper_type = int(cube_types[helper_id])
                    if tuple(map(int, interim_state[helper_id])) not in target_sets[helper_type]:
                        current_missing = routes._missing_targets(interim_state, cube_types, targets, target_types)
                        restore_goals = current_missing.get(helper_type, set())
                        if restore_goals and perf_counter() < deadline and proposals < args.max_proposals:
                            restore_route_candidate, restored_state, restore_stats = routes._route_for_cube(
                                interim_state, helper_id, restore_goals, args.max_route_nodes,
                                args.max_route_depth, min(args.max_proposals - proposals, 1800), deadline,
                            )
                            proposals += restore_stats["proposals"]
                            accepted += restore_stats["accepted"]
                            rejected += restore_stats["rejected"]
                            route_nodes += restore_stats["nodes"]
                            simulator_initialization_seconds += float(restore_stats.get("simulator_initialization_seconds", 0.0))
                            path_reposition_moves += int(restore_stats.get("path_reposition_moves", 0))
                            reset_fallbacks += int(restore_stats.get("reset_fallbacks", 0))
                            if restore_route_candidate is not None and restored_state is not None:
                                restore_route = restore_route_candidate
                                interim_state = restored_state
                    combined = macro + restore_route
                    candidate_moves = moves + combined
                    candidate_matches = routes._matches(interim_state, cube_types, target_sets)
                    if candidate_matches > baseline_matches and len(candidate_moves) <= command_limit:
                        replay = routes._replay(initial, candidate_moves)
                        if not np.array_equal(replay, interim_state):
                            raise RuntimeError("Helper macro disagrees with full replay from Initial.")
                        replay_matches = routes._matches(replay, cube_types, target_sets)
                        if replay_matches <= baseline_matches or replay_matches != candidate_matches:
                            raise RuntimeError("Helper macro replay did not preserve its net placement gain.")
                        final_moves = candidate_moves
                        final_positions = replay
                        final_matches = replay_matches
                        committed = {
                            "focus_cube_id": focus_id,
                            "focus_type": focus_type,
                            "helper_cube_id": helper_id,
                            "helper_move_id": helper_move,
                            "focus_route": [[cube, move] for cube, move in route],
                            "helper_restore_route": [[cube, move] for cube, move in restore_route],
                            "matches_before": baseline_matches,
                            "matches_after": replay_matches,
                            "macro_commands": len(combined),
                            "replay_status": "PASS",
                        }
                        print(f"{args.problem} helper_macro focus={focus_id} helper={helper_id} "
                              f"matches={replay_matches}/{len(initial)} commands={len(combined)} "
                              f"proposals={proposals}", flush=True)
                        stop_reason = "verified_net_improvement"
                        break

                inverse = base_simulator.apply_single_update_step(helper_id, helper_move ^ 1)
                if inverse != 1 or not np.array_equal(base_simulator.cube_position, positions):
                    base_simulator.reset(positions.copy())
                if perf_counter() >= deadline or proposals >= args.max_proposals:
                    stop_reason = "time_limit" if perf_counter() >= deadline else "proposal_limit"
                    break
            if committed is not None or stop_reason in ("time_limit", "proposal_limit"):
                break
        if committed is not None or stop_reason in ("time_limit", "proposal_limit"):
            break
    else:
        stop_reason = "no_verified_one_helper_macro_found"

    if committed is None and perf_counter() >= deadline:
        stop_reason = "time_limit"
    elif committed is None and proposals >= args.max_proposals:
        stop_reason = "proposal_limit"

    result_end = perf_counter()
    independent = routes._replay(initial, final_moves)
    if not np.array_equal(independent, final_positions):
        raise RuntimeError("Final independent replay disagrees with the result state.")
    fitness = float(udp.fitness(routes._chromosome(final_moves))[0])
    if not np.array_equal(np.asarray(udp.final_cube_positions, dtype=np.int64), independent):
        raise RuntimeError("Official UDP final positions disagree with independent replay.")
    if routes._matches(independent, cube_types, target_sets) != final_matches:
        raise RuntimeError("Official final placement count does not match the saved score.")

    output_root = args.output_root if args.output_root.is_absolute() else ROOT / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out_dir = output_root / f"single_cube_helper_route_sweep_{args.problem}_seed_{args.seed}_{stamp}"
    out_dir.mkdir()
    result = {
        "algorithm": "one-helper legal macro followed by focus route and optional helper restoration",
        "scenario": args.problem,
        "seed": args.seed,
        "cube_count": len(initial),
        "official_command_limit": command_limit,
        "baseline": {"source_result": str(source_path.resolve()), "correct_cubes": baseline_matches,
                     "commands": len(moves), "fitness": baseline_fitness},
        "parameters": {"time_limit_seconds": args.time_limit_seconds,
                       "max_proposals": args.max_proposals,
                       "focus_candidates": args.focus_candidates,
                       "focus_offset": args.focus_offset,
                       "ranked_focus_count": len(ranked_focuses),
                       "helpers_per_focus": args.helpers_per_focus,
                       "helper_offset": args.helper_offset,
                       "helper_radius": args.helper_radius,
                       "max_route_nodes": args.max_route_nodes,
                       "max_route_depth": args.max_route_depth},
        "search": {"stop_reason": stop_reason, "proposals": proposals,
                   "accepted_proposals": accepted, "rejected_proposals": rejected,
                   "routes_tested": routes_tested, "helper_candidates": helper_candidates,
                   "route_nodes_expanded": route_nodes,
                   "candidate_generation_seconds": candidate_generation_seconds,
                   "simulator_initialization_seconds": simulator_initialization_seconds,
                   "path_reposition_moves": path_reposition_moves,
                   "reset_fallbacks": reset_fallbacks,
                   "elapsed_seconds": result_end - search_start,
                   "deadline_overrun_seconds": max(0.0, result_end - deadline)},
        "verified_macro": committed,
        "best_verified_official_result": {
            "correct_cubes": final_matches,
            "incorrect_cubes": len(initial) - final_matches,
            "match_percent": 100.0 * final_matches / len(initial),
            "all_positions_and_types_match_target": final_matches == len(initial),
            "commands": len(final_moves),
            "fitness": fitness,
            "chromosome": routes._chromosome(final_moves).tolist(),
            "final_positions": independent.tolist(),
            "replay_status": "PASS",
        },
        "verification": {"all_commands_accepted": True, "full_replay_from_initial": "PASS",
                          "udp_positions_match_replay": True, "official_fitness": fitness,
                          "command_limit_respected": len(final_moves) <= command_limit},
    }
    result_path = out_dir / f"{args.problem.lower()}_seed_{args.seed}_result.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{args.problem}: {final_matches}/{len(initial)}, commands={len(final_moves)}, "
          f"fitness={fitness:.12f}, complete={final_matches == len(initial)}, replay=PASS, result={result_path}",
          flush=True)
    return result_path


if __name__ == "__main__":
    _run(parse_args())
