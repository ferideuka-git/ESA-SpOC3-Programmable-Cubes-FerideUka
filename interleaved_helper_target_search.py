"""Bounded joint-state search that interleaves focus and helper moves.

Unlike fixed helper-prefix macros, the focus and helper may move in any order
throughout the route. Each edge is checked by ESA's official simulator. A
candidate is saved only if the final exact typed-target count rises and the
whole chromosome replays from the official Initial configuration.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import heapq
import itertools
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
import single_cube_helper_route_sweep as one_helper  # noqa: E402
from programmable_cubes_UDP import ProgrammableCubes, programmable_cubes_UDP  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interleaved focus/helper target-route search.")
    parser.add_argument("--problem", choices=("ISS", "JWST", "Enterprise"), required=True)
    parser.add_argument("--start-result", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=52123)
    parser.add_argument("--time-limit-seconds", type=float, default=60.0)
    parser.add_argument("--max-proposals", type=int, default=20000)
    parser.add_argument("--focus-candidates", type=int, default=8)
    parser.add_argument("--focus-offset", type=int, default=0)
    parser.add_argument("--helpers-per-focus", type=int, default=12)
    parser.add_argument("--helper-radius", type=float, default=5.0)
    parser.add_argument("--pair-offset", type=int, default=0)
    parser.add_argument("--max-focus-helper-pairs", type=int, default=24)
    parser.add_argument("--max-nodes-per-pair", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=24)
    parser.add_argument("--max-route-nodes", type=int, default=100)
    parser.add_argument("--output-root", type=Path,
                        default=ROOT / "results" / "interleaved_helper_target_search")
    args = parser.parse_args()
    if (args.time_limit_seconds <= 0 or args.max_proposals <= 0
            or args.focus_candidates <= 0 or args.focus_offset < 0
            or args.helpers_per_focus <= 1 or args.helper_radius <= 0
            or args.pair_offset < 0 or args.max_focus_helper_pairs <= 0
            or args.max_nodes_per_pair <= 0 or args.max_depth <= 0
            or args.max_route_nodes <= 0):
        parser.error("all search limits must be positive; helper count must exceed one")
    return args


def _run(args: argparse.Namespace) -> Path:
    os.chdir(ESA_DIR)
    udp = programmable_cubes_UDP(args.problem)
    data_dir = Path(udp.setup["path"])
    initial = np.asarray(np.load(data_dir / "Initial_Config.npy"), dtype=np.int64)
    cube_types = np.asarray(np.load(data_dir / "Initial_Cube_Types.npy"), dtype=np.int64)
    targets = np.asarray(np.load(data_dir / "Target_Config.npy"), dtype=np.int64)
    target_types = np.asarray(np.load(data_dir / "Target_Cube_Types.npy"), dtype=np.int64)
    command_limit = int(udp.setup["max_cmds"])
    type_count = int(max(cube_types.max(), target_types.max())) + 1
    target_sets = [{tuple(map(int, p)) for p in targets[target_types == t]}
                   for t in range(type_count)]

    source_path = args.start_result if args.start_result.is_absolute() else ROOT / args.start_result
    source = json.loads(source_path.read_text(encoding="utf-8"))
    source_best = source.get("best_verified_official_result", source.get("best"))
    if str(source.get("scenario", "")).lower() != args.problem.lower() or not isinstance(source_best, dict):
        raise ValueError("Start result is for the wrong scenario or lacks best-result data.")
    start_moves = routes._moves_from_chromosome(source_best["chromosome"], command_limit)
    start_positions = routes._replay(initial, start_moves)
    if not np.array_equal(start_positions, np.asarray(source_best["final_positions"], dtype=np.int64)):
        raise RuntimeError("Warm-start replay does not match saved positions.")
    baseline_matches = routes._matches(start_positions, cube_types, target_sets)
    baseline_fitness = float(udp.fitness(routes._chromosome(start_moves))[0])
    if not np.array_equal(np.asarray(udp.final_cube_positions, dtype=np.int64), start_positions):
        raise RuntimeError("Warm-start disagrees with official UDP state.")

    search_start = perf_counter()
    deadline = search_start + args.time_limit_seconds
    proposals = accepted = rejected = popped_nodes = route_nodes = 0
    reposition_moves = reset_fallbacks = pairs_started = 0
    helper_init_seconds = 0.0
    new_best: dict[str, Any] | None = None
    final_moves = list(start_moves)
    final_positions = start_positions.copy()
    final_matches = baseline_matches
    stop_reason = "candidate_limit"
    missing = routes._missing_targets(start_positions, cube_types, targets, target_types)
    ranked_focuses = one_helper._ranked_focuses(start_positions, cube_types, missing, target_sets)
    focuses = ranked_focuses[args.focus_offset:args.focus_offset + args.focus_candidates]
    base_sim = ProgrammableCubes(start_positions.copy())
    serial = itertools.count()

    def run_pair(focus_id: int, helper_id: int, goals: set[tuple[int, int, int]]) -> None:
        nonlocal proposals, accepted, rejected, popped_nodes, route_nodes
        nonlocal reposition_moves, reset_fallbacks, helper_init_seconds
        nonlocal new_best, final_moves, final_positions, final_matches, stop_reason

        start_key = (tuple(map(int, start_positions[focus_id])),
                     tuple(map(int, start_positions[helper_id])))
        # heap key is path length + Manhattan lower bound for the focus cube.
        open_heap: list[tuple[int, int, int, tuple[tuple[int, int], ...],
                              tuple[tuple[int, int, int], tuple[int, int, int]]]] = []
        start_h = min((sum(abs(a - b) for a, b in zip(start_key[0], goal)) for goal in goals),
                      default=0)
        heapq.heappush(open_heap, (start_h, 0, next(serial), (), start_key))
        best_depth = {start_key: 0}
        current_path: tuple[tuple[int, int], ...] = ()
        pair_nodes = 0
        simulator_init = perf_counter()
        sim = ProgrammableCubes(start_positions.copy())
        helper_init_seconds += perf_counter() - simulator_init

        def sync_path(target_path: tuple[tuple[int, int], ...]) -> bool:
            nonlocal current_path, reposition_moves, reset_fallbacks
            common = 0
            while (common < len(current_path) and common < len(target_path)
                   and current_path[common] == target_path[common]):
                common += 1
            reversible = True
            for cube_id, move_id in reversed(current_path[common:]):
                if perf_counter() >= deadline:
                    return False
                status = sim.apply_single_update_step(cube_id, move_id ^ 1)
                reposition_moves += 1
                if status != 1:
                    reversible = False
                    break
            if not reversible:
                reset_fallbacks += 1
                sim.reset(start_positions.copy())
                current_path = ()
                common = 0
            for cube_id, move_id in target_path[common:]:
                if perf_counter() >= deadline:
                    return False
                status = sim.apply_single_update_step(cube_id, move_id)
                reposition_moves += 1
                if status != 1:
                    raise RuntimeError(f"Previously legal path failed to replay: {(cube_id, move_id)}")
            current_path = target_path
            return True

        while (open_heap and pair_nodes < args.max_nodes_per_pair
               and proposals < args.max_proposals and perf_counter() < deadline):
            _priority, depth, _order, path, key = heapq.heappop(open_heap)
            if depth != best_depth.get(key):
                continue
            if depth >= args.max_depth or not sync_path(path):
                continue
            pair_nodes += 1
            popped_nodes += 1
            if (tuple(map(int, sim.cube_position[focus_id])) != key[0]
                    or tuple(map(int, sim.cube_position[helper_id])) != key[1]):
                raise RuntimeError("Joint-search simulator state does not match its key.")
            for cube_id in (focus_id, helper_id):
                for move_id in range(6):
                    if proposals >= args.max_proposals or perf_counter() >= deadline:
                        break
                    parent_positions = sim.cube_position.copy()
                    proposals += 1
                    status = sim.apply_single_update_step(cube_id, move_id)
                    if status == 0:
                        rejected += 1
                        continue
                    if status != 1:
                        raise RuntimeError(f"Unexpected simulator result {status!r} in joint search.")
                    accepted += 1
                    child_path = path + ((cube_id, move_id),)
                    child_key = (tuple(map(int, sim.cube_position[focus_id])),
                                 tuple(map(int, sim.cube_position[helper_id])))
                    child_depth = depth + 1
                    previous = best_depth.get(child_key)
                    if previous is None or child_depth < previous:
                        best_depth[child_key] = child_depth
                        h = min((sum(abs(a - b) for a, b in zip(child_key[0], goal))
                                 for goal in goals), default=0)
                        heapq.heappush(open_heap, (child_depth + h, child_depth,
                                                   next(serial), child_path, child_key))

                    if child_key[0] in goals:
                        focus_state = sim.cube_position.copy()
                        trial_paths: list[tuple[list[tuple[int, int]], np.ndarray, str]] = [
                            ([], focus_state, "no_helper_restore")]
                        helper_type = int(cube_types[helper_id])
                        if tuple(map(int, focus_state[helper_id])) not in target_sets[helper_type]:
                            after_missing = routes._missing_targets(
                                focus_state, cube_types, targets, target_types)
                            helper_goals = after_missing.get(helper_type, set())
                            remaining = min(args.max_proposals - proposals, 1800)
                            if helper_goals and remaining > 0 and perf_counter() < deadline:
                                restore, restored, stats = routes._route_for_cube(
                                    focus_state, helper_id, helper_goals,
                                    args.max_route_nodes, args.max_depth, remaining, deadline)
                                proposals += stats["proposals"]
                                accepted += stats["accepted"]
                                rejected += stats["rejected"]
                                route_nodes += stats["nodes"]
                                reposition_moves += stats.get("path_reposition_moves", 0)
                                reset_fallbacks += stats.get("reset_fallbacks", 0)
                                if restore is not None and restored is not None:
                                    trial_paths.append((restore, restored, "helper_restored_to_any_same_type_target"))
                        for restore_path, trial_state, restore_label in trial_paths:
                            matches = routes._matches(trial_state, cube_types, target_sets)
                            if matches <= baseline_matches:
                                continue
                            candidate_moves = start_moves + list(child_path) + restore_path
                            if len(candidate_moves) > command_limit:
                                continue
                            replay = routes._replay(initial, candidate_moves)
                            if not np.array_equal(replay, trial_state):
                                raise RuntimeError("Joint macro failed independent replay from Initial.")
                            if routes._matches(replay, cube_types, target_sets) != matches:
                                raise RuntimeError("Replay exact-placement count differs from joint state.")
                            final_moves = candidate_moves
                            final_positions = replay
                            final_matches = matches
                            new_best = {
                                "focus_cube_id": focus_id, "focus_type": int(cube_types[focus_id]),
                                "helper_cube_id": helper_id,
                                "interleaved_route": [[cube, move] for cube, move in child_path],
                                "helper_restoration": restore_label,
                                "helper_restore_route": [[cube, move] for cube, move in restore_path],
                                "matches_before": baseline_matches, "matches_after": matches,
                                "macro_commands": len(child_path) + len(restore_path),
                                "replay_status": "PASS",
                            }
                            print(f"{args.problem} interleaved_macro focus={focus_id} helper={helper_id} "
                                  f"matches={matches}/{len(initial)} commands={len(child_path)+len(restore_path)} "
                                  f"proposals={proposals}", flush=True)
                            stop_reason = "verified_net_improvement"
                            return

                    # Return to this popped parent before trying its next action.
                    inverse = sim.apply_single_update_step(cube_id, move_id ^ 1)
                    reposition_moves += 1
                    if inverse != 1 or not np.array_equal(sim.cube_position, parent_positions):
                        reset_fallbacks += 1
                        sim.reset(start_positions.copy())
                        current_path = ()
                        for restore_cube, restore_move in path:
                            status_restore = sim.apply_single_update_step(restore_cube, restore_move)
                            reposition_moves += 1
                            if status_restore != 1:
                                raise RuntimeError("Could not restore joint-search parent after inverse failure.")
                        current_path = path
                if new_best is not None or proposals >= args.max_proposals or perf_counter() >= deadline:
                    break

    for focus_id, focus_type, focus_goals in focuses:
        if proposals >= args.max_proposals or perf_counter() >= deadline:
            stop_reason = "proposal_limit" if proposals >= args.max_proposals else "time_limit"
            break
        candidates = one_helper._nearby_helpers(
            start_positions, cube_types, focus_id, focus_goals, target_sets,
            base_sim, args.helpers_per_focus, args.helper_radius, 0)
        pair_list = [(focus_id, h) for h in candidates]
        pair_list = pair_list[args.pair_offset:args.pair_offset + args.max_focus_helper_pairs]
        for selected_focus, helper_id in pair_list:
            if helper_id == selected_focus:
                continue
            pairs_started += 1
            run_pair(focus_id, helper_id, focus_goals)
            if new_best is not None:
                break
            if proposals >= args.max_proposals or perf_counter() >= deadline:
                break
        if new_best is not None:
            break
        if proposals >= args.max_proposals or perf_counter() >= deadline:
            stop_reason = "proposal_limit" if proposals >= args.max_proposals else "time_limit"
            break
    else:
        stop_reason = "no_verified_interleaved_gain"

    result_end = perf_counter()
    independent = routes._replay(initial, final_moves)
    if not np.array_equal(independent, final_positions):
        raise RuntimeError("Saved result positions disagree with independent replay.")
    final_fitness = float(udp.fitness(routes._chromosome(final_moves))[0])
    if not np.array_equal(np.asarray(udp.final_cube_positions, dtype=np.int64), independent):
        raise RuntimeError("UDP final positions disagree with replay.")
    if routes._matches(independent, cube_types, target_sets) != final_matches:
        raise RuntimeError("UDP exact typed-placement count disagrees with saved score.")

    output_root = args.output_root if args.output_root.is_absolute() else ROOT / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out_dir = output_root / f"interleaved_helper_target_search_{args.problem}_seed_{args.seed}_{stamp}"
    out_dir.mkdir()
    result = {
        "algorithm": "A*-ordered joint search interleaving focus and helper moves",
        "scenario": args.problem, "seed": args.seed, "cube_count": len(initial),
        "official_command_limit": command_limit,
        "baseline": {"source_result": str(source_path.resolve()), "correct_cubes": baseline_matches,
                     "commands": len(start_moves), "fitness": baseline_fitness},
        "parameters": {"time_limit_seconds": args.time_limit_seconds,
                       "max_proposals": args.max_proposals,
                       "focus_candidates": args.focus_candidates,
                       "focus_offset": args.focus_offset,
                       "ranked_focus_count": len(ranked_focuses),
                       "helpers_per_focus": args.helpers_per_focus,
                       "helper_radius": args.helper_radius,
                       "pair_offset": args.pair_offset,
                       "max_focus_helper_pairs": args.max_focus_helper_pairs,
                       "max_nodes_per_pair": args.max_nodes_per_pair,
                       "max_depth": args.max_depth,
                       "max_route_nodes": args.max_route_nodes},
        "search": {"stop_reason": stop_reason, "proposals": proposals,
                   "accepted_proposals": accepted, "rejected_proposals": rejected,
                   "focus_helper_pairs_started": pairs_started,
                   "joint_states_popped": popped_nodes, "route_nodes_expanded": route_nodes,
                   "path_reposition_moves": reposition_moves, "reset_fallbacks": reset_fallbacks,
                   "simulator_initialization_seconds": helper_init_seconds,
                   "elapsed_seconds": result_end - search_start,
                   "deadline_overrun_seconds": max(0.0, result_end - deadline)},
        "verified_macro": new_best,
        "best_verified_official_result": {
            "correct_cubes": final_matches, "incorrect_cubes": len(initial) - final_matches,
            "match_percent": 100.0 * final_matches / len(initial),
            "all_positions_and_types_match_target": final_matches == len(initial),
            "commands": len(final_moves), "fitness": final_fitness,
            "chromosome": routes._chromosome(final_moves).tolist(),
            "final_positions": independent.tolist(), "replay_status": "PASS"},
        "verification": {"all_commands_accepted": True, "full_replay_from_initial": "PASS",
                         "udp_positions_match_replay": True, "official_fitness": final_fitness,
                         "command_limit_respected": len(final_moves) <= command_limit},
    }
    result_path = out_dir / f"{args.problem.lower()}_seed_{args.seed}_result.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{args.problem}: {final_matches}/{len(initial)}, commands={len(final_moves)}, "
          f"fitness={final_fitness:.12f}, complete={final_matches == len(initial)}, "
          f"replay=PASS, result={result_path}", flush=True)
    return result_path


if __name__ == "__main__":
    _run(parse_args())
