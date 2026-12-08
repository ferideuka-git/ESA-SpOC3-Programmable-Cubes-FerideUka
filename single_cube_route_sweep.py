"""Sweep for legal single-cube routes into currently missing target cells.

For each misplaced cube, this planner runs a bounded BFS over that cube's
positions while holding the rest of the current configuration fixed. Every
edge is checked by ESA's original simulator. A route is committed only when it
fills a missing same-type Target cell and increases the exact global score.
The component-constraint planner can then handle cases that require helper
cubes to move together.
"""

from __future__ import annotations

import argparse
from collections import deque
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
    "ISS": ROOT / "results/component_constraint_planner/component_constraint_ISS_seed_12345_20261123T221142_906238Z/iss_seed_12345_result.json",
    "JWST": ROOT / "results/component_constraint_planner/component_constraint_JWST_seed_77777_20261123T222220_221271Z/jwst_seed_77777_result.json",
    "Enterprise": ROOT / "results/component_constraint_planner/component_constraint_Enterprise_seed_77777_20261123T222341_561852Z/enterprise_seed_77777_result.json",
}
sys.path.insert(0, str(ESA_DIR))
from programmable_cubes_UDP import ProgrammableCubes, programmable_cubes_UDP  # noqa: E402
from search_deadline import SearchDeadline  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Find direct legal single-cube routes into missing typed targets.")
    parser.add_argument("--problem", choices=PROBLEMS, required=True)
    parser.add_argument("--seed", type=int, default=52123)
    parser.add_argument("--start-result", type=Path, default=None)
    parser.add_argument("--max-proposals", type=int, default=6000)
    parser.add_argument("--time-limit-seconds", type=float, default=60.0)
    parser.add_argument("--max-route-nodes-per-cube", type=int, default=400)
    parser.add_argument("--max-route-depth", type=int, default=40)
    parser.add_argument("--max-macros", type=int, default=30)
    parser.add_argument("--sources-per-type", type=int, default=100)
    parser.add_argument(
        "--candidate-offset", type=int, default=0,
        help="Skip this many ranked misplaced-cube candidates in the first route sweep.",
    )
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "single_cube_route_sweep")
    args = parser.parse_args(argv)
    if min(args.max_proposals, args.max_route_nodes_per_cube, args.max_route_depth,
           args.max_macros, args.sources_per_type) < 1 or args.time_limit_seconds <= 0:
        parser.error("route limits and time must be positive")
    if args.candidate_offset < 0:
        parser.error("candidate offset cannot be negative")
    return args


def _moves_from_chromosome(values: Any, command_limit: int) -> list[tuple[int, int]]:
    arr = np.asarray(values, dtype=np.int64)
    stops = np.flatnonzero(arr == -1)
    if len(stops) != 1 or int(stops[0]) != len(arr) - 1 or int(stops[0]) % 2:
        raise ValueError("Warm-start chromosome must contain cube/move pairs and one final -1.")
    moves = [(int(arr[i]), int(arr[i + 1])) for i in range(0, int(stops[0]), 2)]
    if len(moves) > command_limit:
        raise ValueError("Warm-start chromosome exceeds the official command limit.")
    return moves


def _chromosome(moves: list[tuple[int, int]]) -> np.ndarray:
    return np.asarray([v for pair in moves for v in pair] + [-1], dtype=np.int64)


def _expired(deadline: float | SearchDeadline) -> bool:
    return deadline.expired if isinstance(deadline, SearchDeadline) else perf_counter() >= deadline


def _replay(initial: np.ndarray, moves: list[tuple[int, int]],
            deadline: SearchDeadline | None = None) -> np.ndarray:
    sim = ProgrammableCubes(initial.copy())
    for step, (cube_id, move_id) in enumerate(moves):
        if deadline is not None and step % 64 == 0 and deadline.expired:
            raise TimeoutError(f"Deadline during official replay at command {step}.")
        if sim.apply_single_update_step(cube_id, move_id, step=step) != 1:
            raise RuntimeError(f"Official replay rejected command {step}: {(cube_id, move_id)}")
    return sim.cube_position.copy()


def _save_timeout_partial(args: argparse.Namespace, output_root: Path,
                          source_path: Path | None, deadline: SearchDeadline,
                          status: str, source_commands: int = 0,
                          replayed_commands: int = 0,
                          best_count: int | None = None,
                          best_commands: int | None = None) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out_dir = output_root / f"single_cube_route_sweep_{args.problem}_seed_{args.seed}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)
    partial = {
        "algorithm": "bounded BFS route sweep across misplaced same-type cubes",
        "scenario": args.problem, "seed": args.seed, "status": status,
        "source_result": str(source_path) if source_path else None,
        "source_commands": source_commands,
        "source_commands_replayed": replayed_commands,
        "best_verified_correct_cubes": best_count,
        "best_verified_commands": best_commands,
        "parameters": vars(args),
        "elapsed_seconds": deadline.wall_elapsed_seconds,
        "monotonic_elapsed_seconds": deadline.monotonic_elapsed_seconds,
        "time_limit_seconds": args.time_limit_seconds,
        "deadline_expired": deadline.expired,
    }
    result_file = out_dir / "partial_summary.json"
    with result_file.open("x", encoding="utf-8") as stream:
        json.dump(partial, stream, indent=2, ensure_ascii=False, default=str)
    print(json.dumps({**partial, "partial_file": str(result_file)}, indent=2,
                     ensure_ascii=False, default=str), flush=True)
    return out_dir


def _matches(positions: np.ndarray, cube_types: np.ndarray,
             targets_by_type: list[set[tuple[int, int, int]]]) -> int:
    return sum(tuple(map(int, positions[i])) in targets_by_type[int(cube_types[i])]
               for i in range(len(positions)))


def _missing_targets(positions: np.ndarray, cube_types: np.ndarray,
                     targets: np.ndarray, target_types: np.ndarray,
                     deadline: SearchDeadline | None = None) -> dict[int, set[tuple[int, int, int]]]:
    occupied = {tuple(map(int, p)): int(cube_types[i]) for i, p in enumerate(positions)}
    missing: dict[int, set[tuple[int, int, int]]] = {}
    for index, (p, target_type) in enumerate(zip(targets, target_types)):
        if deadline is not None and index % 64 == 0 and deadline.expired:
            raise TimeoutError("Deadline during missing-target generation.")
        goal = tuple(map(int, p))
        if occupied.get(goal) != int(target_type):
            missing.setdefault(int(target_type), set()).add(goal)
    return missing


def _direct_target_move(
    positions: np.ndarray,
    cube_types: np.ndarray,
    missing: dict[int, set[tuple[int, int, int]]],
    target_sets: list[set[tuple[int, int, int]]],
    proposal_budget: int,
    deadline: float | SearchDeadline,
) -> tuple[tuple[int, int] | None, np.ndarray | None, dict[str, Any]]:
    """Check target-adjacent wrong cubes, with time checks during generation and execution."""
    generation_start = perf_counter()
    candidates: set[int] = set()
    for cube_type, goals in missing.items():
        if _expired(deadline):
            break
        goal_points = np.asarray(list(goals), dtype=np.int64)
        for cube_id, point in enumerate(positions):
            if _expired(deadline):
                break
            if int(cube_types[cube_id]) != cube_type or tuple(map(int, point)) in target_sets[cube_type]:
                continue
            if goal_points.size and np.any(np.abs(goal_points - point).sum(axis=1) <= 2):
                candidates.add(cube_id)
    candidate_generation_seconds = perf_counter() - generation_start
    proposals = accepted = rejected = 0
    simulator_initialization_seconds = 0.0

    def stats() -> dict[str, Any]:
        return {
            "proposals": proposals,
            "accepted": accepted,
            "rejected": rejected,
            "candidate_generation_seconds": candidate_generation_seconds,
            "simulator_initialization_seconds": simulator_initialization_seconds,
            "timed_out": _expired(deadline),
        }

    if _expired(deadline):
        return None, None, stats()
    simulator_init_start = perf_counter()
    simulator = ProgrammableCubes(positions.copy())
    simulator_initialization_seconds = perf_counter() - simulator_init_start
    if _expired(deadline):
        return None, None, stats()

    for cube_id in sorted(candidates):
        goals = missing.get(int(cube_types[cube_id]), set())
        for move_id in range(6):
            if proposals >= proposal_budget or _expired(deadline):
                return None, None, stats()
            proposals += 1
            before = simulator.cube_position[cube_id].copy()
            status = simulator.apply_single_update_step(cube_id, move_id)
            if status == 0:
                rejected += 1
                if _expired(deadline):
                    return None, None, stats()
                continue
            if status != 1:
                raise RuntimeError(f"Unexpected simulator result {status!r} in direct-target scan.")
            accepted += 1
            destination = tuple(map(int, simulator.cube_position[cube_id]))
            if destination in goals:
                return (cube_id, move_id), simulator.cube_position.copy(), stats()
            # The simulator is local to this scan, so it is safe to abandon it at deadline.
            if _expired(deadline):
                return None, None, stats()
            inverse = simulator.apply_single_update_step(cube_id, move_id ^ 1)
            if _expired(deadline):
                return None, None, stats()
            if inverse != 1 or not np.array_equal(simulator.cube_position[cube_id], before):
                simulator.reset(positions.copy())
    return None, None, stats()


def _route_for_cube(
    base_positions: np.ndarray,
    cube_id: int,
    goals: set[tuple[int, int, int]],
    max_nodes: int,
    max_depth: int,
    proposal_budget: int,
    deadline: float | SearchDeadline,
) -> tuple[list[tuple[int, int]] | None, np.ndarray | None, dict[str, int]]:
    """BFS over one cube's legal positions with all other cubes held fixed.

    Reuse one official simulator while traversing the BFS. The previous version
    rebuilt all cube neighborhoods for every queue node, although this search
    changes only the focus cube. Reaching another queued node is done by
    reversing the current path and replaying the requested path through the
    official move checker. If an inverse is unexpectedly rejected, reset is a
    safe fallback; every generated edge is still checked by ESA's simulator.
    """
    start = tuple(map(int, base_positions[cube_id]))
    if start in goals:
        return [], base_positions.copy(), {"nodes": 0, "proposals": 0, "accepted": 0, "rejected": 0,
                                           "simulator_initialization_seconds": 0.0,
                                           "path_reposition_moves": 0, "reset_fallbacks": 0}
    if _expired(deadline):
        return None, None, {"nodes": 0, "proposals": 0, "accepted": 0, "rejected": 0,
                            "simulator_initialization_seconds": 0.0,
                            "path_reposition_moves": 0, "reset_fallbacks": 0,
                            "timed_out": True}
    queue = deque([(start, ())])
    visited = {start}
    nodes = proposals = accepted = rejected = 0
    path_reposition_moves = reset_fallbacks = 0
    simulator_initialization_seconds = 0.0

    init_start = perf_counter()
    simulator = ProgrammableCubes(base_positions.copy())
    simulator_initialization_seconds += perf_counter() - init_start
    if _expired(deadline):
        return None, None, {"nodes": 0, "proposals": 0, "accepted": 0, "rejected": 0,
                            "simulator_initialization_seconds": simulator_initialization_seconds,
                            "path_reposition_moves": 0, "reset_fallbacks": 0,
                            "timed_out": True}
    current_path: tuple[tuple[int, int], ...] = ()

    def reposition(target_path: tuple[tuple[int, int], ...]) -> bool:
        """Move the live simulator from current_path to target_path legally."""
        nonlocal current_path, path_reposition_moves, reset_fallbacks
        common = 0
        while (common < len(current_path) and common < len(target_path)
               and current_path[common] == target_path[common]):
            common += 1

        reversible = True
        for old_cube, old_move in reversed(current_path[common:]):
            if _expired(deadline):
                return False
            status = simulator.apply_single_update_step(old_cube, old_move ^ 1)
            path_reposition_moves += 1
            if status != 1:
                reversible = False
                break

        if not reversible:
            # Reverse moves are expected to work for this fixed-environment
            # single-cube graph, but reset and replay is the correctness fallback.
            reset_fallbacks += 1
            simulator.reset(base_positions.copy())
            current_path = ()
            common = 0

        for cube, move in target_path[common:]:
            if _expired(deadline):
                return False
            status = simulator.apply_single_update_step(cube, move)
            path_reposition_moves += 1
            if status != 1:
                # This path was admitted earlier by the same official
                # simulator; a mismatch indicates state corruption or a
                # simulator determinism issue, so do not continue silently.
                raise RuntimeError(f"Previously accepted route failed while repositioning: {(cube, move)}")
        current_path = target_path
        return True

    while queue and nodes < max_nodes and proposals < proposal_budget and not _expired(deadline):
        point, path = queue.popleft()
        if len(path) >= max_depth:
            continue
        if not reposition(path):
            break
        if tuple(map(int, simulator.cube_position[cube_id])) != point:
            raise RuntimeError("Repositioned simulator state does not match the queued BFS node.")
        nodes += 1
        if _expired(deadline):
            break
        for move_id in range(6):
            if proposals >= proposal_budget or _expired(deadline):
                break
            proposals += 1
            status = simulator.apply_single_update_step(cube_id, move_id)
            if status == 0:
                rejected += 1
                if _expired(deadline):
                    return None, None, {"nodes": nodes, "proposals": proposals,
                                        "accepted": accepted, "rejected": rejected,
                                        "simulator_initialization_seconds": simulator_initialization_seconds,
                                        "path_reposition_moves": path_reposition_moves,
                                        "reset_fallbacks": reset_fallbacks}
                continue
            if status != 1:
                raise RuntimeError(f"Unexpected simulator result {status!r} during route BFS.")
            accepted += 1
            destination = tuple(map(int, simulator.cube_position[cube_id]))
            child_path = path + ((cube_id, move_id),)
            if destination in goals:
                final = simulator.cube_position.copy()
                return list(child_path), final, {
                    "nodes": nodes, "proposals": proposals, "accepted": accepted, "rejected": rejected,
                    "simulator_initialization_seconds": simulator_initialization_seconds,
                    "path_reposition_moves": path_reposition_moves,
                    "reset_fallbacks": reset_fallbacks,
                }
            if _expired(deadline):
                return None, None, {"nodes": nodes, "proposals": proposals,
                                    "accepted": accepted, "rejected": rejected,
                                    "simulator_initialization_seconds": simulator_initialization_seconds,
                                    "path_reposition_moves": path_reposition_moves,
                                    "reset_fallbacks": reset_fallbacks}
            if destination not in visited:
                visited.add(destination)
                queue.append((destination, child_path))
            inverse = simulator.apply_single_update_step(cube_id, move_id ^ 1)
            if _expired(deadline):
                return None, None, {"nodes": nodes, "proposals": proposals,
                                    "accepted": accepted, "rejected": rejected,
                                    "simulator_initialization_seconds": simulator_initialization_seconds,
                                    "path_reposition_moves": path_reposition_moves,
                                    "reset_fallbacks": reset_fallbacks}
            if inverse != 1 or tuple(map(int, simulator.cube_position[cube_id])) != point:
                reset_fallbacks += 1
                simulator.reset(base_positions.copy())
                current_path = ()
                for restore_cube, restore_move in path:
                    if _expired(deadline):
                        return None, None, {"nodes": nodes, "proposals": proposals,
                                            "accepted": accepted, "rejected": rejected,
                                            "simulator_initialization_seconds": simulator_initialization_seconds,
                                            "path_reposition_moves": path_reposition_moves,
                                            "reset_fallbacks": reset_fallbacks}
                    restore_status = simulator.apply_single_update_step(restore_cube, restore_move)
                    path_reposition_moves += 1
                    if restore_status != 1:
                        raise RuntimeError("Could not restore the current BFS node after inverse fallback.")
                current_path = path
                if _expired(deadline):
                    return None, None, {"nodes": nodes, "proposals": proposals,
                                        "accepted": accepted, "rejected": rejected,
                                        "simulator_initialization_seconds": simulator_initialization_seconds,
                                        "path_reposition_moves": path_reposition_moves,
                                        "reset_fallbacks": reset_fallbacks}
    return None, None, {"nodes": nodes, "proposals": proposals,
                        "accepted": accepted, "rejected": rejected,
                        "simulator_initialization_seconds": simulator_initialization_seconds,
                        "path_reposition_moves": path_reposition_moves,
                        "reset_fallbacks": reset_fallbacks}


def _run(args: argparse.Namespace) -> Path:
    project_cwd = Path.cwd()
    overall_start = perf_counter()
    deadline = SearchDeadline(args.time_limit_seconds)
    output_root = args.output_root if args.output_root.is_absolute() else project_cwd / args.output_root
    output_root = output_root.resolve()
    source_path = args.start_result or START_RESULTS[args.problem]
    if not source_path.is_absolute():
        source_path = project_cwd / source_path
    source_path = source_path.resolve()
    os.chdir(ESA_DIR)
    udp = programmable_cubes_UDP(args.problem)
    data_dir = Path(udp.setup["path"])
    initial = np.asarray(np.load(data_dir / "Initial_Config.npy"), dtype=np.int64)
    cube_types = np.asarray(np.load(data_dir / "Initial_Cube_Types.npy"), dtype=np.int64)
    targets = np.asarray(np.load(data_dir / "Target_Config.npy"), dtype=np.int64)
    target_types = np.asarray(np.load(data_dir / "Target_Cube_Types.npy"), dtype=np.int64)
    command_limit = int(udp.setup["max_cmds"])
    type_count = int(max(cube_types.max(), target_types.max())) + 1
    targets_by_type = [{tuple(map(int, p)) for p in targets[target_types == t]} for t in range(type_count)]
    if deadline.expired:
        return _save_timeout_partial(args, output_root, source_path, deadline,
                                     "TIME_LIMIT_DURING_SCENARIO_SETUP")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    source_best = source.get("best", source.get("best_verified_official_result", source))
    if str(source.get("scenario", "")).lower() != args.problem.lower() or not isinstance(source_best, dict):
        raise ValueError("Warm-start result has the wrong scenario or no best-result record.")
    moves = _moves_from_chromosome(source_best["chromosome"], command_limit)
    try:
        positions = _replay(initial, moves, deadline)
    except TimeoutError as error:
        try:
            replayed = int(str(error).rsplit(" ", 1)[-1].rstrip("."))
        except ValueError:
            replayed = 0
        return _save_timeout_partial(args, output_root, source_path, deadline,
                                     "TIME_LIMIT_DURING_WARM_START_REPLAY",
                                     len(moves), replayed)
    if not np.array_equal(positions, np.asarray(source_best["final_positions"], dtype=np.int64)):
        raise RuntimeError("Warm-start replay disagrees with saved positions.")
    baseline_matches = _matches(positions, cube_types, targets_by_type)
    baseline_fitness_value = source_best.get("fitness")
    if baseline_fitness_value is None:
        if deadline.expired:
            return _save_timeout_partial(args, output_root, source_path, deadline,
                                         "TIME_LIMIT_BEFORE_BASELINE_FITNESS",
                                         len(moves), len(moves), baseline_matches, len(moves))
        baseline_fitness_value = float(np.asarray(udp.fitness(_chromosome(moves))).reshape(-1)[0])
        if deadline.expired or not np.array_equal(np.asarray(udp.final_cube_positions, dtype=np.int64), positions):
            return _save_timeout_partial(args, output_root, source_path, deadline,
                                         "TIME_LIMIT_OR_MISMATCH_DURING_BASELINE_FITNESS",
                                         len(moves), len(moves), baseline_matches, len(moves))
    baseline_fitness = float(baseline_fitness_value)
    current_fitness = baseline_fitness

    baseline_end = perf_counter()
    search_start = baseline_end
    verification_reserve = max(25.0, len(moves) / 1000.0 + 12.0)
    proposals = accepted = rejected = route_nodes = routes_tested = 0
    macros: list[dict[str, Any]] = []
    candidate_offset_pending = args.candidate_offset
    initial_candidate_count: int | None = None
    candidate_generation_seconds = 0.0
    simulator_initialization_seconds = 0.0
    path_reposition_moves = 0
    reset_fallbacks = 0
    stop_reason = "route_or_time_budget"
    for macro_index in range(args.max_macros):
        if (proposals >= args.max_proposals or deadline.expired
                or deadline.remaining_seconds <= verification_reserve or len(moves) >= command_limit):
            stop_reason = "budget_or_command_limit_or_verification_reserve"
            break
        try:
            missing = _missing_targets(positions, cube_types, targets, target_types, deadline)
        except TimeoutError:
            stop_reason = "time_limit_during_target_generation"
            break
        if not missing:
            stop_reason = "complete_target_reached"
            break
        direct_move, direct_state, direct_stats = _direct_target_move(
            positions, cube_types, missing, targets_by_type,
            args.max_proposals - proposals,
            deadline.child(max(0.0, deadline.remaining_seconds - verification_reserve)),
        )
        proposals += direct_stats["proposals"]
        accepted += direct_stats["accepted"]
        rejected += direct_stats["rejected"]
        candidate_generation_seconds += float(direct_stats.get("candidate_generation_seconds", 0.0))
        simulator_initialization_seconds += float(direct_stats.get("simulator_initialization_seconds", 0.0))
        if direct_move is not None and direct_state is not None:
            cube_id, move_id = direct_move
            proposed_moves = moves + [direct_move]
            if len(proposed_moves) > command_limit:
                stop_reason = "official_command_limit"
                break
            reserve = max(25.0, len(proposed_moves) / 1000.0 + 12.0)
            if deadline.remaining_seconds < reserve:
                stop_reason = "verification_reserve"
                break
            try:
                replay = _replay(initial, proposed_moves, deadline)
            except TimeoutError:
                stop_reason = "time_limit_during_candidate_replay"
                break
            if not np.array_equal(replay, direct_state):
                raise RuntimeError("One-step target macro failed full official-initial replay.")
            old_matches = _matches(positions, cube_types, targets_by_type)
            new_matches = _matches(replay, cube_types, targets_by_type)
            if new_matches <= old_matches:
                raise RuntimeError("A direct target move did not improve the type-aware match count.")
            candidate_fitness = float(np.asarray(udp.fitness(_chromosome(proposed_moves))).reshape(-1)[0])
            if deadline.expired:
                stop_reason = "time_limit_during_candidate_fitness"
                break
            if not np.array_equal(np.asarray(udp.final_cube_positions, dtype=np.int64), replay):
                raise RuntimeError("UDP positions differ from independent replay.")
            goal = list(map(int, replay[cube_id]))
            moves = proposed_moves
            positions = replay
            current_fitness = candidate_fitness
            macros.append({
                "macro": macro_index + 1,
                "kind": "one_step_direct_target",
                "cube_id": cube_id,
                "cube_type": int(cube_types[cube_id]),
                "target": goal,
                "commands": 1,
                "move_ids": [move_id],
                "matches_before": old_matches,
                "matches_after": new_matches,
                "route_search": direct_stats,
                "replay_status": "PASS",
            })
            print(f"{args.problem} direct_macro={macro_index+1} cube={cube_id} "
                  f"target={goal} matches={new_matches}/{len(initial)} proposals={proposals}", flush=True)
            continue
        if deadline.expired or deadline.remaining_seconds <= verification_reserve:
            stop_reason = "time_limit"
            break
        source_candidates: list[tuple[int, int, int, int]] = []
        source_generation_start = perf_counter()
        source_generation_timed_out = False
        for cube_type, goals in missing.items():
            goal_points = np.asarray(list(goals), dtype=np.int64)
            for cube_id, point in enumerate(positions):
                if deadline.expired or deadline.remaining_seconds <= verification_reserve:
                    source_generation_timed_out = True
                    break
                if int(cube_types[cube_id]) != cube_type or tuple(map(int, point)) in targets_by_type[cube_type]:
                    continue
                if goal_points.size == 0:
                    continue
                distance = int(np.abs(goal_points - point).sum(axis=1).min())
                source_candidates.append((distance, cube_type, cube_id, len(goals)))
            if source_generation_timed_out:
                break
        candidate_generation_seconds += perf_counter() - source_generation_start
        source_candidates.sort(key=lambda row: (row[0], row[2]))
        source_candidates = source_candidates[: args.sources_per_type * type_count]
        if initial_candidate_count is None:
            initial_candidate_count = len(source_candidates)
        if source_generation_timed_out or deadline.expired or deadline.remaining_seconds <= verification_reserve:
            stop_reason = "time_limit"
            break
        if candidate_offset_pending:
            source_candidates = source_candidates[candidate_offset_pending:]
            candidate_offset_pending = 0
        route_found = False
        for distance, cube_type, cube_id, _goal_count in source_candidates:
            if (proposals >= args.max_proposals or deadline.expired
                    or deadline.remaining_seconds <= verification_reserve):
                break
            goals = missing[cube_type]
            routes_tested += 1
            per_cube_budget = min(1800, args.max_proposals - proposals)
            route_deadline = deadline.child(
                max(0.0, deadline.remaining_seconds - verification_reserve))
            route, final_state, stats = _route_for_cube(
                positions, cube_id, goals, args.max_route_nodes_per_cube,
                args.max_route_depth, per_cube_budget, route_deadline,
            )
            proposals += stats["proposals"]
            accepted += stats["accepted"]
            rejected += stats["rejected"]
            simulator_initialization_seconds += float(stats.get("simulator_initialization_seconds", 0.0))
            path_reposition_moves += int(stats.get("path_reposition_moves", 0))
            reset_fallbacks += int(stats.get("reset_fallbacks", 0))
            route_nodes += stats["nodes"]
            if route is None or final_state is None:
                continue
            proposed_moves = moves + route
            if len(proposed_moves) > command_limit:
                continue
            reserve = max(25.0, len(proposed_moves) / 1000.0 + 12.0)
            if deadline.remaining_seconds < reserve:
                stop_reason = "verification_reserve"
                break
            try:
                replay = _replay(initial, proposed_moves, deadline)
            except TimeoutError:
                stop_reason = "time_limit_during_candidate_replay"
                break
            if not np.array_equal(replay, final_state):
                raise RuntimeError("Direct route failed full replay from the official Initial configuration.")
            new_matches = _matches(replay, cube_types, targets_by_type)
            if new_matches <= _matches(positions, cube_types, targets_by_type):
                raise RuntimeError("Route reached a missing target without increasing exact type-aware matches.")
            target_reached = next((list(goal) for goal in goals
                                   if tuple(map(int, replay[cube_id])) == goal), None)
            if target_reached is None:
                raise RuntimeError("Route endpoint is not one of the selected missing target cells.")
            old_matches = _matches(positions, cube_types, targets_by_type)
            candidate_fitness = float(np.asarray(udp.fitness(_chromosome(proposed_moves))).reshape(-1)[0])
            if deadline.expired:
                stop_reason = "time_limit_during_candidate_fitness"
                break
            if not np.array_equal(np.asarray(udp.final_cube_positions, dtype=np.int64), replay):
                raise RuntimeError("UDP positions differ from independent replay.")
            moves = proposed_moves
            positions = replay
            current_fitness = candidate_fitness
            macros.append({
                "macro": macro_index + 1,
                "cube_id": cube_id,
                "cube_type": cube_type,
                "target": target_reached,
                "commands": len(route),
                "move_ids": [move for _cube, move in route],
                "matches_before": old_matches,
                "matches_after": new_matches,
                "route_search": stats,
                "replay_status": "PASS",
            })
            print(f"{args.problem} route_macro={macro_index+1} cube={cube_id} "
                  f"target={target_reached} matches={new_matches}/{len(initial)} "
                  f"route_commands={len(route)} proposals={proposals}", flush=True)
            route_found = True
            break
        if not route_found:
            if stop_reason in {"verification_reserve", "time_limit_during_candidate_replay",
                               "time_limit_during_candidate_fitness"}:
                break
            if proposals >= args.max_proposals:
                stop_reason = "proposal_limit"
            elif deadline.expired:
                stop_reason = "time_limit"
            elif len(moves) >= command_limit:
                stop_reason = "official_command_limit"
            else:
                stop_reason = "no_direct_single_cube_route_found_in_ranked_candidates"
            break

    search_end = perf_counter()
    final_validation_start = search_end
    final_positions = positions.copy()
    final_matches = _matches(final_positions, cube_types, targets_by_type)
    fitness = current_fitness
    complete = final_matches == len(initial)
    final_validation_end = perf_counter()

    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out_dir = output_root / f"single_cube_route_sweep_{args.problem}_seed_{args.seed}_{stamp}"
    out_dir.mkdir()
    result = {
        "algorithm": "bounded BFS route sweep across misplaced same-type cubes",
        "scenario": args.problem,
        "seed": args.seed,
        "cube_count": len(initial),
        "official_command_limit": command_limit,
        "baseline": {"source_result": str(source_path.resolve()),
                     "correct_cubes": baseline_matches, "commands": len(_moves_from_chromosome(source_best["chromosome"], command_limit)),
                     "fitness": baseline_fitness},
        "parameters": {"max_proposals": args.max_proposals,
                       "time_limit_seconds": args.time_limit_seconds,
                       "max_route_nodes_per_cube": args.max_route_nodes_per_cube,
                       "max_route_depth": args.max_route_depth,
                       "max_macros": args.max_macros,
                       "sources_per_type": args.sources_per_type,
                       "candidate_offset": args.candidate_offset},
        "search": {"stop_reason": stop_reason, "proposals": proposals,
                   "accepted_proposals": accepted, "rejected_proposals": rejected,
                   "route_nodes_expanded": route_nodes, "routes_tested": routes_tested,
                   "candidate_generation_seconds": candidate_generation_seconds,
                   "simulator_initialization_seconds": simulator_initialization_seconds,
                   "path_reposition_moves": path_reposition_moves,
                   "reset_fallbacks": reset_fallbacks,
                   "initial_ranked_candidates": initial_candidate_count,
                   "initial_candidate_offset": args.candidate_offset,
                   "macros_committed": macros,
                   "elapsed_seconds": search_end - search_start,
                   "deadline_overrun_seconds": max(0.0, deadline.wall_elapsed_seconds - args.time_limit_seconds)},
        "timing": {
            "setup_and_baseline_seconds": baseline_end - overall_start,
            "search_seconds": search_end - search_start,
            "final_replay_and_fitness_seconds": final_validation_end - final_validation_start,
            "total_seconds_before_result_write": final_validation_end - overall_start,
            "search_deadline_seconds": args.time_limit_seconds,
            "total_deadline_elapsed_seconds": deadline.wall_elapsed_seconds,
            "monotonic_deadline_elapsed_seconds": deadline.monotonic_elapsed_seconds,
        },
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
