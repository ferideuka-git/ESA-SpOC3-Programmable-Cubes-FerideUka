"""Type-aware target route planning with legal blocker parking.

Unlike the macro-annealing search in hierarchical_optimizer.py, this planner
uses a bounded A* search for one cube at a time while all other cubes are held
fixed.  If a target is occupied or the path is obstructed, it searches for a
legal route that parks a nearby cube outside the target region, then replans.
All transitions are checked by the official ESA simulator.
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Callable

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
ESA_CHALLENGE_DIR = PROJECT_DIR / "SpOC3-main" / "Challenge 3 Programmable Cubes"
sys.path.insert(0, str(ESA_CHALLENGE_DIR))
from programmable_cubes_UDP import ProgrammableCubes, programmable_cubes_UDP  # noqa: E402
from advanced_optimizer import _global_assignment  # noqa: E402

PROBLEMS = ("ISS", "JWST", "Enterprise")
SEEDS = (52123, 12345, 2026, 77777, 99999)
OFFSETS = tuple(
    (dx, dy, dz)
    for dx in range(-3, 4)
    for dy in range(-3, 4)
    for dz in range(-3, 4)
    if 0 < dx * dx + dy * dy + dz * dz < 3.5 * 3.5
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plan legal target routes and temporarily park obstructing cubes."
    )
    parser.add_argument("--problem", choices=PROBLEMS, required=True)
    parser.add_argument("--seed", choices=SEEDS, type=int, required=True)
    parser.add_argument("--start-result", type=Path, required=True)
    parser.add_argument("--max-proposals", type=int, default=5000)
    parser.add_argument("--time-limit-seconds", type=float, default=60.0)
    parser.add_argument("--route-max-depth", type=int, default=10)
    parser.add_argument("--route-max-nodes", type=int, default=36)
    parser.add_argument("--route-goals-per-round", type=int, default=3)
    parser.add_argument("--parking-max-depth", type=int, default=5)
    parser.add_argument("--parking-max-nodes", type=int, default=18)
    parser.add_argument("--restart-after", type=int, default=40)
    parser.add_argument(
        "--goal-policy",
        choices=("assigned", "any_unoccupied"),
        default="assigned",
        help=(
            "Route each cube to its Hungarian-assigned target (default), or to any "
            "currently unoccupied target of the same cube type."
        ),
    )
    parser.add_argument("--output-root", type=Path,
                        default=PROJECT_DIR / "results" / "route_planner_runs")
    args = parser.parse_args(argv)
    if args.max_proposals < 1 or args.time_limit_seconds <= 0:
        parser.error("Proposal and time budgets must be positive")
    if min(args.route_max_depth, args.route_max_nodes, args.route_goals_per_round,
           args.parking_max_depth, args.parking_max_nodes, args.restart_after) < 1:
        parser.error("Planning limits must be positive")
    return args


def _digest(positions: np.ndarray) -> bytes:
    return hashlib.blake2b(
        np.ascontiguousarray(positions).view(np.uint8), digest_size=16
    ).digest()


def _flat(moves: list[tuple[int, int]] | tuple[tuple[int, int], ...]) -> np.ndarray:
    return np.asarray([v for pair in moves for v in pair] + [-1], dtype=np.int64)


def _read_chromosome(chromosome: Any, max_commands: int) -> tuple[tuple[int, int], ...]:
    values = np.asarray(chromosome, dtype=np.int64)
    stops = np.flatnonzero(values == -1)
    if len(stops) != 1 or int(stops[0]) != len(values) - 1 or int(stops[0]) % 2:
        raise ValueError("Warm-start chromosome must end with one pair-aligned -1.")
    count = int(stops[0] // 2)
    if count > max_commands:
        raise ValueError("Warm-start exceeds ESA's command limit.")
    return tuple((int(values[2*i]), int(values[2*i+1])) for i in range(count))


def _replay(initial: np.ndarray, moves: list[tuple[int, int]] | tuple[tuple[int, int], ...]) -> np.ndarray:
    simulator = ProgrammableCubes(initial.copy())
    for index, (cube_id, move_id) in enumerate(moves):
        if simulator.apply_single_update_step(cube_id, move_id, step=index) != 1:
            raise RuntimeError(f"Replay rejected command {index}.")
    return simulator.cube_position.copy()


def _loop_erase(initial: np.ndarray, moves: tuple[tuple[int, int], ...]) -> tuple[tuple[tuple[int, int], ...], int]:
    simulator = ProgrammableCubes(initial.copy())
    kept: list[tuple[int, int]] = []
    stack = [initial.copy()]
    indices = {_digest(initial): 0}
    removed = 0
    for step, move in enumerate(moves):
        if simulator.apply_single_update_step(move[0], move[1], step=step) != 1:
            raise RuntimeError(f"Loop analysis rejected command {step}.")
        key = _digest(simulator.cube_position)
        if key in indices:
            prior = indices[key]
            removed += len(kept) - prior + 1
            kept = kept[:prior]
            stack = stack[:prior + 1]
            indices = {_digest(value): idx for idx, value in enumerate(stack)}
        else:
            kept.append(move)
            stack.append(simulator.cube_position.copy())
            indices[key] = len(stack) - 1
    if not np.array_equal(_replay(initial, kept), simulator.cube_position):
        raise RuntimeError("Loop removal changed the route's final configuration.")
    return tuple(kept), removed


def _measure(
    positions: np.ndarray,
    cube_types: np.ndarray,
    targets_by_type: list[np.ndarray],
    target_index: list[dict[tuple[int, int, int], int]],
    target_sets: list[set[tuple[int, int, int]]],
    target_type_at: dict[tuple[int, int, int], int],
) -> tuple[int, int, int, np.ndarray, list[int]]:
    matches, assignment_cost, assigned = _global_assignment(
        positions, cube_types, targets_by_type, target_index
    )
    direct = sum(
        tuple(map(int, point)) in target_sets[int(cube_types[i])]
        for i, point in enumerate(positions)
    )
    if direct != matches:
        raise RuntimeError("Type-aware match count disagrees with Hungarian assignment.")
    blockers = sum(
        tuple(map(int, point)) in target_type_at
        and target_type_at[tuple(map(int, point))] != int(cube_types[i])
        for i, point in enumerate(positions)
    )
    return int(matches), int(blockers), int(assignment_cost), assigned, [int(direct)]


def _goal_tasks(
    positions: np.ndarray,
    cube_types: np.ndarray,
    assigned: np.ndarray,
    target_sets: list[set[tuple[int, int, int]]],
    target_type_at: dict[tuple[int, int, int], int],
    target_counts: np.ndarray,
) -> list[tuple[float, int, tuple[int, int, int], int | None]]:
    occupancy = {tuple(map(int, p)): i for i, p in enumerate(positions)}
    max_count = max(1, int(target_counts.max()))
    tasks = []
    visited_goals: set[tuple[int, int, int]] = set()
    for cube_id, point in enumerate(positions):
        typ = int(cube_types[cube_id])
        if tuple(map(int, point)) in target_sets[typ]:
            continue
        goal = tuple(map(int, assigned[cube_id]))
        if goal in visited_goals:
            continue
        visited_goals.add(goal)
        occupant = occupancy.get(goal)
        blocked_by = occupant if occupant is not None and occupant != cube_id else None
        rarity = math.sqrt(max_count / max(1, int(target_counts[typ])))
        distance = int(np.abs(positions[cube_id] - assigned[cube_id]).sum())
        priority = 20.0 * rarity if blocked_by is not None else 8.0 * rarity
        priority -= min(distance, 40) * 0.05
        tasks.append((priority, cube_id, goal, blocked_by))
    tasks.sort(key=lambda item: item[0], reverse=True)
    return tasks


def _route_heuristic(point: tuple[int, int, int], goal: tuple[int, int, int]) -> int:
    # Each ESA pivot changes any one coordinate by at most one.
    return max(abs(point[axis] - goal[axis]) for axis in range(3))


def _nearest_target_heuristic(
    point: tuple[int, int, int], goals: tuple[tuple[int, int, int], ...]
) -> int:
    """Admissible Chebyshev lower bound to the nearest target in a goal set."""
    return min(_route_heuristic(point, goal) for goal in goals)


def _astar_single_cube(
    base_positions: np.ndarray,
    cube_id: int,
    goal_test: Callable[[tuple[int, int, int]], bool],
    heuristic: Callable[[tuple[int, int, int]], int],
    max_depth: int,
    max_nodes: int,
    stats: dict[str, int],
    global_limit: int,
    started: float,
    time_limit: float,
) -> tuple[tuple[tuple[int, int], ...] | None, int]:
    """A* over one cube's coordinate while all other cubes remain fixed.

    A real ESA simulator checks each edge.  It is reset to the parent node
    after every accepted edge probe, so sibling checks cannot inherit cache state.
    Rejected calls leave ESA positions unchanged by the official implementation.
    """
    start_point = tuple(map(int, base_positions[cube_id]))
    if goal_test(start_point):
        return (), 0
    frontier: list[tuple[int, int, int, tuple[int, int, int], tuple[int, ...]]] = []
    serial = 0
    heapq.heappush(frontier, (heuristic(start_point), 0, serial, start_point, ()))
    best_depth = {start_point: 0}
    simulator = ProgrammableCubes(base_positions.copy())
    expanded = 0
    while frontier and expanded < max_nodes:
        if stats["proposals"] >= global_limit or perf_counter() - started >= time_limit:
            break
        _, depth, _, point, path = heapq.heappop(frontier)
        if best_depth.get(point) != depth or depth >= max_depth:
            continue
        node_positions = base_positions.copy()
        node_positions[cube_id] = point
        simulator.reset(node_positions)
        expanded += 1
        stats["route_nodes_expanded"] += 1
        for move_id in range(6):
            if stats["proposals"] >= global_limit or perf_counter() - started >= time_limit:
                break
            stats["proposals"] += 1
            result = simulator.apply_single_update_step(cube_id, move_id)
            if result == 0:
                stats["rejected_proposals"] += 1
                continue
            if result != 1:
                raise RuntimeError(f"Unexpected ESA movement result {result!r}.")
            stats["legal_proposals"] += 1
            next_point = tuple(map(int, simulator.cube_position[cube_id]))
            next_path = path + (move_id,)
            # Restore the parent before any other action probe.
            simulator.reset(node_positions)
            if goal_test(next_point):
                return tuple((cube_id, command) for command in next_path), expanded
            next_depth = depth + 1
            if next_depth <= max_depth and next_depth < best_depth.get(next_point, 10**9):
                best_depth[next_point] = next_depth
                serial += 1
                priority = next_depth + heuristic(next_point)
                heapq.heappush(frontier, (priority, next_depth, serial, next_point, next_path))
    return None, expanded


def _near_goal_cube_ids(
    positions: np.ndarray,
    goal: tuple[int, int, int],
    occupancy: dict[tuple[int, int, int], int],
    exclude: set[int],
) -> list[int]:
    candidates: set[int] = set()
    for dx, dy, dz in OFFSETS:
        point = (goal[0] + dx, goal[1] + dy, goal[2] + dz)
        cube_id = occupancy.get(point)
        if cube_id is not None and cube_id not in exclude:
            candidates.add(cube_id)
    return sorted(candidates, key=lambda i: int(np.abs(positions[i] - goal).sum()))


def _commit_path(
    simulator: ProgrammableCubes,
    moves: list[tuple[int, int]],
    path: tuple[tuple[int, int], ...],
    max_commands: int,
    stats: dict[str, int],
) -> bool:
    if len(moves) + len(path) > max_commands:
        return False
    for cube_id, move_id in path:
        if simulator.apply_single_update_step(cube_id, move_id) != 1:
            raise RuntimeError("A path produced by simulator-backed A* failed on commit.")
        moves.append((cube_id, move_id))
        stats["committed_commands"] += 1
    return True


def _run(args: argparse.Namespace) -> Path:
    started = perf_counter()
    rng = np.random.default_rng(args.seed)
    udp = programmable_cubes_UDP(args.problem)
    setup = udp.setup
    cube_count = int(setup["num_cubes"])
    type_count = int(setup["num_cube_types"])
    max_commands = int(setup["max_cmds"])
    data_dir = Path(setup["path"])
    initial_path = data_dir / "Initial_Config.npy"
    target_path = data_dir / "Target_Config.npy"
    initial_positions = np.load(initial_path)
    initial_types = np.load(data_dir / "Initial_Cube_Types.npy")
    target_positions = np.load(target_path)
    target_types = np.load(data_dir / "Target_Cube_Types.npy")
    if not np.array_equal(np.bincount(initial_types), np.bincount(target_types)):
        raise RuntimeError("Official initial/target cube-type counts do not match.")
    targets_by_type = [target_positions[target_types == t] for t in range(type_count)]
    target_sets = [
        {tuple(map(int, point)) for point in targets_by_type[t]} for t in range(type_count)
    ]
    target_index = [
        {tuple(map(int, point)): i for i, point in enumerate(targets_by_type[t])}
        for t in range(type_count)
    ]
    target_type_at = {
        tuple(map(int, point)): int(target_types[i])
        for i, point in enumerate(target_positions)
    }
    target_counts = np.bincount(target_types, minlength=type_count)

    start_path = args.start_result
    if not start_path.is_absolute():
        start_path = PROJECT_DIR / start_path
    source = json.loads(start_path.read_text(encoding="utf-8"))
    if str(source.get("scenario", "")).lower() != args.problem.lower():
        raise ValueError("Warm-start result is for a different scenario.")
    # Accept both this planner's historical ``best`` schema and the verified
    # result schema used by the newer checkpointed planners. This lets a
    # current independently verified warm start be used without rewriting its
    # chromosome or result JSON.
    best_data = source.get("best", source.get("best_verified_official_result"))
    if not isinstance(best_data, dict):
        raise ValueError("Warm-start result has no supported best-result object.")
    values = np.asarray(best_data["chromosome"], dtype=np.int64)
    marker = np.flatnonzero(values == -1)
    if len(marker) != 1 or int(marker[0]) != len(values) - 1 or int(marker[0]) % 2:
        raise ValueError("Warm-start chromosome has an invalid ESA terminator.")
    warm_count = int(marker[0] // 2)
    if warm_count > max_commands:
        raise ValueError("Warm start exceeds the official command limit.")
    moves = [(int(values[2*i]), int(values[2*i+1])) for i in range(warm_count)]
    current_positions = _replay(initial_positions, moves)
    if not np.array_equal(current_positions, np.asarray(best_data["final_positions"], dtype=np.int64)):
        raise RuntimeError("Warm-start replay disagrees with its saved final positions.")

    baseline_fitness = float(udp.fitness(_flat([]))[0])
    current_matches, current_blockers, current_cost, current_assignment, _ = _measure(
        current_positions, initial_types, targets_by_type, target_index,
        target_sets, target_type_at,
    )
    best_positions = current_positions.copy()
    best_moves = tuple(moves)
    best_matches, best_blockers, best_cost = current_matches, current_blockers, current_cost
    stats = {
        "proposals": 0,
        "legal_proposals": 0,
        "rejected_proposals": 0,
        "route_nodes_expanded": 0,
        "route_plans_attempted": 0,
        "route_plans_found": 0,
        "alternate_target_routes": 0,
        "parking_plans_found": 0,
        "committed_commands": 0,
        "temporary_relocations": 0,
        "fallback_moves": 0,
        "assignment_evaluations": 1,
        "restarts_to_best": 0,
        "tabu_states_skipped": 0,
        "reset_calls_after_probes": 0,
    }
    tabu_queue: deque[bytes] = deque([_digest(current_positions)])
    tabu = {_digest(current_positions)}
    scratch = ProgrammableCubes(current_positions.copy())
    stagnant = 0
    stop_reason = "proposal_limit"
    last_goal: tuple[int, int, int] | None = None

    def evaluate_and_save() -> bool:
        nonlocal current_positions, current_matches, current_blockers, current_cost
        nonlocal current_assignment, best_positions, best_moves, best_matches, best_blockers, best_cost
        current_positions = scratch.cube_position.copy()
        current_matches, current_blockers, current_cost, current_assignment, _ = _measure(
            current_positions, initial_types, targets_by_type, target_index,
            target_sets, target_type_at,
        )
        stats["assignment_evaluations"] += 1
        digest = _digest(current_positions)
        rank = (current_matches, -current_blockers, -current_cost, -len(moves))
        best_rank = (best_matches, -best_blockers, -best_cost, -len(best_moves))
        if rank > best_rank:
            best_positions = current_positions.copy()
            best_moves = tuple(moves)
            best_matches, best_blockers, best_cost = current_matches, current_blockers, current_cost
            tabu.add(digest)
            tabu_queue.append(digest)
            return True
        if digest not in tabu:
            tabu.add(digest)
            tabu_queue.append(digest)
        while len(tabu_queue) > 2000:
            old = tabu_queue.popleft()
            tabu.discard(old)
        return False

    while (
        stats["proposals"] < args.max_proposals
        and perf_counter() - started < args.time_limit_seconds
        and best_matches < cube_count
    ):
        # Rebuild the real working simulator at the exact current state each round.
        scratch.reset(current_positions.copy())
        occupancy = {tuple(map(int, point)): i for i, point in enumerate(current_positions)}
        open_targets_by_type = [
            tuple(
                tuple(map(int, point))
                for point in targets_by_type[typ]
                if tuple(map(int, point)) not in occupancy
            )
            for typ in range(type_count)
        ]
        tasks = _goal_tasks(
            current_positions, initial_types, current_assignment, target_sets,
            target_type_at, target_counts,
        )
        if not tasks:
            break
        moved = False
        attempted_tasks = 0
        blocked_tasks: list[tuple[float, int, tuple[int, int, int], int | None]] = []
        for _, cube_id, goal, blocked_by in tasks:
            if attempted_tasks >= args.route_goals_per_round:
                break
            if stats["proposals"] >= args.max_proposals or perf_counter() - started >= args.time_limit_seconds:
                break
            if blocked_by is not None and args.goal_policy == "assigned":
                blocked_tasks.append((0.0, cube_id, goal, blocked_by))
                continue
            attempted_tasks += 1
            stats["route_plans_attempted"] += 1
            if args.goal_policy == "any_unoccupied":
                route_goals = open_targets_by_type[int(initial_types[cube_id])]
                if not route_goals:
                    continue
                route_goal_set = frozenset(route_goals)
                goal_test = lambda point, valid=route_goal_set: point in valid
                heuristic = lambda point, valid=route_goals: _nearest_target_heuristic(point, valid)
            else:
                goal_test = lambda point, target=goal: point == target
                heuristic = lambda point, target=goal: _route_heuristic(point, target)
            path, _ = _astar_single_cube(
                current_positions, cube_id,
                goal_test,
                heuristic,
                args.route_max_depth, args.route_max_nodes, stats,
                args.max_proposals, started, args.time_limit_seconds,
            )
            if path:
                stats["route_plans_found"] += 1
                if not _commit_path(scratch, moves, path, max_commands, stats):
                    continue
                moved = True
                last_goal = tuple(map(int, scratch.cube_position[cube_id]))
                if args.goal_policy == "any_unoccupied" and last_goal != goal:
                    stats["alternate_target_routes"] += 1
                improved = evaluate_and_save()
                stagnant = 0 if improved else stagnant + 1
                break
        if moved:
            continue

        # Find an occupied wrong-type goal or a cube in the pivot neighbourhood,
        # then plan a legal route to a non-target parking coordinate.
        chosen_goal = blocked_tasks[0][2] if blocked_tasks else (tasks[0][2] if tasks else last_goal)
        if chosen_goal is None:
            break
        candidate_ids: list[int] = []
        direct_blocker = occupancy.get(chosen_goal)
        if direct_blocker is not None and tuple(map(int, current_positions[direct_blocker])) in target_type_at:
            if int(initial_types[direct_blocker]) != target_type_at[chosen_goal]:
                candidate_ids.append(direct_blocker)
        candidate_ids.extend(_near_goal_cube_ids(
            current_positions, chosen_goal, occupancy,
            {tasks[0][1]} if tasks else set(),
        ))
        candidate_ids = list(dict.fromkeys(candidate_ids))
        candidate_ids.sort(key=lambda i: (
            tuple(map(int, current_positions[i])) not in target_sets[int(initial_types[i])],
            tuple(map(int, current_positions[i])) == chosen_goal,
            -int(np.abs(current_positions[i] - np.asarray(chosen_goal)).sum()),
        ), reverse=True)

        for cube_id in candidate_ids[:12]:
            if stats["proposals"] >= args.max_proposals or perf_counter() - started >= args.time_limit_seconds:
                break
            start_point = tuple(map(int, current_positions[cube_id]))
            start_distance = sum(abs(start_point[a] - chosen_goal[a]) for a in range(3))
            def parking_test(point: tuple[int, int, int]) -> bool:
                distance = sum(abs(point[a] - chosen_goal[a]) for a in range(3))
                return point not in target_type_at and distance >= start_distance + 1
            stats["route_plans_attempted"] += 1
            path, _ = _astar_single_cube(
                current_positions, cube_id, parking_test,
                lambda point, origin=start_distance, goal=chosen_goal: max(
                    0, math.ceil((origin + 1 - sum(abs(point[a] - goal[a]) for a in range(3))) / 2)
                ),
                args.parking_max_depth, args.parking_max_nodes, stats,
                args.max_proposals, started, args.time_limit_seconds,
            )
            if path:
                stats["parking_plans_found"] += 1
                if not _commit_path(scratch, moves, path, max_commands, stats):
                    continue
                stats["temporary_relocations"] += 1
                moved = True
                last_goal = chosen_goal
                improved = evaluate_and_save()
                stagnant = 0 if improved else stagnant + 1
                break
        if moved:
            if stagnant >= args.restart_after:
                scratch.reset(best_positions.copy())
                current_positions = best_positions.copy()
                moves = list(best_moves)
                current_matches, current_blockers, current_cost, current_assignment, _ = _measure(
                    current_positions, initial_types, targets_by_type, target_index,
                    target_sets, target_type_at,
                )
                stats["assignment_evaluations"] += 1
                stats["restarts_to_best"] += 1
                stagnant = 0
            continue

        # If bounded A* cannot route or park a cube, test a small local set of
        # one-step obstruction moves.  This remains a destroy step: it may reduce
        # the match count temporarily if it clears a target's local pivot space.
        fallback_ids = candidate_ids[:12] or [int(i) for i in np.flatnonzero(
            [tuple(map(int, p)) not in target_sets[int(initial_types[j])] for j, p in enumerate(current_positions)]
        )[:12]]
        best_action: tuple[float, int, int, np.ndarray] | None = None
        base_matches, base_blockers, base_cost, base_assigned, _ = _measure(
            current_positions, initial_types, targets_by_type, target_index,
            target_sets, target_type_at,
        )
        for cube_id in fallback_ids:
            old_pos = current_positions[cube_id].copy()
            typ = int(initial_types[cube_id])
            old_key = tuple(map(int, old_pos))
            was_correct = old_key in target_sets[typ]
            old_blocker = old_key in target_type_at and target_type_at[old_key] != typ
            old_assigned_dist = int(np.abs(old_pos - base_assigned[cube_id]).sum())
            old_goal_dist = sum(abs(int(old_pos[a]) - chosen_goal[a]) for a in range(3))
            scratch.reset(current_positions.copy())
            for move_id in range(6):
                if stats["proposals"] >= args.max_proposals or perf_counter() - started >= args.time_limit_seconds:
                    break
                stats["proposals"] += 1
                result = scratch.apply_single_update_step(cube_id, move_id)
                if result == 0:
                    stats["rejected_proposals"] += 1
                    continue
                if result != 1:
                    raise RuntimeError(f"Unexpected ESA result {result!r}.")
                stats["legal_proposals"] += 1
                new_pos = scratch.cube_position[cube_id].copy()
                new_key = tuple(map(int, new_pos))
                if new_key in target_type_at and target_type_at[new_key] != typ:
                    scratch.reset(current_positions.copy())
                    stats["reset_calls_after_probes"] += 1
                    continue
                new_correct = new_key in target_sets[typ]
                new_blocker = new_key in target_type_at and target_type_at[new_key] != typ
                new_assigned_dist = int(np.abs(new_pos - base_assigned[cube_id]).sum())
                new_goal_dist = sum(abs(int(new_pos[a]) - chosen_goal[a]) for a in range(3))
                match_delta = int(new_correct) - int(was_correct)
                blocker_clear = int(old_blocker) - int(new_blocker)
                clearance = new_goal_dist - old_goal_dist
                assignment_delta = new_assigned_dist - old_assigned_dist
                candidate_positions = current_positions.copy()
                candidate_positions[cube_id] = new_pos
                if _digest(candidate_positions) in tabu:
                    stats["tabu_states_skipped"] += 1
                    scratch.reset(current_positions.copy())
                    stats["reset_calls_after_probes"] += 1
                    continue
                # Prefer keeping exact placements, except when moving away from
                # the blocked goal is needed to open a legal route.
                score = 100.0 * match_delta + 30.0 * blocker_clear + 5.0 * clearance - 0.4 * assignment_delta
                allowed = match_delta >= 0 or blocker_clear > 0 or (was_correct and clearance >= 2)
                scratch.reset(current_positions.copy())
                stats["reset_calls_after_probes"] += 1
                if allowed and (best_action is None or score > best_action[0]):
                    best_action = (score, cube_id, move_id, candidate_positions)
            if stats["proposals"] >= args.max_proposals or perf_counter() - started >= args.time_limit_seconds:
                break

        if best_action is not None and len(moves) < max_commands:
            _, cube_id, move_id, candidate_positions = best_action
            if scratch.apply_single_update_step(cube_id, move_id) != 1:
                raise RuntimeError("Selected obstruction move failed when committed.")
            moves.append((cube_id, move_id))
            stats["committed_commands"] += 1
            stats["temporary_relocations"] += 1
            current_positions = scratch.cube_position.copy()
            rank_state = _measure(current_positions, initial_types, targets_by_type,
                                  target_index, target_sets, target_type_at)
            digest = _digest(current_positions)
            if digest in tabu:
                raise RuntimeError("A tabu obstruction state was committed accidentally.")
            tabu.add(digest)
            tabu_queue.append(digest)
            while len(tabu_queue) > 2000:
                tabu.discard(tabu_queue.popleft())
            current_matches, current_blockers, current_cost, current_assignment, _ = rank_state
            stats["assignment_evaluations"] += 1
            rank = (current_matches, -current_blockers, -current_cost, -len(moves))
            best_rank = (best_matches, -best_blockers, -best_cost, -len(best_moves))
            if rank > best_rank:
                best_positions = current_positions.copy()
                best_moves = tuple(moves)
                best_matches, best_blockers, best_cost = current_matches, current_blockers, current_cost
                stagnant = 0
            else:
                stagnant += 1
            if stagnant >= args.restart_after:
                scratch.reset(best_positions.copy())
                current_positions = best_positions.copy()
                moves = list(best_moves)
                current_matches, current_blockers, current_cost, current_assignment, _ = _measure(
                    current_positions, initial_types, targets_by_type, target_index,
                    target_sets, target_type_at,
                )
                stats["assignment_evaluations"] += 1
                stats["restarts_to_best"] += 1
                stagnant = 0
            continue

        # A bounded, legal random walk prevents a dead-end round from looping.
        fallback_moved = False
        for _ in range(min(100, args.max_proposals - stats["proposals"])):
            if perf_counter() - started >= args.time_limit_seconds:
                break
            cube_id = int(rng.integers(cube_count))
            move_id = int(rng.integers(6))
            stats["proposals"] += 1
            result = scratch.apply_single_update_step(cube_id, move_id)
            if result == 0:
                stats["rejected_proposals"] += 1
                continue
            if result != 1:
                raise RuntimeError(f"Unexpected ESA result {result!r}.")
            stats["legal_proposals"] += 1
            candidate_positions = scratch.cube_position.copy()
            if _digest(candidate_positions) in tabu:
                stats["tabu_states_skipped"] += 1
                scratch.reset(current_positions.copy())
                stats["reset_calls_after_probes"] += 1
                continue
            moves.append((cube_id, move_id))
            stats["committed_commands"] += 1
            stats["fallback_moves"] += 1
            current_positions = candidate_positions
            scratch.reset(current_positions.copy())
            current_matches, current_blockers, current_cost, current_assignment, _ = _measure(
                current_positions, initial_types, targets_by_type, target_index,
                target_sets, target_type_at,
            )
            stats["assignment_evaluations"] += 1
            digest = _digest(current_positions)
            tabu.add(digest); tabu_queue.append(digest)
            while len(tabu_queue) > 2000: tabu.discard(tabu_queue.popleft())
            rank = (current_matches, -current_blockers, -current_cost, -len(moves))
            best_rank = (best_matches, -best_blockers, -best_cost, -len(best_moves))
            if rank > best_rank:
                best_positions = current_positions.copy(); best_moves = tuple(moves)
                best_matches, best_blockers, best_cost = current_matches, current_blockers, current_cost
                stagnant = 0
            else:
                stagnant += 1
            fallback_moved = True
            break
        if not fallback_moved:
            # No legal action was found in a bounded random batch.  Reset to the
            # best known state and let the outer budget try a new target ordering.
            scratch.reset(best_positions.copy())
            current_positions = best_positions.copy()
            moves = list(best_moves)
            current_matches, current_blockers, current_cost, current_assignment, _ = _measure(
                current_positions, initial_types, targets_by_type, target_index,
                target_sets, target_type_at,
            )
            stats["assignment_evaluations"] += 1
            stats["restarts_to_best"] += 1

    if best_matches == cube_count:
        stop_reason = "full_target_match"
    elif stats["proposals"] >= args.max_proposals:
        stop_reason = "proposal_limit"
    elif perf_counter() - started >= args.time_limit_seconds:
        stop_reason = "time_limit"
    else:
        stop_reason = "no_legal_moves_in_bounded_fallback"

    best_moves_erased, loops_removed = _loop_erase(initial_positions, best_moves)
    chromosome = _flat(best_moves_erased)
    final_manual = _replay(initial_positions, best_moves_erased)
    if not np.array_equal(final_manual, best_positions):
        raise RuntimeError("Loop-erased route does not match the saved best state.")
    if len(best_moves_erased) > max_commands:
        raise RuntimeError("Final route exceeds ESA's official command limit.")
    fitness = float(udp.fitness(chromosome)[0])
    official_positions = np.asarray(udp.final_cube_positions, dtype=np.int64).copy()
    if not np.array_equal(official_positions, final_manual):
        raise RuntimeError("Official fitness replay differs from the independent replay.")

    by_type: dict[str, dict[str, Any]] = {}
    all_match = True
    for typ in range(type_count):
        final_set = {tuple(map(int, p)) for p in official_positions[initial_types == typ]}
        goal_set = {tuple(map(int, p)) for p in target_positions[target_types == typ]}
        correct = len(final_set & goal_set)
        match = final_set == goal_set
        all_match = all_match and match
        by_type[str(typ)] = {
            "cube_count": int(np.count_nonzero(initial_types == typ)),
            "target_count": len(goal_set),
            "correct_positions": correct,
            "incorrect_positions": len(goal_set) - correct,
            "all_positions_match": match,
        }
    final_matches = sum(item["correct_positions"] for item in by_type.values())
    if final_matches != best_matches:
        raise RuntimeError("Final cube-type counts disagree with the search count.")
    all_match = all_match and final_matches == cube_count
    elapsed = perf_counter() - started
    output_root = args.output_root if args.output_root.is_absolute() else PROJECT_DIR / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = output_root / f"route_{args.problem}_seed_{args.seed}_{stamp}"
    run_dir.mkdir()
    result = {
        "algorithm": "Type-aware single-cube A* routes with legal blocker parking and tabu diversification",
        "scenario": args.problem,
        "seed": args.seed,
        "configuration": {
            "cube_count": cube_count,
            "cube_type_count": type_count,
            "max_commands": max_commands,
            "initial_configuration_file": str(initial_path.resolve()),
            "target_configuration_file": str(target_path.resolve()),
            "initial_cube_type_counts": {str(t): int(np.count_nonzero(initial_types == t)) for t in range(type_count)},
            "target_cube_type_counts": {str(t): int(np.count_nonzero(target_types == t)) for t in range(type_count)},
        },
        "parameters": {
            "max_proposals": args.max_proposals,
            "time_limit_seconds": args.time_limit_seconds,
            "route_max_depth": args.route_max_depth,
            "route_max_nodes": args.route_max_nodes,
            "route_goals_per_round": args.route_goals_per_round,
            "parking_max_depth": args.parking_max_depth,
            "parking_max_nodes": args.parking_max_nodes,
            "restart_after": args.restart_after,
            "goal_policy": args.goal_policy,
            "target_matching": "minimum-cost Hungarian assignment within each cube type",
            "goal_priority": "unmet target cells, type rarity, and wrong-type occupants",
            "parking_goal": "legal non-target coordinate that moves a local obstruction away from the selected goal",
            "movement_validation": "official ProgrammableCubes.apply_single_update_step only",
        },
        "initial": {
            "official_empty_chromosome_fitness": baseline_fitness,
        },
        "warm_start": {
            "result_json": str(start_path.resolve()),
            "commands": warm_count,
            "correct_positions": int(best_data.get(
                "correct_positions", best_data.get("correct_cubes", -1))),
        },
        "best": {
            "fitness": fitness,
            "chromosome": chromosome.tolist(),
            "accepted_movements": len(best_moves_erased),
            "final_positions": official_positions.tolist(),
            "correct_positions": final_matches,
            "incorrect_positions": cube_count - final_matches,
            "all_positions_and_types_match_target": all_match,
            "matches_by_cube_type": by_type,
            "independent_replay_all_moves_accepted": True,
            "manual_and_official_positions_match": True,
            "loop_commands_removed": loops_removed,
        },
        "summary": {
            **stats,
            "fitness_evaluations": 2,
            "baseline_fitness_calls": 1,
            "final_solution_verification_calls": 1,
            "proposal_limit": args.max_proposals,
            "proposal_accounting_consistent": stats["proposals"] == stats["legal_proposals"] + stats["rejected_proposals"],
            "stop_reason": stop_reason,
            "elapsed_seconds": elapsed,
        },
    }
    result_path = run_dir / f"{args.problem.lower()}_seed_{args.seed}.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"{args.problem} seed={args.seed}: {final_matches}/{cube_count} ({100*final_matches/cube_count:.2f}%), "
        f"fitness={fitness:.12f}, commands={len(best_moves_erased)}, proposals={stats['proposals']}, "
        f"rejected={stats['rejected_proposals']}, routes={stats['route_plans_found']}, "
        f"parkings={stats['parking_plans_found']}, stop={stop_reason}, elapsed={elapsed:.2f}s"
    )
    print(f"Saved: {result_path}")
    return result_path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.chdir(ESA_CHALLENGE_DIR)
    _run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
