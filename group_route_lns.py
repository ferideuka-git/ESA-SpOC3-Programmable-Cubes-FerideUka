"""Group-level LNS with legal blocker parking and coordinated beam repair.

Each neighborhood selects a related cube group, may legally park blockers,
then searches multi-cube move sequences within the selected group. Every edge
and committed command is validated by the original ESA simulator.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import csv
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
ESA_CHALLENGE_DIR = PROJECT_DIR / "SpOC3-main" / "Challenge 3 Programmable Cubes"
sys.path.insert(0, str(ESA_CHALLENGE_DIR))

from adaptive_lns import (  # noqa: E402
    PROBLEMS,
    SEEDS,
    SearchState,
    _add_to_archive,
    _checkpoint,
    _choose_group,
    _digest,
    _flat,
    _loop_erase,
    _measure,
    _replay,
    _scenario_parameters,
    _zone,
)
from programmable_cubes_UDP import ProgrammableCubes, programmable_cubes_UDP  # noqa: E402
from target_route_planner import (  # noqa: E402
    _astar_single_cube,
)
from advanced_optimizer import _global_assignment  # noqa: E402

OFFSETS_6 = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


@dataclass
class JointRepairNode:
    """One legal partial configuration inside a coordinated group repair."""

    positions: np.ndarray
    suffix: tuple[tuple[int, int], ...]
    matches: int
    blockers: int
    assignment_proxy: int
    digest: bytes
    last_cube_id: int


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run grouped ruin-and-repair LNS with bounded legal A* cube routes."
    )
    parser.add_argument("--problem", choices=PROBLEMS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--start-result", type=Path, required=True)
    parser.add_argument("--start-mode", choices=("warm", "initial", "mixed"), default="warm")
    parser.add_argument("--max-proposals", type=int, default=5000)
    parser.add_argument("--max-proposals-per-neighborhood", type=int, default=160,
                        help="Hard cap for legal-move probes spent in one destroy/repair neighborhood.")
    parser.add_argument("--destroy-budget-fraction", type=float, default=0.30,
                        help="Maximum share of each neighborhood budget reserved for blocker parking.")
    parser.add_argument("--max-iterations", type=int, default=40)
    parser.add_argument("--time-limit-seconds", type=float, default=120.0)
    parser.add_argument("--archive-size", type=int, default=12)
    parser.add_argument("--restart-after", type=int, default=5)
    parser.add_argument("--repair-depth", type=int, default=None,
                        help="Maximum coordinated-move depth of the group beam repair.")
    parser.add_argument("--repair-width", type=int, default=None,
                        help="Number of diverse joint configurations retained per repair layer.")
    parser.add_argument("--park-nodes", type=int, default=None)
    parser.add_argument("--park-depth", type=int, default=None)
    parser.add_argument("--route-proposals-per-cube", type=int, default=120)
    parser.add_argument("--max-destroy-cubes", type=int, default=None)
    parser.add_argument("--max-repair-cubes", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--minimum-temperature", type=float, default=0.12)
    parser.add_argument("--output-root", type=Path,
                        default=PROJECT_DIR / "results" / "group_route_lns_runs")
    args = parser.parse_args(argv)
    if min(args.max_proposals, args.max_proposals_per_neighborhood, args.max_iterations, args.archive_size, args.restart_after,
           args.route_proposals_per_cube) < 1 or args.time_limit_seconds <= 0:
        parser.error("Search, route, archive, restart, and time budgets must be positive")
    if not 0.1 <= args.destroy_budget_fraction <= 0.6:
        parser.error("--destroy-budget-fraction must be between 0.1 and 0.6")
    if args.repair_depth is not None and args.repair_depth < 1:
        parser.error("--repair-depth must be positive")
    if args.repair_width is not None and args.repair_width < 1:
        parser.error("--repair-width must be positive")
    if args.max_destroy_cubes is not None and args.max_destroy_cubes < 1:
        parser.error("--max-destroy-cubes must be positive")
    if args.max_repair_cubes is not None and args.max_repair_cubes < 1:
        parser.error("--max-repair-cubes must be positive")
    return args


def _profiles(
    positions: np.ndarray,
    cube_types: np.ndarray,
    targets_by_type: list[np.ndarray],
    target_sets: list[set[tuple[int, int, int]]],
    target_type_at: dict[tuple[int, int, int], int],
) -> tuple[dict[tuple[int, int, int], int], np.ndarray, np.ndarray]:
    occupancy = {tuple(map(int, p)): i for i, p in enumerate(positions)}
    exact = np.asarray([
        tuple(map(int, positions[i])) in target_sets[int(cube_types[i])]
        for i in range(len(positions))
    ], dtype=bool)
    wrong = np.asarray([
        tuple(map(int, positions[i])) in target_type_at
        and target_type_at[tuple(map(int, positions[i]))] != int(cube_types[i])
        for i in range(len(positions))
    ], dtype=bool)
    return occupancy, exact, wrong


def _commit_path(
    simulator: ProgrammableCubes,
    path: tuple[tuple[int, int], ...] | None,
    moves: list[tuple[int, int]],
    stats: dict[str, Any],
    max_commands: int,
) -> bool:
    if not path or len(moves) + len(path) > max_commands:
        return False
    for cube_id, move_id in path:
        if simulator.apply_single_update_step(cube_id, move_id) != 1:
            raise RuntimeError("A simulator-validated A* route failed during commit.")
        moves.append((cube_id, move_id))
        stats["committed_route_commands"] += 1
    return True


def _open_targets(
    positions: np.ndarray,
    targets_by_type: list[np.ndarray],
) -> list[tuple[tuple[int, int, int], ...]]:
    occupied = {tuple(map(int, point)) for point in positions}
    return [
        tuple(tuple(map(int, point)) for point in targets if tuple(map(int, point)) not in occupied)
        for targets in targets_by_type
    ]


def _frontier_goals(
    goals: tuple[tuple[int, int, int], ...],
    positions: np.ndarray,
    cube_types: np.ndarray,
    target_sets: list[set[tuple[int, int, int]]],
    focus_zone: int,
    target_center: np.ndarray,
) -> tuple[tuple[int, int, int], ...]:
    occupancy = {tuple(map(int, p)): i for i, p in enumerate(positions)}
    selected = []
    for goal in goals:
        if _zone(goal, target_center) != focus_zone:
            continue
        for dx, dy, dz in OFFSETS_6:
            neighbor = (goal[0] + dx, goal[1] + dy, goal[2] + dz)
            cube_id = occupancy.get(neighbor)
            if cube_id is not None and neighbor in target_sets[int(cube_types[cube_id])]:
                selected.append(goal)
                break
    return tuple(selected)


def _joint_group_repair(
    base_positions: np.ndarray,
    repair_ids: list[int],
    cube_types: np.ndarray,
    target_sets: list[set[tuple[int, int, int]]],
    target_type_at: dict[tuple[int, int, int], int],
    assigned_targets: np.ndarray,
    width: int,
    depth_limit: int,
    stats: dict[str, Any],
    proposal_limit: int,
    started: float,
    time_limit: float,
    preserve_match_diversity: bool = False,
) -> tuple[tuple[tuple[int, int], ...] | None, np.ndarray | None]:
    """Search legal, coordinated move sequences over all selected repair cubes.

    This group beam can temporarily move one member to let another member move.
    It keeps all non-selected cubes fixed and validates every action with ESA.
    The per-cube target assignment is a fixed Hungarian assignment from the
    destroy phase; its updated Manhattan sum is a search proxy. Exact type-aware
    matches and the final global assignment are recomputed after the macro.
    """
    root_matches = sum(
        tuple(map(int, base_positions[i])) in target_sets[int(cube_types[i])]
        for i in range(len(base_positions))
    )
    root_blockers = sum(
        tuple(map(int, point)) in target_type_at
        and target_type_at[tuple(map(int, point))] != int(cube_types[i])
        for i, point in enumerate(base_positions)
    )
    root = JointRepairNode(
        positions=base_positions.copy(),
        suffix=(),
        matches=int(root_matches),
        blockers=int(root_blockers),
        assignment_proxy=int(np.abs(base_positions - assigned_targets).sum()),
        digest=_digest(base_positions),
        last_cube_id=-1,
    )
    beam = [root]
    seen = {root.digest}
    best_node: JointRepairNode | None = None
    simulator = ProgrammableCubes(base_positions.copy())

    def rank(node: JointRepairNode) -> tuple[int, int, int, int]:
        return (node.matches, -node.blockers, -node.assignment_proxy, -len(node.suffix))

    for _ in range(depth_limit):
        if stats["proposals"] >= proposal_limit or perf_counter() - started >= time_limit:
            break
        candidates: list[JointRepairNode] = []
        for parent in beam:
            if stats["proposals"] >= proposal_limit or perf_counter() - started >= time_limit:
                break
            stats["route_nodes_expanded"] += 1
            simulator.reset(parent.positions.copy())
            for cube_id in repair_ids:
                if stats["proposals"] >= proposal_limit or perf_counter() - started >= time_limit:
                    break
                old_position = parent.positions[cube_id].copy()
                old_key = tuple(map(int, old_position))
                cube_type = int(cube_types[cube_id])
                old_exact = old_key in target_sets[cube_type]
                old_blocker = old_key in target_type_at and target_type_at[old_key] != cube_type
                old_distance = int(np.abs(old_position - assigned_targets[cube_id]).sum())
                for move_id in range(6):
                    if stats["proposals"] >= proposal_limit or perf_counter() - started >= time_limit:
                        break
                    if parent.suffix and parent.suffix[-1][0] == cube_id and parent.suffix[-1][1] == (move_id ^ 1):
                        continue
                    stats["proposals"] += 1
                    result = simulator.apply_single_update_step(cube_id, move_id)
                    if result == 0:
                        stats["rejected_proposals"] += 1
                        continue
                    if result != 1:
                        raise RuntimeError(f"Unexpected ESA movement result {result!r} in group repair.")
                    stats["legal_proposals"] += 1
                    destination = simulator.cube_position[cube_id].copy()
                    destination_key = tuple(map(int, destination))
                    new_exact = destination_key in target_sets[cube_type]
                    new_blocker = destination_key in target_type_at and target_type_at[destination_key] != cube_type
                    new_distance = int(np.abs(destination - assigned_targets[cube_id]).sum())
                    next_positions = parent.positions.copy()
                    next_positions[cube_id] = destination
                    digest = _digest(next_positions)
                    if digest not in seen:
                        seen.add(digest)
                        child = JointRepairNode(
                            positions=next_positions,
                            suffix=parent.suffix + ((cube_id, move_id),),
                            matches=parent.matches + int(new_exact) - int(old_exact),
                            blockers=parent.blockers + int(new_blocker) - int(old_blocker),
                            assignment_proxy=parent.assignment_proxy - old_distance + new_distance,
                            digest=digest,
                            last_cube_id=cube_id,
                        )
                        candidates.append(child)
                        if best_node is None or rank(child) > rank(best_node):
                            best_node = child
                    # Restore the exact parent before probing the next edge.
                    simulator.reset(parent.positions.copy())
                simulator.reset(parent.positions.copy())

        if not candidates:
            break
        candidates.sort(key=rank, reverse=True)
        selected: list[JointRepairNode] = []
        selected_digests: set[bytes] = set()
        selected_cubes: set[int] = set()
        if preserve_match_diversity:
            # Reserve part of each layer for temporary setbacks. A route may
            # need to move an already-correct cube away before it can free a
            # neighboring target, so keeping only the highest match count can
            # prune every useful unblocking prefix immediately.
            elite_width = max(1, width // 2)
            for candidate in candidates:
                if candidate.digest in selected_digests or candidate.last_cube_id in selected_cubes:
                    continue
                selected.append(candidate)
                selected_digests.add(candidate.digest)
                selected_cubes.add(candidate.last_cube_id)
                if len(selected) >= elite_width:
                    break
            lower_match_bands = sorted(
                {candidate.matches for candidate in candidates if candidate.matches < root_matches},
                reverse=True,
            )
            for match_band in lower_match_bands:
                if len(selected) >= width:
                    break
                for candidate in candidates:
                    if candidate.matches != match_band:
                        continue
                    if candidate.digest in selected_digests or candidate.last_cube_id in selected_cubes:
                        continue
                    selected.append(candidate)
                    selected_digests.add(candidate.digest)
                    selected_cubes.add(candidate.last_cube_id)
                    break
        else:
            # Default behavior stays unchanged for existing group-route runs.
            # First retain states whose last action moved different group members.
            for candidate in candidates:
                if candidate.digest in selected_digests or candidate.last_cube_id in selected_cubes:
                    continue
                selected.append(candidate)
                selected_digests.add(candidate.digest)
                selected_cubes.add(candidate.last_cube_id)
                if len(selected) >= width:
                    break
        for candidate in candidates:
            if len(selected) >= width:
                break
            if candidate.digest not in selected_digests:
                selected.append(candidate)
                selected_digests.add(candidate.digest)
        beam = selected

    if best_node is None:
        return None, None
    return best_node.suffix, best_node.positions.copy()


def _choose_enterprise_region_group(
    state: SearchState,
    rng: np.random.Generator,
    cube_types: np.ndarray,
    target_positions: np.ndarray,
    target_types: np.ndarray,
    target_sets: list[set[tuple[int, int, int]]],
    target_type_at: dict[tuple[int, int, int], int],
    target_center: np.ndarray,
    offsets: tuple[tuple[int, int, int], ...],
) -> tuple[list[int], int, tuple[int, int, int]]:
    """Choose an Enterprise region from target conflicts, then gather its blockers.

    This is a deterministic-structure, stochastic-tie hierarchical selector:
    zones with more missing cells and wrong-type occupants receive greater
    weight; the selected group contains nearby blockers and cubes assigned to
    that target region.
    """
    positions = state.positions
    occupancy = {tuple(map(int, point)): i for i, point in enumerate(positions)}
    exact = np.asarray([
        tuple(map(int, positions[i])) in target_sets[int(cube_types[i])]
        for i in range(len(positions))
    ], dtype=bool)
    wrong = np.asarray([
        tuple(map(int, positions[i])) in target_type_at
        and target_type_at[tuple(map(int, positions[i]))] != int(cube_types[i])
        for i in range(len(positions))
    ], dtype=bool)
    missing_by_zone: dict[int, list[tuple[tuple[int, int, int], int, int | None]]] = {
        zone: [] for zone in range(8)
    }
    for point_array, target_type_value in zip(target_positions, target_types):
        point = tuple(map(int, point_array))
        occupant = occupancy.get(point)
        if occupant is not None and int(cube_types[occupant]) == int(target_type_value):
            continue
        zone = _zone(point, target_center)
        missing_by_zone[zone].append((point, int(target_type_value), occupant))
    weights = np.zeros(8, dtype=float)
    for zone, items in missing_by_zone.items():
        for goal, goal_type, occupant in items:
            wrong_occupant = occupant is not None and int(cube_types[occupant]) != goal_type
            adjacent = sum(
                (goal[0] + dx, goal[1] + dy, goal[2] + dz) in occupancy
                for dx, dy, dz in offsets
            )
            weights[zone] += 1.0 + 5.0 * wrong_occupant + 0.01 * adjacent
    if weights.sum() <= 0:
        weights[:] = 1.0
    focus_zone = int(rng.choice(8, p=weights / weights.sum()))
    focus_items = missing_by_zone[focus_zone]
    if focus_items:
        goal_weights = np.asarray([
            1.0
            + 5.0 * (occupant is not None and int(cube_types[occupant]) != goal_type)
            + 0.02 * sum(
                (goal[0] + dx, goal[1] + dy, goal[2] + dz) in occupancy
                for dx, dy, dz in offsets
            )
            for goal, goal_type, occupant in focus_items
        ], dtype=float)
        focus_goal = focus_items[int(rng.choice(len(focus_items), p=goal_weights / goal_weights.sum()))][0]
    else:
        misplaced = np.flatnonzero(~exact)
        focus_goal = tuple(map(int, state.assigned_targets[int(rng.choice(misplaced))])) if misplaced.size else tuple(map(int, positions[0]))

    nearby_ids: set[int] = set()
    for dx, dy, dz in offsets:
        cube_id = occupancy.get((focus_goal[0] + dx, focus_goal[1] + dy, focus_goal[2] + dz))
        if cube_id is not None:
            nearby_ids.add(cube_id)
    direct_occupant = occupancy.get(focus_goal)
    if direct_occupant is not None:
        nearby_ids.add(direct_occupant)
    blocker_ids = [
        int(i) for i in np.flatnonzero(wrong)
        if _zone(tuple(map(int, positions[i])), target_center) == focus_zone
    ]
    assigned_region_ids = [
        i for i in np.flatnonzero(~exact)
        if _zone(tuple(map(int, state.assigned_targets[i])), target_center) == focus_zone
    ]
    prioritized = list(dict.fromkeys(
        blocker_ids + sorted(nearby_ids)
        + sorted(assigned_region_ids,
                 key=lambda i: int(np.abs(positions[i] - state.assigned_targets[i]).sum()))
        + [int(i) for i in np.flatnonzero(~exact)]
    ))
    desired = min(64, max(24, int(rng.integers(24, 65))))
    if len(prioritized) > desired:
        fixed = list(dict.fromkeys(blocker_ids + sorted(nearby_ids)))[:desired]
        remaining = [i for i in prioritized if i not in fixed]
        take = desired - len(fixed)
        if take > 0 and remaining:
            distances = np.asarray([
                1.0 + max(0.0, float(np.abs(positions[i] - state.assigned_targets[i]).sum()) / 20.0)
                for i in remaining
            ], dtype=float)
            selected = rng.choice(remaining, size=min(take, len(remaining)), replace=False,
                                  p=distances / distances.sum())
            fixed.extend(int(i) for i in selected)
        prioritized = fixed
    return prioritized, focus_zone, focus_goal


def _run(args: argparse.Namespace) -> Path:
    os.chdir(ESA_CHALLENGE_DIR)
    started = perf_counter()
    rng = np.random.default_rng(args.seed)
    udp = programmable_cubes_UDP(args.problem)
    setup = udp.setup
    cube_count = int(setup["num_cubes"])
    type_count = int(setup["num_cube_types"])
    official_limit = int(setup["max_cmds"])
    data_dir = Path(setup["path"])
    initial = np.load(data_dir / "Initial_Config.npy")
    cube_types = np.load(data_dir / "Initial_Cube_Types.npy")
    target_positions = np.load(data_dir / "Target_Config.npy")
    target_types = np.load(data_dir / "Target_Cube_Types.npy")
    if initial.shape != (cube_count, 3) or target_positions.shape != (cube_count, 3):
        raise RuntimeError("Official scenario arrays disagree with setup metadata.")
    if not np.array_equal(np.bincount(cube_types), np.bincount(target_types)):
        raise RuntimeError("Initial and target type counts differ.")

    targets_by_type = [target_positions[target_types == t] for t in range(type_count)]
    target_sets = [{tuple(map(int, p)) for p in targets_by_type[t]} for t in range(type_count)]
    target_index = [
        {tuple(map(int, p)): index for index, p in enumerate(targets_by_type[t])}
        for t in range(type_count)
    ]
    target_type_at = {
        tuple(map(int, point)): int(target_types[i]) for i, point in enumerate(target_positions)
    }
    target_center = target_positions.astype(float).mean(axis=0)
    target_zones = {
        tuple(map(int, point)): _zone(tuple(map(int, point)), target_center)
        for point in target_positions
    }
    scenario = _scenario_parameters(args.problem, argparse.Namespace(
        group_min=None, group_max=None, macro_min_moves=None, macro_max_moves=None,
        destroy_fraction=None, initial_temperature=None,
    ))
    route_defaults = {
        "ISS": {"park_depth": 8, "park_nodes": 20,
                "repair_depth": 5, "repair_width": 4,
                "destroy_cubes": 3, "repair_cubes": 4, "temperature": 2.0},
        "JWST": {"park_depth": 7, "park_nodes": 18,
                 "repair_depth": 4, "repair_width": 3,
                 "destroy_cubes": 5, "repair_cubes": 6, "temperature": 2.6},
        "Enterprise": {"park_depth": 6, "park_nodes": 16,
                       "repair_depth": 3, "repair_width": 3,
                       "destroy_cubes": 6, "repair_cubes": 8, "temperature": 2.2},
    }[args.problem]
    park_depth = args.park_depth or int(route_defaults["park_depth"])
    park_nodes = args.park_nodes or int(route_defaults["park_nodes"])
    repair_depth = args.repair_depth or int(route_defaults["repair_depth"])
    repair_width = args.repair_width or int(route_defaults["repair_width"])
    destroy_limit = args.max_destroy_cubes or int(route_defaults["destroy_cubes"])
    repair_limit = args.max_repair_cubes or int(route_defaults["repair_cubes"])
    temperature0 = args.temperature if args.temperature is not None else float(route_defaults["temperature"])

    initial_state = _measure(
        initial, (), cube_types, targets_by_type, target_index, target_sets,
        target_type_at, adaptive_lns_offsets(),
    )
    start_path = args.start_result if args.start_result.is_absolute() else PROJECT_DIR / args.start_result
    source = json.loads(start_path.read_text(encoding="utf-8"))
    if str(source.get("scenario", "")).lower() != args.problem.lower():
        raise ValueError("Warm start belongs to another scenario.")
    warm_moves = _read_moves(source["best"]["chromosome"], official_limit)
    warm_positions = _replay(initial, warm_moves)
    if not np.array_equal(warm_positions, np.asarray(source["best"]["final_positions"], dtype=np.int64)):
        raise RuntimeError("Warm-start route did not replay to its saved positions.")
    warm_state = _measure(
        warm_positions, warm_moves, cube_types, targets_by_type, target_index,
        target_sets, target_type_at, adaptive_lns_offsets(),
    )
    if args.start_mode == "initial":
        current = initial_state
    elif args.start_mode == "mixed":
        current = warm_state if rng.random() < 0.5 else initial_state
    else:
        current = warm_state
    search_start_matches = current.matches
    best = max((initial_state, warm_state), key=lambda state: state.rank())
    archive: list[SearchState] = []
    archive = _add_to_archive(archive, best, args.archive_size, (initial_state, warm_state, current))

    baseline_fitness = float(udp.fitness(_flat([]))[0])
    output_root = args.output_root if args.output_root.is_absolute() else PROJECT_DIR / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = output_root / f"group_route_lns_{args.problem}_seed_{args.seed}_{stamp}"
    run_dir.mkdir()
    checkpoint_path = run_dir / "best_checkpoint.json"
    progress_path = run_dir / "progress.csv"
    _checkpoint(checkpoint_path, best, args.problem, args.seed, 0)

    destroy_ops = ("evacuate_blocker_cluster", "free_target_shell", "regional_group")
    repair_ops = ("assigned_goals", "open_same_type_goals", "target_frontier")
    destroy_weights = {name: 1.0 for name in destroy_ops}
    repair_weights = {name: 1.0 for name in repair_ops}
    stats: dict[str, Any] = {
        "proposals": 0,
        "legal_proposals": 0,
        "rejected_proposals": 0,
        "iterations": 0,
        "group_candidates": 0,
        "destroy_members_attempted": 0,
        "parking_routes_attempted": 0,
        "parking_routes_found": 0,
        "repair_members_attempted": 0,
        "repair_routes_attempted": 0,
        "repair_routes_found": 0,
        "joint_repair_searches": 0,
        "joint_repair_paths_found": 0,
        "route_nodes_expanded": 0,
        "committed_route_commands": 0,
        "assignment_evaluations": 2,
        "annealing_accepts": 0,
        "annealing_rejections": 0,
        "archive_restarts": 0,
        "archive_duplicate_states": 0,
        "global_best_rank_improvements": 0,
        "destroy_operator_uses": {name: 0 for name in destroy_ops},
        "repair_operator_uses": {name: 0 for name in repair_ops},
        "operator_rewards": {"destroy": {name: 0.0 for name in destroy_ops},
                             "repair": {name: 0.0 for name in repair_ops}},
    }
    alpha = 0.25
    stagnation = 0
    simulator = ProgrammableCubes(initial.copy())
    stop_reason = "proposal_limit"
    progress_fields = ["iteration", "proposals", "legal", "rejected", "destroy_op", "repair_op",
                       "group_size", "parking_routes", "repair_routes", "macro_commands",
                       "candidate_matches", "current_matches", "best_matches", "candidate_blockers",
                       "candidate_assignment_cost", "temperature", "accepted", "new_best_rank",
                       "archive_size"]

    with progress_path.open("w", encoding="utf-8", newline="") as progress_file:
        writer = csv.DictWriter(progress_file, fieldnames=progress_fields)
        writer.writeheader()
        progress_file.flush()
        while (
            stats["proposals"] < args.max_proposals
            and stats["iterations"] < args.max_iterations
            and perf_counter() - started < args.time_limit_seconds
            and best.matches < cube_count
        ):
            stats["iterations"] += 1
            iteration = stats["iterations"]
            neighborhood_start = stats["proposals"]
            neighborhood_limit = min(
                args.max_proposals,
                neighborhood_start + args.max_proposals_per_neighborhood,
            )
            neighborhood_budget = neighborhood_limit - neighborhood_start
            destroy_limit_proposals = neighborhood_start + int(
                neighborhood_budget * args.destroy_budget_fraction
            )
            if stagnation >= args.restart_after or rng.random() < 0.12:
                scores = np.asarray([
                    0.4 + state.matches - 0.25 * state.blockers
                    - 0.02 * state.assignment_cost / max(1, cube_count)
                    for state in archive
                ], dtype=float)
                scores -= scores.max()
                probs = np.exp(scores / 2.0)
                probs /= probs.sum()
                current = archive[int(rng.choice(len(archive), p=probs))]
                stats["archive_restarts"] += 1
                stagnation = 0

            dprob = np.asarray([destroy_weights[name] for name in destroy_ops], dtype=float)
            rprob = np.asarray([repair_weights[name] for name in repair_ops], dtype=float)
            dprob /= dprob.sum(); rprob /= rprob.sum()
            destroy_op = destroy_ops[int(rng.choice(len(destroy_ops), p=dprob))]
            repair_op = repair_ops[int(rng.choice(len(repair_ops), p=rprob))]
            stats["destroy_operator_uses"][destroy_op] += 1
            stats["repair_operator_uses"][repair_op] += 1

            parent = current
            simulator.reset(parent.positions.copy())
            group_operator = {
                "evacuate_blocker_cluster": "blocker_cluster",
                "free_target_shell": "regional_cluster",
                "regional_group": "random_cluster",
            }[destroy_op]
            if args.problem == "Enterprise":
                group, focus_zone, focus_goal = _choose_enterprise_region_group(
                    parent, rng, cube_types, target_positions, target_types,
                    target_sets, target_type_at, target_center, adaptive_lns_offsets(),
                )
            else:
                group, focus_zone, focus_goal = _choose_group(
                    parent, group_operator, rng, int(scenario["group_min"]), int(scenario["group_max"]),
                    cube_types, targets_by_type, target_sets, target_type_at,
                    target_zones, target_center, adaptive_lns_offsets(),
                )
            if not group:
                continue
            stats["group_candidates"] += 1
            candidate_moves = list(parent.moves)
            occupancy, exact, wrong = _profiles(
                simulator.cube_position, cube_types, targets_by_type, target_sets, target_type_at
            )
            group_priorities = []
            if destroy_op == "evacuate_blocker_cluster":
                group_priorities.extend(int(i) for i in np.flatnonzero(wrong) if int(i) in group)
            if destroy_op == "free_target_shell":
                group_priorities.extend(int(i) for i in np.flatnonzero(exact) if int(i) in group)
            group_priorities.extend(i for i in group if i not in group_priorities)
            destroy_count = min(len(group_priorities), destroy_limit)
            parking_found_this = 0
            destroy_ids = group_priorities[:destroy_count]
            for destroy_index, cube_id in enumerate(destroy_ids):
                if stats["proposals"] >= destroy_limit_proposals or perf_counter() - started >= args.time_limit_seconds:
                    break
                current_position = tuple(map(int, simulator.cube_position[cube_id]))
                origin_distance = sum(abs(current_position[a] - focus_goal[a]) for a in range(3))
                def park_test(point: tuple[int, int, int]) -> bool:
                    dist = sum(abs(point[a] - focus_goal[a]) for a in range(3))
                    return point not in target_type_at and dist >= origin_distance + 1
                stats["destroy_members_attempted"] += 1
                stats["parking_routes_attempted"] += 1
                route_stats = stats
                destroy_budget_left = destroy_limit_proposals - stats["proposals"]
                destroy_routes_left = max(1, len(destroy_ids) - destroy_index)
                route_share = max(6, destroy_budget_left // destroy_routes_left)
                route_limit = min(
                    destroy_limit_proposals,
                    stats["proposals"] + min(args.route_proposals_per_cube, route_share),
                )
                path, _ = _astar_single_cube(
                    simulator.cube_position.copy(), cube_id, park_test,
                    lambda point, origin=origin_distance, goal=focus_goal: max(
                        0, math.ceil((origin + 1 - sum(abs(point[a] - goal[a]) for a in range(3))) / 2)
                    ),
                    park_depth, park_nodes, route_stats, route_limit, started, args.time_limit_seconds,
                )
                if path:
                    if _commit_path(simulator, path, candidate_moves, stats, official_limit):
                        stats["parking_routes_found"] += 1
                        parking_found_this += 1

            # Recompute the global one-to-one target assignment after the ruin phase.
            _, _, assigned_after_destroy = _global_assignment(
                simulator.cube_position, cube_types, targets_by_type, target_index
            )
            stats["assignment_evaluations"] += 1
            occupancy, exact, wrong = _profiles(
                simulator.cube_position, cube_types, targets_by_type, target_sets, target_type_at
            )
            repair_candidates = set(group)
            for dx, dy, dz in adaptive_lns_offsets():
                near = occupancy.get((focus_goal[0] + dx, focus_goal[1] + dy, focus_goal[2] + dz))
                if near is not None:
                    repair_candidates.add(near)
            repair_ids = [i for i in repair_candidates if not exact[i]]
            open_by_type = _open_targets(simulator.cube_position, targets_by_type)

            def repair_priority(cube_id: int) -> tuple[bool, int]:
                point = tuple(map(int, simulator.cube_position[cube_id]))
                wrong_type = point in target_type_at and target_type_at[point] != int(cube_types[cube_id])
                if repair_op == "assigned_goals":
                    goals = (tuple(map(int, assigned_after_destroy[cube_id])),)
                elif repair_op == "target_frontier":
                    goals = _frontier_goals(
                        open_by_type[int(cube_types[cube_id])], simulator.cube_position,
                        cube_types, target_sets, focus_zone, target_center,
                    ) or tuple(open_by_type[int(cube_types[cube_id])])
                else:
                    goals = tuple(open_by_type[int(cube_types[cube_id])])
                distance = min((sum(abs(point[a] - goal[a]) for a in range(3)) for goal in goals), default=10**6)
                return wrong_type, -distance

            repair_ids.sort(key=repair_priority, reverse=True)
            repair_count = min(len(repair_ids), repair_limit)
            repair_found_this = 0
            repair_ids_to_process = repair_ids[:repair_count]
            if repair_ids_to_process and stats["proposals"] < neighborhood_limit:
                stats["repair_members_attempted"] += len(repair_ids_to_process)
                stats["repair_routes_attempted"] += 1
                stats["joint_repair_searches"] += 1
                repair_path, predicted_positions = _joint_group_repair(
                    simulator.cube_position.copy(), repair_ids_to_process,
                    cube_types, target_sets, target_type_at, assigned_after_destroy,
                    repair_width, repair_depth, stats, neighborhood_limit,
                    started, args.time_limit_seconds,
                )
                if repair_path and _commit_path(
                    simulator, repair_path, candidate_moves, stats, official_limit
                ):
                    if not np.array_equal(simulator.cube_position, predicted_positions):
                        raise RuntimeError("Joint group repair replay differs from its predicted state.")
                    stats["repair_routes_found"] += 1
                    stats["joint_repair_paths_found"] += 1
                    repair_found_this = 1

            if not candidate_moves[len(parent.moves):]:
                stagnation += 1
                writer.writerow({
                    "iteration": iteration,
                    "proposals": stats["proposals"],
                    "legal": stats["legal_proposals"],
                    "rejected": stats["rejected_proposals"],
                    "destroy_op": destroy_op,
                    "repair_op": repair_op,
                    "group_size": len(group),
                    "parking_routes": parking_found_this,
                    "repair_routes": repair_found_this,
                    "macro_commands": 0,
                    "candidate_matches": parent.matches,
                    "current_matches": current.matches,
                    "best_matches": best.matches,
                    "candidate_blockers": parent.blockers,
                    "candidate_assignment_cost": parent.assignment_cost,
                    "temperature": args.minimum_temperature,
                    "accepted": 0,
                    "new_best_rank": 0,
                    "archive_size": len(archive),
                })
                progress_file.flush()
                continue
            candidate = _measure(
                simulator.cube_position.copy(), tuple(candidate_moves), cube_types,
                targets_by_type, target_index, target_sets, target_type_at,
                adaptive_lns_offsets(),
            )
            stats["assignment_evaluations"] += 1
            is_new_best = candidate.rank() > best.rank()
            delta = candidate.energy(cube_count) - parent.energy(cube_count)
            progress_fraction = min(1.0, stagnation / max(1, args.restart_after))
            temperature = max(args.minimum_temperature, temperature0 * math.exp(-1.8 * progress_fraction))
            accept = is_new_best or delta <= 0 or rng.random() < math.exp(-min(60.0, delta / temperature))
            if accept:
                current = candidate
                stats["annealing_accepts"] += 1
            else:
                stats["annealing_rejections"] += 1
            archive = _add_to_archive(archive, candidate, args.archive_size, (best, initial_state, current))
            reward = 0.15
            if is_new_best:
                best = candidate
                stats["global_best_rank_improvements"] += 1
                stagnation = 0
                _checkpoint(checkpoint_path, best, args.problem, args.seed, stats["proposals"])
                reward = 8.0
            elif accept and candidate.matches > parent.matches:
                reward = 5.0
            elif accept and candidate.blockers < parent.blockers:
                reward = 3.0
            elif accept and candidate.assignment_cost < parent.assignment_cost:
                reward = 2.0
            elif accept:
                reward = 0.8
            else:
                stagnation += 1
            destroy_weights[destroy_op] = max(0.05, (1-alpha)*destroy_weights[destroy_op] + alpha*reward)
            repair_weights[repair_op] = max(0.05, (1-alpha)*repair_weights[repair_op] + alpha*reward)
            stats["operator_rewards"]["destroy"][destroy_op] += reward
            stats["operator_rewards"]["repair"][repair_op] += reward
            writer.writerow({
                "iteration": iteration,
                "proposals": stats["proposals"],
                "legal": stats["legal_proposals"],
                "rejected": stats["rejected_proposals"],
                "destroy_op": destroy_op,
                "repair_op": repair_op,
                "group_size": len(group),
                "parking_routes": parking_found_this,
                "repair_routes": repair_found_this,
                "macro_commands": len(candidate_moves) - len(parent.moves),
                "candidate_matches": candidate.matches,
                "current_matches": current.matches,
                "best_matches": best.matches,
                "candidate_blockers": candidate.blockers,
                "candidate_assignment_cost": candidate.assignment_cost,
                "temperature": round(temperature, 6),
                "accepted": int(accept),
                "new_best_rank": int(is_new_best),
                "archive_size": len(archive),
            })
            progress_file.flush()
            if best.matches == cube_count:
                stop_reason = "full_target_match"
                break

    if best.matches == cube_count:
        stop_reason = "full_target_match"
    elif stats["proposals"] >= args.max_proposals:
        stop_reason = "proposal_limit"
    elif stats["iterations"] >= args.max_iterations:
        stop_reason = "iteration_limit"
    elif perf_counter() - started >= args.time_limit_seconds:
        stop_reason = "time_limit"

    best_moves, loops_removed = _loop_erase(initial, best.moves)
    manual = _replay(initial, best_moves)
    if not np.array_equal(manual, best.positions):
        raise RuntimeError("Loop-erased group-route solution changed final positions.")
    chromosome = _flat(best_moves)
    fitness = float(udp.fitness(chromosome)[0])
    official = np.asarray(udp.final_cube_positions, dtype=np.int64).copy()
    if not np.array_equal(official, manual):
        raise RuntimeError("UDP replay and independent group-route replay disagree.")
    final_state = _measure(
        official, best_moves, cube_types, targets_by_type, target_index,
        target_sets, target_type_at, adaptive_lns_offsets(),
    )
    stats["assignment_evaluations"] += 1
    by_type = {}
    all_match = True
    for typ in range(type_count):
        final_set = {tuple(map(int, p)) for p in official[cube_types == typ]}
        goal_set = {tuple(map(int, p)) for p in target_positions[target_types == typ]}
        correct = len(final_set & goal_set)
        match = final_set == goal_set
        all_match = all_match and match
        by_type[str(typ)] = {"cube_count": int(np.count_nonzero(cube_types == typ),),
                             "target_count": len(goal_set), "correct_positions": correct,
                             "incorrect_positions": len(goal_set) - correct,
                             "all_positions_match": match}
    if final_state.matches != sum(item["correct_positions"] for item in by_type.values()):
        raise RuntimeError("Type-aware counts disagree at final replay.")
    all_match = all_match and final_state.matches == cube_count
    elapsed = perf_counter() - started
    summary = {
        **stats,
        "fitness_evaluations": 2,
        "baseline_fitness_calls": 1,
        "final_verification_fitness_calls": 1,
        "proposal_limit": args.max_proposals,
        "proposal_accounting_consistent": stats["proposals"] == stats["legal_proposals"] + stats["rejected_proposals"],
        "accepted_commands_in_best": len(best_moves),
        "loop_commands_removed": loops_removed,
        "stop_reason": stop_reason,
        "elapsed_seconds": elapsed,
        "final_archive_size": len(archive),
        "final_destroy_weights": destroy_weights,
        "final_repair_weights": repair_weights,
    }
    result = {
        "algorithm": "Adaptive group LNS: legal blocker parking + coordinated multi-cube beam repair + annealing + diverse archive",
        "scenario": args.problem,
        "seed": args.seed,
        "configuration": {
            "cube_count": cube_count,
            "cube_type_count": type_count,
            "initial_type_counts": {str(t): int(np.count_nonzero(cube_types == t)) for t in range(type_count)},
            "target_type_counts": {str(t): int(np.count_nonzero(target_types == t)) for t in range(type_count)},
            "initial_configuration_file": str((data_dir / "Initial_Config.npy").resolve()),
            "target_configuration_file": str((data_dir / "Target_Config.npy").resolve()),
            "official_command_limit": official_limit,
        },
        "start": {
            "mode": args.start_mode,
            "warm_start_json": str(start_path.resolve()),
            "initial_correct_positions": initial_state.matches,
            "warm_start_correct_positions": warm_state.matches,
            "search_start_correct_positions": search_start_matches,
        },
        "parameters": {
            "max_proposals": args.max_proposals,
            "max_proposals_per_neighborhood": args.max_proposals_per_neighborhood,
            "destroy_budget_fraction": args.destroy_budget_fraction,
            "max_iterations": args.max_iterations,
            "time_limit_seconds": args.time_limit_seconds,
            "park_depth": park_depth,
            "park_nodes": park_nodes,
            "repair_depth": repair_depth,
            "repair_width": repair_width,
            "route_proposals_per_cube": args.route_proposals_per_cube,
            "max_destroy_cubes": destroy_limit,
            "max_repair_cubes": repair_limit,
            "initial_temperature": temperature0,
            "minimum_temperature": args.minimum_temperature,
            "archive_size": args.archive_size,
            "restart_after": args.restart_after,
            "destroy_operators": list(destroy_ops),
            "repair_operators": list(repair_ops),
            "matching": "minimum-cost Hungarian assignment within each cube type",
            "repair_goals": "direct improvement in exact type-aware placements, blocker count, then fixed Hungarian assignment distance proxy",
            "movement_validation": "official ProgrammableCubes.apply_single_update_step for parking A* edges, every joint beam edge, and committed commands",
        },
        "initial": {"official_empty_chromosome_fitness": baseline_fitness},
        "best": {
            "fitness": fitness,
            "chromosome": chromosome.tolist(),
            "accepted_commands": len(best_moves),
            "final_positions": official.tolist(),
            "correct_positions": final_state.matches,
            "incorrect_positions": cube_count - final_state.matches,
            "match_percent": 100.0 * final_state.matches / cube_count,
            "wrong_type_target_occupants": final_state.blockers,
            "minimum_assignment_manhattan_cost": final_state.assignment_cost,
            "access_pressure_proxy": final_state.access_pressure,
            "all_positions_and_types_match_target": all_match,
            "matches_by_cube_type": by_type,
            "independent_replay_all_moves_accepted": True,
            "manual_and_official_positions_match": True,
        },
        "summary": summary,
        "progress_csv": str(progress_path.resolve()),
        "checkpoint_json": str(checkpoint_path.resolve()),
    }
    result_path = run_dir / f"{args.problem.lower()}_seed_{args.seed}.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    _checkpoint(checkpoint_path, final_state, args.problem, args.seed, stats["proposals"])
    print(
        f"{args.problem} seed={args.seed}: {final_state.matches}/{cube_count} "
        f"({100*final_state.matches/cube_count:.2f}%), fitness={fitness:.12f}, "
        f"commands={len(best_moves)}, proposals={stats['proposals']} "
        f"(legal={stats['legal_proposals']}, rejected={stats['rejected_proposals']}), "
        f"parking={stats['parking_routes_found']}, repair={stats['repair_routes_found']}, "
        f"macros={stats['iterations']}, stop={stop_reason}, elapsed={elapsed:.2f}s"
    )
    print(f"Saved: {result_path}")
    return result_path


def adaptive_lns_offsets() -> tuple[tuple[int, int, int], ...]:
    return tuple(
        (dx, dy, dz)
        for dx in range(-3, 4)
        for dy in range(-3, 4)
        for dz in range(-3, 4)
        if 0 < dx * dx + dy * dy + dz * dz < 3.5 * 3.5
    )


def _read_moves(chromosome: Any, max_commands: int) -> tuple[tuple[int, int], ...]:
    values = np.asarray(chromosome, dtype=np.int64)
    stops = np.flatnonzero(values == -1)
    if len(stops) != 1 or int(stops[0]) != len(values) - 1 or int(stops[0]) % 2:
        raise ValueError("Warm-start chromosome must have one aligned -1 terminator.")
    count = int(stops[0] // 2)
    if count > max_commands:
        raise ValueError("Warm start exceeds ESA's command limit.")
    return tuple((int(values[2*i]), int(values[2*i+1])) for i in range(count))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
