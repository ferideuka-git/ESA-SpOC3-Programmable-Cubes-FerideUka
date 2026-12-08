"""Cooperative type-region ALNS with large legal group neighborhoods.

Several search agents alternate over different (cube type, target region)
subproblems. They share a diverse state archive, use adaptive destroy/repair
operators and simulated annealing, and repair each group with a legal joint
beam. All simulator transitions are validated by ESA's original API.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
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
    NEAR_OFFSETS,
    _add_to_archive,
    _checkpoint,
    _digest,
    _flat,
    _loop_erase,
    _measure,
    _replay,
    _zone,
)
from advanced_optimizer import _global_assignment  # noqa: E402
from group_route_lns import _astar_single_cube, _commit_path, _joint_group_repair  # noqa: E402
from programmable_cubes_UDP import ProgrammableCubes, programmable_cubes_UDP  # noqa: E402


OPERATORS = ("target_blockers", "release_correct_shell", "type_region_bundle")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cooperative type/region search with large legal group repair."
    )
    parser.add_argument("--problem", choices=PROBLEMS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--start-result", type=Path, required=True)
    parser.add_argument("--group-size", type=int, choices=(12, 24, 48), required=True)
    parser.add_argument("--repair-action-pool-size", type=int, default=8,
                        help="Maximum distinct cubes explored by the joint beam in one neighborhood.")
    parser.add_argument("--agents", type=int, default=4)
    parser.add_argument("--max-proposals", type=int, default=5000)
    parser.add_argument("--max-proposals-per-neighborhood", type=int, default=500)
    parser.add_argument("--max-macros", type=int, default=80)
    parser.add_argument("--time-limit-seconds", type=float, default=180.0)
    parser.add_argument("--repair-depth", type=int, default=6)
    parser.add_argument("--repair-width", type=int, default=5)
    parser.add_argument("--destroy-cubes", type=int, default=8)
    parser.add_argument("--destroy-budget-fraction", type=float, default=0.2)
    parser.add_argument("--park-proposals-per-cube", type=int, default=48)
    parser.add_argument("--park-depth", type=int, default=8)
    parser.add_argument("--park-nodes", type=int, default=18)
    parser.add_argument("--archive-size", type=int, default=20)
    parser.add_argument("--tabu-size", type=int, default=10000)
    parser.add_argument("--restart-after", type=int, default=4)
    parser.add_argument("--share-probability", type=float, default=0.55)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--minimum-temperature", type=float, default=0.15)
    parser.add_argument("--output-root", type=Path,
                        default=PROJECT_DIR / "results" / "cooperative_type_region_runs")
    args = parser.parse_args(argv)
    if min(args.agents, args.repair_action_pool_size, args.max_proposals, args.max_proposals_per_neighborhood,
           args.max_macros, args.repair_depth, args.repair_width, args.destroy_cubes,
           args.park_proposals_per_cube, args.park_depth, args.park_nodes,
           args.archive_size, args.tabu_size, args.restart_after) < 1:
        parser.error("Search, group, archive, and route limits must be positive")
    if args.time_limit_seconds <= 0 or args.temperature <= 0 or args.minimum_temperature <= 0:
        parser.error("Time and temperature values must be positive")
    if not 0.1 <= args.destroy_budget_fraction <= 0.5:
        parser.error("--destroy-budget-fraction must be between 0.1 and 0.5")
    if not 0.0 <= args.share_probability <= 1.0:
        parser.error("--share-probability must be between 0 and 1")
    if args.archive_size < 2:
        parser.error("--archive-size must be at least 2")
    return args


def _type_region_tasks(
    positions: np.ndarray,
    cube_types: np.ndarray,
    targets_by_type: list[np.ndarray],
    target_sets: list[set[tuple[int, int, int]]],
    target_type_at: dict[tuple[int, int, int], int],
    target_center: np.ndarray,
) -> list[tuple[float, int, int, tuple[int, int, int]]]:
    """Rank (type, zone) tasks by unresolved cells and wrong-type blockers."""
    occupancy = {tuple(map(int, point)): i for i, point in enumerate(positions)}
    counts: dict[tuple[int, int], float] = {}
    best_goals: dict[tuple[int, int], list[tuple[float, tuple[int, int, int]]]] = {}
    max_type_count = max((len(t) for t in targets_by_type), default=1)
    for typ, target_array in enumerate(targets_by_type):
        rarity = math.sqrt(max_type_count / max(1, len(target_array)))
        for target_array_point in target_array:
            goal = tuple(map(int, target_array_point))
            occupant = occupancy.get(goal)
            if occupant is not None and int(cube_types[occupant]) == typ:
                continue
            zone = _zone(goal, target_center)
            wrong_occupant = occupant is not None and int(cube_types[occupant]) != typ
            nearby = sum(
                (goal[0] + dx, goal[1] + dy, goal[2] + dz) in occupancy
                for dx, dy, dz in NEAR_OFFSETS
            )
            key = (typ, zone)
            priority = 1.0 + 4.0 * wrong_occupant + rarity + 0.015 * nearby
            counts[key] = counts.get(key, 0.0) + priority
            best_goals.setdefault(key, []).append((priority, goal))
    tasks = []
    for (typ, zone), score in counts.items():
        goal = max(best_goals[(typ, zone)], key=lambda item: item[0])[1]
        tasks.append((score, typ, zone, goal))
    tasks.sort(reverse=True)
    return tasks


def _build_large_group(
    state: SearchState,
    focus_type: int,
    focus_zone: int,
    focus_goal: tuple[int, int, int],
    group_size: int,
    rng: np.random.Generator,
    positions: np.ndarray,
    cube_types: np.ndarray,
    targets_by_type: list[np.ndarray],
    target_sets: list[set[tuple[int, int, int]]],
    target_type_at: dict[tuple[int, int, int], int],
    target_center: np.ndarray,
) -> tuple[list[int], dict[int, float]]:
    """Collect target cubes, wrong-type occupants, and nearby movable shell cubes."""
    occupancy = {tuple(map(int, point)): i for i, point in enumerate(positions)}
    exact = np.asarray([
        tuple(map(int, positions[i])) in target_sets[int(cube_types[i])]
        for i in range(len(positions))
    ], dtype=bool)
    current_type_positions = {
        tuple(map(int, positions[i]))
        for i in np.flatnonzero(cube_types == focus_type)
    }
    score: dict[int, float] = {}
    goals = [
        tuple(map(int, point)) for point in targets_by_type[focus_type]
        if _zone(tuple(map(int, point)), target_center) == focus_zone
        and tuple(map(int, point)) not in current_type_positions
    ]
    if focus_goal not in goals:
        goals.append(focus_goal)

    for goal in goals:
        occupant = occupancy.get(goal)
        if occupant is not None:
            is_wrong = int(cube_types[occupant]) != focus_type
            score[occupant] = max(score.get(occupant, 0.0), 20.0 if is_wrong else 12.0)
        for dx, dy, dz in NEAR_OFFSETS:
            cube_id = occupancy.get((goal[0] + dx, goal[1] + dy, goal[2] + dz))
            if cube_id is not None:
                # Correct cubes are retained when they sit in a target's local shell:
                # they may need a legal temporary move before the group can repair.
                exact_bonus = 5.0 if exact[cube_id] else 0.0
                same_type_bonus = 3.0 if int(cube_types[cube_id]) == focus_type else 0.0
                score[cube_id] = max(score.get(cube_id, 0.0), 4.0 + exact_bonus + same_type_bonus)

    for cube_id, point in enumerate(positions):
        current = tuple(map(int, point))
        if exact[cube_id]:
            continue
        assigned_zone = _zone(tuple(map(int, state.assigned_targets[cube_id])), target_center)
        if int(cube_types[cube_id]) == focus_type and assigned_zone == focus_zone:
            distance = int(np.abs(positions[cube_id] - state.assigned_targets[cube_id]).sum())
            score[cube_id] = max(score.get(cube_id, 0.0), 10.0 + 0.05 * min(distance, 100))
        if _zone(current, target_center) == focus_zone:
            score[cube_id] = max(score.get(cube_id, 0.0), 2.0)

    if not score:
        for cube_id in np.flatnonzero(~exact):
            score[int(cube_id)] = 1.0
    ids = list(score)
    jitter = rng.random(len(ids)) * 0.1
    ids = [ids[index] for index in np.argsort(
        np.asarray([score[cube_id] for cube_id in ids]) + jitter
    )[::-1]]
    selected = ids[:group_size]
    return selected, score


def _correct_by_type(
    positions: np.ndarray,
    cube_types: np.ndarray,
    target_sets: list[set[tuple[int, int, int]]],
) -> dict[str, int]:
    return {
        str(typ): int(sum(
            tuple(map(int, positions[i])) in target_sets[int(cube_types[i])]
            for i in np.flatnonzero(cube_types == typ)
        ))
        for typ in range(len(target_sets))
    }


def _run(args: argparse.Namespace) -> Path:
    os.chdir(ESA_CHALLENGE_DIR)
    started = perf_counter()
    rng = np.random.default_rng(args.seed)
    udp = programmable_cubes_UDP(args.problem)
    setup = udp.setup
    cube_count = int(setup["num_cubes"])
    type_count = int(setup["num_cube_types"])
    command_limit = int(setup["max_cmds"])
    data_dir = Path(setup["path"])
    initial = np.load(data_dir / "Initial_Config.npy")
    cube_types = np.load(data_dir / "Initial_Cube_Types.npy")
    targets = np.load(data_dir / "Target_Config.npy")
    target_types = np.load(data_dir / "Target_Cube_Types.npy")
    if initial.shape != (cube_count, 3) or targets.shape != (cube_count, 3):
        raise RuntimeError("Official initial/target arrays disagree with scenario metadata.")
    if len({tuple(map(int, point)) for point in initial}) != cube_count:
        raise RuntimeError("Initial configuration contains duplicate positions.")
    if len({tuple(map(int, point)) for point in targets}) != cube_count:
        raise RuntimeError("Target configuration contains duplicate positions.")
    if not np.array_equal(np.bincount(cube_types), np.bincount(target_types)):
        raise RuntimeError("Initial and target cube-type counts differ.")

    targets_by_type = [targets[target_types == typ] for typ in range(type_count)]
    target_sets = [
        {tuple(map(int, point)) for point in targets_by_type[typ]}
        for typ in range(type_count)
    ]
    target_index = [
        {tuple(map(int, point)): index for index, point in enumerate(targets_by_type[typ])}
        for typ in range(type_count)
    ]
    target_type_at = {
        tuple(map(int, point)): int(target_types[index])
        for index, point in enumerate(targets)
    }
    target_center = targets.astype(float).mean(axis=0)
    target_zones = {
        tuple(map(int, point)): _zone(tuple(map(int, point)), target_center)
        for point in targets
    }
    offsets = tuple(NEAR_OFFSETS)

    warm_path = args.start_result if args.start_result.is_absolute() else PROJECT_DIR / args.start_result
    warm_json = json.loads(warm_path.read_text(encoding="utf-8"))
    if str(warm_json.get("scenario", "")).lower() != args.problem.lower():
        raise ValueError("Warm-start result is for another scenario.")
    chromosome = np.asarray(warm_json["best"]["chromosome"], dtype=np.int64)
    stop = np.flatnonzero(chromosome == -1)
    if len(stop) != 1 or int(stop[0]) != len(chromosome) - 1 or int(stop[0]) % 2:
        raise ValueError("Warm start has an invalid ESA chromosome terminator.")
    warm_count = int(stop[0] // 2)
    if warm_count > command_limit:
        raise ValueError("Warm-start chromosome exceeds the official command limit.")
    warm_moves = tuple(
        (int(chromosome[2 * i]), int(chromosome[2 * i + 1])) for i in range(warm_count)
    )
    warm_positions = _replay(initial, warm_moves)
    if not np.array_equal(warm_positions, np.asarray(warm_json["best"]["final_positions"], dtype=np.int64)):
        raise RuntimeError("Warm-start chromosome does not replay to its saved positions.")

    initial_state = _measure(
        initial, (), cube_types, targets_by_type, target_index, target_sets,
        target_type_at, offsets,
    )
    warm_state = _measure(
        warm_positions, warm_moves, cube_types, targets_by_type, target_index,
        target_sets, target_type_at, offsets,
    )
    best = max((initial_state, warm_state), key=lambda state: state.rank())
    archive = _add_to_archive([], best, args.archive_size, (initial_state, warm_state))
    agents = [warm_state if agent_id % 2 == 0 else initial_state for agent_id in range(args.agents)]
    baseline_fitness = float(udp.fitness(_flat([]))[0])

    output_root = args.output_root if args.output_root.is_absolute() else PROJECT_DIR / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = output_root / f"cooperative_{args.problem}_group{args.group_size}_seed_{args.seed}_{stamp}"
    run_dir.mkdir()
    progress_path = run_dir / "progress.csv"
    checkpoint_path = run_dir / "best_checkpoint.json"
    _checkpoint(checkpoint_path, best, args.problem, args.seed, 0)

    stats: dict[str, Any] = {
        "proposals": 0,
        "legal_proposals": 0,
        "rejected_proposals": 0,
        "macros": 0,
        "group_candidates": 0,
        "destroy_moves_attempted": 0,
        "parking_paths_found": 0,
        "joint_repair_searches": 0,
        "joint_repair_paths_found": 0,
        "joint_nodes_expanded": 0,
        "repair_action_cubes_total": 0,
        "committed_route_commands": 0,
        "archive_restarts": 0,
        "archive_duplicate_states": 0,
        "repeated_states_seen": 0,
        "global_best_updates": 0,
        "best_first_reached_proposal": 0,
        "best_improvement_proposals": [],
        "best_match_count_first_reached_proposal": 0,
        "match_improvement_proposals": [],
        "tabu_rejections": 0,
        "operator_uses": {name: 0 for name in OPERATORS},
        "operator_best_improvements": {name: 0 for name in OPERATORS},
        "operator_match_improvements": {name: 0 for name in OPERATORS},
        "operator_reward": {name: 0.0 for name in OPERATORS},
        "operator_weights": {name: 1.0 for name in OPERATORS},
        "type_region_uses": {},
    }
    # The shared repair routine records route expansion counts under this key.
    stats["route_nodes_expanded"] = 0
    seen_states = {initial_state.digest, warm_state.digest}
    tabu: list[bytes] = [initial_state.digest, warm_state.digest]
    tabu_set = set(tabu)
    stagnation = [0] * args.agents
    simulator = ProgrammableCubes(initial.copy())
    stop_reason = "proposal_limit"
    alpha = 0.22
    progress_fields = [
        "macro", "agent", "focus_type", "focus_zone", "operator", "group_size", "repair_action_count",
        "destroy_count", "parking_found", "repair_path_found", "proposals_total",
        "legal_total", "rejected_total", "candidate_correct", "current_correct",
        "best_correct", "candidate_blockers", "assignment_cost", "accepted",
        "new_global_best", "new_best_match_count", "repeat_state", "archive_size", "correct_by_type_json",
    ]

    with progress_path.open("w", newline="", encoding="utf-8") as progress_file:
        writer = csv.DictWriter(progress_file, fieldnames=progress_fields)
        writer.writeheader()
        progress_file.flush()
        while (
            stats["proposals"] < args.max_proposals
            and stats["macros"] < args.max_macros
            and perf_counter() - started < args.time_limit_seconds
            and best.matches < cube_count
        ):
            agent_id = stats["macros"] % args.agents
            stats["macros"] += 1
            macro_start = stats["proposals"]
            macro_limit = min(args.max_proposals, macro_start + args.max_proposals_per_neighborhood)
            macro_budget = macro_limit - macro_start
            destroy_proposal_limit = macro_start + int(macro_budget * args.destroy_budget_fraction)

            # Agents exchange states through the archive; stagnating agents restart
            # from a different high-quality, spatially distinct archive member.
            if stagnation[agent_id] >= args.restart_after or rng.random() < args.share_probability:
                scores = np.asarray([
                    0.5 * state.matches - 0.25 * state.blockers
                    - 0.02 * state.assignment_cost / max(1, cube_count)
                    for state in archive
                ], dtype=float)
                scores -= scores.max()
                probabilities = np.exp(scores / max(1.0, args.temperature))
                probabilities /= probabilities.sum()
                parent = archive[int(rng.choice(len(archive), p=probabilities))]
                stats["archive_restarts"] += 1
                stagnation[agent_id] = 0
            else:
                parent = agents[agent_id]

            tasks = _type_region_tasks(
                parent.positions, cube_types, targets_by_type, target_sets,
                target_type_at, target_center,
            )
            if not tasks:
                stop_reason = "full_target_match"
                break
            # First keep the highest-priority region for each distinct cube type.
            # This stops a high-count type such as JWST type 1 or Enterprise type 0
            # from occupying every agent's target queue.
            best_by_type: dict[int, tuple[float, int, int, tuple[int, int, int]]] = {}
            for task in tasks:
                best_by_type.setdefault(task[1], task)
            type_balanced_tasks = sorted(best_by_type.values(), reverse=True)
            active_tasks = type_balanced_tasks[:max(1, min(len(type_balanced_tasks), args.agents * 2))]
            task_index = (agent_id + (stats["macros"] - 1) // args.agents) % len(active_tasks)
            focus_score, focus_type, focus_zone, focus_goal = active_tasks[task_index]
            task_key = f"{focus_type}:{focus_zone}"
            stats["type_region_uses"][task_key] = stats["type_region_uses"].get(task_key, 0) + 1

            operator_weights = np.asarray([stats["operator_weights"][name] for name in OPERATORS], dtype=float)
            operator_weights /= operator_weights.sum()
            operator = OPERATORS[int(rng.choice(len(OPERATORS), p=operator_weights))]
            stats["operator_uses"][operator] += 1
            simulator.reset(parent.positions.copy())
            group, group_scores = _build_large_group(
                parent, focus_type, focus_zone, focus_goal, args.group_size, rng,
                simulator.cube_position.copy(), cube_types, targets_by_type,
                target_sets, target_type_at, target_center,
            )
            if not group:
                continue
            stats["group_candidates"] += 1
            candidate_moves = list(parent.moves)
            occupancy = {tuple(map(int, point)): i for i, point in enumerate(simulator.cube_position)}
            exact = np.asarray([
                tuple(map(int, simulator.cube_position[i])) in target_sets[int(cube_types[i])]
                for i in range(cube_count)
            ], dtype=bool)
            wrong_ids = [
                int(i) for i in np.flatnonzero(~exact)
                if tuple(map(int, simulator.cube_position[i])) in target_type_at
                and target_type_at[tuple(map(int, simulator.cube_position[i]))] != int(cube_types[i])
            ]
            if operator == "target_blockers":
                ruin_ids = [i for i in group if i in wrong_ids]
                ruin_ids += [i for i in group if i not in ruin_ids and group_scores.get(i, 0) >= 9.0]
            elif operator == "release_correct_shell":
                ruin_ids = [i for i in group if exact[i] and group_scores.get(i, 0) >= 8.0]
                ruin_ids += [i for i in group if i not in ruin_ids and i in wrong_ids]
            else:
                ruin_ids = [i for i in group if i in wrong_ids]
                remainder = [i for i in group if i not in ruin_ids]
                if remainder:
                    probabilities = np.asarray([1.0 + group_scores.get(i, 0.0) for i in remainder], dtype=float)
                    probabilities /= probabilities.sum()
                    count = min(len(remainder), max(1, args.destroy_cubes // 2))
                    ruin_ids += [int(i) for i in rng.choice(remainder, size=count, replace=False, p=probabilities)]
            ruin_ids = list(dict.fromkeys(ruin_ids))[:args.destroy_cubes]
            parking_found = 0
            for destroy_index, cube_id in enumerate(ruin_ids):
                if stats["proposals"] >= destroy_proposal_limit or perf_counter() - started >= args.time_limit_seconds:
                    break
                stats["destroy_moves_attempted"] += 1
                point = tuple(map(int, simulator.cube_position[cube_id]))
                origin_dist = sum(abs(point[a] - focus_goal[a]) for a in range(3))
                def park_test(candidate: tuple[int, int, int]) -> bool:
                    return candidate not in target_type_at and sum(
                        abs(candidate[a] - focus_goal[a]) for a in range(3)
                    ) >= origin_dist + 1
                proposals_left = destroy_proposal_limit - stats["proposals"]
                routes_left = max(1, len(ruin_ids) - destroy_index)
                route_budget = max(6, proposals_left // routes_left)
                route_cap = min(
                    destroy_proposal_limit,
                    stats["proposals"] + args.park_proposals_per_cube,
                    stats["proposals"] + route_budget,
                )
                path, _ = _astar_single_cube(
                    simulator.cube_position.copy(), cube_id, park_test,
                    lambda candidate, origin=origin_dist, goal=focus_goal: max(
                        0, math.ceil((origin + 1 - sum(abs(candidate[a] - goal[a]) for a in range(3))) / 2)
                    ),
                    args.park_depth, args.park_nodes, stats, route_cap,
                    started, args.time_limit_seconds,
                )
                if path and _commit_path(simulator, path, candidate_moves, stats, command_limit):
                    parking_found += 1
                    stats["parking_paths_found"] += 1

            _, _, assigned = _global_assignment(
                simulator.cube_position, cube_types, targets_by_type, target_index
            )
            repair_pool = set(group)
            current_occupancy = {tuple(map(int, point)): i for i, point in enumerate(simulator.cube_position)}
            for dx, dy, dz in offsets:
                cube_id = current_occupancy.get((focus_goal[0] + dx, focus_goal[1] + dy, focus_goal[2] + dz))
                if cube_id is not None:
                    repair_pool.add(cube_id)
            repair_ids = list(repair_pool)
            # Keep the requested neighborhood large; sort by blockers, nearby shell,
            # then assignment proximity, but do not discard currently-correct shell cubes.
            repair_ids.sort(key=lambda i: (
                i in wrong_ids,
                group_scores.get(i, 0.0),
                -int(np.abs(simulator.cube_position[i] - assigned[i]).sum()),
                float(rng.random()),
            ), reverse=True)
            repair_ids = repair_ids[:args.group_size]
            # Keep the selected group large for neighborhood construction and
            # blocker parking, but cap the beam's action frontier. With 48 cubes,
            # testing all six moves for every cube at every beam node can consume
            # the whole neighborhood budget before the beam reaches depth two.
            # Preserve the parked cubes first, then add the highest-priority
            # members of the larger group.
            repair_action_ids = list(dict.fromkeys(ruin_ids + repair_ids))
            repair_action_ids = repair_action_ids[:args.repair_action_pool_size]
            stats["repair_action_cubes_total"] += len(repair_action_ids)
            repair_path = None
            predicted_positions = None
            if repair_action_ids and stats["proposals"] < macro_limit:
                stats["joint_repair_searches"] += 1
                route_nodes_before_joint_search = stats["route_nodes_expanded"]
                repair_path, predicted_positions = _joint_group_repair(
                    simulator.cube_position.copy(), repair_action_ids, cube_types,
                    target_sets, target_type_at, assigned, args.repair_width,
                    args.repair_depth, stats, macro_limit, started,
                    args.time_limit_seconds, True,
                )
                # The shared ESA-validated beam helper records node expansions in
                # route_nodes_expanded. Split those counts back out so the JSON
                # reports parking-route work and joint-beam work separately.
                joint_nodes = stats["route_nodes_expanded"] - route_nodes_before_joint_search
                stats["route_nodes_expanded"] -= joint_nodes
                stats["joint_nodes_expanded"] += joint_nodes
                if repair_path and _commit_path(simulator, repair_path, candidate_moves, stats, command_limit):
                    if not np.array_equal(simulator.cube_position, predicted_positions):
                        raise RuntimeError("Cooperative group repair differs from its simulator replay.")
                    stats["joint_repair_paths_found"] += 1

            if len(candidate_moves) == len(parent.moves):
                stagnation[agent_id] += 1
                writer.writerow({
                    "macro": stats["macros"], "agent": agent_id,
                    "focus_type": focus_type, "focus_zone": focus_zone,
                    "operator": operator, "group_size": len(group),
                    "repair_action_count": len(repair_action_ids),
                    "destroy_count": len(ruin_ids), "parking_found": parking_found,
                    "repair_path_found": int(bool(repair_path)),
                    "proposals_total": stats["proposals"], "legal_total": stats["legal_proposals"],
                    "rejected_total": stats["rejected_proposals"],
                    "candidate_correct": parent.matches, "current_correct": agents[agent_id].matches,
                    "best_correct": best.matches, "candidate_blockers": parent.blockers,
                    "assignment_cost": parent.assignment_cost, "accepted": 0,
                    "new_global_best": 0, "new_best_match_count": 0,
                    "repeat_state": 0, "archive_size": len(archive),
                    "correct_by_type_json": json.dumps(_correct_by_type(parent.positions, cube_types, target_sets), sort_keys=True),
                })
                progress_file.flush()
                continue

            candidate = _measure(
                simulator.cube_position.copy(), tuple(candidate_moves), cube_types,
                targets_by_type, target_index, target_sets, target_type_at, offsets,
            )
            duplicate = candidate.digest in seen_states
            if duplicate:
                stats["repeated_states_seen"] += 1
            else:
                seen_states.add(candidate.digest)
                tabu.append(candidate.digest)
                tabu_set.add(candidate.digest)
                if len(tabu) > args.tabu_size:
                    tabu_set.discard(tabu.pop(0))
            parent_rank = parent.rank()
            is_new_best = candidate.rank() > best.rank()
            is_new_match_best = candidate.matches > best.matches
            delta = candidate.energy(cube_count) - parent.energy(cube_count)
            temperature = max(
                args.minimum_temperature,
                args.temperature * math.exp(-0.04 * stagnation[agent_id]),
            )
            accept = is_new_best or delta <= 0 or rng.random() < math.exp(-min(60.0, delta / temperature))
            if duplicate and candidate.digest in tabu_set and not is_new_best:
                accept = False
                stats["tabu_rejections"] += 1
            if accept:
                agents[agent_id] = candidate
                stagnation[agent_id] = 0 if candidate.rank() > parent_rank else stagnation[agent_id] + 1
            else:
                stagnation[agent_id] += 1

            archive_before = len(archive)
            archive = _add_to_archive(archive, candidate, args.archive_size, (best, initial_state, warm_state))
            if len(archive) == archive_before and duplicate:
                stats["archive_duplicate_states"] += 1
            reward = 0.1
            if is_new_best:
                best = candidate
                stats["global_best_updates"] += 1
                if stats["best_first_reached_proposal"] == 0:
                    stats["best_first_reached_proposal"] = stats["proposals"]
                stats["best_improvement_proposals"].append(stats["proposals"])
                _checkpoint(checkpoint_path, best, args.problem, args.seed, stats["proposals"])
                stats["operator_best_improvements"][operator] += 1
                reward = 8.0
            if is_new_match_best:
                stats["best_match_count_first_reached_proposal"] = stats["proposals"]
                stats["match_improvement_proposals"].append(stats["proposals"])
                stats["operator_match_improvements"][operator] += 1
            elif accept and candidate.matches > parent.matches:
                reward = 4.0
            elif accept and candidate.blockers < parent.blockers:
                reward = 2.5
            elif accept and candidate.assignment_cost < parent.assignment_cost:
                reward = 1.8
            elif accept:
                reward = 0.5
            stats["operator_reward"][operator] += reward
            stats["operator_weights"][operator] = max(
                0.05, (1.0 - alpha) * stats["operator_weights"][operator] + alpha * reward
            )
            writer.writerow({
                "macro": stats["macros"], "agent": agent_id,
                "focus_type": focus_type, "focus_zone": focus_zone,
                "operator": operator, "group_size": len(group),
                "repair_action_count": len(repair_action_ids),
                "destroy_count": len(ruin_ids), "parking_found": parking_found,
                "repair_path_found": int(bool(repair_path)),
                "proposals_total": stats["proposals"], "legal_total": stats["legal_proposals"],
                "rejected_total": stats["rejected_proposals"],
                "candidate_correct": candidate.matches, "current_correct": agents[agent_id].matches,
                "best_correct": best.matches, "candidate_blockers": candidate.blockers,
                "assignment_cost": candidate.assignment_cost, "accepted": int(accept),
                "new_global_best": int(is_new_best),
                "new_best_match_count": int(is_new_match_best),
                "repeat_state": int(duplicate),
                "archive_size": len(archive),
                "correct_by_type_json": json.dumps(_correct_by_type(candidate.positions, cube_types, target_sets), sort_keys=True),
            })
            progress_file.flush()

    if stats["proposals"] >= args.max_proposals:
        stop_reason = "proposal_limit"
    elif stats["macros"] >= args.max_macros:
        stop_reason = "macro_limit"
    elif perf_counter() - started >= args.time_limit_seconds:
        stop_reason = "time_limit"
    if best.matches == cube_count:
        stop_reason = "full_target_match"

    best_moves, loops_removed = _loop_erase(initial, best.moves)
    manual_positions = _replay(initial, best_moves)
    if not np.array_equal(manual_positions, best.positions):
        raise RuntimeError("Loop-erased best chromosome changed its final positions.")
    final_chromosome = _flat(best_moves)
    fitness = float(udp.fitness(final_chromosome)[0])
    official_positions = np.asarray(udp.final_cube_positions, dtype=np.int64).copy()
    if not np.array_equal(official_positions, manual_positions):
        raise RuntimeError("Official UDP and independent replay positions differ.")
    final_state = _measure(
        official_positions, best_moves, cube_types, targets_by_type, target_index,
        target_sets, target_type_at, offsets,
    )
    matches_by_type = {}
    full_target = True
    for typ in range(type_count):
        actual = {tuple(map(int, point)) for point in official_positions[cube_types == typ]}
        target_points = {tuple(map(int, point)) for point in targets[target_types == typ]}
        correct = len(actual & target_points)
        full_type = actual == target_points
        full_target = full_target and full_type
        matches_by_type[str(typ)] = {
            "cubes": int(np.count_nonzero(cube_types == typ)),
            "target_positions": int(np.count_nonzero(target_types == typ)),
            "correct": correct,
            "incorrect": int(np.count_nonzero(target_types == typ)) - correct,
            "all_positions_match": full_type,
        }
    if final_state.matches != sum(item["correct"] for item in matches_by_type.values()):
        raise RuntimeError("Final type-aware counts disagree with the optimizer state.")
    full_target = bool(full_target and final_state.matches == cube_count)
    elapsed = perf_counter() - started
    stats["route_nodes_expanded"] = int(stats["route_nodes_expanded"])
    result = {
        "algorithm": "Cooperative type-region ALNS with multi-agent archive and match-stratified bounded-action beam repair",
        "scenario": args.problem,
        "seed": args.seed,
        "configuration": {
            "cube_count": cube_count,
            "cube_type_count": type_count,
            "initial_type_counts": {str(t): int(np.count_nonzero(cube_types == t)) for t in range(type_count)},
            "target_type_counts": {str(t): int(np.count_nonzero(target_types == t)) for t in range(type_count)},
            "initial_configuration_file": str((data_dir / "Initial_Config.npy").resolve()),
            "target_configuration_file": str((data_dir / "Target_Config.npy").resolve()),
            "official_command_limit": command_limit,
        },
        "start": {
            "warm_start_json": str(warm_path.resolve()),
            "warm_start_correct_positions": warm_state.matches,
            "initial_correct_positions": initial_state.matches,
            "agents_alternate_warm_and_initial_states": True,
        },
        "parameters": {
            "group_size": args.group_size,
            "repair_action_pool_size": args.repair_action_pool_size,
            "beam_preserves_temporary_match_losses": True,
            "agents": args.agents,
            "max_proposals": args.max_proposals,
            "max_proposals_per_neighborhood": args.max_proposals_per_neighborhood,
            "max_macros": args.max_macros,
            "time_limit_seconds": args.time_limit_seconds,
            "repair_depth": args.repair_depth,
            "repair_width": args.repair_width,
            "destroy_cubes": args.destroy_cubes,
            "destroy_budget_fraction": args.destroy_budget_fraction,
            "adaptive_operators": list(OPERATORS),
            "type_region_task_score": "missing target cells + wrong-type target occupants + local occupancy pressure + type rarity",
            "group_members": "focus-type assigned cubes plus wrong-type target occupants and all-type cubes in missing-target neighborhoods",
            "joint_repair": "selected group may contain 12/24/48 cubes; the action pool is capped to preserve beam depth under a fixed proposal budget; every searched edge is checked by the official simulator",
            "global_assignment": "Hungarian assignment is recomputed after destruction and for each macro endpoint; beam uses its fixed assignment Manhattan proxy internally",
        },
        "initial": {"official_empty_chromosome_fitness": baseline_fitness},
        "best": {
            "fitness": fitness,
            "chromosome": final_chromosome.tolist(),
            "accepted_commands": len(best_moves),
            "loop_commands_removed": loops_removed,
            "final_positions": official_positions.tolist(),
            "correct_positions": final_state.matches,
            "incorrect_positions": cube_count - final_state.matches,
            "match_percent": 100.0 * final_state.matches / cube_count,
            "wrong_type_target_occupants": final_state.blockers,
            "minimum_assignment_manhattan_cost": final_state.assignment_cost,
            "access_pressure_proxy": final_state.access_pressure,
            "all_positions_and_types_match_target": full_target,
            "matches_by_cube_type": matches_by_type,
            "independent_replay_all_moves_accepted": True,
            "manual_and_official_positions_match": True,
            "official_fitness_matches_saved": True,
        },
        "summary": {
            **stats,
            "fitness_evaluations": 2,
            "baseline_fitness_calls": 1,
            "final_verification_fitness_calls": 1,
            "proposal_limit": args.max_proposals,
            "proposal_accounting_consistent": stats["proposals"] == stats["legal_proposals"] + stats["rejected_proposals"],
            "stop_reason": stop_reason,
            "elapsed_seconds": elapsed,
            "final_archive_size": len(archive),
            "tabu_size_at_end": len(tabu_set),
            "progress_csv": str(progress_path.resolve()),
        },
        "progress_csv": str(progress_path.resolve()),
        "checkpoint_json": str(checkpoint_path.resolve()),
    }
    result_path = run_dir / f"{args.problem.lower()}_group{args.group_size}_seed_{args.seed}.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    _checkpoint(checkpoint_path, final_state, args.problem, args.seed, stats["proposals"])
    print(
        f"{args.problem} group={args.group_size} seed={args.seed}: "
        f"{final_state.matches}/{cube_count} ({100*final_state.matches/cube_count:.2f}%), "
        f"fitness={fitness:.12f}, commands={len(best_moves)}, proposals={stats['proposals']} "
        f"(legal={stats['legal_proposals']}, rejected={stats['rejected_proposals']}), "
        f"macros={stats['macros']}, archive={len(archive)}, repeats={stats['repeated_states_seen']}, "
        f"stop={stop_reason}, elapsed={elapsed:.2f}s"
    )
    print(f"Saved: {result_path}")
    return result_path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
