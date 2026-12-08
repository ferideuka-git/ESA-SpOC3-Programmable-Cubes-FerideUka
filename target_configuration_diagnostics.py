"""Evidence-based diagnosis of the best verified SpOC-3 target placements.

The report distinguishes a current-state mobility/route observation from a
proof of global reachability. All proposed moves are checked by the official
ProgrammableCubes.apply_single_update_step implementation.
"""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np
from numba.typed import List as NumbaList

ROOT = Path(__file__).resolve().parent
ESA_DIR = ROOT / "SpOC3-main" / "Challenge 3 Programmable Cubes"
sys.path.insert(0, str(ESA_DIR))
from advanced_optimizer import _global_assignment  # noqa: E402
from programmable_cubes_UDP import (  # noqa: E402
    ProgrammableCubes,
    check_connectivity_of_cubes,
    programmable_cubes_UDP,
)


BEST_RESULTS = {
    "ISS": ROOT / "results" / "parallel_goal_directed_parallelized_experiments_20261123"
    / "parallel_goal_directed_ISS_seed_12345_20261122T233616_326198Z" / "iss_seed_12345.json",
    "JWST": ROOT / "results" / "parallel_goal_directed_intensification_20261123"
    / "parallel_goal_directed_JWST_seed_52123_20261122T234316_049826Z" / "jwst_seed_52123.json",
    "Enterprise": ROOT / "results" / "parallel_goal_directed_parallelized_experiments_20261123"
    / "parallel_goal_directed_Enterprise_seed_12345_20261122T233919_588292Z" / "enterprise_seed_12345.json",
}


def _flat_moves(chromosome: list[int]) -> list[tuple[int, int]]:
    vector = np.asarray(chromosome, dtype=np.int64)
    stops = np.flatnonzero(vector == -1)
    if len(stops) != 1 or int(stops[0]) != len(vector) - 1 or int(stops[0]) % 2:
        raise ValueError("Invalid ESA chromosome format in selected best result.")
    stop = int(stops[0])
    return [(int(vector[i]), int(vector[i + 1])) for i in range(0, stop, 2)]


def _clone_simulator(snapshot: dict[str, Any], positions: np.ndarray | None = None) -> ProgrammableCubes:
    sim = object.__new__(ProgrammableCubes)
    sim.cube_position = (
        snapshot["positions"].copy() if positions is None else np.asarray(positions, dtype=np.int64).copy()
    )
    for field in ("cube_surroundings", "cube_neighbours"):
        values = NumbaList()
        for vector in snapshot[field]:
            values.append(np.asarray(vector, dtype=np.int64).copy())
        setattr(sim, field, values)
    sim.moveset = snapshot["moveset"]
    if positions is not None and not np.array_equal(sim.cube_position, snapshot["positions"]):
        raise ValueError("A changed position array cannot reuse stale simulator surroundings.")
    return sim


def _snapshot(sim: ProgrammableCubes) -> dict[str, Any]:
    return {
        "positions": sim.cube_position.copy(),
        "cube_surroundings": tuple(np.asarray(v, dtype=np.int64).copy() for v in sim.cube_surroundings),
        "cube_neighbours": tuple(np.asarray(v, dtype=np.int64).copy() for v in sim.cube_neighbours),
        "moveset": sim.moveset,
    }


def _route_search(
    sim: ProgrammableCubes,
    cube_id: int,
    goal: tuple[int, int, int],
    max_expanded: int,
    max_depth: int,
) -> dict[str, Any]:
    """BFS for one cube with all other cubes fixed; report only bounded reachability."""
    root = sim.cube_position.copy()
    root_point = tuple(map(int, root[cube_id]))
    queue: list[tuple[np.ndarray, tuple[tuple[int, int], ...]]] = [(root, tuple())]
    head = 0
    visited = {root_point}
    frontier = [root_point]
    expanded = proposals = accepted = rejected = internal_calls = 0
    connectivity_rejections = geometry_rejections = 0
    if root_point == goal:
        return {"found": True, "path": [], "positions": root, "frontier": frontier,
                "expanded": 0, "proposals": 0, "accepted": 0, "rejected": 0,
                "connectivity_rejections": 0, "geometry_rejections": 0,
                "internal_calls": 0, "bounded_out": False}

    # The simulator is already at root. Move between BFS nodes by applying
    # inverses and forward prefixes, avoiding a full O(n^2) reset per node.
    current_path: tuple[tuple[int, int], ...] = ()

    def move_to_path(target_path: tuple[tuple[int, int], ...]) -> None:
        nonlocal current_path, internal_calls
        common = 0
        limit = min(len(current_path), len(target_path))
        while common < limit and current_path[common] == target_path[common]:
            common += 1
        for moved_cube, move_id in reversed(current_path[common:]):
            internal_calls += 1
            if sim.apply_single_update_step(moved_cube, move_id ^ 1) != 1:
                raise RuntimeError("ESA rejected an inverse while traversing diagnostic BFS.")
        for moved_cube, move_id in target_path[common:]:
            internal_calls += 1
            if sim.apply_single_update_step(moved_cube, move_id) != 1:
                raise RuntimeError("ESA rejected a path prefix while traversing diagnostic BFS.")
        current_path = target_path

    found_path: tuple[tuple[int, int], ...] | None = None
    found_positions: np.ndarray | None = None
    while head < len(queue) and expanded < max_expanded:
        state, path = queue[head]
        head += 1
        move_to_path(path)
        if len(path) >= max_depth:
            continue
        expanded += 1
        for move_id in range(6):
            can_remove_without_disconnect = bool(check_connectivity_of_cubes(sim.cube_neighbours, cube_id))
            proposals += 1
            accepted_move = sim.apply_single_update_step(cube_id, move_id)
            if accepted_move != 1:
                rejected += 1
                if can_remove_without_disconnect:
                    geometry_rejections += 1
                else:
                    connectivity_rejections += 1
                continue
            accepted += 1
            child_positions = sim.cube_position.copy()
            child_point = tuple(map(int, child_positions[cube_id]))
            internal_calls += 1
            if sim.apply_single_update_step(cube_id, move_id ^ 1) != 1:
                raise RuntimeError("ESA rejected inverse move during diagnostic route search.")
            if child_point == goal:
                found_path = path + ((cube_id, move_id),)
                found_positions = child_positions
                break
            if child_point in visited:
                continue
            visited.add(child_point)
            frontier.append(child_point)
            queue.append((child_positions, path + ((cube_id, move_id),)))
        if found_path is not None:
            break
    bounded_out = found_path is None and (head < len(queue) or expanded >= max_expanded)
    return {
        "found": found_path is not None,
        "path": [list(pair) for pair in found_path] if found_path is not None else None,
        "positions": found_positions,
        "frontier": frontier,
        "expanded": expanded,
        "proposals": proposals,
        "accepted": accepted,
        "rejected": rejected,
        "connectivity_rejections": connectivity_rejections,
        "geometry_rejections": geometry_rejections,
        "internal_calls": internal_calls,
        "bounded_out": bounded_out,
    }


def _count_exact(positions: np.ndarray, cube_types: np.ndarray, target_sets: list[set[tuple[int, int, int]]]) -> int:
    return int(sum(
        tuple(map(int, positions[i])) in target_sets[int(cube_types[i])]
        for i in range(len(positions))
    ))


def _run_scenario(scenario: str, output_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    source_path = BEST_RESULTS[scenario]
    saved = json.loads(source_path.read_text(encoding="utf-8"))
    if saved.get("scenario") != scenario:
        raise ValueError(f"Best result scenario mismatch: {source_path}")
    udp = programmable_cubes_UDP(scenario)
    data_dir = Path(udp.setup["path"])
    initial = np.asarray(np.load(data_dir / "Initial_Config.npy"), dtype=np.int64)
    cube_types = np.asarray(np.load(data_dir / "Initial_Cube_Types.npy"), dtype=np.int64)
    targets = np.asarray(np.load(data_dir / "Target_Config.npy"), dtype=np.int64)
    target_types = np.asarray(np.load(data_dir / "Target_Cube_Types.npy"), dtype=np.int64)
    type_count = int(udp.setup["num_cube_types"])
    targets_by_type = [targets[target_types == t] for t in range(type_count)]
    target_sets = [{tuple(map(int, p)) for p in points} for points in targets_by_type]
    target_indices = [
        {tuple(map(int, p)): i for i, p in enumerate(targets_by_type[t])}
        for t in range(type_count)
    ]
    target_type_at = {tuple(map(int, p)): int(t) for p, t in zip(targets, target_types)}
    initial_moves = _flat_moves(saved["best"]["chromosome"])

    # First independently replay and check official fitness before diagnosing it.
    manual = ProgrammableCubes(initial.copy())
    for step, (cube_id, move_id) in enumerate(initial_moves):
        if manual.apply_single_update_step(cube_id, move_id, step=step) != 1:
            raise RuntimeError(f"{scenario}: saved best replay rejects move {step}.")
    final_positions = manual.cube_position.copy()
    if not np.array_equal(final_positions, np.asarray(saved["best"]["final_positions"], dtype=np.int64)):
        raise RuntimeError(f"{scenario}: saved result positions differ from replay.")
    official_fitness = float(udp.fitness(np.asarray(saved["best"]["chromosome"], dtype=np.int64))[0])
    if not np.array_equal(udp.final_cube_positions, final_positions):
        raise RuntimeError(f"{scenario}: udp.fitness positions differ from replay.")
    if not np.isclose(official_fitness, float(saved["best"]["fitness"]), rtol=0, atol=1e-12):
        raise RuntimeError(f"{scenario}: official fitness differs from saved JSON.")
    exact_count = _count_exact(final_positions, cube_types, target_sets)
    if exact_count != int(saved["best"]["correct_positions"]):
        raise RuntimeError(f"{scenario}: type-aware exact count differs from result.")

    occupancy = {tuple(map(int, p)): i for i, p in enumerate(final_positions)}
    assignment_matches, assignment_cost, assigned_targets = _global_assignment(
        final_positions, cube_types, targets_by_type, target_indices
    )
    initial_matches, initial_assignment_cost, _ = _global_assignment(
        initial, cube_types, targets_by_type, target_indices
    )
    missing_ids = [
        i for i in range(len(initial))
        if tuple(map(int, final_positions[i])) not in target_sets[int(cube_types[i])]
    ]

    # One official state sweep: count currently legal moves and distinguish
    # connectivity rejection from pivot-pattern/collision rejection.
    base_sim = ProgrammableCubes(final_positions.copy())
    base_snapshot = _snapshot(base_sim)
    legal_moves_by_cube: dict[int, list[dict[str, Any]]] = {}
    mobility_rows: list[dict[str, Any]] = []
    all_move_proposals = all_move_legal = all_move_rejected = 0
    all_connectivity_rejected = all_geometry_rejected = 0
    exact_locked = exact_mobile = wrong_locked = wrong_mobile = articulation_count = 0
    max_move_l1 = int(np.abs(base_sim.moveset.displacements).sum(axis=1).max())
    for cube_id in range(len(final_positions)):
        legal: list[dict[str, Any]] = []
        conn_reject = geom_reject = 0
        for move_id in range(6):
            can_detach = bool(check_connectivity_of_cubes(base_sim.cube_neighbours, cube_id))
            all_move_proposals += 1
            result = int(base_sim.apply_single_update_step(cube_id, move_id))
            if result == 1:
                all_move_legal += 1
                destination = tuple(map(int, base_sim.cube_position[cube_id]))
                delta_l1 = int(np.abs(base_sim.cube_position[cube_id] - final_positions[cube_id]).sum())
                legal.append({"move_id": move_id, "destination": destination, "delta_l1": delta_l1})
                if base_sim.apply_single_update_step(cube_id, move_id ^ 1) != 1:
                    raise RuntimeError("ESA inverse failed in one-state mobility sweep.")
                if not np.array_equal(base_sim.cube_position, final_positions):
                    raise RuntimeError("ESA inverse did not restore the mobility-sweep state.")
            else:
                all_move_rejected += 1
                if can_detach:
                    geom_reject += 1
                    all_geometry_rejected += 1
                else:
                    conn_reject += 1
                    all_connectivity_rejected += 1
        legal_moves_by_cube[cube_id] = legal
        is_exact = tuple(map(int, final_positions[cube_id])) in target_sets[int(cube_types[cube_id])]
        if conn_reject == 6:
            articulation_count += 1
        if is_exact:
            exact_mobile += int(bool(legal))
            exact_locked += int(not legal)
        else:
            wrong_mobile += int(bool(legal))
            wrong_locked += int(not legal)
        row = {
            "scenario": scenario,
            "cube_id": cube_id,
            "cube_type": int(cube_types[cube_id]),
            "position": list(map(int, final_positions[cube_id])),
            "in_correct_type_target": bool(is_exact),
            "assigned_target": list(map(int, assigned_targets[cube_id])),
            "assignment_manhattan": int(np.abs(final_positions[cube_id] - assigned_targets[cube_id]).sum()),
            "legal_moves_current_state": len(legal),
            "connectivity_rejected_moves": conn_reject,
            "pivot_or_collision_rejected_moves": geom_reject,
            "all_moves_blocked_by_current_connectivity": conn_reject == 6,
            "target_occupant_id": occupancy.get(tuple(map(int, assigned_targets[cube_id]))),
            "target_occupant_type": (
                int(cube_types[occupancy[tuple(map(int, assigned_targets[cube_id]))]])
                if tuple(map(int, assigned_targets[cube_id])) in occupancy else None
            ),
        }
        if not is_exact:
            occupant = row["target_occupant_id"]
            row["target_occupied_by_wrong_type"] = bool(
                occupant is not None and int(cube_types[occupant]) != int(cube_types[cube_id])
            )
            row["target_occupied_by_exact_same_type_cube"] = bool(
                occupant is not None and int(cube_types[occupant]) == int(cube_types[cube_id])
                and tuple(map(int, final_positions[occupant])) in target_sets[int(cube_types[occupant])]
            )
        else:
            row["target_occupied_by_wrong_type"] = False
            row["target_occupied_by_exact_same_type_cube"] = False
        mobility_rows.append(row)

    # Bounded per-cube route screening. “Not reached” means not found in this
    # shallow route budget; it is explicitly not labelled unreachable.
    task_rows: list[dict[str, Any]] = []
    route_stats = {"proposals": 0, "legal": 0, "rejected": 0,
                   "connectivity_rejections": 0, "geometry_rejections": 0,
                   "expanded": 0, "bounded_out": 0}
    for cube_id in missing_ids:
        goal = tuple(map(int, assigned_targets[cube_id]))
        sim = _clone_simulator(base_snapshot)
        route = _route_search(sim, cube_id, goal, max_expanded=2, max_depth=2)
        for key, value in (
            ("proposals", "proposals"), ("legal", "accepted"), ("rejected", "rejected"),
            ("connectivity_rejections", "connectivity_rejections"),
            ("geometry_rejections", "geometry_rejections"), ("expanded", "expanded"),
        ):
            route_stats[key] += int(route[value])
        route_stats["bounded_out"] += int(route["bounded_out"])
        occupant = occupancy.get(goal)
        task_rows.append({
            "scenario": scenario,
            "cube_id": cube_id,
            "cube_type": int(cube_types[cube_id]),
            "current_position": list(map(int, final_positions[cube_id])),
            "assigned_target": list(goal),
            "manhattan_distance": int(np.abs(final_positions[cube_id] - np.asarray(goal)).sum()),
            "target_occupied": occupant is not None,
            "target_occupant_id": occupant,
            "target_occupant_type": int(cube_types[occupant]) if occupant is not None else None,
            "target_occupant_is_wrong_type": bool(occupant is not None and int(cube_types[occupant]) != int(cube_types[cube_id])),
            "legal_moves_from_current_position": len(legal_moves_by_cube[cube_id]),
            "target_reachable_with_other_cubes_fixed_within_2_moves": bool(route["found"]),
            "bounded_route_search_expanded": int(route["expanded"]),
            "bounded_route_search_nodes_truncated": bool(route["bounded_out"]),
            "route_frontier_size": len(route["frontier"]),
            "route_frontier_nearest_manhattan": min(
                (int(np.abs(np.asarray(point) - np.asarray(goal)).sum()) for point in route["frontier"]),
                default=None,
            ),
        })

    # Probe whether legal one-step blocker relocations change a target's
    # reachable frontier for a small, explicitly bounded set of hard tasks.
    hard_tasks = sorted(
        [row for row in task_rows if not row["target_reachable_with_other_cubes_fixed_within_2_moves"]],
        key=lambda row: (
            -int(row["target_occupant_is_wrong_type"]),
            row["legal_moves_from_current_position"],
            -row["manhattan_distance"],
            row["cube_id"],
        ),
    )[: min(8, len(task_rows))]
    blocker_rows: list[dict[str, Any]] = []
    blocker_probe_totals = {"proposals": 0, "legal_blocker_relocations": 0,
                            "target_routes_enabled_within_4_moves": 0,
                            "frontier_improvements": 0, "internal_inverse_calls": 0}
    all_target_points = set(target_type_at)
    for task_row in hard_tasks:
        mover = int(task_row["cube_id"])
        goal = tuple(task_row["assigned_target"])
        source = final_positions[mover]
        goal_vec = np.asarray(goal, dtype=np.int64)
        proximity = np.max(np.abs(final_positions - source), axis=1) <= 2
        goal_proximity = np.max(np.abs(final_positions - goal_vec), axis=1) <= 2
        suspect_scores: dict[int, float] = {}
        occupant = task_row["target_occupant_id"]
        if occupant is not None and int(occupant) != mover:
            suspect_scores[int(occupant)] = 1000.0 + 100.0 * int(
                int(cube_types[int(occupant)]) != int(cube_types[mover])
            )
        for candidate in range(len(final_positions)):
            if candidate == mover:
                continue
            if proximity[candidate] or goal_proximity[candidate]:
                score = 4.0 * int(proximity[candidate]) + 3.0 * int(goal_proximity[candidate])
                score += 1.0 * int(tuple(map(int, final_positions[candidate])) in all_target_points)
                suspect_scores[candidate] = max(suspect_scores.get(candidate, 0.0), score)
        suspects = sorted(suspect_scores, key=lambda i: (suspect_scores[i], -i), reverse=True)[:4]
        baseline_route_sim = _clone_simulator(base_snapshot)
        baseline_route = _route_search(baseline_route_sim, mover, goal, max_expanded=4, max_depth=4)
        for blocker_id in suspects:
            for move_id in range(6):
                trial = _clone_simulator(base_snapshot)
                can_detach = bool(check_connectivity_of_cubes(trial.cube_neighbours, blocker_id))
                blocker_probe_totals["proposals"] += 1
                blocker_probe_totals["internal_inverse_calls"] += 0
                if trial.apply_single_update_step(blocker_id, move_id) != 1:
                    blocker_rows.append({
                        "scenario": scenario, "target_cube_id": mover,
                        "target_cube_type": int(cube_types[mover]), "target_position": list(goal),
                        "blocker_cube_id": blocker_id, "blocker_cube_type": int(cube_types[blocker_id]),
                        "blocker_was_exactly_placed": bool(tuple(map(int, final_positions[blocker_id])) in target_sets[int(cube_types[blocker_id])]),
                        "blocker_move_id": move_id, "blocker_relocation_legal": False,
                        "rejection_class": "pivot_or_collision" if can_detach else "connectivity",
                        "target_reachable_before_within_4": bool(baseline_route["found"]),
                        "target_reachable_after_within_4": False,
                        "frontier_size_before": len(baseline_route["frontier"]),
                        "frontier_size_after": None,
                        "frontier_nearest_before": min((sum(abs(a-b) for a,b in zip(point, goal)) for point in baseline_route["frontier"]), default=None),
                        "frontier_nearest_after": None,
                        "observed_dependency": False,
                    })
                    continue
                blocker_probe_totals["legal_blocker_relocations"] += 1
                moved_state = trial.cube_position.copy()
                after_route = _route_search(trial, mover, goal, max_expanded=4, max_depth=4)
                nearest_before = min((sum(abs(a-b) for a,b in zip(point, goal)) for point in baseline_route["frontier"]), default=999)
                nearest_after = min((sum(abs(a-b) for a,b in zip(point, goal)) for point in after_route["frontier"]), default=999)
                route_enabled = not baseline_route["found"] and bool(after_route["found"])
                frontier_improved = (
                    (nearest_after < nearest_before)
                    or (len(set(after_route["frontier"]) - set(baseline_route["frontier"])) > 0)
                )
                evidence = bool(route_enabled or frontier_improved)
                blocker_probe_totals["target_routes_enabled_within_4_moves"] += int(route_enabled)
                blocker_probe_totals["frontier_improvements"] += int(frontier_improved)
                blocker_rows.append({
                    "scenario": scenario, "target_cube_id": mover,
                    "target_cube_type": int(cube_types[mover]), "target_position": list(goal),
                    "blocker_cube_id": blocker_id, "blocker_cube_type": int(cube_types[blocker_id]),
                    "blocker_was_exactly_placed": bool(tuple(map(int, final_positions[blocker_id])) in target_sets[int(cube_types[blocker_id])]),
                    "blocker_move_id": move_id, "blocker_relocation_legal": True,
                    "rejection_class": "", "blocker_destination": list(map(int, moved_state[blocker_id])),
                    "target_reachable_before_within_4": bool(baseline_route["found"]),
                    "target_reachable_after_within_4": bool(after_route["found"]),
                    "frontier_size_before": len(baseline_route["frontier"]),
                    "frontier_size_after": len(after_route["frontier"]),
                    "frontier_nearest_before": nearest_before,
                    "frontier_nearest_after": nearest_after,
                    "observed_dependency": evidence,
                    "evidence": "route_enabled" if route_enabled else ("new_frontier_or_closer" if frontier_improved else "no_observed_change"),
                    "blocker_command": 1,
                    "target_route_commands_if_found": len(after_route["path"]) if after_route["path"] is not None else None,
                })

    target_occupancy_counts = {str(t): {"target_cells": len(target_sets[t]), "correctly_occupied": 0,
                                        "wrong_type_occupied": 0, "empty": 0}
                               for t in range(type_count)}
    for target_pos, target_type in target_type_at.items():
        occupant = occupancy.get(target_pos)
        info = target_occupancy_counts[str(target_type)]
        if occupant is None:
            info["empty"] += 1
        elif int(cube_types[occupant]) == target_type:
            info["correctly_occupied"] += 1
        else:
            info["wrong_type_occupied"] += 1

    official_command_limit = int(udp.setup["max_cmds"])
    assignment_lb_initial = int(math.ceil(initial_assignment_cost / max(1, max_move_l1)))
    assignment_lb_final = int(math.ceil(assignment_cost / max(1, max_move_l1)))
    commands_used = len(initial_moves)
    type_counts = {str(t): {
        "cubes": int(np.count_nonzero(cube_types == t)),
        "exact": int(sum(row["cube_type"] == t and row["in_correct_type_target"] for row in mobility_rows)),
        "not_exact": int(sum(row["cube_type"] == t and not row["in_correct_type_target"] for row in mobility_rows)),
    } for t in range(type_count)}
    summary = {
        "scenario": scenario,
        "best_result_json": str(source_path),
        "cube_count": len(initial),
        "type_count": type_count,
        "commands_in_verified_best": commands_used,
        "official_command_limit": official_command_limit,
        "remaining_command_capacity_after_this_prefix": official_command_limit - commands_used,
        "type_aware_exact_matches": exact_count,
        "incorrect_cube_count": len(initial) - exact_count,
        "all_positions_and_types_match_target": exact_count == len(initial),
        "official_fitness": official_fitness,
        "initial_exact_matches": initial_matches,
        "initial_global_assignment_manhattan_cost": initial_assignment_cost,
        "final_global_assignment_manhattan_cost": assignment_cost,
        "max_single_move_manhattan_displacement": max_move_l1,
        "optimistic_initial_commands_lower_bound": assignment_lb_initial,
        "optimistic_suffix_commands_lower_bound_from_saved_final": assignment_lb_final,
        "prefix_plus_suffix_lower_bound": commands_used + assignment_lb_final,
        "command_budget_can_be_ruled_out_by_this_lower_bound": assignment_lb_initial > official_command_limit,
        "target_occupancy_by_type": target_occupancy_counts,
        "type_counts": type_counts,
        "current_state_mobility_sweep": {
            "movement_proposals": all_move_proposals,
            "legal_moves": all_move_legal,
            "rejected_moves": all_move_rejected,
            "connectivity_rejections": all_connectivity_rejected,
            "pivot_or_collision_rejections": all_geometry_rejected,
            "articulation_at_current_state_all_six_moves_rejected_by_connectivity": articulation_count,
            "correctly_placed_but_currently_immobile": exact_locked,
            "correctly_placed_and_mobile": exact_mobile,
            "misplaced_but_currently_immobile": wrong_locked,
            "misplaced_and_mobile": wrong_mobile,
        },
        "bounded_single_cube_route_screen": {
            "tested_misplaced_cubes": len(missing_ids),
            "reachable_to_assigned_target_with_all_other_cubes_fixed_within_2_moves": sum(r["target_reachable_with_other_cubes_fixed_within_2_moves"] for r in task_rows),
            "not_reached_within_2_moves_not_a_proof_of_unreachability": sum(not r["target_reachable_with_other_cubes_fixed_within_2_moves"] for r in task_rows),
            "movement_proposals": route_stats,
        },
        "bounded_blocker_probe": blocker_probe_totals,
        "important_limit": "All route screens are bounded (2-move sweep / 4-move blocker probes). A route not found within these limits is unknown, not unreachable.",
    }
    return summary, mobility_rows, task_rows, blocker_rows


def main() -> int:
    started = perf_counter()
    os.chdir(ESA_DIR)
    output_dir = ROOT / "results" / "target_configuration_diagnostics_20261123"
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    mobility_all: list[dict[str, Any]] = []
    tasks_all: list[dict[str, Any]] = []
    blockers_all: list[dict[str, Any]] = []
    for scenario in ("ISS", "JWST", "Enterprise"):
        print(f"Analyzing {scenario}...", flush=True)
        summary, mobility, tasks, blockers = _run_scenario(scenario, output_dir)
        summaries.append(summary)
        mobility_all.extend(mobility)
        tasks_all.extend(tasks)
        blockers_all.extend(blockers)
        print(
            f"{scenario}: exact={summary['type_aware_exact_matches']}/{summary['cube_count']}, "
            f"unplaced={summary['incorrect_cube_count']}, current legal moves="
            f"{summary['current_state_mobility_sweep']['legal_moves']}, "
            f"2-move routes={summary['bounded_single_cube_route_screen']['reachable_to_assigned_target_with_all_other_cubes_fixed_within_2_moves']}, "
            f"blocker-route enablers={summary['bounded_blocker_probe']['target_routes_enabled_within_4_moves']}",
            flush=True,
        )

    def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            path.write_text("", encoding="utf-8")
            return
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: json.dumps(value) if isinstance(value, (dict, list)) else value for key, value in row.items()})

    write_csv(output_dir / "all_cube_mobility.csv", mobility_all)
    write_csv(output_dir / "unplaced_cube_targets.csv", tasks_all)
    write_csv(output_dir / "bounded_blocker_probe_evidence.csv", blockers_all)
    for summary in summaries:
        summary["runtime_seconds_for_analysis"] = perf_counter() - started
    (output_dir / "diagnostics_summary.json").write_text(json.dumps({
        "analysis_method": "Replay and udp.fitness verification; global same-type Hungarian assignment; official 6-move current-state mobility sweep; depth-limited legal route and blocker probes.",
        "scenarios": summaries,
        "limits": "A current mobility screen and bounded route probes do not prove global impossibility or global reachability.",
    }, indent=2), encoding="utf-8")
    print(f"Saved diagnostics to {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
