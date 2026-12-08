"""Goal-first, bidirectional legal-move search for small dependency groups.

The planner first fixes a desired typed-target arrangement for a group, then
searches backward from that arrangement and forward from the verified warm
state. Every search edge is executed by ESA's ProgrammableCubes simulator.
The rest of the ensemble stays fixed during a group search.
"""

from __future__ import annotations

import heapq
from itertools import count
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
ESA_DIR = PROJECT_DIR / "SpOC3-main" / "Challenge 3 Programmable Cubes"
sys.path.insert(0, str(ESA_DIR))

from advanced_optimizer import _global_assignment  # noqa: E402
from adaptive_lns import _flat, _read_moves, _replay  # noqa: E402
from programmable_cubes_UDP import (  # noqa: E402
    ProgrammableCubes,
    check_connectivity_of_cubes,
    check_if_move_is_valid,
    get_surrounding_cubes,
    programmable_cubes_UDP,
    scan_surrounding,
)


def _exact_count(positions: np.ndarray, cube_types: np.ndarray,
                 target_sets: list[set[tuple[int, int, int]]]) -> int:
    return sum(tuple(map(int, positions[i])) in target_sets[int(cube_types[i])]
               for i in range(len(positions)))


def _focus_precondition_cost(
    positions: np.ndarray,
    focus_ids: tuple[int, ...],
    goals: list[tuple[tuple[int, int, int], ...]],
    moveset: Any,
) -> int:
    """Estimate how blocked each focus cube's target-progress pivots are.

    This uses the official move pattern arrays and mapping. It affects only
    expansion order: official apply_single_update_step remains authoritative.
    A zero cost means some pivot pattern for a target-progress command is open.
    """
    occupancy = {tuple(map(int, p)) for p in positions}
    total = 0
    offsets_by_axis = moveset.diffs_to_surrounding
    for focus_index, cube_id in enumerate(focus_ids):
        point = positions[cube_id].astype(np.int64)
        target_options = [variant[focus_index] for variant in goals]
        if any(tuple(map(int, point)) == goal for goal in target_options):
            continue
        distances = [int(np.abs(point - np.asarray(goal)).sum()) for goal in target_options]
        move_scores: list[int] = []
        for move_id in range(6):
            axis, direction = divmod(move_id, 2)
            offsets = offsets_by_axis[axis]
            occupied_bits = [
                tuple(map(int, point + offsets[index])) in occupancy
                for index in range(len(offsets))
            ]
            pattern_costs = []
            for raw_pattern in moveset.move_pattern_mapping[direction]:
                pattern = int(raw_pattern)
                required = moveset.move_patterns_occupied[pattern]
                forbidden = moveset.move_patterns_empty[pattern]
                cost = sum(not occupied_bits[int(index)] for index in required)
                cost += sum(occupied_bits[int(index)] for index in forbidden)
                pattern_costs.append(cost)
            # Commands that can reduce distance to a selected target are the
            # first priorities; sideways legal moves remain available if no
            # direct-progress move pattern is currently considered.
            displacement_indices = [
                int(value) for value in moveset.move_pattern_mapping[direction]
            ]
            is_progress = any(
                int(np.abs(point + np.asarray(moveset.displacements[axis * moveset.number_moves + pat])
                           - np.asarray(goal)).sum()) < distances[gi]
                for pat in displacement_indices for gi, goal in enumerate(target_options)
            )
            if is_progress:
                move_scores.append(min(pattern_costs, default=8))
        if not move_scores:
            # Fall back to the least obstructed pivot if the target is diagonal
            # or a temporary reposition is required first.
            for move_id in range(6):
                axis, direction = divmod(move_id, 2)
                offsets = offsets_by_axis[axis]
                occupied_bits = [
                    tuple(map(int, point + offsets[index])) in occupancy
                    for index in range(len(offsets))
                ]
                costs = []
                for raw_pattern in moveset.move_pattern_mapping[direction]:
                    pattern = int(raw_pattern)
                    costs.append(
                        sum(not occupied_bits[int(index)] for index in moveset.move_patterns_occupied[pattern])
                        + sum(occupied_bits[int(index)] for index in moveset.move_patterns_empty[pattern])
                    )
                move_scores.append(min(costs, default=8))
        if not _connected_without_cube(positions, cube_id):
            total += 12
        else:
            total += min(move_scores, default=8)
    return int(total)


def _focus_progress_move_count(
    positions: np.ndarray,
    focus_ids: tuple[int, ...],
    goals: list[tuple[tuple[int, int, int], ...]],
    moveset: Any,
) -> int:
    """Count actual ESA-pattern legal moves that reduce focus-target distance."""
    occupancy = {tuple(map(int, p)) for p in positions}
    total = 0
    for focus_index, cube_id in enumerate(focus_ids):
        if not _connected_without_cube(positions, cube_id):
            continue
        point = positions[cube_id].astype(np.int64)
        target_options = [variant[focus_index] for variant in goals]
        current_distance = min(int(np.abs(point - np.asarray(goal)).sum()) for goal in target_options)
        for move_id in range(6):
            axis, direction = divmod(move_id, 2)
            occupance = np.asarray([
                tuple(map(int, point + offset)) in occupancy
                for offset in moveset.diffs_to_surrounding[axis]
            ], dtype=np.bool_)
            legal, pattern = check_if_move_is_valid(
                direction, occupance, moveset.move_pattern_mapping,
                moveset.move_patterns_occupied, moveset.move_patterns_empty,
            )
            if not legal:
                continue
            displacement = np.asarray(
                moveset.displacements[axis * moveset.number_moves + int(pattern)], dtype=np.int64
            )
            destination = point + displacement
            new_distance = min(
                int(np.abs(destination - np.asarray(goal)).sum()) for goal in target_options
            )
            if new_distance < current_distance:
                total += 1
    return total


def _evaluate_focus_state(
    simulator: ProgrammableCubes,
    focus_ids: tuple[int, ...],
    goals: list[tuple[tuple[int, int, int], ...]],
    occupied: set[tuple[int, int, int]] | None = None,
) -> tuple[int, int]:
    """Compute both focus heuristics from one live, official simulator state.

    The state-dependent occupancy set is built once, and articulation is
    checked once per focus cube through the same maintained neighbor graph and
    connectivity predicate used by ESA's move validator. This function only
    orders search states; every attempted transition still goes through
    apply_single_update_step().
    """
    positions = simulator.cube_position
    moveset = simulator.moveset
    if occupied is None:
        occupied = {tuple(map(int, point)) for point in positions}
    precondition_total = 0
    progress_total = 0

    for focus_index, cube_id in enumerate(focus_ids):
        point = positions[cube_id]
        target_options = goals and [variant[focus_index] for variant in goals]
        if not target_options:
            continue
        point_key = (int(point[0]), int(point[1]), int(point[2]))
        if point_key in target_options:
            continue

        current_distances = [
            abs(point_key[0] - goal[0])
            + abs(point_key[1] - goal[1])
            + abs(point_key[2] - goal[2])
            for goal in target_options
        ]
        stays_connected = check_connectivity_of_cubes(
            simulator.cube_neighbours, cube_id
        )
        best_progress_cost: int | None = None
        fallback_cost: int | None = None

        for move_id in range(6):
            axis, direction = divmod(move_id, 2)
            offsets = moveset.diffs_to_surrounding[axis]
            occupied_bits = np.fromiter(
                (
                    (int(point[0] + offset[0]),
                     int(point[1] + offset[1]),
                     int(point[2] + offset[2])) in occupied
                    for offset in offsets
                ),
                dtype=np.bool_,
                count=len(offsets),
            )

            pattern_costs: list[int] = []
            for raw_pattern in moveset.move_pattern_mapping[direction]:
                pattern = int(raw_pattern)
                required = moveset.move_patterns_occupied[pattern]
                forbidden = moveset.move_patterns_empty[pattern]
                cost = sum(not occupied_bits[int(index)] for index in required)
                cost += sum(occupied_bits[int(index)] for index in forbidden)
                pattern_costs.append(cost)
            direction_cost = min(pattern_costs, default=8)
            fallback_cost = direction_cost if fallback_cost is None else min(fallback_cost, direction_cost)

            is_target_progress_direction = False
            for pattern_value in moveset.move_pattern_mapping[direction]:
                pattern = int(pattern_value)
                displacement = moveset.displacements[
                    axis * moveset.number_moves + pattern
                ]
                for goal_index, goal in enumerate(target_options):
                    next_distance = (
                        abs(int(point[0] + displacement[0]) - goal[0])
                        + abs(int(point[1] + displacement[1]) - goal[1])
                        + abs(int(point[2] + displacement[2]) - goal[2])
                    )
                    if next_distance < current_distances[goal_index]:
                        is_target_progress_direction = True
                        break
                if is_target_progress_direction:
                    break
            if is_target_progress_direction:
                best_progress_cost = (
                    direction_cost if best_progress_cost is None
                    else min(best_progress_cost, direction_cost)
                )

            legal_pivot, selected_pattern = check_if_move_is_valid(
                direction,
                occupied_bits,
                moveset.move_pattern_mapping,
                moveset.move_patterns_occupied,
                moveset.move_patterns_empty,
            )
            if stays_connected and legal_pivot:
                displacement = moveset.displacements[
                    axis * moveset.number_moves + int(selected_pattern)
                ]
                destination = (
                    int(point[0] + displacement[0]),
                    int(point[1] + displacement[1]),
                    int(point[2] + displacement[2]),
                )
                new_distance = min(
                    abs(destination[0] - goal[0])
                    + abs(destination[1] - goal[1])
                    + abs(destination[2] - goal[2])
                    for goal in target_options
                )
                if new_distance < min(current_distances):
                    progress_total += 1

        if not stays_connected:
            precondition_total += 12
        elif best_progress_cost is not None:
            precondition_total += best_progress_cost
        else:
            precondition_total += 8 if fallback_cost is None else fallback_cost

    return int(precondition_total), int(progress_total)


def _connected_without_cube(positions: np.ndarray, cube_id: int) -> bool:
    if len(positions) <= 2:
        return True
    lookup = {tuple(map(int, point)): i for i, point in enumerate(positions) if i != cube_id}
    start = next(i for i in range(len(positions)) if i != cube_id)
    seen = {start}
    todo = [start]
    offsets = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    while todo:
        current = todo.pop()
        x, y, z = map(int, positions[current])
        for dx, dy, dz in offsets:
            neighbor = lookup.get((x + dx, y + dy, z + dz))
            if neighbor is not None and neighbor not in seen:
                seen.add(neighbor)
                todo.append(neighbor)
    return len(seen) == len(positions) - 1


def _connected(positions: np.ndarray) -> bool:
    """Check the simulator's face-neighbor connectivity condition."""
    n = len(positions)
    if n < 2:
        return True
    seen = {0}
    todo = [0]
    while todo:
        i = todo.pop()
        delta = np.abs(positions - positions[i]).sum(axis=1)
        for j in np.flatnonzero(delta == 1):
            j = int(j)
            if j not in seen:
                seen.add(j)
                todo.append(j)
    return len(seen) == n


def _group_key(positions: np.ndarray, group: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(int(v) for v in positions[np.asarray(group, dtype=np.int64)].reshape(-1))


def _positions_for_key(base: np.ndarray, group: tuple[int, ...],
                       key: tuple[int, ...]) -> np.ndarray:
    positions = base.copy()
    positions[np.asarray(group, dtype=np.int64)] = np.asarray(key, dtype=np.int64).reshape(-1, 3)
    return positions


def _components_without(positions: np.ndarray, excluded: int
                        ) -> tuple[dict[tuple[int, int, int], int], dict[int, int]]:
    """Return coordinate lookup and face-connectivity components after removal."""
    coordinate_to_id = {
        tuple(map(int, point)): i for i, point in enumerate(positions) if i != excluded
    }
    labels: dict[int, int] = {}
    component = 0
    offsets = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    for cube_id in coordinate_to_id.values():
        if cube_id in labels:
            continue
        labels[cube_id] = component
        todo = [cube_id]
        while todo:
            current = todo.pop()
            x, y, z = map(int, positions[current])
            for dx, dy, dz in offsets:
                neighbor = coordinate_to_id.get((x + dx, y + dy, z + dz))
                if neighbor is not None and neighbor not in labels:
                    labels[neighbor] = component
                    todo.append(neighbor)
        component += 1
    return coordinate_to_id, labels


def _goal_predecessors(
    goal_state: np.ndarray,
    group: tuple[int, ...],
    moveset: Any,
    stats: dict[str, Any],
    proposal_limit: int,
) -> list[tuple[tuple[int, ...], int]]:
    """Generate predecessors by checking forward moves into the goal state.

    ESA's command inverse is not always a legal reverse transition because the
    connectivity test is evaluated at the cube's source. For each possible
    source displacement, this routine reconstructs a candidate predecessor,
    checks connectivity and pivot-pattern precedence, then confirms the edge
    with the official simulator in the forward direction.
    """
    all_points = {tuple(map(int, p)): i for i, p in enumerate(goal_state)}
    found: dict[tuple[int, ...], int] = {}
    local_proposals = 0
    displacements = moveset.displacements
    for cube_id in group:
        coordinate_to_id, component_labels = _components_without(goal_state, cube_id)
        other_ids = [i for i in range(len(goal_state)) if i != cube_id]
        other_positions = goal_state[np.asarray(other_ids, dtype=np.int64)]
        current = goal_state[cube_id].astype(np.int64)
        for move_id in range(6):
            axis, direction = divmod(move_id, 2)
            pattern_options = moveset.move_pattern_mapping[direction]
            for raw_pattern in pattern_options:
                if local_proposals >= proposal_limit:
                    return [(key, action) for key, action in found.items()]
                local_proposals += 1
                pattern = int(raw_pattern)
                stats["proposals"] += 1
                displacement = np.asarray(displacements[axis * moveset.number_moves + pattern], dtype=np.int64)
                predecessor_point = current - displacement
                predecessor_key = tuple(map(int, predecessor_point))
                if predecessor_key in all_points:
                    stats["rejected_transitions"] += 1
                    continue

                # The simulator's connectivity check removes the moving cube
                # from the source ensemble. All its other cubes are unchanged.
                face_offsets = ((1, 0, 0), (-1, 0, 0), (0, 1, 0),
                                (0, -1, 0), (0, 0, 1), (0, 0, -1))
                direct_neighbors = []
                px, py, pz = predecessor_key
                for dx, dy, dz in face_offsets:
                    neighbor = coordinate_to_id.get((px + dx, py + dy, pz + dz))
                    if neighbor is not None:
                        direct_neighbors.append(neighbor)
                if not direct_neighbors or len({component_labels[i] for i in direct_neighbors}) != 1:
                    stats["rejected_transitions"] += 1
                    continue

                occupance = scan_surrounding(
                    predecessor_point,
                    moveset.diffs_to_surrounding[axis],
                    other_positions,
                )
                legal_pattern, selected_pattern = check_if_move_is_valid(
                    direction, occupance, moveset.move_pattern_mapping,
                    moveset.move_patterns_occupied, moveset.move_patterns_empty,
                )
                if not legal_pattern:
                    stats["rejected_transitions"] += 1
                    continue
                actual_displacement = np.asarray(
                    displacements[axis * moveset.number_moves + int(selected_pattern)],
                    dtype=np.int64,
                )
                if not np.array_equal(predecessor_point + actual_displacement, current):
                    stats["rejected_transitions"] += 1
                    continue

                predecessor_state = goal_state.copy()
                predecessor_state[cube_id] = predecessor_point
                official = ProgrammableCubes(predecessor_state.copy())
                stats["official_predecessor_checks"] = stats.get("official_predecessor_checks", 0) + 1
                result = official.apply_single_update_step(cube_id, move_id)
                if result != 1 or not np.array_equal(official.cube_position, goal_state):
                    stats["rejected_transitions"] += 1
                    stats["precheck_false_positives"] = stats.get("precheck_false_positives", 0) + 1
                    continue
                stats["legal_transitions"] += 1
                child_key = _group_key(predecessor_state, group)
                found.setdefault(child_key, cube_id * 6 + move_id)
    return [(key, action) for key, action in found.items()]


def _precondition_helpers(
    positions: np.ndarray,
    group: tuple[int, ...],
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Rank outside cubes that block legal predecessor moves of group goals."""
    simulator = ProgrammableCubes(positions.copy())
    moveset = simulator.moveset
    occupancy = {tuple(map(int, p)): i for i, p in enumerate(positions)}
    active = set(group)
    scores: dict[int, float] = {}
    reasons: dict[int, set[str]] = {}

    def add(cube_id: int | None, score: float, reason: str) -> None:
        if cube_id is None or cube_id in active:
            return
        scores[cube_id] = scores.get(cube_id, 0.0) + score
        reasons.setdefault(cube_id, set()).add(reason)

    for cube_id in group:
        if not check_connectivity_of_cubes(simulator.cube_neighbours, cube_id):
            for neighbor in simulator.cube_neighbours[cube_id]:
                add(int(neighbor), 10.0, f"face-connectivity neighbor of {cube_id}")
            continue
        for move_id in range(6):
            axis, direction = divmod(move_id, 2)
            surrounding_positions = positions[simulator.cube_surroundings[cube_id]]
            occupance = scan_surrounding(
                positions[cube_id], moveset.diffs_to_surrounding[axis], surrounding_positions
            )
            legal, _ = check_if_move_is_valid(
                direction, occupance, moveset.move_pattern_mapping,
                moveset.move_patterns_occupied, moveset.move_patterns_empty,
            )
            if legal:
                continue
            patterns: list[tuple[int, int, list[int], list[int]]] = []
            for raw_pattern in moveset.move_pattern_mapping[direction]:
                pattern = int(raw_pattern)
                missing = [int(i) for i in moveset.move_patterns_occupied[pattern]
                           if not occupance[int(i)]]
                blocked = [int(i) for i in moveset.move_patterns_empty[pattern]
                           if occupance[int(i)]]
                patterns.append((len(missing) + len(blocked), pattern, missing, blocked))
            if not patterns:
                continue
            minimum = min(item[0] for item in patterns)
            for _, pattern, missing, blocked in patterns:
                if len(missing) + len(blocked) != minimum:
                    continue
                for index in blocked:
                    offset = moveset.diffs_to_surrounding[axis][index]
                    cell = tuple(map(int, positions[cube_id] + offset))
                    add(occupancy.get(cell), 3.0, f"occupies forbidden pivot cell for {cube_id}/move{move_id}")
                for index in missing:
                    offset = moveset.diffs_to_surrounding[axis][index]
                    support = positions[cube_id] + offset
                    # A missing support needs a cube to be brought into the
                    # cell. Nearby cubes are concrete candidates; the official
                    # simulator will decide whether any route is legal.
                    for other_id, point in enumerate(positions):
                        if other_id in active:
                            continue
                        distance = int(np.abs(point - support).sum())
                        if 0 < distance <= 3:
                            add(other_id, 1.0 / distance, f"near support cell for {cube_id}/move{move_id}")

    ranked = sorted(scores, key=lambda cube_id: (-scores[cube_id], cube_id))[:limit]
    return [
        {"cube_id": cube_id, "score": scores[cube_id], "reasons": sorted(reasons[cube_id])}
        for cube_id in ranked
    ]


def _goal_variants(
    positions: np.ndarray,
    group: tuple[int, ...],
    assigned: np.ndarray,
    cube_types: np.ndarray,
    targets_by_type: list[np.ndarray],
    max_variants: int,
) -> list[tuple[tuple[int, int, int], ...]]:
    """Build low-cost joint target assignments rather than one-cube swaps.

    Every group cube receives a distinct target of its own type. Targets occupied
    by cubes outside the active group are unavailable. A small k-best beam over
    partial assignments creates coordinated endpoint alternatives; the global
    Hungarian assignment is always retained as the first candidate.
    """
    occupancy = {tuple(map(int, p)): i for i, p in enumerate(positions)}
    group_set = set(group)
    base = tuple(tuple(map(int, assigned[i])) for i in group)
    variants = [base]
    # The assignment baseline is already optimal for total Manhattan distance.
    # The alternatives below are intentionally different matchings that may
    # shorten legal local move sequences or avoid target interlocking.
    partials: list[tuple[int, tuple[tuple[int, int, int], ...], frozenset[tuple[int, int, int]]]] = [
        (0, (), frozenset())
    ]
    for offset, cube_id in enumerate(group):
        typ = int(cube_types[cube_id])
        candidates: list[tuple[int, tuple[int, int, int]]] = []
        for target in targets_by_type[typ]:
            goal = tuple(map(int, target))
            occupant = occupancy.get(goal)
            if occupant is not None and occupant not in group_set:
                continue
            distance = int(np.abs(positions[cube_id] - np.asarray(goal)).sum())
            candidates.append((distance, goal))
        assigned_goal = base[offset]
        candidates.sort(key=lambda item: (item[1] != assigned_goal, item[0], item[1]))
        # Keep the assigned target and nearest alternatives; broad target lists
        # would make partial-assignment branching dominate the planner budget.
        selected = candidates[: min(5, max(2, max_variants))]
        if assigned_goal not in {goal for _, goal in selected}:
            selected.insert(0, (int(np.abs(positions[cube_id] - np.asarray(assigned_goal)).sum()), assigned_goal))
        expanded = []
        for accumulated_cost, chosen, used in partials:
            for distance, goal in selected:
                if goal in used:
                    continue
                extra = 0 if goal == assigned_goal else 1
                expanded.append((accumulated_cost + distance + extra, chosen + (goal,), used | {goal}))
        expanded.sort(key=lambda item: (item[0], item[1]))
        partials = expanded[:max(16, max_variants * 4)]
    for _, assignment, _ in partials:
        if assignment not in variants:
            variants.append(assignment)
        if len(variants) >= max_variants:
            break
    return variants


def _bidirectional_search(
    start_positions: np.ndarray,
    goal_positions: np.ndarray,
    group: tuple[int, ...],
    proposal_limit: int,
    state_limit: int,
    max_depth_per_side: int,
) -> tuple[tuple[tuple[int, int], ...] | None, dict[str, Any]]:
    """Meet goal-directed A* with exact, simulator-checked predecessors.

    The lower-bound heuristic is the sum, over group cubes, of half their
    Manhattan distance rounded up. One ESA move changes only one cube and by
    at most two Manhattan units. States with temporary placement losses remain
    eligible; the heuristic orders them but never prunes them by match count.
    """
    group = tuple(group)
    start_key = _group_key(start_positions, group)
    goal_key = _group_key(goal_positions, group)
    stats: dict[str, Any] = {
        "proposals": 0, "legal_transitions": 0, "rejected_transitions": 0,
        "expanded_forward": 0, "expanded_backward": 0, "states_forward": 1,
        "states_backward": 1, "inverse_restores": 0, "inverse_fallback_resets": 0,
        "official_predecessor_checks": 0, "precheck_false_positives": 0,
        "max_forward_depth": 0, "max_backward_depth": 0, "meeting": False,
    }
    if start_key == goal_key:
        return (), stats

    f_parent: dict[tuple[int, ...], tuple[tuple[int, ...], int] | None] = {start_key: None}
    b_parent: dict[tuple[int, ...], tuple[tuple[int, ...], int] | None] = {goal_key: None}
    f_depth = {start_key: 0}
    b_depth = {goal_key: 0}
    f_g = {start_key: 0}
    b_g = {goal_key: 0}
    serial = count()

    def heuristic(key: tuple[int, ...], other: tuple[int, ...]) -> int:
        current = np.asarray(key, dtype=np.int64).reshape(-1, 3)
        target = np.asarray(other, dtype=np.int64).reshape(-1, 3)
        per_cube_l1 = np.abs(current - target).sum(axis=1)
        return int(np.ceil(per_cube_l1 / 2.0).sum())

    f_open = [(heuristic(start_key, goal_key), 0, next(serial), start_key)]
    b_open = [(heuristic(goal_key, start_key), 0, next(serial), goal_key)]
    f_sim = ProgrammableCubes(start_positions.copy())
    moveset = f_sim.moveset
    f_cursor: tuple[int, ...] = ()
    meeting: tuple[int, ...] | None = None

    # Paths are encoded as (cube_id * 6 + move_id) so both the mover and move
    # survive parent-chain reconstruction without storing full states.
    def decode(action: int) -> tuple[int, int]:
        return divmod(action, 6)

    def reconstruct(root: tuple[int, ...], node: tuple[int, ...],
                    parents: dict[tuple[int, ...], tuple[tuple[int, ...], int] | None]
                    ) -> tuple[int, ...]:
        actions = []
        current = node
        while current != root:
            item = parents[current]
            if item is None:
                raise RuntimeError("Broken bidirectional-search parent chain.")
            current, action = item
            actions.append(action)
        actions.reverse()
        return tuple(actions)

    def sync(sim: ProgrammableCubes, root: np.ndarray, current: tuple[int, ...],
             target: tuple[int, ...]) -> tuple[int, ...]:
        common = 0
        while common < min(len(current), len(target)) and current[common] == target[common]:
            common += 1
        try:
            for encoded in reversed(current[common:]):
                cube_id, move_id = decode(encoded)
                if sim.apply_single_update_step(cube_id, move_id ^ 1) != 1:
                    raise RuntimeError("Stored inverse edge was rejected.")
            for encoded in target[common:]:
                cube_id, move_id = decode(encoded)
                if sim.apply_single_update_step(cube_id, move_id) != 1:
                    raise RuntimeError("Stored path edge was rejected.")
        except RuntimeError:
            stats["inverse_fallback_resets"] += 1
            sim.reset(root.copy())
            for encoded in target:
                cube_id, move_id = decode(encoded)
                if sim.apply_single_update_step(cube_id, move_id) != 1:
                    raise RuntimeError("Cannot reconstruct a stored legal path from its root.")
        return target

    while f_open and b_open and stats["proposals"] < proposal_limit:
        if len(f_parent) + len(b_parent) >= state_limit:
            break
        expand_forward = f_open[0][0] <= b_open[0][0]
        open_set = f_open if expand_forward else b_open
        g_values = f_g if expand_forward else b_g
        depth_values = f_depth if expand_forward else b_depth
        parent_map = f_parent if expand_forward else b_parent
        other_g = b_g if expand_forward else f_g
        while open_set:
            _, queued_g, _, node = heapq.heappop(open_set)
            if queued_g == g_values.get(node):
                break
        else:
            break
        node_depth = depth_values[node]
        if node_depth >= max_depth_per_side:
            continue

        if expand_forward:
            path = reconstruct(start_key, node, f_parent)
            f_cursor = sync(f_sim, start_positions, f_cursor, path)
            expected = _positions_for_key(start_positions, group, node)
            if not np.array_equal(f_sim.cube_position, expected):
                raise RuntimeError("Official simulator cursor differs from the queued forward state.")
            stats["expanded_forward"] += 1
            children: list[tuple[tuple[int, ...], int]] = []
            for cube_id in group:
                for move_id in range(6):
                    if stats["proposals"] >= proposal_limit:
                        break
                    stats["proposals"] += 1
                    result = f_sim.apply_single_update_step(cube_id, move_id)
                    if result == 0:
                        stats["rejected_transitions"] += 1
                        continue
                    if result != 1:
                        raise RuntimeError(f"Unexpected simulator result: {result!r}")
                    stats["legal_transitions"] += 1
                    child = _group_key(f_sim.cube_position, group)
                    encoded = cube_id * 6 + move_id
                    inverse_result = f_sim.apply_single_update_step(cube_id, move_id ^ 1)
                    inverse_restored = inverse_result == 1 and np.array_equal(f_sim.cube_position, expected)
                    if not inverse_restored:
                        stats["inverse_fallback_resets"] += 1
                        f_sim.reset(expected.copy())
                    else:
                        stats["inverse_restores"] += 1
                    children.append((child, encoded))
                if stats["proposals"] >= proposal_limit:
                    break
            child_g = node_depth + 1
            for child, encoded in children:
                if child_g >= f_g.get(child, 1 << 60):
                    continue
                f_parent[child] = (node, encoded)
                f_g[child] = child_g
                f_depth[child] = child_g
                stats["max_forward_depth"] = max(stats["max_forward_depth"], child_g)
                if child in b_g:
                    meeting = child
                    stats["meeting"] = True
                    break
                heapq.heappush(f_open, (
                    child_g + heuristic(child, goal_key), child_g, next(serial), child
                ))
        else:
            stats["expanded_backward"] += 1
            goal_state = _positions_for_key(goal_positions, group, node)
            predecessors = _goal_predecessors(
                goal_state, group, moveset, stats,
                proposal_limit - stats["proposals"],
            )
            child_g = node_depth + 1
            for child, forward_action in predecessors:
                if child_g >= b_g.get(child, 1 << 60):
                    continue
                b_parent[child] = (node, forward_action)
                b_g[child] = child_g
                b_depth[child] = child_g
                stats["max_backward_depth"] = max(stats["max_backward_depth"], child_g)
                if child in f_g:
                    meeting = child
                    stats["meeting"] = True
                    break
                heapq.heappush(b_open, (
                    child_g + heuristic(child, start_key), child_g, next(serial), child
                ))

        stats["states_forward"] = len(f_parent)
        stats["states_backward"] = len(b_parent)
        if meeting is not None:
            break

    if meeting is None:
        return None, stats

    f_codes = reconstruct(start_key, meeting, f_parent)
    b_codes = reconstruct(goal_key, meeting, b_parent)
    # Goal-side parent edges store their forward command (predecessor -> parent).
    forward_codes = list(f_codes)
    forward_codes.extend(reversed(b_codes))
    commands = tuple(decode(encoded) for encoded in forward_codes)
    return commands, stats


def _forward_goal_search(
    start_positions: np.ndarray,
    group: tuple[int, ...],
    focus_ids: tuple[int, ...],
    goal_variants: list[tuple[tuple[int, int, int], ...]],
    cube_types: np.ndarray,
    target_sets: list[set[tuple[int, int, int]]],
    proposal_limit: int,
    state_limit: int,
    max_depth: int,
) -> tuple[tuple[tuple[int, int], ...] | None, np.ndarray | None, dict[str, Any]]:
    """Forward A* whose goal is the focus placements plus positive net gain.

    Helpers are free to finish on any position. This removes the earlier
    requirement that every helper end at a predetermined Target, while the goal
    predicate still requires all focus cubes on compatible Target coordinates
    and a strict increase in the full typed-placement count.
    """
    search_started = perf_counter()
    group = tuple(group)
    focus_ids = tuple(focus_ids)
    start_key = _group_key(start_positions, group)
    goal_sets = []
    for goals in goal_variants:
        if len(goals) == len(group):
            selected_goals = tuple(goals[group.index(i)] for i in focus_ids)
        elif len(goals) == len(focus_ids):
            selected_goals = tuple(goals)
        else:
            raise ValueError("Each goal variant must describe the group or just the focus cubes.")
        goal_sets.append(tuple(tuple(map(int, goal)) for goal in selected_goals))
    stats: dict[str, Any] = {
        "proposals": 0, "legal_transitions": 0, "rejected_transitions": 0,
        "expanded_states": 0, "unique_states": 1, "max_depth": 0,
        "goal_tests": 0, "best_focus_cubes_on_assigned_targets": 0,
        "best_exact_placements_seen": _exact_count(start_positions, cube_types, target_sets),
        "best_exact_gain_path_found": False,
        "inverse_restores": 0, "reset_restores": 0,
        "official_simulator_calls": 0,
        "simulator_evaluation_seconds": 0.0,
        "state_feature_evaluations": 0,
        "state_feature_cache_hits": 0,
        "heuristic_evaluation_seconds": 0.0,
        "path_replay_seconds": 0.0,
        "full_state_reconstructions": 0,
        "path_reconstruction_steps": 0,
        "occupancy_set_rebuilds": 0,
        "occupancy_delta_updates": 0,
    }
    baseline = stats["best_exact_placements_seen"]
    best_key = start_key
    best_matches = baseline
    def focus_hits(key: tuple[int, ...], goals: tuple[tuple[int, int, int], ...]) -> int:
        return sum(tuple(key[3 * focus_offsets[cube_id]:3 * focus_offsets[cube_id] + 3]) == goal
                   for cube_id, goal in zip(focus_ids, goals))

    def heuristic(key: tuple[int, ...]) -> int:
        best_distance: int | None = None
        for goals in goal_sets:
            distance = 0
            for cube_id, goal in zip(focus_ids, goals):
                offset = 3 * focus_offsets[cube_id]
                x, y, z = key[offset], key[offset + 1], key[offset + 2]
                manhattan = abs(x - goal[0]) + abs(y - goal[1]) + abs(z - goal[2])
                distance += (manhattan + 1) // 2
            best_distance = distance if best_distance is None else min(best_distance, distance)
        return int(best_distance or 0)

    def goal_matches(key: tuple[int, ...]) -> bool:
        return any(all(
            tuple(key[3 * focus_offsets[cube_id]:3 * focus_offsets[cube_id] + 3]) == goal
            for cube_id, goal in zip(focus_ids, goals)
        ) for goals in goal_sets)

    parent: dict[tuple[int, ...], tuple[tuple[int, ...], int] | None] = {start_key: None}
    g_cost = {start_key: 0}
    match_count = {start_key: baseline}
    serial = count()
    focus_offsets = {cube_id: offset for offset, cube_id in enumerate(group)}
    simulator = ProgrammableCubes(start_positions.copy())
    start_occupancy = {tuple(map(int, point)) for point in simulator.cube_position}
    cursor_occupancy = start_occupancy
    stats["occupancy_set_rebuilds"] += 1
    feature_started = perf_counter()
    start_precondition, start_progress = _evaluate_focus_state(
        simulator, focus_ids, goal_sets, start_occupancy
    )
    stats["state_feature_evaluations"] += 1
    stats["heuristic_evaluation_seconds"] += perf_counter() - feature_started
    # These maps are exact caches keyed by the complete moving-group state.
    # Cubes outside `group` never move in this search, so equal keys imply the
    # same full configuration and therefore the same simulator diagnostics.
    precondition_cost: dict[tuple[int, ...], int] = {start_key: start_precondition}
    progress_moves: dict[tuple[int, ...], int] = {start_key: start_progress}
    open_heap = [(
        heuristic(start_key) + 0.65 * precondition_cost[start_key] - 0.5 * progress_moves[start_key],
        heuristic(start_key), precondition_cost[start_key], -progress_moves[start_key], -baseline,
        next(serial), start_key,
    )]
    goal_key_found: tuple[int, ...] | None = None
    cursor_path: tuple[int, ...] = ()
    stats["initial_focus_precondition_cost"] = start_precondition
    stats["best_focus_precondition_cost"] = start_precondition
    stats["initial_legal_target_progress_moves"] = start_progress
    stats["best_legal_target_progress_moves"] = start_progress
    initial_focus_distance = heuristic(start_key)
    stats["initial_focus_distance"] = initial_focus_distance
    stats["best_focus_distance"] = initial_focus_distance
    # For a resumable branch, prefer a state with an executable target-progress
    # action before preferring a merely smaller geometric distance. A closer
    # articulation can be a dead end, while a slightly farther state may have
    # opened a legal continuation.
    initial_focus_metric = (
        -start_progress, initial_focus_distance,
        start_precondition, -baseline,
    )
    best_focus_metric = initial_focus_metric
    best_focus_key = start_key

    def apply_official(cube_id: int, move_id: int) -> int:
        call_started = perf_counter()
        old_point = tuple(map(int, simulator.cube_position[cube_id]))
        result = simulator.apply_single_update_step(cube_id, move_id)
        if result == 1:
            new_point = tuple(map(int, simulator.cube_position[cube_id]))
            if new_point != old_point:
                if old_point not in cursor_occupancy or new_point in cursor_occupancy:
                    raise RuntimeError("Incremental occupancy transition is inconsistent with ESA state.")
                cursor_occupancy.remove(old_point)
                cursor_occupancy.add(new_point)
                stats["occupancy_delta_updates"] += 1
        stats["official_simulator_calls"] += 1
        stats["simulator_evaluation_seconds"] += perf_counter() - call_started
        return int(result)

    def restore_parent_state(cube_id: int, move_id: int, parent_key: tuple[int, ...]) -> None:
        inverse_result = apply_official(cube_id, move_id ^ 1)
        if inverse_result == 1 and _group_key(simulator.cube_position, group) == parent_key:
            stats["inverse_restores"] += 1
            return
        # A rejected/non-inverting reverse edge is rare. Rebuild only on this
        # fallback path, then the next state is still checked against its key.
        stats["full_state_reconstructions"] += 1
        simulator.reset(_positions_for_key(start_positions, group, parent_key))
        cursor_occupancy.clear()
        cursor_occupancy.update(tuple(map(int, point)) for point in simulator.cube_position)
        stats["occupancy_set_rebuilds"] += 1
        stats["reset_restores"] += 1

    while open_heap and stats["proposals"] < proposal_limit and len(parent) < state_limit:
        _, _, _, _, _, _, node = heapq.heappop(open_heap)
        depth = g_cost[node]
        if depth > max_depth:
            continue
        # Move the owned simulator between frontier states through the stored
        # legal path. This avoids rebuilding all cube surroundings for every
        # state. If any inverse edge fails, reconstruct from the root instead.
        path_codes: list[int] = []
        path_node = node
        while path_node != start_key:
            item = parent[path_node]
            if item is None:
                raise RuntimeError("Forward-search parent chain is incomplete.")
            path_node, encoded = item
            path_codes.append(encoded)
        target_path = tuple(reversed(path_codes))
        stats["path_reconstruction_steps"] += len(target_path)
        common = 0
        while common < min(len(cursor_path), len(target_path)) and cursor_path[common] == target_path[common]:
            common += 1
        try:
            for encoded in reversed(cursor_path[common:]):
                cube_id, move_id = divmod(encoded, 6)
                if apply_official(cube_id, move_id ^ 1) != 1:
                    raise RuntimeError("Inverse frontier path move was rejected.")
            for encoded in target_path[common:]:
                cube_id, move_id = divmod(encoded, 6)
                if apply_official(cube_id, move_id) != 1:
                    raise RuntimeError("Stored frontier path move was rejected.")
        except RuntimeError:
            stats["full_state_reconstructions"] += 1
            simulator.reset(start_positions.copy())
            cursor_occupancy.clear()
            cursor_occupancy.update(tuple(map(int, point)) for point in simulator.cube_position)
            stats["occupancy_set_rebuilds"] += 1
            for encoded in target_path:
                cube_id, move_id = divmod(encoded, 6)
                if apply_official(cube_id, move_id) != 1:
                    raise RuntimeError("Cannot replay a queued frontier path from the root.")
            stats["reset_restores"] += 1
        cursor_path = target_path
        if _group_key(simulator.cube_position, group) != node:
            raise RuntimeError("Cursor-based simulator state does not match the queued node.")
        # The persistent occupancy set follows every official simulator move,
        # including cursor-path inverses and child rollbacks.
        occupied_coords = cursor_occupancy
        stats["expanded_states"] += 1
        hits = max((focus_hits(node, goals) for goals in goal_sets), default=0)
        stats["best_focus_cubes_on_assigned_targets"] = max(
            stats["best_focus_cubes_on_assigned_targets"], hits
        )
        stats["best_exact_placements_seen"] = max(
            stats["best_exact_placements_seen"], match_count[node]
        )
        stats["goal_tests"] += 1
        if match_count[node] > baseline and goal_matches(node):
            goal_key_found = node
            break
        if depth == max_depth:
            continue

        for cube_id in group:
            old_point = simulator.cube_position[cube_id].copy()
            old_exact = tuple(map(int, old_point)) in target_sets[int(cube_types[cube_id])]
            for move_id in range(6):
                if stats["proposals"] >= proposal_limit:
                    break
                stats["proposals"] += 1
                result = apply_official(cube_id, move_id)
                if result == 0:
                    stats["rejected_transitions"] += 1
                    continue
                if result != 1:
                    raise RuntimeError(f"Unexpected official simulator result: {result!r}")
                stats["legal_transitions"] += 1
                child = _group_key(simulator.cube_position, group)
                new_point = tuple(map(int, simulator.cube_position[cube_id]))
                new_exact = new_point in target_sets[int(cube_types[cube_id])]
                child_matches = match_count[node] + int(new_exact) - int(old_exact)
                if child in parent and g_cost[child] <= depth + 1:
                    restore_parent_state(cube_id, move_id, node)
                    continue
                if depth + 1 > max_depth:
                    restore_parent_state(cube_id, move_id, node)
                    continue
                parent[child] = (node, cube_id * 6 + move_id)
                g_cost[child] = depth + 1
                match_count[child] = child_matches
                if child_matches > best_matches:
                    best_matches = child_matches
                    best_key = child
                    stats["best_exact_placements_seen"] = best_matches
                    stats["best_exact_gain_path_found"] = best_matches > baseline
                stats["max_depth"] = max(stats["max_depth"], depth + 1)
                if child in precondition_cost:
                    child_precondition_cost = precondition_cost[child]
                    child_progress_moves = progress_moves[child]
                    stats["state_feature_cache_hits"] += 1
                else:
                    feature_started = perf_counter()
                    child_precondition_cost, child_progress_moves = _evaluate_focus_state(
                        simulator, focus_ids, goal_sets, occupied_coords
                    )
                    stats["state_feature_evaluations"] += 1
                    stats["heuristic_evaluation_seconds"] += perf_counter() - feature_started
                    precondition_cost[child] = child_precondition_cost
                    progress_moves[child] = child_progress_moves
                stats["best_focus_precondition_cost"] = min(
                    stats["best_focus_precondition_cost"], child_precondition_cost
                )
                stats["best_legal_target_progress_moves"] = max(
                    stats["best_legal_target_progress_moves"], child_progress_moves
                )
                child_h = heuristic(child)
                child_focus_metric = (
                    -child_progress_moves, child_h,
                    child_precondition_cost, -child_matches,
                )
                if child_focus_metric < best_focus_metric:
                    best_focus_metric = child_focus_metric
                    best_focus_key = child
                    stats["best_focus_distance"] = child_h
                heapq.heappush(open_heap, (
                    depth + 1 + child_h + 0.65 * child_precondition_cost - 0.5 * child_progress_moves,
                    child_h, child_precondition_cost, -child_progress_moves, -child_matches,
                    next(serial), child,
                ))
                restore_parent_state(cube_id, move_id, node)
            if stats["proposals"] >= proposal_limit:
                break
        stats["unique_states"] = len(parent)

    result_key = goal_key_found
    stats["focus_goal_reached"] = goal_key_found is not None
    stats["endpoint_kind"] = "focus_goal" if goal_key_found is not None else None
    if result_key is None and best_matches > baseline:
        # Preserve a real net exact-placement gain even if the planned focus
        # arrangement was not completed. The caller independently replays and
        # verifies it before saving or using it as a warm start.
        result_key = best_key
        stats["endpoint_kind"] = "net_exact_gain"
    elif result_key is None and best_focus_metric < initial_focus_metric:
        # Preserve a branch that exposes target-directed moves or shortens the
        # focus route. It is never presented as a global best unless exact
        # placements rise.
        result_key = best_focus_key
        stats["endpoint_kind"] = "focus_distance_checkpoint"
    if result_key is None:
        elapsed = perf_counter() - search_started
        stats["elapsed_search_seconds"] = elapsed
        stats["search_logic_seconds"] = max(
            0.0, elapsed - stats["simulator_evaluation_seconds"]
            - stats["heuristic_evaluation_seconds"]
        )
        return None, None, stats
    encoded_path: list[int] = []
    current = result_key
    while current != start_key:
        item = parent[current]
        if item is None:
            raise RuntimeError("Forward goal search parent chain is incomplete.")
        current, action = item
        encoded_path.append(action)
    encoded_path.reverse()
    commands = tuple((action // 6, action % 6) for action in encoded_path)
    replay_started = perf_counter()
    final_positions = _replay(start_positions, commands)
    stats["path_replay_seconds"] += perf_counter() - replay_started
    if not np.array_equal(_group_key(final_positions, group), result_key):
        raise RuntimeError("Forward goal-search path does not replay to its saved endpoint.")
    elapsed = perf_counter() - search_started
    stats["elapsed_search_seconds"] = elapsed
    stats["search_logic_seconds"] = max(
        0.0, elapsed - stats["simulator_evaluation_seconds"]
        - stats["heuristic_evaluation_seconds"] - stats["path_replay_seconds"]
    )
    return commands, final_positions, stats


def run_focus_group(
    problem: str,
    warm_result_path: Path,
    group_ids: list[int],
    focus_ids: list[int],
    output_root: Path,
    proposals: int = 5000,
    state_limit: int = 1500,
    max_depth: int = 24,
    goal_variants: int = 8,
) -> dict[str, Any]:
    """Search for a net gain while leaving helper endpoints unconstrained."""
    run_started = perf_counter()
    warm_result_path = warm_result_path.resolve()
    output_root = output_root.resolve()
    os.chdir(ESA_DIR)
    warm_data = json.loads(warm_result_path.read_text(encoding="utf-8"))
    if warm_data.get("scenario", "").lower() != problem.lower():
        raise ValueError("Warm-start scenario mismatch.")
    udp = programmable_cubes_UDP(problem)
    setup = udp.setup
    data_dir = Path(setup["path"])
    initial = np.load(data_dir / "Initial_Config.npy").astype(np.int64)
    cube_types = np.load(data_dir / "Initial_Cube_Types.npy").astype(np.int64)
    targets = np.load(data_dir / "Target_Config.npy").astype(np.int64)
    target_types = np.load(data_dir / "Target_Cube_Types.npy").astype(np.int64)
    targets_by_type = [targets[target_types == t] for t in range(int(setup["num_cube_types"]))]
    target_sets = [{tuple(map(int, p)) for p in group} for group in targets_by_type]
    target_index = [
        {tuple(map(int, p)): ix for ix, p in enumerate(group)} for group in targets_by_type
    ]
    command_limit = int(setup["max_cmds"])
    best = warm_data.get("best") or warm_data.get("best_verified_official_result")
    if best is None:
        raise ValueError("Warm-start file has no best result.")
    warm_moves = _read_moves(np.asarray(best["chromosome"], dtype=np.int64), command_limit)
    warm_positions = _replay(initial, warm_moves)
    if not np.array_equal(warm_positions, np.asarray(best["final_positions"], dtype=np.int64)):
        raise RuntimeError("Warm-start replay does not match its stored final positions.")
    baseline = _exact_count(warm_positions, cube_types, target_sets)
    if baseline != int(best.get("correct_positions", best.get("correct_cubes", baseline))):
        raise RuntimeError("Warm-start exact target count mismatch.")
    group = tuple(dict.fromkeys(int(i) for i in group_ids))
    focus = tuple(dict.fromkeys(int(i) for i in focus_ids))
    if not set(focus).issubset(group):
        raise ValueError("Every focus cube must belong to the active dependency group.")
    _, assignment_cost, assigned = _global_assignment(
        warm_positions, cube_types, targets_by_type, target_index
    )
    variants = _goal_variants(
        warm_positions, group, assigned, cube_types, targets_by_type, goal_variants
    )
    # Many joint helper assignments share the same focus goals. Since helper
    # endpoints are intentionally unconstrained in this search, exploring those
    # variants separately would repeat the exact same state space.
    focus_goal_variants: list[tuple[tuple[int, int, int], ...]] = []
    seen_focus_goals: set[tuple[tuple[int, int, int], ...]] = set()
    for goals in variants:
        focus_goals = tuple(tuple(map(int, goals[group.index(i)])) for i in focus)
        if focus_goals not in seen_focus_goals:
            seen_focus_goals.add(focus_goals)
            focus_goal_variants.append(focus_goals)
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = output_root / f"goal_first_forward_{problem}_{stamp}"
    run_dir.mkdir()
    outcome: dict[str, Any] = {
        "algorithm": "Goal-first forward A* with unconstrained helper endpoints",
        "scenario": problem,
        "warm_start": str(warm_result_path),
        "group": list(group),
        "focus_cubes": list(focus),
        "baseline_exact_typed_placements": baseline,
        "assignment_cost": int(assignment_cost),
        "group_assignment_variants": len(variants),
        "distinct_focus_goal_variants": len(focus_goal_variants),
        "parameters": {
            "proposal_limit": proposals, "state_limit": state_limit,
            "max_depth": max_depth, "helper_endpoints_unconstrained": True,
        },
    }
    chosen = None
    branch_checkpoint = None
    tried_stats = []
    for focus_goals in focus_goal_variants:
        commands, positions, stats = _forward_goal_search(
            warm_positions, group, focus, [focus_goals], cube_types, target_sets,
            proposal_limit=proposals, state_limit=state_limit, max_depth=max_depth,
        )
        tried_stats.append({"focus_goal_positions": [list(goal) for goal in focus_goals], **stats})
        if commands is not None and positions is not None:
            final_count = _exact_count(positions, cube_types, target_sets)
            if final_count > baseline:
                chosen = (commands, positions, final_count, stats, focus_goals)
                break
            if stats.get("endpoint_kind") == "focus_distance_checkpoint":
                progress_gain = int(stats.get("best_legal_target_progress_moves", 0)) - int(
                    stats.get("initial_legal_target_progress_moves", 0)
                )
                distance_gain = int(stats.get("initial_focus_distance", 0)) - int(
                    stats.get("best_focus_distance", stats.get("initial_focus_distance", 0))
                )
                branch_score = (progress_gain, distance_gain)
                prior_score = (-1, -1) if branch_checkpoint is None else branch_checkpoint[0]
                if branch_score > prior_score:
                    branch_checkpoint = (
                        branch_score, commands, positions, final_count, stats, focus_goals
                    )

    outcome["goal_attempts"] = tried_stats
    summed_keys = (
        "proposals", "expanded_states", "unique_states", "legal_transitions",
        "rejected_transitions", "official_simulator_calls", "state_feature_evaluations",
        "state_feature_cache_hits", "path_reconstruction_steps",
        "occupancy_delta_updates", "full_state_reconstructions",
    )
    outcome["experiment_metrics"] = {
        key: sum(int(attempt.get(key, 0)) for attempt in tried_stats)
        for key in summed_keys
    }
    outcome["experiment_metrics"].update({
        "baseline_exact_typed_placements": baseline,
        "simulator_evaluation_seconds": sum(
            float(attempt.get("simulator_evaluation_seconds", 0.0)) for attempt in tried_stats
        ),
        "heuristic_evaluation_seconds": sum(
            float(attempt.get("heuristic_evaluation_seconds", 0.0)) for attempt in tried_stats
        ),
        "search_logic_seconds": sum(
            float(attempt.get("search_logic_seconds", 0.0)) for attempt in tried_stats
        ),
        "search_wall_seconds": sum(
            float(attempt.get("elapsed_search_seconds", 0.0)) for attempt in tried_stats
        ),
    })
    outcome["improvement_found"] = chosen is not None
    if chosen is not None:
        commands, positions, final_count, stats, focus_goals = chosen
        full_moves = tuple(warm_moves) + tuple(commands)
        if len(full_moves) > command_limit:
            outcome["improvement_found"] = False
            outcome["failure_reason"] = "official_command_limit_exceeded"
        else:
            replay_positions = _replay(initial, full_moves)
            if not np.array_equal(replay_positions, positions):
                raise RuntimeError("Independent replay differs from the group search result.")
            chromosome = _flat(full_moves)
            fitness = float(udp.fitness(chromosome)[0])
            udp_positions = np.asarray(udp.final_cube_positions, dtype=np.int64).copy()
            if not np.array_equal(udp_positions, positions):
                raise RuntimeError("Official UDP positions differ from independent replay.")
            verified_count = _exact_count(udp_positions, cube_types, target_sets)
            if verified_count != final_count or verified_count <= baseline:
                raise RuntimeError("Candidate failed exact typed-placement verification.")
            outcome["verified_best"] = {
                "exact_typed_placements": verified_count,
                "incorrect_cubes": len(initial) - verified_count,
                "accepted_commands": len(full_moves),
                "fitness": fitness,
                "final_positions": udp_positions.tolist(),
                "chromosome": chromosome.tolist(),
                "group_macro": [list(move) for move in commands],
                "selected_focus_goals": [list(goal) for goal in focus_goals],
                "all_positions_and_types_match_target": verified_count == len(initial),
                "independent_replay": True,
                "udp_positions_match_replay": True,
                "fitness_matches_udp": True,
            }
    elif branch_checkpoint is not None:
        branch_score, commands, positions, final_count, stats, focus_goals = branch_checkpoint
        progress_gain, distance_gain = branch_score
        full_moves = tuple(warm_moves) + tuple(commands)
        if len(full_moves) <= command_limit:
            replay_positions = _replay(initial, full_moves)
            if not np.array_equal(replay_positions, positions):
                raise RuntimeError("Branch checkpoint replay differs from the search endpoint.")
            chromosome = _flat(full_moves)
            fitness = float(udp.fitness(chromosome)[0])
            udp_positions = np.asarray(udp.final_cube_positions, dtype=np.int64).copy()
            if not np.array_equal(udp_positions, replay_positions):
                raise RuntimeError("UDP positions differ from the branch checkpoint replay.")
            verified_count = _exact_count(udp_positions, cube_types, target_sets)
            if verified_count != final_count:
                raise RuntimeError("Branch checkpoint exact-placement count changed on replay.")
            branch_path = run_dir / "focus_distance_branch_checkpoint.json"
            branch_data = {
                "algorithm": "Goal-first focus-distance branch checkpoint",
                "scenario": problem,
                "source_warm_start": str(warm_result_path),
                "group": list(group),
                "focus_cubes": list(focus),
                "focus_goal_positions": [list(goal) for goal in focus_goals],
                "focus_progress_move_gain": progress_gain,
                "focus_distance_improvement": distance_gain,
                "endpoint_kind": stats.get("endpoint_kind"),
                "exact_typed_placements": verified_count,
                "is_global_best": False,
                "all_commands_accepted": True,
                "independent_replay": True,
                "udp_positions_match_replay": True,
                "fitness": fitness,
                "best": {
                    "correct_positions": verified_count,
                    "incorrect_positions": len(initial) - verified_count,
                    "accepted_commands": len(full_moves),
                    "fitness": fitness,
                    "final_positions": udp_positions.tolist(),
                    "chromosome": chromosome.tolist(),
                },
            }
            branch_path.write_text(json.dumps(branch_data, indent=2), encoding="utf-8")
            outcome["branch_checkpoint"] = {
                "path": str(branch_path.resolve()),
                "focus_progress_move_gain": progress_gain,
                "focus_distance_improvement": distance_gain,
                "exact_typed_placements": verified_count,
                "accepted_commands": len(full_moves),
                "independent_replay": True,
                "udp_positions_match_replay": True,
                "fitness": fitness,
                "is_global_best": False,
            }
        else:
            outcome["branch_checkpoint_failure"] = "official_command_limit_exceeded"
    result_path = run_dir / f"{problem.lower()}_goal_first_forward.json"
    final_count = baseline
    if outcome.get("verified_best"):
        final_count = int(outcome["verified_best"]["exact_typed_placements"])
    elif outcome.get("branch_checkpoint"):
        final_count = int(outcome["branch_checkpoint"]["exact_typed_placements"])
    outcome["experiment_metrics"]["final_exact_typed_placements"] = final_count
    outcome["experiment_metrics"]["verified_net_placement_gain"] = max(0, final_count - baseline)
    outcome["experiment_metrics"]["total_wall_seconds"] = perf_counter() - run_started
    outcome["result_path"] = str(result_path)
    result_path.write_text(json.dumps(outcome, indent=2), encoding="utf-8")
    return outcome


def run_group(
    problem: str,
    warm_result_path: Path,
    group_ids: list[int],
    output_root: Path,
    proposals_per_goal: int = 1600,
    states_per_goal: int = 2500,
    max_depth_per_side: int = 5,
    max_goal_variants: int = 4,
) -> dict[str, Any]:
    """Try a goal-first dependency group and save its verified outcome."""
    warm_result_path = warm_result_path.resolve()
    output_root = output_root.resolve()
    os.chdir(ESA_DIR)
    warm_data = json.loads(warm_result_path.read_text(encoding="utf-8"))
    if warm_data.get("scenario", "").lower() != problem.lower():
        raise ValueError("Warm start belongs to another scenario.")
    udp = programmable_cubes_UDP(problem)
    setup = udp.setup
    data_dir = Path(setup["path"])
    initial = np.load(data_dir / "Initial_Config.npy").astype(np.int64)
    cube_types = np.load(data_dir / "Initial_Cube_Types.npy").astype(np.int64)
    targets = np.load(data_dir / "Target_Config.npy").astype(np.int64)
    target_types = np.load(data_dir / "Target_Cube_Types.npy").astype(np.int64)
    targets_by_type = [targets[target_types == t] for t in range(int(setup["num_cube_types"]))]
    target_sets = [{tuple(map(int, p)) for p in group} for group in targets_by_type]
    target_index = [
        {tuple(map(int, p)): i for i, p in enumerate(group)} for group in targets_by_type
    ]
    command_limit = int(setup["max_cmds"])

    best = warm_data.get("best") or warm_data.get("best_verified_official_result")
    if best is None:
        raise ValueError("Warm-start JSON has no best result.")
    chromosome = np.asarray(best["chromosome"], dtype=np.int64)
    warm_moves = _read_moves(chromosome, command_limit)
    warm_positions = _replay(initial, warm_moves)
    saved_positions = np.asarray(best["final_positions"], dtype=np.int64)
    if not np.array_equal(warm_positions, saved_positions):
        raise RuntimeError("Warm-start chromosome does not independently replay to its saved positions.")
    baseline_matches = _exact_count(warm_positions, cube_types, target_sets)
    if baseline_matches != int(best.get("correct_positions", best.get("correct_cubes", baseline_matches))):
        raise RuntimeError("Warm-start target count does not match exact typed-position checking.")

    group = tuple(dict.fromkeys(int(i) for i in group_ids))
    if not group or any(i < 0 or i >= len(warm_positions) for i in group):
        raise ValueError("Dependency group contains an invalid cube ID.")
    _, assignment_cost, assigned = _global_assignment(
        warm_positions, cube_types, targets_by_type, target_index
    )
    variants = _goal_variants(
        warm_positions, group, assigned, cube_types, targets_by_type, max_goal_variants
    )
    occupancy = {tuple(map(int, p)): i for i, p in enumerate(warm_positions)}
    tested_goals: list[dict[str, Any]] = []
    chosen: tuple[tuple[int, int], ...] | None = None
    chosen_positions: np.ndarray | None = None
    chosen_stats: dict[str, Any] | None = None
    chosen_goal: tuple[tuple[int, int, int], ...] | None = None
    all_goal_stats: list[dict[str, Any]] = []
    started = perf_counter()

    for goal in variants:
        goal_positions = warm_positions.copy()
        goal_positions[np.asarray(group, dtype=np.int64)] = np.asarray(goal, dtype=np.int64)
        seen_positions: set[tuple[int, int, int]] = set()
        has_collision = False
        for point in goal_positions:
            point_key = tuple(map(int, point))
            if point_key in seen_positions:
                has_collision = True
                break
            seen_positions.add(point_key)
        if has_collision:
            tested_goals.append({"goal_positions": goal, "status": "duplicate_occupancy"})
            continue
        if not _connected(goal_positions):
            tested_goals.append({"goal_positions": goal, "status": "goal_configuration_disconnected"})
            continue
        commands, stats = _bidirectional_search(
            warm_positions, goal_positions, group,
            proposal_limit=proposals_per_goal,
            state_limit=states_per_goal,
            max_depth_per_side=max_depth_per_side,
        )
        outcome = {"goal_positions": goal, **stats, "status": "route_found" if commands is not None else "no_meeting"}
        tested_goals.append(outcome)
        all_goal_stats.append(stats)
        if commands is None:
            continue
        macro_sim = ProgrammableCubes(warm_positions.copy())
        for step, (cube_id, move_id) in enumerate(commands):
            if macro_sim.apply_single_update_step(cube_id, move_id, step=step) != 1:
                raise RuntimeError(f"Goal-first reconstructed command {step} was rejected.")
        if not np.array_equal(macro_sim.cube_position, goal_positions):
            raise RuntimeError("Reconstructed forward macro did not reach its selected goal arrangement.")
        final_matches = _exact_count(macro_sim.cube_position, cube_types, target_sets)
        if final_matches <= baseline_matches:
            continue
        chosen, chosen_positions, chosen_stats, chosen_goal = commands, macro_sim.cube_position.copy(), stats, goal
        break

    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = output_root / f"goal_first_{problem}_seed_2026_{stamp}"
    run_dir.mkdir()
    record: dict[str, Any] = {
        "algorithm": "Goal-first group arrangement with bidirectional ESA-validated search",
        "scenario": problem,
        "warm_start": str(warm_result_path.resolve()),
        "dependency_group": list(group),
        "group_initial_positions": {str(i): warm_positions[i].tolist() for i in group},
        "group_assigned_target_positions": {str(i): assigned[i].tolist() for i in group},
        "global_assignment_cost": int(assignment_cost),
        "baseline_exact_typed_placements": baseline_matches,
        "goal_variants_tried": tested_goals,
        "parameters": {
            "proposals_per_goal": proposals_per_goal,
            "states_per_goal": states_per_goal,
            "max_depth_per_side": max_depth_per_side,
            "max_goal_variants": max_goal_variants,
            "fixed_outside_group": True,
        },
        "elapsed_search_seconds": perf_counter() - started,
        "improvement_found": chosen is not None,
    }

    if chosen is not None and chosen_positions is not None:
        full_moves = tuple(warm_moves) + tuple(chosen)
        if len(full_moves) > command_limit:
            record["improvement_found"] = False
            record["failure_reason"] = "official_command_limit_exceeded"
        else:
            final_chromosome = _flat(full_moves)
            replay_positions = _replay(initial, full_moves)
            if not np.array_equal(replay_positions, chosen_positions):
                raise RuntimeError("Independent full replay differs from the macro result.")
            udp_fitness = float(udp.fitness(final_chromosome)[0])
            official_positions = np.asarray(udp.final_cube_positions, dtype=np.int64).copy()
            if not np.array_equal(official_positions, replay_positions):
                raise RuntimeError("UDP positions differ from the independent full replay.")
            exact = _exact_count(official_positions, cube_types, target_sets)
            if exact <= baseline_matches:
                raise RuntimeError("Verified candidate did not increase exact typed placements.")
            verification = {
                "all_commands_accepted": True,
                "full_replay_from_initial": True,
                "replay_matches_saved_positions": True,
                "udp_positions_match_replay": True,
                "fitness": udp_fitness,
                "command_limit_respected": len(full_moves) <= command_limit,
                "all_positions_and_types_match_target": exact == len(initial),
            }
            record["verified_best"] = {
                "exact_typed_placements": exact,
                "incorrect_cubes": len(initial) - exact,
                "accepted_commands": len(full_moves),
                "fitness": udp_fitness,
                "final_positions": official_positions.tolist(),
                "chromosome": final_chromosome.tolist(),
                "goal_macro": [list(move) for move in chosen],
                "selected_goal_positions": [list(point) for point in chosen_goal or ()],
            }
            record["verification"] = verification

    result_path = run_dir / f"{problem.lower()}_goal_first_result.json"
    record["result_path"] = str(result_path.resolve())
    result_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record

