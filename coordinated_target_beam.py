"""Diverse full-state beam search for coordinated ESA Target rearrangements.

Unlike a one-focus hill-climb, this search retains several complete legal
configurations at each depth. It can temporarily lose exact typed placements,
and ranks the beam using the whole ensemble plus focus-target accessibility.
Every edge is still executed by ESA's ProgrammableCubes simulator.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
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

import goal_first_group_planner as gfp  # noqa: E402
from advanced_optimizer import _global_assignment  # noqa: E402
from adaptive_lns import _flat, _read_moves, _replay  # noqa: E402
from programmable_cubes_UDP import (  # noqa: E402
    ProgrammableCubes,
    check_connectivity_of_cubes,
    check_if_move_is_valid,
    programmable_cubes_UDP,
    scan_surrounding,
)


@dataclass
class BeamNode:
    path: tuple[tuple[int, int], ...]
    positions: np.ndarray
    state_key: bytes
    exact: int
    distance_sum: int
    precondition_cost: int
    target_progress_moves: int
    target_ready_moves: int
    target_conflicts: int
    score: float
    last_cube: int
    priority_actions: tuple[tuple[int, int], ...] = ()


def _typed_exact_count(
    positions: np.ndarray,
    cube_types: np.ndarray,
    target_sets: list[set[tuple[int, int, int]]],
) -> int:
    return sum(
        tuple(map(int, positions[cube_id])) in target_sets[int(cube_types[cube_id])]
        for cube_id in range(len(positions))
    )


def _nearest_typed_target_distance(
    cube_type: int,
    point: tuple[int, int, int],
    targets_by_type: list[np.ndarray],
    cache: dict[tuple[int, int, int, int], int],
) -> int:
    key = (int(cube_type), point[0], point[1], point[2])
    cached = cache.get(key)
    if cached is not None:
        return cached
    target_array = targets_by_type[int(cube_type)]
    distance = int(np.abs(target_array - np.asarray(point, dtype=np.int64)).sum(axis=1).min())
    cache[key] = distance
    return distance


def _same_type_goal_options(
    focus_ids: tuple[int, ...],
    positions: np.ndarray,
    cube_types: np.ndarray,
    targets_by_type: list[np.ndarray],
    assigned: np.ndarray,
    limit_per_focus: int = 4,
) -> list[list[tuple[int, int, int]]]:
    """Keep the assigned Target and nearby same-type alternatives."""
    options: list[list[tuple[int, int, int]]] = []
    for cube_id in focus_ids:
        typ = int(cube_types[cube_id])
        assigned_goal = tuple(map(int, assigned[cube_id]))
        candidates = [
            tuple(map(int, point)) for point in targets_by_type[typ]
        ]
        candidates.sort(key=lambda point: (
            point != assigned_goal,
            sum(abs(int(positions[cube_id, axis]) - point[axis]) for axis in range(3)),
            point,
        ))
        selected = list(dict.fromkeys([assigned_goal, *candidates]))[:limit_per_focus]
        options.append(selected)
    return options


def _focus_goal_variants(
    options: list[list[tuple[int, int, int]]],
    variant_limit: int = 16,
) -> list[tuple[tuple[int, int, int], ...]]:
    """Try independent and paired assignments without a full Cartesian product."""
    if not options:
        return []
    base = tuple(cube_options[0] for cube_options in options)
    variants = [base]
    seen = {base}

    def add_variant(changes: dict[int, int]) -> None:
        current = list(base)
        for focus_index, option_index in changes.items():
            current[focus_index] = options[focus_index][option_index]
        value = tuple(current)
        if value not in seen and len(variants) < variant_limit:
            seen.add(value)
            variants.append(value)

    # Test each focus's alternatives independently before coordinated changes.
    max_rank = max(len(cube_options) for cube_options in options)
    for option_index in range(1, max_rank):
        for focus_index, cube_options in enumerate(options):
            if option_index < len(cube_options):
                add_variant({focus_index: option_index})

    # Add paired changes to represent small target reassignment cycles.
    for left in range(len(options)):
        for right in range(left + 1, len(options)):
            if len(variants) >= variant_limit:
                break
            if len(options[left]) > 1 and len(options[right]) > 1:
                add_variant({left: 1, right: 1})
        if len(variants) >= variant_limit:
            break
    return variants


def _target_conflict_count(
    focus_ids: tuple[int, ...],
    goal_variants: list[tuple[tuple[int, int, int], ...]],
    occupant_by_position: dict[tuple[int, int, int], int],
) -> int:
    conflicts = 0
    for focus_index, cube_id in enumerate(focus_ids):
        best = 1
        for goals in goal_variants:
            occupant = occupant_by_position.get(goals[focus_index])
            best = min(best, int(occupant is not None and occupant != cube_id))
        conflicts += best
    return conflicts


def _dependency_core(
    focus_ids: tuple[int, ...],
    assigned: np.ndarray,
    occupant_by_position: dict[tuple[int, int, int], int],
    positions: np.ndarray,
    max_chain: int,
) -> tuple[set[int], set[int]]:
    """Follow occupied assigned Targets to build a state-specific AND group."""
    core = set(focus_ids)
    blockers: set[int] = set()
    queue = list(focus_ids)
    processed: set[int] = set()
    while queue and len(processed) < max_chain:
        cube_id = queue.pop(0)
        if cube_id in processed:
            continue
        processed.add(cube_id)
        target = tuple(map(int, assigned[cube_id]))
        occupant = occupant_by_position.get(target)
        if occupant is not None and occupant != cube_id:
            blockers.add(occupant)
            if occupant not in core:
                core.add(occupant)
                queue.append(occupant)
    return core, blockers


def _active_cube_roles(
    simulator: ProgrammableCubes,
    focus_ids: tuple[int, ...],
    assigned: np.ndarray,
    goal_options: list[list[tuple[int, int, int]]],
    moved_ids: set[int],
    occupant_by_position: dict[tuple[int, int, int], int],
    position_by_id: np.ndarray,
    max_dependency_chain: int,
) -> dict[int, int]:
    """Dynamically expand actions to target blockers and local helpers.

    Lower role numbers are expanded first: focus cubes, occupied assigned
    Targets, articulation neighbors, previously moved helpers, then the local
    pivot/surrounding cubes around those dependencies and candidate Targets.
    """
    core, blockers = _dependency_core(
        focus_ids, assigned, occupant_by_position, position_by_id,
        max_dependency_chain,
    )
    roles: dict[int, int] = {}

    def add(cube_id: int, role: int) -> None:
        existing = roles.get(cube_id)
        if existing is None or role < existing:
            roles[cube_id] = role

    for cube_id in focus_ids:
        add(cube_id, 0)
    for cube_id in blockers:
        add(cube_id, 1)
    for cube_id in core:
        if not check_connectivity_of_cubes(simulator.cube_neighbours, cube_id):
            for neighbor in simulator.cube_neighbours[cube_id]:
                add(int(neighbor), 2)
    for cube_id in moved_ids:
        add(cube_id, 3)

    local_centres = set(core) | set(moved_ids)
    for cube_id in local_centres:
        for nearby in simulator.cube_surroundings[cube_id]:
            add(int(nearby), 4 if int(nearby) not in blockers else 1)

    # Add cubes next to candidate Target cells. ESA's surroundings use
    # Euclidean distance < 3.5, so enumerate the same lattice neighborhood.
    offsets = [
        (dx, dy, dz)
        for dx in range(-3, 4)
        for dy in range(-3, 4)
        for dz in range(-3, 4)
        if 0 < dx * dx + dy * dy + dz * dz < 3.5 * 3.5
    ]
    for cube_options in goal_options:
        for goal in cube_options:
            for dx, dy, dz in offsets:
                occupant = occupant_by_position.get((goal[0] + dx, goal[1] + dy, goal[2] + dz))
                if occupant is not None:
                    add(occupant, 4)
            occupant = occupant_by_position.get(goal)
            if occupant is not None:
                add(occupant, 1)
    return roles


def _components_without_cube(simulator: ProgrammableCubes, removed: int) -> list[set[int]]:
    """Return connected components of ESA's current face-neighbor graph."""
    count = len(simulator.cube_position)
    unseen = set(range(count)) - {int(removed)}
    components: list[set[int]] = []
    while unseen:
        start = min(unseen)
        component = {start}
        unseen.remove(start)
        queue = [start]
        for current in queue:
            for raw_neighbor in simulator.cube_neighbours[current]:
                neighbor = int(raw_neighbor)
                if neighbor != removed and neighbor in unseen:
                    unseen.remove(neighbor)
                    component.add(neighbor)
                    queue.append(neighbor)
        components.append(component)
    return components


def _diagnose_rejected_move(
    simulator: ProgrammableCubes,
    cube_id: int,
    move_id: int,
    occupant_by_position: dict[tuple[int, int, int], int],
) -> dict[str, Any]:
    """Recover detailed preconditions after ESA returned its binary rejection.

    ESA's public method returns only 0/1. Its verbose branch distinguishes
    connectivity failure from pivot/collision failure. This function follows
    that same branch order and then inspects the official pivot-pattern arrays
    to identify missing occupied cells and occupied empty cells.
    """
    cube_id = int(cube_id)
    move_id = int(move_id)
    if not check_connectivity_of_cubes(simulator.cube_neighbours, cube_id):
        components = _components_without_cube(simulator, cube_id)
        component_of = {
            member: index for index, component in enumerate(components)
            for member in component
        }
        direct = [int(x) for x in simulator.cube_neighbours[cube_id]]
        return {
            "reason": "connectivity_articulation",
            "cube_id": cube_id,
            "move_id": move_id,
            "components": [sorted(component) for component in components],
            "direct_neighbor_components": {
                str(neighbor): component_of.get(neighbor) for neighbor in direct
            },
            "blocking_cube_ids": direct,
            "missing_support_cells": [],
            "occupied_forbidden_cells": [],
            "pattern_options": [],
        }

    axis, direction = divmod(move_id, 2)
    position = tuple(map(int, simulator.cube_position[cube_id]))
    nearby_positions = simulator.cube_position[simulator.cube_surroundings[cube_id]]
    occupancy = scan_surrounding(
        simulator.cube_position[cube_id],
        simulator.moveset.diffs_to_surrounding[axis],
        nearby_positions,
    )
    moveset = simulator.moveset
    pattern_options: list[dict[str, Any]] = []
    all_missing: set[tuple[int, int, int]] = set()
    all_forbidden: set[tuple[int, int, int]] = set()
    blocker_ids: set[int] = set()
    for raw_pattern in moveset.move_pattern_mapping[direction]:
        pattern = int(raw_pattern)
        required = moveset.move_patterns_occupied[pattern]
        forbidden = moveset.move_patterns_empty[pattern]
        offsets = moveset.diffs_to_surrounding[axis]
        missing_cells = [
            tuple(position[k] + int(offsets[int(index)][k]) for k in range(3))
            for index in required if not bool(occupancy[int(index)])
        ]
        occupied_cells = [
            tuple(position[k] + int(offsets[int(index)][k]) for k in range(3))
            for index in forbidden if bool(occupancy[int(index)])
        ]
        destination = tuple(
            position[k] + int(moveset.displacements[axis * moveset.number_moves + pattern][k])
            for k in range(3)
        )
        destination_occupant = occupant_by_position.get(destination)
        for cell in occupied_cells:
            occupant = occupant_by_position.get(cell)
            if occupant is not None:
                blocker_ids.add(int(occupant))
        if destination_occupant is not None and destination_occupant != cube_id:
            blocker_ids.add(int(destination_occupant))
            if destination not in occupied_cells:
                occupied_cells.append(destination)
        all_missing.update(missing_cells)
        all_forbidden.update(occupied_cells)
        pattern_options.append({
            "pattern_id": pattern,
            "destination": list(destination),
            "destination_occupant": destination_occupant,
            "missing_required_cells": [list(cell) for cell in missing_cells],
            "occupied_forbidden_cells": [
                {"position": list(cell), "cube_id": occupant_by_position.get(cell)}
                for cell in occupied_cells
            ],
            "deficit_count": len(missing_cells) + len(occupied_cells),
        })

    selected, _ = check_if_move_is_valid(
        direction, occupancy, moveset.move_pattern_mapping,
        moveset.move_patterns_occupied, moveset.move_patterns_empty,
    )
    if selected:
        # A connected cube with a passing official pivot pattern should be
        # accepted by apply_single_update_step; retain a defensive category.
        reason = "other_simulator_rejection"
    else:
        reason = "pivot_pattern_blocked"
    return {
        "reason": reason,
        "cube_id": cube_id,
        "move_id": move_id,
        "components": [],
        "direct_neighbor_components": {},
        "blocking_cube_ids": sorted(blocker_ids),
        "missing_support_cells": [list(cell) for cell in sorted(all_missing)],
        "occupied_forbidden_cells": [list(cell) for cell in sorted(all_forbidden)],
        "pattern_options": pattern_options,
    }


def _moves_to_occupy_cell(
    simulator: ProgrammableCubes,
    cell: tuple[int, int, int],
    occupant_by_position: dict[tuple[int, int, int], int],
) -> set[tuple[int, int]]:
    """Find cube/command pairs whose one of ESA's patterns lands on a cell."""
    candidates: set[tuple[int, int]] = set()
    moveset = simulator.moveset
    for axis in range(3):
        for direction in range(2):
            move_id = axis * 2 + direction
            for raw_pattern in moveset.move_pattern_mapping[direction]:
                pattern = int(raw_pattern)
                displacement = moveset.displacements[
                    axis * moveset.number_moves + pattern
                ]
                source = tuple(cell[k] - int(displacement[k]) for k in range(3))
                cube_id = occupant_by_position.get(source)
                if cube_id is not None:
                    candidates.add((int(cube_id), move_id))
    return candidates


def _connectivity_bridge_actions(
    simulator: ProgrammableCubes,
    articulation_cube: int,
    components: list[set[int]],
    occupant_by_position: dict[tuple[int, int, int], int],
) -> set[tuple[int, int]]:
    """Suggest legal-checked helper moves that could join split components."""
    if len(components) < 2:
        return set()
    positions = simulator.cube_position
    face_offsets = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    pivot = tuple(map(int, positions[int(articulation_cube)]))
    component_of = {
        cube_id: index for index, component in enumerate(components)
        for cube_id in component
    }
    actions: set[tuple[int, int]] = set()
    for left_index in range(len(components)):
        for right_index in range(left_index + 1, len(components)):
            for anchor_side, source_side in ((right_index, left_index), (left_index, right_index)):
                anchors = sorted(
                    components[anchor_side],
                    key=lambda cube: (
                        sum(abs(int(positions[cube, k]) - pivot[k]) for k in range(3)),
                        cube,
                    ),
                )[:24]
                for anchor in anchors:
                    anchor_position = tuple(map(int, positions[anchor]))
                    for dx, dy, dz in face_offsets:
                        bridge_cell = (anchor_position[0] + dx, anchor_position[1] + dy, anchor_position[2] + dz)
                        if bridge_cell in occupant_by_position:
                            continue
                        for cube_id, move_id in _moves_to_occupy_cell(
                            simulator, bridge_cell, occupant_by_position
                        ):
                            if cube_id != articulation_cube and component_of.get(cube_id) == source_side:
                                actions.add((cube_id, move_id))
                                if len(actions) >= 96:
                                    return actions
    return actions


def _helper_actions_for_failure(
    simulator: ProgrammableCubes,
    diagnostic: dict[str, Any],
    occupant_by_position: dict[tuple[int, int, int], int],
) -> list[tuple[int, int]]:
    """Generate actions tied directly to the diagnosed simulator failure."""
    candidates: set[tuple[int, int]] = set()
    if diagnostic["reason"] == "connectivity_articulation":
        components = [set(map(int, component)) for component in diagnostic["components"]]
        candidates.update(_connectivity_bridge_actions(
            simulator, int(diagnostic["cube_id"]), components, occupant_by_position
        ))
        # If no geometric bridge action is visible yet, try the articulation's
        # actual face neighbors. Each proposal remains subject to ESA legality.
        if not candidates:
            for raw_neighbor in simulator.cube_neighbours[int(diagnostic["cube_id"])]:
                candidates.update((int(raw_neighbor), move) for move in range(6))
    else:
        # Move cubes occupying forbidden pivot/destination cells.
        for cube_id in diagnostic["blocking_cube_ids"]:
            if int(cube_id) != int(diagnostic["cube_id"]):
                candidates.update((int(cube_id), move) for move in range(6))
        # Move a nearby cube onto a required support cell when one can reach it
        # in a single official pivot displacement.
        for raw_cell in diagnostic["missing_support_cells"]:
            cell = tuple(map(int, raw_cell))
            if cell not in occupant_by_position:
                candidates.update(_moves_to_occupy_cell(simulator, cell, occupant_by_position))
    candidates.discard((int(diagnostic["cube_id"]), int(diagnostic["move_id"])))
    return sorted(candidates)


def _preflight_failure(
    simulator: ProgrammableCubes,
    cube_id: int,
    move_id: int,
    occupant_by_position: dict[tuple[int, int, int], int],
) -> dict[str, Any] | None:
    """Mirror the simulator's two acceptance predicates without mutation."""
    if not check_connectivity_of_cubes(simulator.cube_neighbours, int(cube_id)):
        return _diagnose_rejected_move(
            simulator, cube_id, move_id, occupant_by_position
        )
    axis, direction = divmod(int(move_id), 2)
    nearby_positions = simulator.cube_position[simulator.cube_surroundings[int(cube_id)]]
    occupancy = scan_surrounding(
        simulator.cube_position[int(cube_id)],
        simulator.moveset.diffs_to_surrounding[axis],
        nearby_positions,
    )
    valid, _ = check_if_move_is_valid(
        direction, occupancy, simulator.moveset.move_pattern_mapping,
        simulator.moveset.move_patterns_occupied,
        simulator.moveset.move_patterns_empty,
    )
    if valid:
        return None
    return _diagnose_rejected_move(
        simulator, cube_id, move_id, occupant_by_position
    )


def _dependency_legal_actions(
    simulator: ProgrammableCubes,
    seeds: list[tuple[int, int]],
    state_key: bytes,
    occupant_by_position: dict[tuple[int, int, int], int],
    preflight_cache: dict[tuple[bytes, tuple[int, int]], dict[str, Any] | None],
    failure_cache: dict[tuple[bytes, tuple[int, int]], dict[str, Any]],
    max_nodes: int = 48,
    max_depth: int = 1,
) -> tuple[list[tuple[int, int]], list[dict[str, Any]], int]:
    """Expand failed prerequisites to currently executable ESA helper moves.

    A failed helper is not proposed repeatedly. Its own exact pivot or
    connectivity blockers are expanded one bounded layer so that executable
    prerequisite moves can be tried first. After any such move the planner
    returns to the original focus target from the resulting official state.
    """
    queue = [(action, 0) for action in seeds]
    cursor = 0
    seen: set[tuple[int, int]] = set()
    legal: list[tuple[int, int]] = []
    records: list[dict[str, Any]] = []
    cache_hits = 0
    while cursor < len(queue) and len(seen) < max_nodes:
        action, depth = queue[cursor]
        cursor += 1
        if action in seen:
            continue
        seen.add(action)
        cache_key = (state_key, action)
        if cache_key in preflight_cache:
            diagnostic = preflight_cache[cache_key]
            cache_hits += 1
        else:
            diagnostic = _preflight_failure(
                simulator, action[0], action[1], occupant_by_position
            )
            preflight_cache[cache_key] = diagnostic
        if diagnostic is None:
            legal.append(action)
            continue
        failure_cache.setdefault(cache_key, diagnostic)
        records.append({
            "action": list(action),
            "reason": diagnostic["reason"],
            "blocking_cube_ids": diagnostic["blocking_cube_ids"],
            "missing_support_cells": diagnostic["missing_support_cells"],
            "occupied_forbidden_cells": diagnostic["occupied_forbidden_cells"],
            "pattern_options": diagnostic["pattern_options"],
            "expansion_depth": depth,
        })
        if depth >= max_depth:
            continue
        for helper_action in _helper_actions_for_failure(
            simulator, diagnostic, occupant_by_position
        ):
            if helper_action not in seen:
                queue.append((helper_action, depth + 1))
    return list(dict.fromkeys(legal)), records, cache_hits


def _rank_dependency_actions_by_effect(
    simulator: ProgrammableCubes,
    blocked_action: tuple[int, int],
    baseline_failure: dict[str, Any],
    legal_helpers: list[tuple[int, int]],
) -> tuple[list[tuple[int, int]], dict[str, int], list[dict[str, Any]]]:
    """Rank legal helpers by their measured effect on the failed ESA command.

    A legal helper is tested as a one-step counterfactual in the official
    simulator. The original blocked command is then rechecked against ESA's
    connectivity and pivot-pattern predicates. This puts helpers that really
    unlock (or reduce the exact deficit of) the failed command before helpers
    that merely happen to be legal nearby.
    """
    original_positions = simulator.cube_position.copy()
    original_key = original_positions.tobytes()

    def minimum_deficit(failure: dict[str, Any] | None) -> int:
        if failure is None:
            return 0
        if failure.get("reason") == "connectivity_articulation":
            return max(0, len(failure.get("components", [])) - 1)
        return min(
            (int(option.get("deficit_count", 0))
             for option in failure.get("pattern_options", [])),
            default=0,
        )

    baseline_deficit = minimum_deficit(baseline_failure)
    baseline_blockers = len(set(map(int, baseline_failure.get("blocking_cube_ids", []))))
    ranked: list[tuple[tuple[int, int, int, int, int, int], tuple[int, int]]] = []
    details: list[dict[str, Any]] = []
    stats = {"checks": 0, "officially_legal": 0, "unlocked": 0, "improved": 0}

    for helper_action in dict.fromkeys(legal_helpers):
        stats["checks"] += 1
        cube_id, move_id = helper_action
        if simulator.apply_single_update_step(cube_id, move_id) != 1:
            # Preflight and ESA must agree. If this ever happens, keep the
            # state pristine and fail loudly instead of trusting stale data.
            if simulator.cube_position.tobytes() != original_key:
                simulator.reset(original_positions.copy())
            raise RuntimeError(
                f"Preflight marked helper {helper_action} legal, but ESA rejected it."
            )
        stats["officially_legal"] += 1
        occupied_after = {
            tuple(map(int, point)): index
            for index, point in enumerate(simulator.cube_position)
        }
        after_failure = _preflight_failure(
            simulator, blocked_action[0], blocked_action[1], occupied_after
        )
        after_deficit = minimum_deficit(after_failure)
        after_blockers = (
            len(set(map(int, after_failure.get("blocking_cube_ids", []))))
            if after_failure is not None else 0
        )
        unlocked = int(after_failure is None)
        deficit_reduction = baseline_deficit - after_deficit
        blocker_reduction = baseline_blockers - after_blockers
        stats["unlocked"] += unlocked
        stats["improved"] += int(unlocked or deficit_reduction > 0 or blocker_reduction > 0)
        details.append({
            "action": [cube_id, move_id],
            "unlocked_original_command": bool(unlocked),
            "deficit_reduction": int(deficit_reduction),
            "blocker_reduction": int(blocker_reduction),
            "remaining_failure": (
                None if after_failure is None else str(after_failure.get("reason"))
            ),
        })

        # Restore the exact parent configuration before inspecting another
        # helper. An inverse ESA move is preferred; reset is the safe fallback.
        restored = simulator.apply_single_update_step(cube_id, move_id ^ 1) == 1
        if not restored or simulator.cube_position.tobytes() != original_key:
            simulator.reset(original_positions.copy())
        if simulator.cube_position.tobytes() != original_key:
            raise RuntimeError("Counterfactual helper scoring failed to restore state.")

        ranked.append((
            (
                -unlocked,
                -deficit_reduction,
                -blocker_reduction,
                after_deficit,
                after_blockers,
                cube_id * 6 + move_id,
            ),
            helper_action,
        ))

    ranked.sort(key=lambda item: item[0])
    details.sort(key=lambda item: (
        not item["unlocked_original_command"],
        -item["deficit_reduction"],
        -item["blocker_reduction"],
        item["action"],
    ))
    return [action for _, action in ranked], stats, details


def _node_score(
    exact: int,
    distance_sum: int,
    precondition_cost: int,
    progress_moves: int,
    target_ready_moves: int,
    target_conflicts: int,
    path_length: int,
) -> float:
    # Exact typed placements dominate; the beam selector separately reserves
    # states at lower placement counts so temporary losses are retained.
    return (
        exact * 100_000
        - distance_sum * 12
        - target_conflicts * 120
        + progress_moves * 18
        + target_ready_moves * 500
        - precondition_cost * 3
        - path_length
    )


def _count_target_ready_moves(
    simulator: ProgrammableCubes,
    focus_ids: tuple[int, ...],
    goal_variants: list[tuple[tuple[int, int, int], ...]],
) -> int:
    """Count actual legal, precedence-resolved focus moves toward a goal.

    This uses the same official pivot-pattern predicate and connectivity test
    as apply_single_update_step, but does not mutate the simulator. A count
    increase therefore means a helper arrangement enabled concrete focus
    commands, rather than merely improving a geometric estimate.
    """
    ready = 0
    moveset = simulator.moveset
    for focus_index, cube_id in enumerate(focus_ids):
        goals = [variant[focus_index] for variant in goal_variants]
        if not goals or not check_connectivity_of_cubes(simulator.cube_neighbours, cube_id):
            continue
        source = tuple(map(int, simulator.cube_position[cube_id]))
        source_distance = min(
            sum(abs(source[k] - goal[k]) for k in range(3)) for goal in goals
        )
        nearby = simulator.cube_position[simulator.cube_surroundings[cube_id]]
        for move_id in range(6):
            axis, direction = divmod(move_id, 2)
            occupancy = scan_surrounding(
                simulator.cube_position[cube_id],
                moveset.diffs_to_surrounding[axis],
                nearby,
            )
            valid, selected_pattern = check_if_move_is_valid(
                direction, occupancy, moveset.move_pattern_mapping,
                moveset.move_patterns_occupied, moveset.move_patterns_empty,
            )
            if not valid:
                continue
            displacement = moveset.displacements[
                axis * moveset.number_moves + int(selected_pattern)
            ]
            destination = tuple(source[k] + int(displacement[k]) for k in range(3))
            destination_distance = min(
                sum(abs(destination[k] - goal[k]) for k in range(3))
                for goal in goals
            )
            if destination_distance < source_distance:
                ready += 1
    return ready


def _select_diverse_beam(
    nodes: list[BeamNode],
    beam_width: int,
    focus_ids: tuple[int, ...],
) -> list[BeamNode]:
    """Reserve slots across exact-count tiers, then fill by global score."""
    ordered = sorted(nodes, key=lambda node: (node.score, -len(node.path)), reverse=True)
    selected: list[BeamNode] = []
    selected_state_keys: set[bytes] = set()
    selected_signatures: set[tuple[Any, ...]] = set()
    per_exact_count: dict[int, int] = {}
    per_tier_limit = max(1, beam_width // 5)

    def signature(node: BeamNode) -> tuple[Any, ...]:
        touched = {cube_id for cube_id, _ in node.path}
        touched.update(focus_ids)
        return (
            node.exact,
            tuple(
                (cube_id, tuple(map(int, node.positions[cube_id])))
                for cube_id in sorted(touched)
            ),
        )

    for node in ordered:
        if per_exact_count.get(node.exact, 0) >= per_tier_limit:
            continue
        node_signature = signature(node)
        if node.state_key in selected_state_keys or node_signature in selected_signatures:
            continue
        selected.append(node)
        selected_state_keys.add(node.state_key)
        selected_signatures.add(node_signature)
        per_exact_count[node.exact] = per_exact_count.get(node.exact, 0) + 1
        if len(selected) >= beam_width:
            return selected

    # Fill remaining slots by distinct helper arrangements. Unmoved cubes
    # retain their warm-start positions, so the path's touched set plus its
    # current positions describes the changed part of the full configuration.
    for node in ordered:
        if len(selected) >= beam_width:
            break
        if node.state_key in selected_state_keys:
            continue
        node_signature = signature(node)
        if node_signature in selected_signatures:
            continue
        selected_signatures.add(node_signature)
        selected.append(node)
        selected_state_keys.add(node.state_key)
    return selected


def _atomic_json(path: Path, data: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def run_coordinated_target_beam(
    scenario: str,
    warm_result_path: Path,
    focus_ids: list[int],
    output_root: Path,
    proposal_budget: int = 3000,
    beam_width: int = 16,
    max_depth: int = 10,
    actions_per_state: int = 120,
    max_dependency_chain: int = 32,
) -> dict[str, Any]:
    """Search coordinated helper/focus arrangements and verify every gain."""
    run_started = perf_counter()
    warm_result_path = warm_result_path.resolve()
    output_root = output_root.resolve()
    os.chdir(ESA_DIR)
    warm_data = json.loads(warm_result_path.read_text(encoding="utf-8"))
    if warm_data.get("scenario", "").lower() != scenario.lower():
        raise ValueError("Warm-start scenario mismatch.")
    warm_best = warm_data.get("best") or warm_data.get("best_verified_official_result")
    if warm_best is None:
        raise ValueError("Warm-start has no best result.")

    udp = programmable_cubes_UDP(scenario)
    setup = udp.setup
    data_dir = Path(setup["path"])
    initial = np.load(data_dir / "Initial_Config.npy").astype(np.int64)
    cube_types = np.load(data_dir / "Initial_Cube_Types.npy").astype(np.int64)
    targets = np.load(data_dir / "Target_Config.npy").astype(np.int64)
    target_types = np.load(data_dir / "Target_Cube_Types.npy").astype(np.int64)
    targets_by_type = [targets[target_types == t] for t in range(int(setup["num_cube_types"]))]
    target_sets = [
        {tuple(map(int, point)) for point in targets_by_type[t]}
        for t in range(int(setup["num_cube_types"]))
    ]
    command_limit = int(setup["max_cmds"])
    warm_moves = _read_moves(np.asarray(warm_best["chromosome"], dtype=np.int64), command_limit)
    warm_positions = _replay(initial, warm_moves)
    if not np.array_equal(warm_positions, np.asarray(warm_best["final_positions"], dtype=np.int64)):
        raise RuntimeError("Warm-start did not replay to its saved configuration.")
    baseline = _typed_exact_count(warm_positions, cube_types, target_sets)
    stored_count = int(warm_best.get("correct_positions", warm_best.get("correct_cubes", baseline)))
    if baseline != stored_count:
        raise RuntimeError("Warm-start exact typed-placement count does not match.")

    focus = tuple(dict.fromkeys(int(cube_id) for cube_id in focus_ids))
    if not focus or any(cube_id < 0 or cube_id >= len(warm_positions) for cube_id in focus):
        raise ValueError("Focus IDs are empty or invalid.")
    target_index = [
        {tuple(map(int, point)): i for i, point in enumerate(group)}
        for group in targets_by_type
    ]
    _, assignment_cost, assigned = _global_assignment(
        warm_positions, cube_types, targets_by_type, target_index
    )
    goal_options = _same_type_goal_options(
        focus, warm_positions, cube_types, targets_by_type, assigned,
    )
    goal_variants = _focus_goal_variants(goal_options)

    simulator = ProgrammableCubes(warm_positions.copy())
    occupied = {tuple(map(int, point)) for point in simulator.cube_position}
    occupant_by_position = {
        tuple(map(int, point)): cube_id
        for cube_id, point in enumerate(simulator.cube_position)
    }
    distance_cache: dict[tuple[int, int, int, int], int] = {}
    root_distance = sum(
        _nearest_typed_target_distance(
            int(cube_types[cube_id]), tuple(map(int, point)), targets_by_type, distance_cache
        )
        for cube_id, point in enumerate(warm_positions)
    )
    root_precondition, root_progress = gfp._evaluate_focus_state(
        simulator, focus, goal_variants, occupied
    )
    root_target_ready = _count_target_ready_moves(simulator, focus, goal_variants)
    root_conflicts = _target_conflict_count(focus, goal_variants, occupant_by_position)
    root = BeamNode(
        path=(), positions=warm_positions.copy(), state_key=warm_positions.tobytes(),
        exact=baseline, distance_sum=root_distance,
        precondition_cost=root_precondition, target_progress_moves=root_progress,
        target_ready_moves=root_target_ready,
        target_conflicts=root_conflicts,
        score=_node_score(
            baseline, root_distance, root_precondition, root_progress,
            root_target_ready, root_conflicts, 0,
        ),
        last_cube=-1,
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = output_root / f"coordinated_target_beam_{scenario}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    stats: dict[str, Any] = {
        "proposals": 0,
        "legal_transitions": 0,
        "rejected_transitions": 0,
        "expanded_states": 0,
        "unique_states": 1,
        "duplicate_states": 0,
        "frontier_widths": [1],
        "depths_completed": 0,
        "discovered_dependency_helpers": set(),
        "simulator_evaluation_seconds": 0.0,
        "state_scoring_seconds": 0.0,
        "cursor_restore_seconds": 0.0,
        "verification_seconds": 0.0,
        "checkpoint_seconds": 0.0,
        "occupancy_set_rebuilds": 1,
        "occupancy_delta_updates": 0,
        "cursor_reset_fallbacks": 0,
        "rejection_reasons": {
            "connectivity_articulation": 0,
            "pivot_pattern_blocked": 0,
            "other_simulator_rejection": 0,
        },
        "failure_diagnostic_records": [],
        "dependency_preflight_records": [],
        "dependency_preflight_checks": 0,
        "dependency_preflight_legal": 0,
        "dependency_preflight_rejected": 0,
        "dependency_preflight_reason_counts": {},
        "dependency_counterfactual_checks": 0,
        "dependency_counterfactual_legal": 0,
        "dependency_counterfactual_unlocked": 0,
        "dependency_counterfactual_improved": 0,
        "dependency_counterfactual_seconds": 0.0,
        "dependency_unlock_macro_attempts": 0,
        "dependency_unlock_macro_legal": 0,
        "dependency_followup_commands_rejected": 0,
        "dependency_unlock_macro_unique_states": 0,
        "dependency_unlock_macro_gain_candidates": 0,
        "dependency_followup_failures": 0,
        "dependency_closure_expansions": 0,
        "dependency_followup_failure_records": [],
        "failure_diagnostics_cached": 0,
        "failure_cache_hits": 0,
        "preflight_cache_hits": 0,
        "dependency_actions_generated": 0,
        "dependency_actions_attempted": 0,
        "dependency_legal_transitions": 0,
        "dependency_rejected_transitions": 0,
        "target_directed_actions_attempted": 0,
        "non_target_focus_actions_attempted": 0,
        "best_exact_placements_seen": baseline,
        "verified_net_gain": 0,
        "time_of_best_gain_seconds": None,
    }
    cursor_path: tuple[tuple[int, int], ...] = ()
    best_count = baseline
    best_data: dict[str, Any] | None = None
    visited: set[bytes] = {root.state_key}
    frontier = [root]
    moveset = simulator.moveset
    # A failure is state-dependent. The full positions byte string is part of
    # the key, so no pivot/connectivity diagnosis is reused after any move.
    failure_cache: dict[tuple[bytes, tuple[int, int]], dict[str, Any]] = {}
    preflight_cache: dict[
        tuple[bytes, tuple[int, int]], dict[str, Any] | None
    ] = {}

    def refresh_spatial_indexes() -> None:
        occupied.clear()
        occupied.update(tuple(map(int, point)) for point in simulator.cube_position)
        occupant_by_position.clear()
        occupant_by_position.update({
            tuple(map(int, point)): cube_id
            for cube_id, point in enumerate(simulator.cube_position)
        })
        stats["occupancy_set_rebuilds"] += 1

    def official_move(cube_id: int, move_id: int) -> int:
        call_started = perf_counter()
        old_point = tuple(map(int, simulator.cube_position[cube_id]))
        result = simulator.apply_single_update_step(cube_id, move_id)
        if result == 1:
            new_point = tuple(map(int, simulator.cube_position[cube_id]))
            if new_point != old_point:
                if old_point not in occupied or new_point in occupied:
                    raise RuntimeError("Incremental occupancy diverged from official state.")
                occupied.remove(old_point)
                occupied.add(new_point)
                if occupant_by_position.pop(old_point, None) != cube_id:
                    raise RuntimeError("Incremental position index diverged from official state.")
                occupant_by_position[new_point] = cube_id
                stats["occupancy_delta_updates"] += 1
        stats["simulator_evaluation_seconds"] += perf_counter() - call_started
        return int(result)

    def reset_to(node: BeamNode) -> None:
        simulator.reset(node.positions.copy())
        refresh_spatial_indexes()
        stats["cursor_reset_fallbacks"] += 1

    def move_cursor_to(node: BeamNode) -> None:
        nonlocal cursor_path
        started = perf_counter()
        common = 0
        while common < min(len(cursor_path), len(node.path)) and cursor_path[common] == node.path[common]:
            common += 1
        try:
            for cube_id, move_id in reversed(cursor_path[common:]):
                if official_move(cube_id, move_id ^ 1) != 1:
                    raise RuntimeError("Cursor reverse edge was not accepted by ESA.")
            for cube_id, move_id in node.path[common:]:
                if official_move(cube_id, move_id) != 1:
                    raise RuntimeError("Stored path edge was not accepted by ESA.")
        except RuntimeError:
            reset_to(node)
        cursor_path = node.path
        if simulator.cube_position.tobytes() != node.state_key:
            reset_to(node)
            cursor_path = node.path
            if simulator.cube_position.tobytes() != node.state_key:
                raise RuntimeError("Restored cursor differs from the beam node state.")
        stats["cursor_restore_seconds"] += perf_counter() - started

    def action_candidates(
        node: BeamNode,
    ) -> tuple[list[tuple[int, int]], set[tuple[int, int]]]:
        moved_ids = {cube_id for cube_id, _ in node.path}
        roles = _active_cube_roles(
            simulator, focus, assigned, goal_options, moved_ids,
            occupant_by_position, simulator.cube_position,
            max_dependency_chain,
        )
        stats["discovered_dependency_helpers"].update(
            cube_id for cube_id in roles if cube_id not in focus
        )
        goal_by_cube = {
            cube_id: goal_options[index]
            for index, cube_id in enumerate(focus)
        }
        ranked: list[tuple[tuple[int, int, int, int, int, int], tuple[int, int]]] = []
        target_directed: set[tuple[int, int]] = set()
        for cube_id, role in roles.items():
            # Do not spend the root candidate budget on the generic local
            # surroundings. Those cubes enter the queue only when a concrete
            # failed pivot/connectivity condition names them. Keep focus,
            # occupied-target blockers, articulation neighbors, and helpers
            # already moved by this branch.
            if role > 3:
                continue
            cube_type = int(cube_types[cube_id])
            source = tuple(map(int, simulator.cube_position[cube_id]))
            candidate_goals = goal_by_cube.get(cube_id)
            if not candidate_goals:
                candidate_goals = [
                    tuple(map(int, point)) for point in targets_by_type[cube_type]
                ]
            source_distance = min(
                sum(abs(source[axis] - goal[axis]) for axis in range(3))
                for goal in candidate_goals
            )
            nearby_positions = simulator.cube_position[simulator.cube_surroundings[cube_id]]
            for move_id in range(6):
                axis, direction = divmod(move_id, 2)
                occupancy = scan_surrounding(
                    simulator.cube_position[cube_id],
                    moveset.diffs_to_surrounding[axis],
                    nearby_positions,
                )
                currently_valid, selected_pattern = check_if_move_is_valid(
                    direction, occupancy, moveset.move_pattern_mapping,
                    moveset.move_patterns_occupied, moveset.move_patterns_empty,
                )
                # If ESA currently selects a pivot, use only that displacement
                # (pattern precedence). If blocked, inspect all alternatives to
                # identify target-directed patterns whose deficits can be fixed.
                patterns = (
                    [int(selected_pattern)] if currently_valid
                    else [int(value) for value in moveset.move_pattern_mapping[direction]]
                )
                distance_deltas = []
                for pattern in patterns:
                    displacement = moveset.displacements[
                        axis * moveset.number_moves + pattern
                    ]
                    destination = (
                        source[0] + int(displacement[0]),
                        source[1] + int(displacement[1]),
                        source[2] + int(displacement[2]),
                    )
                    distance_deltas.append(
                        min(
                            sum(abs(destination[k] - goal[k]) for k in range(3))
                            for goal in candidate_goals
                        ) - source_distance
                    )
                best_delta = min(distance_deltas, default=0)
                goal_directed = cube_id in goal_by_cube and best_delta < 0
                if goal_directed:
                    target_directed.add((cube_id, move_id))
                ranked.append((
                    (
                        int(not goal_directed), role, int(best_delta >= 0),
                        best_delta, cube_id, move_id,
                    ),
                    (cube_id, move_id),
                ))
        ranked.sort(key=lambda item: item[0])
        ranked_actions = [action for _, action in ranked[:actions_per_state]]
        ordered_actions = list(dict.fromkeys(
            [*node.priority_actions, *ranked_actions]
        ))[:actions_per_state]
        return ordered_actions, target_directed

    def verify_and_save(node: BeamNode) -> None:
        nonlocal best_count, best_data
        full_moves = warm_moves + node.path
        if len(full_moves) > command_limit:
            return
        started = perf_counter()
        replay_positions = _replay(initial, full_moves)
        if not np.array_equal(replay_positions, node.positions):
            raise RuntimeError("Global-gain candidate failed full replay from Initial.")
        chromosome = _flat(full_moves)
        fitness = float(udp.fitness(chromosome)[0])
        udp_positions = np.asarray(udp.final_cube_positions, dtype=np.int64).copy()
        if not np.array_equal(udp_positions, replay_positions):
            raise RuntimeError("UDP final positions differ from full replay.")
        exact = _typed_exact_count(udp_positions, cube_types, target_sets)
        if exact != node.exact or exact <= best_count:
            raise RuntimeError("Candidate was not a verified strict global improvement.")
        result_dir = run_dir / f"verified_gain_{exact}_{datetime.now(timezone.utc).strftime('%H%M%S_%f')}"
        result_dir.mkdir(parents=True, exist_ok=False)
        best_data = {
            "algorithm": "Diverse coordinated full-state target beam",
            "scenario": scenario,
            "source_warm_start": str(warm_result_path),
            "focus_cubes": list(focus),
            "verification": {
                "all_commands_accepted": True,
                "independent_replay_from_initial": True,
                "replay_matches_search_positions": True,
                "udp_positions_match_replay": True,
                "fitness_matches_udp": True,
                "exact_typed_placements": exact,
                "all_positions_and_types_match_target": exact == len(initial),
            },
            "best": {
                "correct_positions": exact,
                "incorrect_positions": len(initial) - exact,
                "accepted_commands": len(full_moves),
                "fitness": fitness,
                "final_positions": udp_positions.tolist(),
                "chromosome": chromosome.tolist(),
            },
            "path_from_warm_start": [list(move) for move in node.path],
        }
        _atomic_json(result_dir / "verified_global_best.json", best_data)
        best_count = exact
        stats["best_exact_placements_seen"] = max(stats["best_exact_placements_seen"], exact)
        stats["verified_net_gain"] = exact - baseline
        stats["time_of_best_gain_seconds"] = perf_counter() - run_started
        stats["verification_seconds"] += perf_counter() - started

    def consider_child(
        child_path: tuple[tuple[int, int], ...],
        child_exact: int,
        child_distance: int,
        last_cube: int,
        priority_actions: tuple[tuple[int, int], ...] = (),
    ) -> bool:
        """Score, deduplicate, checkpoint, and verify a simulator state."""
        if len(warm_moves) + len(child_path) > command_limit:
            return False
        positions = simulator.cube_position.copy()
        state_key = positions.tobytes()
        if state_key in visited or state_key in children:
            stats["duplicate_states"] += 1
            return False
        score_started = perf_counter()
        precondition, progress = gfp._evaluate_focus_state(
            simulator, focus, goal_variants, occupied
        )
        target_ready = _count_target_ready_moves(
            simulator, focus, goal_variants
        )
        conflicts = _target_conflict_count(
            focus, goal_variants, occupant_by_position
        )
        score = _node_score(
            child_exact, child_distance, precondition, progress,
            target_ready, conflicts, len(child_path),
        )
        stats["state_scoring_seconds"] += perf_counter() - score_started
        child = BeamNode(
            path=child_path,
            positions=positions,
            state_key=state_key,
            exact=child_exact,
            distance_sum=child_distance,
            precondition_cost=precondition,
            target_progress_moves=progress,
            target_ready_moves=target_ready,
            target_conflicts=conflicts,
            score=score,
            last_cube=last_cube,
            priority_actions=priority_actions,
        )
        children[state_key] = child
        visited.add(state_key)
        stats["unique_states"] += 1
        stats["best_exact_placements_seen"] = max(
            stats["best_exact_placements_seen"], child_exact
        )
        if child_exact > best_count:
            verify_and_save(child)
        return True

    def save_layer_checkpoint(depth: int, nodes: list[BeamNode]) -> None:
        started = perf_counter()
        checkpoint = {
            "scenario": scenario,
            "warm_start": str(warm_result_path),
            "depth": depth,
            "baseline_exact_typed_placements": baseline,
            "best_verified_exact_typed_placements": best_count,
            "visited_state_count": len(visited),
            "frontier": [
                {
                    "path_from_warm_start": [list(move) for move in node.path],
                    "positions": node.positions.tolist(),
                    "exact_typed_placements": node.exact,
                    "same_type_target_distance_sum": node.distance_sum,
                    "focus_precondition_cost": node.precondition_cost,
                    "legal_focus_progress_moves": node.target_progress_moves,
                    "legal_focus_target_moves": node.target_ready_moves,
                    "occupied_focus_target_count": node.target_conflicts,
                    "score": node.score,
                    "last_moved_cube": node.last_cube,
                    "priority_actions": [list(action) for action in node.priority_actions],
                }
                for node in nodes
            ],
        }
        _atomic_json(run_dir / f"frontier_depth_{depth:02d}.json", checkpoint)
        stats["checkpoint_seconds"] += perf_counter() - started

    for depth in range(max_depth):
        if not frontier or stats["proposals"] >= proposal_budget:
            break
        children: dict[bytes, BeamNode] = {}
        for node in frontier:
            if stats["proposals"] >= proposal_budget:
                break
            move_cursor_to(node)
            stats["expanded_states"] += 1
            actions, target_directed_actions = action_candidates(node)
            # Start with direct target-progress actions. When the simulator
            # rejects one, insert actions tied to its exact failed conditions
            # ahead of generic candidates for this same parent state.
            action_queue = list(actions)
            tried_actions: set[tuple[int, int]] = set()
            dependency_priority_actions: set[tuple[int, int]] = set()
            dependency_cubes = {int(cube_id) for cube_id in focus}
            # Map each helpful action to the failed command it unlocked or
            # partially resolved. The follow-up is tested immediately; if it
            # still fails, its new preconditions become priority actions on the
            # retained helper child.
            dependency_followups: dict[
                tuple[int, int], dict[tuple[int, int], bool]
            ] = {}
            dependency_expansions = 0
            max_dependency_expansions = max(4, min(8, actions_per_state // 20))
            actions_tested_for_parent = 0
            action_cursor = 0
            while (
                action_cursor < len(action_queue)
                and actions_tested_for_parent < actions_per_state
                and stats["proposals"] < proposal_budget
            ):
                cube_id, move_id = action_queue[action_cursor]
                action_cursor += 1
                action = (cube_id, move_id)
                if action in tried_actions:
                    continue
                tried_actions.add(action)
                actions_tested_for_parent += 1
                stats["proposals"] += 1
                if action in target_directed_actions:
                    stats["target_directed_actions_attempted"] += 1
                elif cube_id in focus:
                    stats["non_target_focus_actions_attempted"] += 1
                old_point = tuple(map(int, simulator.cube_position[cube_id]))
                old_typed_exact = old_point in target_sets[int(cube_types[cube_id])]
                old_distance = _nearest_typed_target_distance(
                    int(cube_types[cube_id]), old_point, targets_by_type, distance_cache
                )
                result = official_move(cube_id, move_id)
                if action in dependency_priority_actions:
                    stats["dependency_actions_attempted"] += 1
                if result == 0:
                    stats["rejected_transitions"] += 1
                    if action in dependency_priority_actions:
                        stats["dependency_rejected_transitions"] += 1
                    cache_key = (node.state_key, action)
                    diagnostic = failure_cache.get(cache_key)
                    if diagnostic is None:
                        diagnostic = _diagnose_rejected_move(
                            simulator, cube_id, move_id, occupant_by_position
                        )
                        failure_cache[cache_key] = diagnostic
                        stats["failure_diagnostics_cached"] += 1
                    else:
                        stats["failure_cache_hits"] += 1
                    reason = str(diagnostic["reason"])
                    if reason not in stats["rejection_reasons"]:
                        stats["rejection_reasons"][reason] = 0
                    stats["rejection_reasons"][reason] += 1
                    injected_actions: list[tuple[int, int]] = []
                    helper_effects: list[dict[str, Any]] = []
                    if (
                        cube_id in dependency_cubes
                        and dependency_expansions < max_dependency_expansions
                    ):
                        dependency_expansions += 1
                        helper_actions = _helper_actions_for_failure(
                            simulator, diagnostic, occupant_by_position
                        )
                        legal_helpers, preflight_records, cache_hits = _dependency_legal_actions(
                            simulator, helper_actions, node.state_key,
                            occupant_by_position, preflight_cache, failure_cache,
                            max_nodes=48, max_depth=1,
                        )
                        stats["dependency_preflight_checks"] += len(legal_helpers) + len(preflight_records)
                        stats["dependency_preflight_legal"] += len(legal_helpers)
                        stats["dependency_preflight_rejected"] += len(preflight_records)
                        stats["preflight_cache_hits"] += cache_hits
                        for preflight_record in preflight_records:
                            preflight_reason = str(preflight_record["reason"])
                            stats["dependency_preflight_reason_counts"][preflight_reason] = (
                                stats["dependency_preflight_reason_counts"].get(preflight_reason, 0) + 1
                            )
                        stats["dependency_preflight_records"].extend(preflight_records)
                        counterfactual_started = perf_counter()
                        legal_helpers, counterfactual_stats, helper_effects = (
                            _rank_dependency_actions_by_effect(
                                simulator, action, diagnostic, legal_helpers
                            )
                        )
                        counterfactual_seconds = perf_counter() - counterfactual_started
                        stats["dependency_counterfactual_seconds"] += counterfactual_seconds
                        for metric in (
                            "checks", "officially_legal", "unlocked", "improved"
                        ):
                            key = {
                                "checks": "dependency_counterfactual_checks",
                                "officially_legal": "dependency_counterfactual_legal",
                                "unlocked": "dependency_counterfactual_unlocked",
                                "improved": "dependency_counterfactual_improved",
                            }[metric]
                            stats[key] += int(counterfactual_stats[metric])
                        additions = []
                        for helper_action in legal_helpers:
                            if helper_action in tried_actions or helper_action in additions:
                                continue
                            additions.append(helper_action)
                        if additions:
                            # Fill only the remaining per-state action slots,
                            # letting diagnostics replace generic tail actions
                            # instead of growing an unbounded helper queue.
                            remaining_capacity = max(
                                0, actions_per_state - actions_tested_for_parent
                            )
                            insertion_limit = min(
                                len(additions), remaining_capacity,
                                max(1, actions_per_state // 3),
                            )
                            chosen = additions[:insertion_limit]
                            chosen_set = set(chosen)
                            pending = [
                                pending_action
                                for pending_action in action_queue[action_cursor:]
                                if pending_action not in chosen_set
                            ]
                            keep_count = max(0, remaining_capacity - len(chosen))
                            action_queue = (
                                action_queue[:action_cursor]
                                + chosen
                                + pending[:keep_count]
                            )
                            dependency_priority_actions.update(chosen)
                            dependency_cubes.update(
                                int(helper_action[0]) for helper_action in chosen
                            )
                            effect_by_action = {
                                tuple(map(int, effect["action"])): effect
                                for effect in helper_effects
                            }
                            for helper_action in chosen:
                                effect = effect_by_action.get(helper_action)
                                if effect and (
                                    effect["unlocked_original_command"]
                                    or effect["deficit_reduction"] > 0
                                    or effect["blocker_reduction"] > 0
                                ):
                                    dependency_followups.setdefault(helper_action, {})[
                                        action
                                    ] = bool(effect["unlocked_original_command"])
                            stats["dependency_actions_generated"] += len(chosen)
                            injected_actions = chosen
                    stats["failure_diagnostic_records"].append({
                        "depth": depth,
                        "state_digest": hashlib.blake2b(
                            node.state_key, digest_size=12
                        ).hexdigest(),
                        "parent_path_from_warm_start": [list(x) for x in node.path],
                        "rejected_action": [cube_id, move_id],
                        "target_directed": action in target_directed_actions,
                        "dependency_priority_action": action in dependency_priority_actions,
                        "reason": reason,
                        "blocking_cube_ids": diagnostic["blocking_cube_ids"],
                        "missing_support_cells": diagnostic["missing_support_cells"],
                        "occupied_forbidden_cells": diagnostic["occupied_forbidden_cells"],
                        "pattern_options": diagnostic["pattern_options"],
                        "helper_action_effects_top5": helper_effects[:5] if injected_actions else [],
                        "helper_actions_inserted": [list(x) for x in injected_actions],
                    })
                    continue
                if result != 1:
                    raise RuntimeError(f"Unexpected simulator response: {result!r}")
                stats["legal_transitions"] += 1
                if action in dependency_priority_actions:
                    stats["dependency_legal_transitions"] += 1
                new_point = tuple(map(int, simulator.cube_position[cube_id]))
                new_typed_exact = new_point in target_sets[int(cube_types[cube_id])]
                exact = node.exact + int(new_typed_exact) - int(old_typed_exact)
                new_distance = _nearest_typed_target_distance(
                    int(cube_types[cube_id]), new_point, targets_by_type, distance_cache
                )
                distance_sum = node.distance_sum - old_distance + new_distance
                helper_path = node.path + ((cube_id, move_id),)
                consider_child(helper_path, exact, distance_sum, cube_id)

                # Keep the helper-only child, and immediately retry the exact
                # command whose preconditions this action changed.
                helper_positions = simulator.cube_position.copy()
                helper_state_key = helper_positions.tobytes()
                helper_child = children.get(helper_state_key)
                for (follow_cube, follow_move), expected_unlocked in sorted(
                    dependency_followups.get(action, {}).items()
                ):
                    macro_path = helper_path + ((follow_cube, follow_move),)
                    if (
                        stats["proposals"] >= proposal_budget
                        or len(warm_moves) + len(macro_path) > command_limit
                    ):
                        break
                    stats["proposals"] += 1
                    stats["dependency_unlock_macro_attempts"] += 1
                    if (follow_cube, follow_move) in target_directed_actions:
                        stats["target_directed_actions_attempted"] += 1
                    before_follow_point = tuple(
                        map(int, simulator.cube_position[follow_cube])
                    )
                    before_follow_typed_exact = (
                        before_follow_point in target_sets[int(cube_types[follow_cube])]
                    )
                    before_follow_distance = _nearest_typed_target_distance(
                        int(cube_types[follow_cube]), before_follow_point,
                        targets_by_type, distance_cache,
                    )
                    follow_result = official_move(follow_cube, follow_move)
                    if follow_result != 1:
                        stats["rejected_transitions"] += 1
                        stats["dependency_followup_commands_rejected"] += 1
                        if expected_unlocked:
                            raise RuntimeError(
                                "A helper ranked as unlocking its command was followed "
                                "by an official simulator rejection."
                            )
                        stats["dependency_followup_failures"] += 1
                        follow_failure = _diagnose_rejected_move(
                            simulator, follow_cube, follow_move,
                            occupant_by_position,
                        )
                        follow_reason = str(follow_failure["reason"])
                        stats["rejection_reasons"][follow_reason] = (
                            stats["rejection_reasons"].get(follow_reason, 0) + 1
                        )
                        follow_seeds = _helper_actions_for_failure(
                            simulator, follow_failure, occupant_by_position
                        )
                        follow_legal, follow_records, follow_cache_hits = (
                            _dependency_legal_actions(
                                simulator, follow_seeds, helper_state_key,
                                occupant_by_position, preflight_cache, failure_cache,
                                max_nodes=48, max_depth=1,
                            )
                        )
                        stats["dependency_preflight_checks"] += (
                            len(follow_legal) + len(follow_records)
                        )
                        stats["dependency_preflight_legal"] += len(follow_legal)
                        stats["dependency_preflight_rejected"] += len(follow_records)
                        stats["preflight_cache_hits"] += follow_cache_hits
                        for follow_record in follow_records:
                            follow_preflight_reason = str(follow_record["reason"])
                            stats["dependency_preflight_reason_counts"][follow_preflight_reason] = (
                                stats["dependency_preflight_reason_counts"].get(
                                    follow_preflight_reason, 0
                                ) + 1
                            )
                        stats["dependency_preflight_records"].extend(follow_records)
                        follow_counter_started = perf_counter()
                        follow_ranked, follow_counter_stats, follow_effects = (
                            _rank_dependency_actions_by_effect(
                                simulator, (follow_cube, follow_move),
                                follow_failure, follow_legal,
                            )
                        )
                        stats["dependency_counterfactual_seconds"] += (
                            perf_counter() - follow_counter_started
                        )
                        stats["dependency_counterfactual_checks"] += int(
                            follow_counter_stats["checks"]
                        )
                        stats["dependency_counterfactual_legal"] += int(
                            follow_counter_stats["officially_legal"]
                        )
                        stats["dependency_counterfactual_unlocked"] += int(
                            follow_counter_stats["unlocked"]
                        )
                        stats["dependency_counterfactual_improved"] += int(
                            follow_counter_stats["improved"]
                        )
                        follow_effect_by_action = {
                            tuple(map(int, effect["action"])): effect
                            for effect in follow_effects
                        }
                        next_priority = tuple(
                            action_candidate for action_candidate in follow_ranked
                            if (
                                (effect := follow_effect_by_action.get(action_candidate))
                                and (
                                    effect["unlocked_original_command"]
                                    or effect["deficit_reduction"] > 0
                                    or effect["blocker_reduction"] > 0
                                )
                            )
                        )[:max(2, min(4, actions_per_state // 12))]
                        if helper_child is not None and next_priority:
                            helper_child.priority_actions = tuple(dict.fromkeys(
                                [*helper_child.priority_actions, *next_priority]
                            ))
                            stats["dependency_closure_expansions"] += len(next_priority)
                            stats["dependency_actions_generated"] += len(next_priority)
                        stats["dependency_followup_failure_records"].append({
                            "parent_depth": depth,
                            "helper_action": [cube_id, move_id],
                            "retried_target_action": [follow_cube, follow_move],
                            "remaining_reason": follow_reason,
                            "remaining_blockers": follow_failure["blocking_cube_ids"],
                            "remaining_missing_support_cells": follow_failure[
                                "missing_support_cells"
                            ],
                            "next_priority_actions": [list(x) for x in next_priority],
                        })
                        continue
                    stats["legal_transitions"] += 1
                    stats["dependency_unlock_macro_legal"] += 1
                    after_follow_point = tuple(
                        map(int, simulator.cube_position[follow_cube])
                    )
                    macro_exact = (
                        exact
                        + int(after_follow_point in target_sets[int(cube_types[follow_cube])])
                        - int(before_follow_typed_exact)
                    )
                    after_follow_distance = _nearest_typed_target_distance(
                        int(cube_types[follow_cube]), after_follow_point,
                        targets_by_type, distance_cache,
                    )
                    macro_distance = (
                        distance_sum - before_follow_distance + after_follow_distance
                    )
                    if macro_exact > baseline:
                        stats["dependency_unlock_macro_gain_candidates"] += 1
                    unique_macro_state = consider_child(
                        macro_path, macro_exact, macro_distance, follow_cube
                    )
                    if unique_macro_state:
                        stats["dependency_unlock_macro_unique_states"] += 1

                    # Restore just the follow-up so additional unlocked
                    # commands can be tested from the same helper state.
                    macro_restore_started = perf_counter()
                    inverse_follow = official_move(follow_cube, follow_move ^ 1)
                    if (
                        inverse_follow != 1
                        or simulator.cube_position.tobytes() != helper_state_key
                    ):
                        simulator.reset(helper_positions.copy())
                        refresh_spatial_indexes()
                    if simulator.cube_position.tobytes() != helper_state_key:
                        raise RuntimeError("Could not restore helper state after macro scoring.")
                    stats["cursor_restore_seconds"] += (
                        perf_counter() - macro_restore_started
                    )

                # Return to the parent through ESA's inverse command; reset only
                # if this state-dependent reverse edge is not legal.
                restore_started = perf_counter()
                inverse = official_move(cube_id, move_id ^ 1)
                if inverse != 1 or simulator.cube_position.tobytes() != node.state_key:
                    simulator.reset(node.positions.copy())
                    refresh_spatial_indexes()
                    cursor_path = node.path
                    stats["cursor_reset_fallbacks"] += 1
                stats["cursor_restore_seconds"] += perf_counter() - restore_started
            cursor_path = node.path
        frontier = _select_diverse_beam(
            list(children.values()), beam_width, focus,
        )
        stats["frontier_widths"].append(len(frontier))
        stats["depths_completed"] = depth + 1
        save_layer_checkpoint(depth + 1, frontier)

    stats["discovered_dependency_helpers"] = sorted(stats["discovered_dependency_helpers"])
    stats["final_frontier_count"] = len(frontier)
    stats["final_exact_typed_placements"] = best_count
    stats["all_positions_and_types_match_target"] = best_count == len(initial)
    stats["total_wall_seconds"] = perf_counter() - run_started
    stats["search_logic_seconds"] = max(
        0.0,
        stats["total_wall_seconds"]
        - stats["simulator_evaluation_seconds"]
        - stats["state_scoring_seconds"]
        - stats["dependency_counterfactual_seconds"]
        - stats["cursor_restore_seconds"]
        - stats["verification_seconds"]
        - stats["checkpoint_seconds"],
    )
    record = {
        "algorithm": "Diverse coordinated full-state target beam",
        "scenario": scenario,
        "warm_start": str(warm_result_path),
        "focus_cubes": list(focus),
        "initial_goal_options": [
            [list(goal) for goal in options] for options in goal_options
        ],
        "goal_assignment_variant_count": len(goal_variants),
        "root_assignment_cost": int(assignment_cost),
        "parameters": {
            "proposal_budget": proposal_budget,
            "beam_width": beam_width,
            "max_depth": max_depth,
            "actions_per_state": actions_per_state,
            "max_dependency_chain": max_dependency_chain,
            "temporary_placement_losses_allowed": True,
            "same_type_alternative_targets": True,
            "dynamic_target_blocker_and_local_helper_closure": True,
        },
        "baseline_exact_typed_placements": baseline,
        "best_exact_typed_placements": best_count,
        "verified_net_placement_gain": max(0, best_count - baseline),
        "verified_best": best_data,
        "statistics": stats,
        "run_directory": str(run_dir.resolve()),
    }
    _atomic_json(run_dir / "run_result.json", record)
    return record
