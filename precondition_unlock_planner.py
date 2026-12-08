"""Precondition-guided cooperative macro search for ESA SpOC-3 cubes.

Unlike a one-cube route sweep, this planner searches global legal move states.
Its heuristic is derived from the official ESA pivot patterns: occupied support
cells that are missing and empty sweep cells that are blocked. A bounded beam
can move multiple helpers, including currently correct cubes, before the focus
cube advances. A macro is retained only after exact typed matches improve and
the complete chromosome replays from the official Initial configuration.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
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
    "ISS": ROOT / "results/single_cube_route_sweep/single_cube_route_sweep_ISS_seed_2026_20261123T232611_285100Z/iss_seed_2026_result.json",
    "JWST": ROOT / "results/single_cube_route_sweep/single_cube_route_sweep_JWST_seed_99999_20261123T224108_508344Z/jwst_seed_99999_result.json",
    "Enterprise": ROOT / "results/single_cube_route_sweep/single_cube_route_sweep_Enterprise_seed_99999_20261123T224127_825137Z/enterprise_seed_99999_result.json",
}
sys.path.insert(0, str(ESA_DIR))
from numba.typed import List as NumbaList  # noqa: E402
from programmable_cubes_UDP import ProgrammableCubes, programmable_cubes_UDP  # noqa: E402
from single_cube_route_sweep import (  # noqa: E402
    _chromosome,
    _matches,
    _moves_from_chromosome,
    _replay,
)


@dataclass
class SearchNode:
    positions: np.ndarray
    surroundings: tuple[np.ndarray, ...]
    neighbours: tuple[np.ndarray, ...]
    moveset: Any
    path: tuple[tuple[int, int], ...]
    matches: int
    score: float
    focus_distance: int
    precondition_cost: float


@dataclass(frozen=True)
class PatternNeed:
    axis: int
    command: int
    displacement: tuple[int, int, int]
    missing_supports: tuple[tuple[int, int, int], ...]
    blockers: tuple[int, ...]
    precedence_helpers: tuple[int, ...]
    cost: float


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search coordinated legal macros guided by ESA pivot preconditions.")
    parser.add_argument("--problem", choices=PROBLEMS, required=True)
    parser.add_argument("--seed", type=int, default=52123)
    parser.add_argument("--start-result", type=Path, default=None)
    parser.add_argument("--max-proposals", type=int, default=3000)
    parser.add_argument("--time-limit-seconds", type=float, default=90.0)
    parser.add_argument("--beam-width", type=int, default=12)
    parser.add_argument("--max-depth", type=int, default=24)
    parser.add_argument("--tasks-per-round", type=int, default=6)
    parser.add_argument("--max-rounds", type=int, default=12)
    parser.add_argument("--active-radius", type=int, default=5)
    parser.add_argument("--active-limit", type=int, default=96)
    parser.add_argument("--macro-helper-limit", type=int, default=24)
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "precondition_unlock_planner")
    args = parser.parse_args(argv)
    if min(args.max_proposals, args.beam_width, args.max_depth, args.tasks_per_round,
           args.max_rounds, args.active_limit, args.macro_helper_limit) < 1:
        parser.error("proposal, beam, depth, task, round and active-cube limits must be positive")
    if args.time_limit_seconds <= 0 or args.active_radius < 0:
        parser.error("time limit must be positive and active radius nonnegative")
    return args


def _snapshot(sim: ProgrammableCubes) -> tuple[np.ndarray, tuple[np.ndarray, ...], tuple[np.ndarray, ...], Any]:
    # ESA update_ensemble replaces per-cube neighbor arrays; it does not mutate
    # their contents. Keeping tuples of the old arrays gives safe copy-on-write
    # snapshots while avoiding a full O(n^2) simulator reset per beam successor.
    return (
        sim.cube_position.copy(),
        tuple(sim.cube_surroundings),
        tuple(sim.cube_neighbours),
        sim.moveset,
    )


def _restore_snapshot(snapshot: tuple[np.ndarray, tuple[np.ndarray, ...], tuple[np.ndarray, ...], Any]) -> ProgrammableCubes:
    sim = object.__new__(ProgrammableCubes)
    sim.cube_position = snapshot[0].copy()
    sim.cube_surroundings = NumbaList()
    sim.cube_neighbours = NumbaList()
    for values in snapshot[1]:
        sim.cube_surroundings.append(values)
    for values in snapshot[2]:
        sim.cube_neighbours.append(values)
    sim.moveset = snapshot[3]
    return sim


def _state_key(positions: np.ndarray) -> bytes:
    return np.ascontiguousarray(positions, dtype=np.int64).tobytes()


def _make_target_sets(targets: np.ndarray, target_types: np.ndarray, type_count: int) -> list[set[tuple[int, int, int]]]:
    return [
        {tuple(map(int, point)) for point in targets[target_types == cube_type]}
        for cube_type in range(type_count)
    ]


def _pattern_needs(
    positions: np.ndarray,
    cube_id: int,
    goal: tuple[int, int, int] | None,
    moveset: Any,
) -> list[PatternNeed]:
    """List official pivot alternatives, optionally restricted toward a goal."""
    current = positions[cube_id]
    current_distance = (int(np.abs(current - np.asarray(goal, dtype=np.int64)).sum())
                        if goal is not None else None)
    occupied_at = {tuple(map(int, point)): i for i, point in enumerate(positions)}
    needs: list[PatternNeed] = []
    for axis in range(3):
        env = np.asarray(moveset.diffs_to_surrounding[axis], dtype=np.int64)
        env_points = current[None, :] + env
        env_cube_ids = [occupied_at.get(tuple(map(int, point))) for point in env_points]
        for direction in range(2):
            command = axis * 2 + direction
            options = [int(value) for value in moveset.move_pattern_mapping[direction]]

            def pattern_is_currently_satisfied(pattern_id: int) -> bool:
                occupied_requirements = [int(v) for v in moveset.move_patterns_occupied[pattern_id]]
                empty_requirements = [int(v) for v in moveset.move_patterns_empty[pattern_id]]
                return (all(env_cube_ids[idx] is not None for idx in occupied_requirements)
                        and all(env_cube_ids[idx] is None for idx in empty_requirements))

            for option_index, pattern in enumerate(options):
                displacement = np.asarray(moveset.displacements[axis * moveset.number_moves + pattern], dtype=np.int64)
                destination = current + displacement
                distance = (int(np.abs(destination - np.asarray(goal, dtype=np.int64)).sum())
                            if goal is not None else None)
                if goal is not None and distance >= current_distance:
                    continue
                required = [int(v) for v in moveset.move_patterns_occupied[pattern]]
                forbidden = [int(v) for v in moveset.move_patterns_empty[pattern]]
                missing_indices = [idx for idx in required if env_cube_ids[idx] is None]
                blocker_ids = sorted({int(env_cube_ids[idx]) for idx in forbidden if env_cube_ids[idx] is not None})
                matched_predecessors = [pid for pid in options[:option_index]
                                        if pattern_is_currently_satisfied(pid)]
                precedence_helpers: set[int] = set()
                for previous in matched_predecessors:
                    previous_required = [int(v) for v in moveset.move_patterns_occupied[previous]]
                    previous_empty = [int(v) for v in moveset.move_patterns_empty[previous]]
                    precedence_helpers.update(int(env_cube_ids[idx]) for idx in previous_required
                                              if env_cube_ids[idx] is not None)
                    for idx in previous_empty:
                        if env_cube_ids[idx] is None:
                            distances = np.abs(positions - env_points[idx][None, :]).sum(axis=1)
                            for near_id in np.argsort(distances)[:3]:
                                precedence_helpers.add(int(near_id))
                support_distance = 0.0
                for idx in missing_indices:
                    cell = env_points[idx]
                    d = np.abs(positions - cell[None, :]).sum(axis=1)
                    support_distance += float(min(6, int(d.min())))
                # A missing support or blocked sweep cell requires a coordinated
                # helper action; geometric proximity to a future support helps
                # rank states before that cell is occupied.
                cost = (7.0 * (len(missing_indices) + len(blocker_ids) + len(matched_predecessors))
                        + support_distance)
                needs.append(PatternNeed(
                    axis=axis,
                    command=command,
                    displacement=tuple(map(int, displacement)),
                    missing_supports=tuple(tuple(map(int, env_points[idx])) for idx in missing_indices),
                    blockers=tuple(blocker_ids),
                    precedence_helpers=tuple(sorted(precedence_helpers)),
                    cost=cost,
                ))
    needs.sort(key=lambda item: (item.cost, item.displacement, item.command))
    return needs


def _focus_tasks(
    positions: np.ndarray,
    cube_types: np.ndarray,
    target_sets: list[set[tuple[int, int, int]]],
    targets: np.ndarray,
    target_types: np.ndarray,
    moveset: Any,
    limit: int,
) -> list[tuple[float, int, tuple[int, int, int]]]:
    occupied = {tuple(map(int, p)): i for i, p in enumerate(positions)}
    candidate_sources: dict[int, list[int]] = {}
    for cube_id, point in enumerate(positions):
        cube_type = int(cube_types[cube_id])
        candidate_sources.setdefault(cube_type, []).append(cube_id)
    coarse: list[tuple[float, int, tuple[int, int, int]]] = []
    for point, cube_type_raw in zip(targets, target_types):
        goal = tuple(map(int, point))
        cube_type = int(cube_type_raw)
        occupant = occupied.get(goal)
        if occupant is not None and int(cube_types[occupant]) == cube_type:
            continue
        # Include correctly placed same-type cubes as possible movers. A cube
        # already at one Target can be the right vehicle for another missing
        # Target, provided the coordinated macro later fills the vacated cell.
        sources = [i for i in candidate_sources.get(cube_type, [])
                   if tuple(map(int, positions[i])) != goal]
        if not sources:
            continue
        source_positions = positions[sources]
        distances = np.abs(source_positions - np.asarray(goal, dtype=np.int64)[None, :]).sum(axis=1)
        source_order = np.argsort(distances)[:max(6, limit * 4)]
        wrong_type_cost = 3.0 if occupant is not None else 0.0
        for source_index in source_order:
            source = int(sources[int(source_index)])
            coarse.append((float(distances[int(source_index)]) + wrong_type_cost, source, goal))
    # Evaluate official pivot constraints only for the best coarse source/goal
    # pairs; this avoids a quadratic Hungarian-style pair scan on Enterprise.
    coarse.sort(key=lambda item: (item[0], item[1], item[2]))
    candidates = []
    for base_cost, source, goal in coarse[:max(24, limit * 8)]:
        distance = int(np.abs(positions[source] - np.asarray(goal, dtype=np.int64)).sum())
        needs = _pattern_needs(positions, source, goal, moveset)
        cost = needs[0].cost if needs else 16.0 + distance
        candidates.append((base_cost + 0.15 * cost, source, goal))
    return sorted(candidates, key=lambda item: (item[0], item[1], item[2]))[:limit]


def _active_cubes(
    positions: np.ndarray,
    source_id: int,
    goal: tuple[int, int, int],
    needs: list[PatternNeed],
    moveset: Any,
    radius: int,
    limit: int,
) -> list[int]:
    goal_array = np.asarray(goal, dtype=np.int64)
    source_array = positions[source_id]
    priority: dict[int, float] = {source_id: -1000.0}
    occupied_at = {tuple(map(int, point)): i for i, point in enumerate(positions)}
    target_occupant = occupied_at.get(tuple(map(int, goal)))
    if target_occupant is not None:
        priority[target_occupant] = -500.0
    for need in needs:
        if tuple(map(int, source_array + np.asarray(need.displacement, dtype=np.int64))) != tuple(map(int, goal)):
            continue
        for blocker in need.blockers:
            priority[blocker] = min(priority.get(blocker, 1e9), -450.0 + need.cost)
        for helper in need.precedence_helpers:
            priority[helper] = min(priority.get(helper, 1e9), -400.0 + need.cost)
        for support in need.missing_supports:
            cell = np.asarray(support, dtype=np.int64)
            distances = np.abs(positions - cell[None, :]).sum(axis=1)
            for cube_id in np.argsort(distances)[:5]:
                priority[int(cube_id)] = min(priority.get(int(cube_id), 1e9), -350.0 + int(distances[cube_id]))
    # Expand one dependency layer around cubes physically blocking an exact
    # target pivot. Their own support/collision cells can require helpers.
    direct_blockers = sorted({blocker for need in needs
                              if tuple(map(int, source_array + np.asarray(need.displacement, dtype=np.int64)))
                              == tuple(map(int, goal))
                              for blocker in need.blockers})
    for blocker in direct_blockers[:4]:
        blocker_needs = _pattern_needs(positions, blocker, None, moveset)
        for helper_need in blocker_needs[:8]:
            for helper in helper_need.precedence_helpers:
                priority[helper] = min(priority.get(helper, 1e9), -220.0 + helper_need.cost)
            for helper in helper_need.blockers:
                priority[helper] = min(priority.get(helper, 1e9), -210.0 + helper_need.cost)
            for support in helper_need.missing_supports:
                cell = np.asarray(support, dtype=np.int64)
                distances = np.abs(positions - cell[None, :]).sum(axis=1)
                for helper in np.argsort(distances)[:3]:
                    priority[int(helper)] = min(priority.get(int(helper), 1e9), -200.0 + int(distances[helper]))
        blocker_position = positions[blocker]
        for helper, point in enumerate(positions):
            distance = int(np.abs(point - blocker_position).sum())
            if distance <= radius:
                priority[helper] = min(priority.get(helper, 1e9), -180.0 + distance)
    for need in needs[:12]:
        for helper in need.precedence_helpers:
            priority[helper] = min(priority.get(helper, 1e9), -60.0 + need.cost)
        for blocker in need.blockers:
            priority[blocker] = min(priority.get(blocker, 1e9), -100.0 + need.cost)
        for support in need.missing_supports:
            cell = np.asarray(support, dtype=np.int64)
            distances = np.abs(positions - cell[None, :]).sum(axis=1)
            nearest = np.argsort(distances)[:4]
            for cube_id in nearest:
                priority[int(cube_id)] = min(priority.get(int(cube_id), 1e9), 3.0 + int(distances[cube_id]))
    for cube_id, point in enumerate(positions):
        d_source = int(np.abs(point - source_array).sum())
        d_goal = int(np.abs(point - goal_array).sum())
        if min(d_source, d_goal) <= radius:
            score = float(min(d_source, d_goal))
            priority[cube_id] = min(priority.get(cube_id, 1e9), score)
    return [cube_id for cube_id, _score in sorted(priority.items(), key=lambda item: (item[1], item[0]))[:limit]]


def _node_score(
    positions: np.ndarray,
    cube_types: np.ndarray,
    target_sets: list[set[tuple[int, int, int]]],
    source_id: int,
    goal: tuple[int, int, int],
    moveset: Any,
    root_matches: int,
    mobility_cache: dict[tuple[bytes, int], float] | None = None,
) -> tuple[int, int, float, float]:
    matches = _matches(positions, cube_types, target_sets)
    distance = int(np.abs(positions[source_id] - np.asarray(goal, dtype=np.int64)).sum())
    needs = _pattern_needs(positions, source_id, goal, moveset)
    general_cost = needs[0].cost if needs else 18.0 + distance
    exact_patterns = [need for need in needs
                      if tuple(map(int, positions[source_id] + np.asarray(need.displacement, dtype=np.int64)))
                      == tuple(map(int, goal))]
    if mobility_cache is None:
        mobility_cache = {}
    state_key = _state_key(positions)
    exact_costs = []
    for need in exact_patterns:
        helper_cost = 0.0
        for blocker in need.blockers:
            cache_key = (state_key, blocker)
            if cache_key not in mobility_cache:
                options = _pattern_needs(positions, blocker, None, moveset)
                mobility_cache[cache_key] = options[0].cost if options else 30.0
            helper_cost += mobility_cache[cache_key]
        exact_costs.append(need.cost + 0.5 * helper_cost)
    # Prioritize the constraints for the actual destination as well as the
    # cheapest distance-reducing pivot; otherwise a nearby decoy cell can
    # dominate the beam while the desired target remains blocked.
    exact_cost = min(exact_costs) if exact_costs else 14.0 + 2.0 * distance
    cost = 0.25 * general_cost + 0.75 * exact_cost
    # The exact match count has a light penalty so temporarily moving a correct
    # helper remains possible; focus distance and official pattern constraints
    # determine the local beam order.
    score = 2.5 * distance + cost + 0.65 * max(0, root_matches - matches)
    return matches, distance, cost, score


def _try_blocker_restore_macro(
    root_snapshot: tuple[np.ndarray, tuple[np.ndarray, ...], tuple[np.ndarray, ...], Any],
    source_id: int,
    goal: tuple[int, int, int],
    prefix_moves: list[tuple[int, int]],
    pending_helper_moves: list[tuple[int, int]],
    initial: np.ndarray,
    cube_types: np.ndarray,
    target_sets: list[set[tuple[int, int, int]]],
    command_limit: int,
    args: argparse.Namespace,
    stats: dict[str, int],
    proposal_limit: int,
    deadline: float,
) -> tuple[list[tuple[int, int]] | None, int]:
    """Try one helper, one target-cell blocker, source placement, then restore both.

    This is a targeted macro operator, not an assumed move rule. Every helper,
    blocker, target, and restore action is applied through the official ESA
    simulator; the complete chromosome is replayed before it is returned.
    """
    root = _restore_snapshot(root_snapshot)
    root_positions = root.cube_position.copy()
    root_matches = _matches(root_positions, cube_types, target_sets)
    target_array = np.asarray(goal, dtype=np.int64)
    if int(np.abs(root_positions[source_id] - target_array).sum()) > 2:
        return None, root_matches
    direct_needs = [need for need in _pattern_needs(root_positions, source_id, goal, root.moveset)
                    if tuple(map(int, root_positions[source_id] + np.asarray(need.displacement, dtype=np.int64))) == goal
                    and need.blockers]
    occupied_target = {tuple(map(int, point)): i for i, point in enumerate(root_positions)}.get(goal)
    if occupied_target is not None:
        return None, root_matches
    helper_trials = blocker_trials = target_trials = restore_trials = 0

    def allowed() -> bool:
        return stats["proposals"] < proposal_limit and perf_counter() < deadline

    def propose(sim: ProgrammableCubes, cube_id: int, move_id: int) -> int | None:
        if not allowed():
            return None
        stats["proposals"] += 1
        stats["blocker_macro_proposals"] += 1
        status = int(sim.apply_single_update_step(cube_id, move_id))
        if status == 1:
            stats["accepted"] += 1
            stats["blocker_macro_accepted"] += 1
        elif status == 0:
            stats["rejected"] += 1
            stats["blocker_macro_rejected"] += 1
        else:
            raise RuntimeError(f"Unexpected ESA simulator result: {status}")
        return status

    for direct in direct_needs:
        for blocker_id in direct.blockers:
            if blocker_id == source_id:
                continue
            blocker_needs = _pattern_needs(root_positions, blocker_id, None, root.moveset)
            helpers: list[int] = []
            for need in blocker_needs[:12]:
                helpers.extend(need.blockers)
                helpers.extend(need.precedence_helpers)
                for support in need.missing_supports:
                    cell = np.asarray(support, dtype=np.int64)
                    d = np.abs(root_positions - cell[None, :]).sum(axis=1)
                    helpers.extend(int(i) for i in np.argsort(d)[:3])
            local = sorted(range(len(root_positions)),
                           key=lambda i: (int(np.abs(root_positions[i] - root_positions[blocker_id]).sum()), i))
            helpers.extend(i for i in local
                           if int(np.abs(root_positions[i] - root_positions[blocker_id]).sum()) <= args.active_radius)
            ordered_helpers = []
            for helper_id in helpers:
                if helper_id not in (source_id, blocker_id) and helper_id not in ordered_helpers:
                    ordered_helpers.append(helper_id)
            for helper_id in ordered_helpers[:args.macro_helper_limit]:
                for helper_move in range(6):
                    if not allowed():
                        break
                    helper_trials += 1
                    branch = _restore_snapshot(root_snapshot)
                    if propose(branch, helper_id, helper_move) != 1:
                        continue
                    helper_after = branch.cube_position[helper_id].copy()
                    for blocker_move in range(6):
                        if not allowed():
                            break
                        blocker_trials += 1
                        if propose(branch, blocker_id, blocker_move) != 1:
                            continue
                        blocker_after = branch.cube_position[blocker_id].copy()
                        if np.array_equal(blocker_after, root_positions[blocker_id]):
                            continue
                        abandon_blocker_trial = False
                        for source_move in range(6):
                            if not allowed():
                                break
                            target_trials += 1
                            if propose(branch, source_id, source_move) != 1:
                                continue
                            if not np.array_equal(branch.cube_position[source_id], target_array):
                                undo_source = propose(branch, source_id, source_move ^ 1)
                                if undo_source != 1:
                                    branch = _restore_snapshot(root_snapshot)
                                    abandon_blocker_trial = True
                                    break
                                continue
                            # Restore the blocker and helper while leaving the
                            # focus cube in its exact Target cell.
                            restore_trials += 1
                            if propose(branch, blocker_id, blocker_move ^ 1) != 1:
                                branch = _restore_snapshot(root_snapshot)
                                abandon_blocker_trial = True
                                break
                            if not np.array_equal(branch.cube_position[blocker_id], root_positions[blocker_id]):
                                branch = _restore_snapshot(root_snapshot)
                                abandon_blocker_trial = True
                                break
                            restore_trials += 1
                            if propose(branch, helper_id, helper_move ^ 1) != 1:
                                branch = _restore_snapshot(root_snapshot)
                                abandon_blocker_trial = True
                                break
                            if not np.array_equal(branch.cube_position[helper_id], root_positions[helper_id]):
                                branch = _restore_snapshot(root_snapshot)
                                abandon_blocker_trial = True
                                break
                            macro = [(helper_id, helper_move), (blocker_id, blocker_move),
                                     (source_id, source_move), (blocker_id, blocker_move ^ 1),
                                     (helper_id, helper_move ^ 1)]
                            restoration_moves = [(cube_id, move_id ^ 1)
                                                 for cube_id, move_id in reversed(pending_helper_moves)]
                            restore_failed = False
                            for restore_cube, restore_move in restoration_moves:
                                restore_trials += 1
                                if propose(branch, restore_cube, restore_move) != 1:
                                    branch = _restore_snapshot(root_snapshot)
                                    restore_failed = True
                                    break
                            if restore_failed:
                                abandon_blocker_trial = True
                                break
                            else:
                                combined = prefix_moves + macro + restoration_moves
                                if len(combined) > command_limit:
                                    continue
                                final_matches = _matches(branch.cube_position, cube_types, target_sets)
                                if final_matches <= root_matches:
                                    branch = _restore_snapshot(root_snapshot)
                                    abandon_blocker_trial = True
                                    break
                                replay = _replay(initial, combined)
                                if not np.array_equal(replay, branch.cube_position):
                                    raise RuntimeError("Restored blocker macro does not replay to its simulator state.")
                                stats["blocker_macros_verified"] += 1
                                stats["blocker_macro_helper_trials"] += helper_trials
                                stats["blocker_macro_blocker_trials"] += blocker_trials
                                stats["blocker_macro_target_trials"] += target_trials
                                stats["blocker_macro_restore_trials"] += restore_trials
                                return macro + restoration_moves, final_matches
                                abandon_blocker_trial = True
                        if abandon_blocker_trial:
                            break
                    if not allowed():
                        break
                if not allowed():
                    break
            if not allowed():
                break
        if not allowed():
            break
    stats["blocker_macro_helper_trials"] += helper_trials
    stats["blocker_macro_blocker_trials"] += blocker_trials
    stats["blocker_macro_target_trials"] += target_trials
    stats["blocker_macro_restore_trials"] += restore_trials
    return None, root_matches


def _beam_task(
    root: SearchNode,
    source_id: int,
    goal: tuple[int, int, int],
    initial: np.ndarray,
    prefix_moves: list[tuple[int, int]],
    cube_types: np.ndarray,
    target_sets: list[set[tuple[int, int, int]]],
    command_limit: int,
    args: argparse.Namespace,
    stats: dict[str, int],
    deadline: float,
    rng: np.random.Generator,
    proposal_limit: int,
) -> tuple[list[tuple[int, int]] | None, int, dict[str, int]]:
    beam = [root]
    visited = {_state_key(root.positions)}
    mobility_cache: dict[tuple[bytes, int], float] = {}
    best_path: list[tuple[int, int]] | None = None
    best_score = root.matches
    checkpoint_path: list[tuple[int, int]] | None = None
    checkpoint_matches = root.matches
    checkpoint_score = root.score
    best_distance = root.focus_distance
    best_precondition_cost = root.precondition_cost
    best_node_score = root.score
    for _depth in range(1, args.max_depth + 1):
        if stats["proposals"] >= proposal_limit or perf_counter() >= deadline:
            break
        candidates: list[SearchNode] = []
        for node in beam:
            sim = _restore_snapshot((node.positions, node.surroundings, node.neighbours, node.moveset))
            needs = _pattern_needs(node.positions, source_id, goal, node.moveset)
            active = _active_cubes(node.positions, source_id, goal, needs, node.moveset,
                                   args.active_radius, args.active_limit)
            for cube_id in active:
                for move_id in range(6):
                    if stats["proposals"] >= proposal_limit or perf_counter() >= deadline:
                        break
                    stats["proposals"] += 1
                    status = int(sim.apply_single_update_step(cube_id, move_id))
                    if status == 0:
                        stats["rejected"] += 1
                        continue
                    if status != 1:
                        raise RuntimeError(f"Unexpected ESA simulator result: {status}")
                    stats["accepted"] += 1
                    child_positions = sim.cube_position.copy()
                    key = _state_key(child_positions)
                    if key not in visited and len(prefix_moves) + len(node.path) + 1 <= command_limit:
                        visited.add(key)
                        child_snapshot = _snapshot(sim)
                        child_path = node.path + ((cube_id, move_id),)
                        matches, distance, cost, score = _node_score(
                            child_positions, cube_types, target_sets, source_id, goal, sim.moveset,
                            root.matches, mobility_cache
                        )
                        child = SearchNode(child_snapshot[0], child_snapshot[1], child_snapshot[2],
                                           child_snapshot[3], child_path, matches, score, distance, cost)
                        if (distance < best_distance or cost < best_precondition_cost
                                or score < best_node_score):
                            best_distance = min(best_distance, distance)
                            best_precondition_cost = min(best_precondition_cost, cost)
                            best_node_score = min(best_node_score, score)
                        if score < checkpoint_score - 0.5:
                            checkpoint_score = score
                            checkpoint_path = list(child_path)
                            checkpoint_matches = matches
                        if matches > best_score:
                            candidate_moves = prefix_moves + list(child_path)
                            replay = _replay(initial, candidate_moves)
                            if _matches(replay, cube_types, target_sets) != matches or not np.array_equal(replay, child_positions):
                                raise RuntimeError("Candidate macro did not match its simulator state on full replay.")
                            best_score = matches
                            best_path = list(child_path)
                        candidates.append(child)
                    undo = int(sim.apply_single_update_step(cube_id, move_id ^ 1))
                    if undo != 1 or not np.array_equal(sim.cube_position, node.positions):
                        # A failed inverse invalidates this live branch only; the
                        # next parent/action gets a fresh simulator from snapshot.
                        sim = _restore_snapshot((node.positions, node.surroundings, node.neighbours, node.moveset))
                if stats["proposals"] >= proposal_limit or perf_counter() >= deadline:
                    break
        if not candidates:
            break
        # A small random tie-break makes equal-potential branches reproducible
        # but diverse. State hashes prevent cycles across all depths of this task.
        candidates.sort(key=lambda node: (node.score + float(rng.random()) * 0.15,
                                          -node.matches, len(node.path)))
        beam = candidates[:args.beam_width]
        stats["beam_nodes"] += len(candidates)
        stats["max_depth_reached"] = max(stats["max_depth_reached"], _depth)
        if best_score == len(initial):
            break
    if best_path is not None:
        selected_path = best_path
        selected_matches = best_score
        path_kind = "exact_match_improvement"
    else:
        selected_path = checkpoint_path
        selected_matches = checkpoint_matches
        path_kind = "heuristic_checkpoint" if checkpoint_path is not None else "none"
    return selected_path, selected_matches, {"best_focus_distance": best_distance,
                                             "best_precondition_cost": round(best_precondition_cost, 4),
                                             "best_node_score": round(best_node_score, 4),
                                             "checkpoint_score": round(checkpoint_score, 4),
                                             "root_node_score": round(root.score, 4),
                                             "path_kind": path_kind}


def _run(args: argparse.Namespace) -> Path:
    started = perf_counter()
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
    target_sets = _make_target_sets(targets, target_types, type_count)
    source_path = args.start_result or START_RESULTS[args.problem]
    if not source_path.is_absolute():
        source_path = ROOT / source_path
    source_json = json.loads(source_path.read_text(encoding="utf-8"))
    source_best = source_json.get("best_verified_official_result", source_json.get("best"))
    if not isinstance(source_best, dict) or str(source_json.get("scenario", "")).lower() != args.problem.lower():
        raise ValueError("Warm-start JSON is not a valid result for the requested scenario.")
    working_moves = _moves_from_chromosome(source_best["chromosome"], command_limit)
    working_positions = _replay(initial, working_moves)
    if not np.array_equal(working_positions, np.asarray(source_best["final_positions"], dtype=np.int64)):
        raise RuntimeError("Warm-start does not independently replay to its saved final positions.")
    baseline_positions = working_positions.copy()
    baseline_matches = _matches(working_positions, cube_types, target_sets)
    best_positions = working_positions.copy()
    best_moves = list(working_moves)
    best_matches = baseline_matches
    working_matches = baseline_matches
    working_seen = {_state_key(working_positions)}
    stats = {"proposals": 0, "accepted": 0, "rejected": 0, "beam_nodes": 0,
             "max_depth_reached": 0, "tasks_tested": 0, "macros_committed": 0,
             "neutral_checkpoints": 0, "working_improvements": 0, "global_improvements": 0,
             "blocker_macro_proposals": 0, "blocker_macro_accepted": 0,
             "blocker_macro_rejected": 0, "blocker_macros_verified": 0,
             "blocker_macro_helper_trials": 0, "blocker_macro_blocker_trials": 0,
             "blocker_macro_target_trials": 0, "blocker_macro_restore_trials": 0}
    attempts: list[dict[str, Any]] = []
    pending_helper_moves: list[tuple[int, int]] = []
    deadline = perf_counter() + args.time_limit_seconds
    stop_reason = "round_or_budget_exhausted"

    for round_id in range(args.max_rounds):
        remaining_budget = args.max_proposals - stats["proposals"]
        if remaining_budget <= 0:
            stop_reason = "proposal_limit"
            break
        rounds_left = max(1, args.max_rounds - round_id)
        # Reserve proposal budget for later macro repair rounds so an early
        # beam cannot consume the entire experiment before blockers are restored.
        round_budget = min(remaining_budget, max(60, remaining_budget // min(3, rounds_left)))
        round_start_matches = working_matches
        root_sim = ProgrammableCubes(working_positions.copy())
        root_snapshot = _snapshot(root_sim)
        root_matches = _matches(working_positions, cube_types, target_sets)
        tasks = _focus_tasks(working_positions, cube_types, target_sets, targets, target_types,
                             root_sim.moveset, args.tasks_per_round)
        if not tasks:
            stop_reason = "all_typed_targets_filled"
            break
        committed = False
        for rank, (_priority, source_id, goal) in enumerate(tasks):
            if stats["proposals"] >= args.max_proposals or perf_counter() >= deadline:
                stop_reason = "proposal_or_time_limit"
                break
            stats["tasks_tested"] += 1
            _matches0, distance, cost, score = _node_score(
                working_positions, cube_types, target_sets, source_id, goal, root_sim.moveset, root_matches
            )
            root = SearchNode(root_snapshot[0], root_snapshot[1], root_snapshot[2], root_snapshot[3],
                              tuple(), root_matches, score, distance, cost)
            local_stats = dict(stats)
            per_task_budget = max(30, round_budget // max(1, len(tasks)))
            task_budget_end = min(args.max_proposals, stats["proposals"] + per_task_budget)
            macro_limit = min(task_budget_end, stats["proposals"] + max(30, per_task_budget // 2))
            macro, macro_score = _try_blocker_restore_macro(
                root_snapshot, source_id, goal, working_moves, pending_helper_moves,
                initial, cube_types, target_sets,
                command_limit, args, stats, macro_limit, deadline
            )
            if macro is not None:
                combined = working_moves + macro
                replay = _replay(initial, combined)
                verified_score = _matches(replay, cube_types, target_sets)
                if verified_score != macro_score or verified_score <= working_matches:
                    raise RuntimeError("Blocker-restoration macro failed its exact-match replay check.")
                working_moves = combined
                working_positions = replay
                working_matches = verified_score
                pending_helper_moves.clear()
                working_seen.add(_state_key(replay))
                stats["macros_committed"] += 1
                stats["working_improvements"] += 1
                if verified_score > best_matches:
                    best_matches = verified_score
                    best_moves = list(combined)
                    best_positions = replay.copy()
                    stats["global_improvements"] += 1
                record.update({"status": "verified_blocker_restore_macro",
                               "path_kind": "helper_blocker_target_restore",
                               "matches_after": verified_score,
                               "macro_moves": [list(pair) for pair in macro],
                               "commands": len(working_moves), "replay_status": "PASS"})
                print(f"{args.problem} round={round_id+1} task={rank+1} target={goal} "
                      f"working={verified_score}/{len(initial)} best={best_matches}/{len(initial)} "
                      f"commands={len(working_moves)} kind=restored_blocker_macro", flush=True)
                committed = True
                attempts.append(record)
                break
            task_proposal_limit = task_budget_end
            path, candidate_score, task_metrics = _beam_task(
                root, source_id, goal, initial, working_moves, cube_types, target_sets,
                command_limit, args, stats, deadline, rng, task_proposal_limit
            )
            record: dict[str, Any] = {"rank": rank + 1, "source_cube_id": source_id,
                                      "target": list(goal), "start_distance": distance,
                                      "start_precondition_cost": cost, "best_score": candidate_score,
                                      **task_metrics}
            if path is not None:
                combined = working_moves + path
                replay = _replay(initial, combined)
                verified_score = _matches(replay, cube_types, target_sets)
                if verified_score != candidate_score:
                    raise RuntimeError("Candidate macro failed its independent match-count replay.")
                candidate_key = _state_key(replay)
                is_global_improvement = verified_score > best_matches
                is_working_improvement = verified_score > working_matches
                is_checkpoint = (
                    task_metrics["path_kind"] == "heuristic_checkpoint"
                    and task_metrics["checkpoint_score"] < task_metrics["root_node_score"] - 0.5
                    and candidate_key not in working_seen
                )
                if is_global_improvement or is_working_improvement or is_checkpoint:
                    working_moves = combined
                    working_positions = replay
                    working_matches = verified_score
                    working_seen.add(candidate_key)
                    pending_helper_moves.extend(pair for pair in path if pair[0] != source_id)
                    stats["macros_committed"] += 1
                    if is_checkpoint:
                        stats["neutral_checkpoints"] += 1
                    if is_working_improvement:
                        stats["working_improvements"] += 1
                    if is_global_improvement:
                        best_moves = list(combined)
                        best_positions = replay.copy()
                        best_matches = verified_score
                        stats["global_improvements"] += 1
                    status = ("verified_global_improvement" if is_global_improvement else
                              "verified_working_improvement" if is_working_improvement else
                              "verified_heuristic_checkpoint")
                    record.update({"status": status,
                                   "matches_after": verified_score,
                                   "helper_moves": [list(pair) for pair in path],
                                   "commands": len(working_moves), "replay_status": "PASS"})
                    print(f"{args.problem} round={round_id+1} task={rank+1} target={goal} "
                          f"working={verified_score}/{len(initial)} best={best_matches}/{len(initial)} "
                          f"commands={len(working_moves)} kind={task_metrics['path_kind']}", flush=True)
                    committed = True
                    attempts.append(record)
                    break
            record.update({"status": "no_improving_macro", "best_score": candidate_score,
                           "search_proposals": stats["proposals"] - local_stats["proposals"],
                           "search_accepted": stats["accepted"] - local_stats["accepted"],
                           "search_rejected": stats["rejected"] - local_stats["rejected"]})
            attempts.append(record)
        if best_matches == len(initial):
            stop_reason = "complete_target_reached"
            break
        if not committed:
            if stop_reason == "round_or_budget_exhausted":
                stop_reason = "no_improving_macro_or_checkpoint_in_round"
            break

    working_replay = _replay(initial, working_moves)
    working_matches = _matches(working_replay, cube_types, target_sets)
    if not np.array_equal(working_replay, working_positions):
        raise RuntimeError("Final replay differs from the retained working checkpoint.")
    final_positions = _replay(initial, best_moves)
    final_matches = _matches(final_positions, cube_types, target_sets)
    if not np.array_equal(final_positions, best_positions):
        raise RuntimeError("Final replay differs from the retained global-best state.")
    if len(best_moves) > command_limit or len(working_moves) > command_limit:
        raise RuntimeError("A retained chromosome exceeds the official command limit.")
    fitness = float(udp.fitness(_chromosome(best_moves))[0])
    if not np.array_equal(np.asarray(udp.final_cube_positions, dtype=np.int64), final_positions):
        raise RuntimeError("Official UDP evaluation differs from independent final replay.")
    complete = final_matches == len(initial)
    output_root = args.output_root if args.output_root.is_absolute() else ROOT / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out_dir = output_root / f"precondition_unlock_{args.problem}_seed_{args.seed}_{stamp}"
    out_dir.mkdir()
    result = {
        "algorithm": "precondition-guided cooperative macro beam search",
        "scenario": args.problem,
        "seed": args.seed,
        "cube_count": len(initial),
        "official_command_limit": command_limit,
        "baseline": {"source_result": str(source_path.resolve()), "correct_cubes": _matches(baseline_positions, cube_types, target_sets),
                     "commands": len(_moves_from_chromosome(source_best["chromosome"], command_limit))},
        "parameters": {"max_proposals": args.max_proposals, "time_limit_seconds": args.time_limit_seconds,
                       "beam_width": args.beam_width, "max_depth": args.max_depth,
                       "tasks_per_round": args.tasks_per_round, "max_rounds": args.max_rounds,
                       "active_radius": args.active_radius, "active_limit": args.active_limit,
                       "macro_helper_limit": args.macro_helper_limit},
        "search": {**stats, "stop_reason": stop_reason, "elapsed_seconds": perf_counter() - started,
                   "attempts": attempts,
                   "working_checkpoint": {"correct_cubes": working_matches,
                                          "commands": len(working_moves),
                                          "chromosome": _chromosome(working_moves).tolist(),
                                          "final_positions": working_replay.tolist(),
                                          "pending_helper_moves": [list(pair) for pair in pending_helper_moves],
                                          "replay_status": "PASS"}},
        "best_verified_official_result": {
            "correct_cubes": final_matches, "incorrect_cubes": len(initial) - final_matches,
            "match_percent": 100.0 * final_matches / len(initial),
            "all_positions_and_types_match_target": complete, "commands": len(best_moves),
            "fitness": fitness, "chromosome": _chromosome(best_moves).tolist(),
            "final_positions": final_positions.tolist(), "replay_status": "PASS",
        },
        "verification": {"all_commands_accepted": True, "full_replay_from_initial": "PASS",
                          "udp_positions_match_replay": True, "official_fitness": fitness,
                          "command_limit_respected": True},
    }
    result_path = out_dir / f"{args.problem.lower()}_seed_{args.seed}_result.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{args.problem}: {final_matches}/{len(initial)}, commands={len(best_moves)}, "
          f"fitness={fitness:.12f}, complete={complete}, replay=PASS, result={result_path}", flush=True)
    return out_dir


def main(argv: list[str] | None = None) -> int:
    _run(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
