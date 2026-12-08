"""Global multi-cut beam search for ESA Programmable Cubes.

Unlike the fixed-focus articulation bridge planner, each beam state considers
several unresolved articulation cubes at once. Candidate helper actions are the
union of their cut neighborhoods. The ranking rewards placement gains, opening
multiple cuts, reducing the remaining cut debt, and lowering same-type global
assignment distance. This lets a legal helper move serve several blocked cubes
or prepare a second helper before any single target becomes immediately
reachable.

Every simulated action is checked by ESA's original simulator. Resumable
frontiers are checksummed, saved atomically, and replay-validated on load.
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime, timezone
import gzip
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

import articulation_bridge_planner as bridge  # noqa: E402
import occupied_target_chain_planner as base  # noqa: E402
import precondition_unlock_planner as unlock  # noqa: E402
from programmable_cubes_UDP import ProgrammableCubes, programmable_cubes_UDP  # noqa: E402


@dataclass
class GlobalNode:
    state: Any
    relative_moves: tuple[tuple[int, int], ...]
    matches: int
    opened_cuts: int
    cut_debt: int
    assignment_cost: int
    dependency_cost: float
    assignment_lower_bound: int
    target_progress: bool
    state_hash: str


@dataclass
class FrontierCandidate:
    """Cheaply scored legal successor before expensive global diagnostics."""
    state: Any
    relative_moves: tuple[tuple[int, int], ...]
    matches: int
    assignment_lower_bound: int
    target_progress: bool
    state_hash: str


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search helper actions across multiple articulation cuts.")
    parser.add_argument("--problem", choices=("JWST", "Enterprise"), required=True)
    parser.add_argument("--seed", type=int, default=52123)
    parser.add_argument("--start-result", type=Path, required=True)
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--extend-proposals", type=int, default=0)
    parser.add_argument("--extend-time-seconds", type=float, default=0.0)
    parser.add_argument("--resume-time-cap-seconds", type=float, default=None,
                        help="Cap wall time for this resumed segment, without discarding saved remaining time.")
    parser.add_argument("--max-proposals", type=int, default=1800)
    parser.add_argument("--time-limit-seconds", type=float, default=75.0)
    parser.add_argument("--beam-width", type=int, default=12)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--focus-count", type=int, default=12)
    parser.add_argument("--focus-radius", type=int, default=7)
    parser.add_argument("--helpers-per-focus", type=int, default=32)
    parser.add_argument("--global-helper-limit", type=int, default=96)
    parser.add_argument("--route-node-limit", type=int, default=150)
    parser.add_argument("--route-proposal-limit", type=int, default=40)
    parser.add_argument("--pivot-focus-limit", type=int, default=4)
    parser.add_argument("--pivot-beam-width", type=int, default=5)
    parser.add_argument("--pivot-depth", type=int, default=3)
    parser.add_argument("--pivot-proposal-limit", type=int, default=220)
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "multi_cut_beam_planner")
    args = parser.parse_args(argv)
    positive = (args.max_proposals, args.beam_width, args.depth, args.focus_count,
                args.helpers_per_focus, args.global_helper_limit,
                    args.route_node_limit, args.route_proposal_limit,
                    args.pivot_focus_limit, args.pivot_beam_width,
                    args.pivot_depth, args.pivot_proposal_limit)
    if min(positive) < 1 or args.time_limit_seconds <= 0 or args.focus_radius < 1:
        parser.error("search sizes and time must be positive")
    if (args.extend_proposals < 0 or args.extend_time_seconds < 0
            or (args.resume_time_cap_seconds is not None
                and args.resume_time_cap_seconds <= 0)):
        parser.error("budget extensions cannot be negative")
    if (args.extend_proposals or args.extend_time_seconds) and args.resume_checkpoint is None:
        parser.error("budget extensions require --resume-checkpoint")
    return args


def profile_all(state: Any, focus_ids: list[int], cube_types: np.ndarray,
                target_sets: list[set[tuple[int, int, int]]]) -> tuple[int, int]:
    """Return (number now movable, total articulation cut debt) for active foci."""
    opened = 0
    debt = 0
    positions = state[0]
    for cube_id in focus_ids:
        cube_type = int(cube_types[cube_id])
        if tuple(map(int, positions[cube_id])) in target_sets[cube_type]:
            continue
        components, gap, _near = bridge.bridge_profile(state, cube_id)
        if components == 1:
            opened += 1
        else:
            # Twenty points per disconnected component dominates one unit of
            # boundary gap, but the gap distinguishes same-sized cuts.
            debt += 20 * (components - 1) + min(20, gap)
    return opened, debt


def nearest_focus_assignments(positions: np.ndarray, cube_types: np.ndarray,
                              target_sets: list[set[tuple[int, int, int]]],
                              focus_ids: list[int]) -> dict[int, tuple[int, int, int]]:
    """Fast distinctness-free focus goals; exact global assignment scores rank finalists."""
    occupied_same_type: list[set[tuple[int, int, int]]] = [set() for _ in target_sets]
    for cube_id, point in enumerate(positions):
        cube_type = int(cube_types[cube_id])
        pos = tuple(map(int, point))
        if pos in target_sets[cube_type]:
            occupied_same_type[cube_type].add(pos)
    arrays = [np.asarray(sorted(goals - occupied_same_type[i]), dtype=np.int64)
              for i, goals in enumerate(target_sets)]
    result: dict[int, tuple[int, int, int]] = {}
    for focus in focus_ids:
        cube_type = int(cube_types[focus])
        goals = arrays[cube_type]
        if not len(goals):
            continue
        distances = np.abs(goals - positions[focus][None, :]).sum(axis=1)
        goal = goals[int(np.argmin(distances))]
        result[focus] = tuple(map(int, goal))
    return result


def make_node(state: Any, relative: tuple[tuple[int, int], ...], focus_ids: list[int],
              cube_types: np.ndarray, target_sets: list[set[tuple[int, int, int]]],
              focus_goal_map: dict[int, tuple[int, int, int]],
              assignment_cache: dict[str, int],
              dependency_cache: dict[str, float],
              assignment_lower_bound: int | None = None,
              target_progress: bool = False) -> GlobalNode:
    key = base.state_hash(state[0])
    opened, debt = profile_all(state, focus_ids, cube_types, target_sets)
    matches = base.exact_matches(state[0], cube_types, target_sets)
    if key not in assignment_cache:
        assignment_cache[key] = base.global_assignment_cost(state[0], cube_types, target_sets)
    if key not in dependency_cache:
        per_type: dict[int, list[float]] = {}
        for focus in focus_ids:
            cube_type = int(cube_types[focus])
            current = tuple(map(int, state[0][focus]))
            if current in target_sets[cube_type]:
                continue
            goal = focus_goal_map.get(focus)
            if goal is None:
                continue
            needs = unlock._pattern_needs(state[0], focus, goal, state[3])
            if not needs:
                value = 16.0 + float(np.abs(state[0][focus] - np.asarray(goal)).sum())
            else:
                goal_delta = tuple(int(v) for v in np.asarray(goal) - state[0][focus])
                exact = [need.cost for need in needs if need.displacement == goal_delta]
                # ESA pivot-pattern cost includes missing supports, occupied
                # sweep blockers, and precedence-intercepting patterns.
                # Prefer a direct target pivot when one exists; otherwise the
                # best legal distance-reducing pivot is the subgoal estimate.
                value = min(exact) if exact else min(float(need.cost) for need in needs)
            per_type.setdefault(cube_type, []).append(float(value))
        # A few hardest low-cost opportunities per type retain type diversity
        # while still exposing chains in high-population cube types.
        aggregate = 0.0
        for costs in per_type.values():
            aggregate += sum(sorted(costs)[:min(3, len(costs))])
        dependency_cache[key] = aggregate
    if assignment_lower_bound is None:
        assignment_lower_bound = nearest_target_lower_bound(state[0], cube_types, target_sets)
    return GlobalNode(state, relative, matches, opened, debt,
                      assignment_cache[key], dependency_cache[key],
                      int(assignment_lower_bound), bool(target_progress), key)


def nearest_target_lower_bound(positions: np.ndarray, cube_types: np.ndarray,
                               target_sets: list[set[tuple[int, int, int]]]) -> int:
    """Fast global assignment lower bound; exact Hungarian is reserved for beam finalists."""
    total = 0
    for cube_type, goals_set in enumerate(target_sets):
        cube_ids = np.flatnonzero(cube_types == cube_type)
        if not len(cube_ids) or not goals_set:
            continue
        goals = np.asarray(sorted(goals_set), dtype=np.int64)
        distances = np.abs(positions[cube_ids, None, :] - goals[None, :, :]).sum(axis=2)
        total += int(distances.min(axis=1).sum())
    return total


def lower_bound_after_move(parent: GlobalNode | FrontierCandidate, state: Any,
                           moved_cube: int, cube_types: np.ndarray,
                           target_sets: list[set[tuple[int, int, int]]]) -> int:
    cube_type = int(cube_types[moved_cube])
    goals = np.asarray(sorted(target_sets[cube_type]), dtype=np.int64)
    if not len(goals):
        return int(parent.assignment_lower_bound)
    old_distance = int(np.abs(parent.state[0][moved_cube][None, :] - goals).sum(axis=1).min())
    new_distance = int(np.abs(state[0][moved_cube][None, :] - goals).sum(axis=1).min())
    return int(parent.assignment_lower_bound - old_distance + new_distance)


def make_candidate(parent: GlobalNode | FrontierCandidate, state: Any,
                   relative: tuple[tuple[int, int], ...], moved_cube: int,
                   cube_types: np.ndarray,
                   target_sets: list[set[tuple[int, int, int]]],
                   target_progress: bool = False) -> FrontierCandidate:
    # One ESA pivot can move several cubes.  Update all changed rows rather
    # than assuming only the command's cube changed its target status.
    matches = int(parent.matches)
    changed = np.flatnonzero(np.any(parent.state[0] != state[0], axis=1))
    assignment_lb = int(parent.assignment_lower_bound)
    for cube_id in changed:
        cube_type = int(cube_types[cube_id])
        old_correct = tuple(map(int, parent.state[0][cube_id])) in target_sets[cube_type]
        new_correct = tuple(map(int, state[0][cube_id])) in target_sets[cube_type]
        matches += int(new_correct) - int(old_correct)
        goals = np.asarray(sorted(target_sets[cube_type]), dtype=np.int64)
        if len(goals):
            old_distance = int(np.abs(parent.state[0][cube_id][None, :] - goals).sum(axis=1).min())
            new_distance = int(np.abs(state[0][cube_id][None, :] - goals).sum(axis=1).min())
            assignment_lb += new_distance - old_distance
    return FrontierCandidate(state, relative, matches,
                             assignment_lb,
                             bool(target_progress), base.state_hash(state[0]))


def score_candidate_beam(candidates: list[FrontierCandidate], width: int,
                         rng: np.random.Generator, focus_ids: list[int],
                         cube_types: np.ndarray,
                         target_sets: list[set[tuple[int, int, int]]],
                         focus_goal_map: dict[int, tuple[int, int, int]],
                         assignment_cache: dict[str, int],
                         dependency_cache: dict[str, float]) -> list[GlobalNode]:
    """Apply exact Hungarian/pivot/cut scoring only to a diverse fast shortlist."""
    unique: dict[str, FrontierCandidate] = {}
    for candidate in candidates:
        current = unique.get(candidate.state_hash)
        if (current is None
                or (candidate.target_progress and not current.target_progress)
                or (candidate.target_progress == current.target_progress
                    and len(candidate.relative_moves) < len(current.relative_moves))):
            unique[candidate.state_hash] = candidate
    ordered = sorted(unique.values(), key=lambda item: (
        item.matches, int(item.target_progress), -item.assignment_lower_bound,
        -len(item.relative_moves), item.state_hash), reverse=True)
    shortlist: list[FrontierCandidate] = []
    buckets: Counter[tuple[int, int]] = Counter()
    limit = max(width * 3, 18)
    directed = sorted((item for item in ordered if item.target_progress),
                      key=lambda item: (item.matches, -item.assignment_lower_bound,
                                        -len(item.relative_moves), item.state_hash), reverse=True)
    selected_hashes: set[str] = set()
    for item in directed[:width]:
        shortlist.append(item)
        selected_hashes.add(item.state_hash)
        buckets[(item.matches, item.assignment_lower_bound // 5)] += 1
    for item in ordered:
        if item.state_hash in selected_hashes:
            continue
        bucket = (item.matches, item.assignment_lower_bound // 5)
        if buckets[bucket] >= 3:
            continue
        shortlist.append(item)
        selected_hashes.add(item.state_hash)
        buckets[bucket] += 1
        if len(shortlist) >= limit:
            break
    scored = [make_node(item.state, item.relative_moves, focus_ids, cube_types,
                        target_sets, focus_goal_map, assignment_cache, dependency_cache,
                        item.assignment_lower_bound, item.target_progress)
              for item in shortlist]
    return choose_beam(scored, width, rng)


def choose_beam(nodes: list[GlobalNode], width: int,
                rng: np.random.Generator) -> list[GlobalNode]:
    """Retain distinct states across different opened-cut and placement strata."""
    random_tie = {node.state_hash: float(rng.random()) for node in nodes}
    # Exact matches remain the primary objective. Among ties, rank the exact
    # ESA movement-precondition debt before geometric assignment cost and cut
    # counts. This discourages openings that do not make any target pivot easier.
    nodes.sort(key=lambda n: (n.matches, int(n.target_progress), -n.dependency_cost,
                              -n.assignment_cost, n.opened_cuts,
                              -n.cut_debt, -len(n.relative_moves),
                              random_tie[n.state_hash]), reverse=True)
    selected: list[GlobalNode] = []
    buckets: Counter[tuple[int, int, int]] = Counter()
    seen: set[str] = set()
    for node in nodes:
        if node.state_hash in seen:
            continue
        # Round debt into bands so near-equivalent cuts still retain alternatives.
        bucket = (node.matches, int(node.dependency_cost) // 10,
                  node.assignment_cost // 10,
                  node.opened_cuts, node.cut_debt // 10)
        if buckets[bucket] >= 2:
            continue
        selected.append(node)
        seen.add(node.state_hash)
        buckets[bucket] += 1
        if len(selected) == width:
            break
    return selected


def select_focus_ids(rows: list[dict[str, Any]], state: Any, count: int) -> list[int]:
    occupied = {tuple(map(int, p)) for p in state[0]}
    candidates = [r for r in rows if r["assigned_target"] is not None
                  and r["target_status"] in {"empty", "wrong_type"}
                  and (r["target_status"] == "wrong_type"
                       or tuple(map(int, r["assigned_target"])) not in occupied)
                  and (r["target_status"] == "wrong_type"
                       or r["connectivity_articulation"] or r["legal_moves"])]
    for row in candidates:
        row["empty_direct_bridge_cells"] = len(
            articulation_bridge_info(state, int(row["cube_id"]))[3])
    # Keep both hard cut cubes and already movable mismatches.  Earlier code
    # selected articulation cubes only, leaving many legal target routes out
    # of the focus task queue entirely.
    direct_by_type: dict[int, list[dict[str, Any]]] = {}
    cut_by_type: dict[int, list[dict[str, Any]]] = {}
    occupied_by_type: dict[int, list[dict[str, Any]]] = {}
    for row in candidates:
        cube_type = int(row["cube_type"])
        if row["target_status"] == "wrong_type":
            occupied_by_type.setdefault(cube_type, []).append(row)
        elif row["connectivity_articulation"]:
            cut_by_type.setdefault(cube_type, []).append(row)
        else:
            direct_by_type.setdefault(cube_type, []).append(row)
    for rows_for_type in occupied_by_type.values():
        rows_for_type.sort(key=lambda r: (int(r["assignment_manhattan"] or 0),
                                          -len(r["legal_moves"]),
                                          -int(r["components_without_cube"]),
                                          int(r["cube_id"])))
    for grouped in (direct_by_type, cut_by_type):
        for rows_for_type in grouped.values():
            if grouped is direct_by_type:
                rows_for_type.sort(key=lambda r: (int(r["assignment_manhattan"] or 0),
                                                   -len(r["legal_moves"]), int(r["cube_id"])))
            else:
                rows_for_type.sort(key=lambda r: (-int(r["empty_direct_bridge_cells"]),
                                                   int(r["components_without_cube"]),
                                                   int(r["boundary_gap"]),
                                                   int(r["assignment_manhattan"] or 0),
                                                   int(r["cube_id"])))
    selected: list[int] = []
    cube_types = sorted(set(direct_by_type).union(cut_by_type).union(occupied_by_type))
    # Seed the focus set with occupied wrong-type targets across cube types.
    for cube_type in cube_types:
        if occupied_by_type.get(cube_type):
            selected.append(int(occupied_by_type[cube_type].pop(0)["cube_id"]))
            if len(selected) == count:
                return selected
    while len(selected) < count:
        added = False
        for cube_type in cube_types:
            for grouped in (occupied_by_type, direct_by_type, cut_by_type):
                if grouped.get(cube_type):
                    selected.append(int(grouped[cube_type].pop(0)["cube_id"]))
                    added = True
                    if len(selected) == count:
                        break
            if len(selected) == count:
                break
        if not added:
            break
    return selected


def articulation_bridge_info(state: Any, focus: int
                              ) -> tuple[int, int, int, list[tuple[int, int, int]]]:
    """Return cut components, boundary gap, near-pair count, and bridge cells.

    The returned cells are geometric suggestions only.  They do not imply a
    legal move or a completed bridge; the ESA simulator checks every proposed
    helper action, and the connectivity profile is recomputed from its state.
    """
    components, labels = bridge.components_without(state[2], focus)
    if len(components) <= 1:
        return 1, 0, 0, []
    occupied = {tuple(map(int, point)) for point in state[0]}
    boundary = [int(value) for value in state[2][focus]
                if int(labels[int(value)]) >= 0]
    cells: set[tuple[int, int, int]] = set()
    gaps: list[int] = []
    near = 0
    for left_index, left in enumerate(boundary):
        for right in boundary[left_index + 1:]:
            if labels[left] == labels[right]:
                continue
            left_pos = state[0][left]
            right_pos = state[0][right]
            distance = int(np.abs(left_pos - right_pos).sum())
            gaps.append(distance)
            near += int(distance <= 3)
            if distance == 2:
                for axis in range(3):
                    for direction in (-1, 1):
                        cell = left_pos.copy()
                        cell[axis] += direction
                        if int(np.abs(cell - right_pos).sum()) != 1:
                            continue
                        key = tuple(map(int, cell))
                        if key not in occupied:
                            cells.add(key)
    return len(components), min(gaps, default=99), near, sorted(cells)


def candidate_helpers(state: Any, focus_ids: list[int], radius: int,
                      per_focus: int, global_limit: int,
                      cube_types: np.ndarray,
                      target_sets: list[set[tuple[int, int, int]]],
                      assigned_targets: dict[int, tuple[int, int, int]] | None = None) -> list[int]:
    """Rank helper cubes using exact ESA pivot-pattern dependency evidence.

    The previous neighborhood used only spatial proximity around each focus.
    Here missing occupied cells, blocked empty cells, and precedence helpers
    from ESA's actual pattern table are prioritized. Nearby cubes remain as a
    fallback to preserve alternate unlock paths.
    """
    priorities: dict[int, tuple[float, int]] = {}
    def add(cube_id: int, rank: float, focus: int) -> None:
        if cube_id == focus or not 0 <= cube_id < len(state[0]):
            return
        current = priorities.get(cube_id)
        value = (float(rank), int(focus))
        if current is None or value < current:
            priorities[cube_id] = value

    assigned = (nearest_focus_assignments(state[0], cube_types, target_sets, focus_ids)
                if assigned_targets is None else assigned_targets)
    for focus in focus_ids:
        focus_pos = state[0][focus]

        # A focus can be immovable because it is the only connection between
        # two parts of the structure.  In that case, a cube placed in an
        # alternate common-neighbour cell can create a second connection and
        # make the focus legally movable.  Rank cubes close to those *empty*
        # cells ahead of generic nearby helpers.  The candidate is still only
        # a hint: every action is checked by the official simulator below.
        _components, _gap, _near, bridge_cells = articulation_bridge_info(state, focus)
        if bridge_cells:
            # Prioritize a bounded number of source cubes near the best
            # candidate slots.  Connectivity filtering removes helpers that
            # cannot be relocated without disconnecting the ensemble;
            # apply_single_update_step remains authoritative.
            cell_array = np.asarray(bridge_cells, dtype=np.int64)
            distances = np.abs(state[0][:, None, :] - cell_array[None, :, :]).sum(axis=2)
            best_distance = distances.min(axis=1)
            # Keep this as a geometric shortlist.  The final shared filter
            # below performs connectivity checks only for shortlisted action
            # cubes; scanning every cube with a graph search here would be
            # needlessly expensive on JWST and Enterprise.
            bridge_sources = [cube for cube in range(len(state[0])) if cube != focus]
            bridge_sources.sort(key=lambda cube: (int(best_distance[cube]),
                                                   int(np.abs(state[0][cube] - focus_pos).sum()),
                                                   cube))
            for cube_id in bridge_sources[:max(8, min(per_focus, 20))]:
                add(cube_id, -40.0 + float(best_distance[cube_id]), focus)

        for cube_id in bridge.helper_candidates(state, focus, radius, per_focus):
            distance = int(np.abs(state[0][cube_id] - focus_pos).sum())
            add(cube_id, 40.0 + distance, focus)

        goal = assigned.get(focus)
        if goal is None:
            continue
        needs = unlock._pattern_needs(state[0], focus, goal, state[3])
        goal_array = np.asarray(goal, dtype=np.int64)
        exact_needs = [need for need in needs
                       if tuple(map(int, focus_pos + np.asarray(need.displacement, dtype=np.int64))) == goal]
        # If no single pivot reaches the target directly, use a few best
        # distance-reducing pivots so the planner can build a longer route.
        selected_needs = exact_needs if exact_needs else needs[:4]
        for need_index, need in enumerate(selected_needs):
            base_rank = float(need_index) * 4.0
            for blocker in need.blockers:
                add(int(blocker), base_rank, focus)
                # A blocked mover can itself require a helper; expose one
                # neighborhood layer around that cube for chain planning.
                for neighbor in state[2][int(blocker)]:
                    add(int(neighbor), base_rank + 8.0, focus)
            for helper in need.precedence_helpers:
                add(int(helper), base_rank + 1.0, focus)
                for neighbor in state[2][int(helper)]:
                    add(int(neighbor), base_rank + 9.0, focus)
            for support in need.missing_supports:
                cell = np.asarray(support, dtype=np.int64)
                distances = np.abs(state[0] - cell[None, :]).sum(axis=1)
                for candidate in np.argsort(distances)[:min(5, len(distances))]:
                    add(int(candidate), base_rank + 2.0 + float(distances[candidate]), focus)

    eligible = [cube_id for cube_id in priorities
                if all(cube_id != focus for focus in focus_ids)
                and base.connectivity_allows_removal(state[2], cube_id)]
    eligible.sort(key=lambda cube_id: (priorities[cube_id][0], priorities[cube_id][1], cube_id))
    return eligible[:global_limit]


def route_focus_full_state(start: Any, focus: int,
                           goals: set[tuple[int, int, int]],
                           budget: Any, node_limit: int, proposal_cap: int
                           ) -> tuple[tuple[int, ...] | None, Any | None, int]:
    """Bounded single-focus BFS keyed by the complete simulator configuration.

    A focus pivot may move several cubes, so the focus coordinate alone is not
    a valid visited-state key.  This route keeps the rest of the configuration
    in the state hash and still asks the official simulator to accept each
    proposed move.
    """
    if tuple(map(int, start[0][focus])) in goals:
        return tuple(), start, 0
    if not base.connectivity_allows_removal(start[2], focus):
        return None, None, 0
    queue = deque([(start, tuple())])
    seen = {base.state_hash(start[0])}
    expanded = 0
    start_proposals = budget.proposals
    while (queue and expanded < node_limit and budget.available()
           and budget.proposals - start_proposals < proposal_cap):
        state, path = queue.popleft()
        expanded += 1
        possible, connectivity_skips, geometry_skips = base.predicted_legal_moves(state, focus)
        budget.prefiltered_connectivity += connectivity_skips
        budget.prefiltered_geometry += geometry_skips
        for move_id in possible:
            if budget.proposals - start_proposals >= proposal_cap:
                break
            branch = base.restore(state)
            budget.context = "full_state_focus_route"
            if budget.apply(branch, focus, int(move_id)) != 1:
                continue
            current_path = path + (int(move_id),)
            position = tuple(map(int, branch.cube_position[focus]))
            if position in goals:
                return current_path, base.snapshot(branch), expanded
            key = base.state_hash(branch.cube_position)
            if key not in seen:
                seen.add(key)
                queue.append((base.snapshot(branch), current_path))
            if not budget.available():
                break
    return None, None, expanded


def route_cooperative_focus(start: Any, focus: int,
                            goal: tuple[int, int, int],
                            budget: Any, node_limit: int, proposal_cap: int,
                            max_depth: int, beam_width: int, helper_limit: int,
                            radius: int, cube_types: np.ndarray,
                            target_sets: list[set[tuple[int, int, int]]]
                            ) -> tuple[tuple[tuple[int, int], ...] | None, Any | None, int,
                                       list[tuple[tuple[tuple[int, int], ...], Any, int, bool]]]:
    """Search a bounded route that interleaves the focus cube and its helpers.

    The older route macro froze all helpers once the focus's cut opened.  This
    beam keeps complete simulator states and can move a helper again between
    focus pivots.  Every attempted action still passes through ESA's simulator.
    """
    goal_key = tuple(map(int, goal))
    if tuple(map(int, start[0][focus])) == goal_key:
        return tuple(), start, 0, []
    if (proposal_cap <= 0 or node_limit <= 0 or max_depth <= 0 or beam_width <= 0
            or not budget.available()):
        return None, None, 0, []

    start_matches = base.exact_matches(start[0], cube_types, target_sets)
    initial_occupants = np.flatnonzero(np.all(start[0] == np.asarray(goal_key), axis=1))
    start_goal_free = not any(int(value) != focus for value in initial_occupants)
    start_distance = int(np.abs(start[0][focus] - np.asarray(goal_key)).sum())
    start_components = bridge.bridge_profile(start, focus)[0]
    start_needs = unlock._pattern_needs(start[0], focus, goal_key, start[3])
    start_delta = tuple(int(v) for v in np.asarray(goal_key) - start[0][focus])
    start_exact = [need.cost for need in start_needs if need.displacement == start_delta]
    start_pattern_cost = (min(start_exact) if start_exact else
                          min((float(need.cost) for need in start_needs),
                              default=16.0 + start_distance))

    # Each entry contains (state, path, exact matches, goal distance,
    # precondition cost, articulation count, progress flag, goal-free flag).
    beam: list[tuple[Any, tuple[tuple[int, int], ...], int, int, float, int, bool, bool]] = [
        (start, tuple(), start_matches, start_distance, float(start_pattern_cost),
         start_components, False, start_goal_free)
    ]
    seen = {base.state_hash(start[0])}
    expanded = 0
    proposal_start = budget.proposals
    assigned = {focus: goal_key}

    def changed_match_count(parent_positions: np.ndarray, child_positions: np.ndarray,
                            parent_matches: int) -> int:
        changed = np.flatnonzero(np.any(parent_positions != child_positions, axis=1))
        value = int(parent_matches)
        for cube_id in changed:
            cube_type = int(cube_types[cube_id])
            old_correct = tuple(map(int, parent_positions[cube_id])) in target_sets[cube_type]
            new_correct = tuple(map(int, child_positions[cube_id])) in target_sets[cube_type]
            value += int(new_correct) - int(old_correct)
        return value

    for _depth in range(max_depth):
        candidates: dict[str, tuple[Any, tuple[tuple[int, int], ...], int,
                                    int, float, int, bool, bool]] = {}
        for state, path, matches, distance, pattern_cost, components, _progress, _goal_free in beam:
            if expanded >= node_limit or not budget.available() \
                    or budget.proposals - proposal_start >= proposal_cap:
                break
            expanded += 1
            occupants = np.flatnonzero(np.all(state[0] == np.asarray(goal_key), axis=1))
            blocker = next((int(value) for value in occupants if int(value) != focus), None)
            active_foci = [focus]
            assigned = {focus: goal_key}
            if blocker is not None:
                active_foci.append(blocker)
                blocker_goal = nearest_focus_assignments(
                    state[0], cube_types, target_sets, [blocker]).get(blocker)
                if blocker_goal is not None:
                    assigned[blocker] = blocker_goal
            helpers = candidate_helpers(
                state, active_foci, radius, max(helper_limit, 1),
                max(helper_limit * 3, helper_limit), cube_types, target_sets, assigned)
            actors = ([blocker] if blocker is not None else []) + [focus]
            actors.extend(cube for cube in helpers if cube not in actors) 
            actors = actors[:helper_limit + 1]
            for actor in actors:
                if not budget.available() or budget.proposals - proposal_start >= proposal_cap:
                    break
                possible, cskip, gskip = base.predicted_legal_moves(state, actor)
                budget.prefiltered_connectivity += cskip
                budget.prefiltered_geometry += gskip
                for move_id in possible:
                    if not budget.available() or budget.proposals - proposal_start >= proposal_cap:
                        break
                    branch = base.restore(state)
                    budget.context = "cooperative_focus_helper_route"
                    if budget.apply(branch, actor, int(move_id)) != 1:
                        continue
                    child = base.snapshot(branch)
                    child_positions = child[0]
                    child_path = path + ((int(actor), int(move_id)),)
                    if tuple(map(int, child_positions[focus])) == goal_key:
                        return child_path, child, expanded, []
                    key = base.state_hash(child_positions)
                    if key in seen:
                        continue
                    seen.add(key)
                    child_matches = changed_match_count(state[0], child_positions, matches)
                    child_distance = int(np.abs(
                        child_positions[focus] - np.asarray(goal_key)).sum())
                    needs = unlock._pattern_needs(child_positions, focus, goal_key, child[3])
                    delta = tuple(int(v) for v in np.asarray(goal_key) - child_positions[focus])
                    exact = [need.cost for need in needs if need.displacement == delta]
                    child_pattern = (min(exact) if exact else
                                     min((float(need.cost) for need in needs),
                                         default=16.0 + child_distance))
                    child_components = bridge.bridge_profile(child, focus)[0]
                    child_occupants = np.flatnonzero(
                        np.all(child_positions == np.asarray(goal_key), axis=1))
                    child_goal_free = not any(int(value) != focus for value in child_occupants)
                    progress = (child_matches > start_matches
                                or child_distance < start_distance
                                or child_pattern < start_pattern_cost
                                or child_components < start_components
                                or (child_goal_free and not start_goal_free))
                    candidates[key] = (
                        child, child_path, child_matches, child_distance,
                        float(child_pattern), child_components, progress, child_goal_free)

        if not candidates:
            break

        ordered = sorted(candidates.values(), key=lambda item: (
            int(item[7]), item[2], int(item[6]), -item[3], -item[4], -item[5],
            -len(item[1]), base.state_hash(item[0][0])), reverse=True)
        max_matches = max(item[2] for item in ordered)
        selected: list[tuple[Any, tuple[tuple[int, int], ...], int,
                              int, float, int, bool, bool]] = []
        selected_hashes: set[str] = set()
        # Keep a small number of globally better states first.
        main_quota = max(1, beam_width - max(1, beam_width // 3))
        for item in ordered:
            key = base.state_hash(item[0][0])
            if key in selected_hashes:
                continue
            selected.append(item)
            selected_hashes.add(key)
            if len(selected) >= main_quota:
                break
        # Reserve a few slots for a target-directed route that temporarily
        # sacrifices at most two exact placements to move a blocker.
        reserve = max(0, beam_width - len(selected))
        if reserve:
            displaced = [item for item in ordered
                         if item[2] < max_matches and item[2] >= start_matches - 2
                         and item[6]]
            displaced.sort(key=lambda item: (not item[7], item[3], item[4], -item[2],
                                              item[5], len(item[1])))
            for item in displaced:
                key = base.state_hash(item[0][0])
                if key in selected_hashes:
                    continue
                selected.append(item)
                selected_hashes.add(key)
                if len(selected) >= beam_width:
                    break
        # Fill remaining slots by global score while retaining exact-state diversity.
        if len(selected) < beam_width:
            for item in ordered:
                key = base.state_hash(item[0][0])
                if key in selected_hashes:
                    continue
                selected.append(item)
                selected_hashes.add(key)
                if len(selected) >= beam_width:
                    break
        beam = selected

    partial_candidates = sorted(beam, key=lambda item: (
        int(item[7]), int(item[6]), item[2], -item[3], -item[4], -item[5], -len(item[1])),
        reverse=True)
    partial_out = [(item[1], item[0], item[2], item[6])
                   for item in partial_candidates[:max(1, min(3, beam_width // 2 + 1))]
                   if item[1]]
    return None, None, expanded, partial_out


def serialize_global_node(node: GlobalNode, root_moves: list[tuple[int, int]],
                          moveset_hash: str) -> dict[str, Any]:
    return {"state": base.serialize_state(node.state, moveset_hash),
            "relative_moves": [list(move) for move in node.relative_moves],
            "full_path_from_initial": [list(move) for move in root_moves + list(node.relative_moves)],
            "depth": len(node.relative_moves), "matches": node.matches,
            "opened_cuts": node.opened_cuts, "cut_debt": node.cut_debt,
            "assignment_cost": node.assignment_cost,
            "dependency_cost": node.dependency_cost,
            "assignment_lower_bound": node.assignment_lower_bound,
            "target_progress": node.target_progress,
            "state_hash": node.state_hash}


def write_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    base.write_frontier_checkpoint(path, payload)


def read_checkpoint(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("format") != "multi-cut-global-frontier-v1":
        raise ValueError("Unsupported multi-cut checkpoint format.")
    digest = payload.get("payload_sha256")
    if not isinstance(digest, str) or digest != base._checkpoint_digest(payload):
        raise ValueError("Multi-cut checkpoint checksum is invalid.")
    return payload


def validate_checkpoint(payload: dict[str, Any], initial: np.ndarray,
                        input_hashes: dict[str, str], moveset_hash: str,
                        cube_types: np.ndarray,
                        target_sets: list[set[tuple[int, int, int]]],
                        command_limit: int) -> tuple[Any, list[GlobalNode], set[str]]:
    if payload.get("input_sha256") != input_hashes or payload.get("moveset_sha256") != moveset_hash:
        raise ValueError("Checkpoint simulator, moveset, or scenario data changed.")
    root_moves = [(int(a), int(b)) for a, b in payload["root_moves"]]
    if len(root_moves) > command_limit:
        raise ValueError("Checkpoint root exceeds the official command limit.")
    root_sim, _ = base.replay(initial, root_moves)
    root_state = base.snapshot(root_sim)
    base._compare_saved_state(root_state, payload["root_state"], "multi-cut root")
    focus_ids = [int(value) for value in payload["focus_ids"]]
    assigned = bridge.assignments_for_state(root_state[0], cube_types, target_sets)
    focus_goal_map = {focus: assigned[focus] for focus in focus_ids if focus in assigned}
    saved_goals = payload.get("focus_target_assignments")
    if saved_goals is not None:
        normalized = {int(cube): tuple(map(int, point)) for cube, point in saved_goals.items()}
        if normalized != focus_goal_map:
            raise ValueError("Checkpoint's assigned focus targets do not match its replayed root.")
    visited_values = payload.get("visited_state_hashes")
    if not isinstance(visited_values, list) or not all(isinstance(x, str) and len(x) == 64 for x in visited_values):
        raise ValueError("Checkpoint visited hashes are malformed.")
    visited = set(visited_values)
    if base.state_hash(root_state[0]) not in visited:
        raise ValueError("Checkpoint visited set omits the root state.")
    assignment_cache: dict[str, int] = {}
    dependency_cache: dict[str, float] = {}
    frontier: list[GlobalNode] = []
    for index, raw in enumerate(payload["frontier"]):
        relative = tuple((int(a), int(b)) for a, b in raw["relative_moves"])
        full = [(int(a), int(b)) for a, b in raw["full_path_from_initial"]]
        if full != root_moves + list(relative) or len(relative) != int(raw["depth"]):
            raise ValueError(f"Checkpoint node {index} path/depth is inconsistent.")
        replayed, _ = base.replay_from_state(root_state, list(relative))
        state = base.snapshot(replayed)
        base._compare_saved_state(state, raw["state"], f"multi-cut frontier {index}")
        if raw["state"].get("moveset_sha256") != moveset_hash:
            raise ValueError(f"Checkpoint node {index} has a different moveset fingerprint.")
        node = make_node(state, relative, focus_ids, cube_types, target_sets,
                         focus_goal_map, assignment_cache, dependency_cache,
                         None,
                         bool(raw.get("target_progress", False)))
        if ("assignment_lower_bound" in raw
                and node.assignment_lower_bound != int(raw["assignment_lower_bound"])):
            print(f"Checkpoint node {index}: recomputed stale assignment lower bound "
                  f"{raw['assignment_lower_bound']} -> {node.assignment_lower_bound}",
                  flush=True)
        if (node.state_hash != raw["state_hash"] or node.matches != int(raw["matches"])
                or node.opened_cuts != int(raw["opened_cuts"])
                or node.cut_debt != int(raw["cut_debt"])
                or node.assignment_cost != int(raw["assignment_cost"])
                or (int(payload.get("scoring_version", 1)) >= 3
                    and "dependency_cost" in raw and not np.isclose(
                    node.dependency_cost, float(raw["dependency_cost"]), atol=1e-9, rtol=0.0))
                or ("target_progress" in raw and node.target_progress
                    != bool(raw["target_progress"]))):
            raise ValueError(f"Checkpoint node {index} score does not match replay.")
        if node.state_hash not in visited:
            raise ValueError(f"Checkpoint node {index} is missing from visited hashes.")
        frontier.append(node)
    if not frontier:
        raise ValueError("Incomplete multi-cut checkpoint has no frontier.")
    return root_state, frontier, visited


def run(args: argparse.Namespace) -> Path:
    started = perf_counter()
    project_cwd = Path.cwd()
    os.chdir(ESA_DIR)
    udp = programmable_cubes_UDP(args.problem)
    data_dir = Path(udp.setup["path"])
    initial = np.asarray(np.load(data_dir / "Initial_Config.npy"), dtype=np.int64)
    cube_types = np.asarray(np.load(data_dir / "Initial_Cube_Types.npy"), dtype=np.int64)
    targets = np.asarray(np.load(data_dir / "Target_Config.npy"), dtype=np.int64)
    target_types = np.asarray(np.load(data_dir / "Target_Cube_Types.npy"), dtype=np.int64)
    command_limit = int(udp.setup["max_cmds"])
    target_sets = base.make_target_sets(targets, target_types,
                                        int(max(cube_types.max(), target_types.max())) + 1)
    input_hashes = base.scenario_input_hashes(data_dir, ESA_DIR)
    initial_sim = ProgrammableCubes(initial.copy())
    moveset_hash = base.moveset_fingerprint(initial_sim.moveset)

    source_path = args.start_result.expanduser()
    if not source_path.is_absolute():
        source_path = project_cwd / source_path
    source_path = source_path.resolve()
    source_json = json.loads(source_path.read_text(encoding="utf-8"))
    if str(source_json.get("scenario", "")).lower() != args.problem.lower():
        raise ValueError("Start result belongs to another scenario.")
    source_best = source_json.get("best_verified_official_result", source_json.get("best", source_json))
    source_moves = base.parse_chromosome(source_best["chromosome"], command_limit)
    source_sim, _ = base.replay(initial, source_moves)
    if not np.array_equal(source_sim.cube_position, np.asarray(source_best["final_positions"], dtype=np.int64)):
        raise ValueError("Start result failed independent replay.")
    source_score = base.exact_matches(source_sim.cube_position, cube_types, target_sets)
    source_fit = float(udp.fitness(base.make_chromosome(source_moves))[0])
    if not np.array_equal(udp.final_cube_positions, source_sim.cube_position):
        raise ValueError("Warm-start official UDP state differs from replay.")

    resume = None
    if args.resume_checkpoint is not None:
        cp_path = args.resume_checkpoint.expanduser()
        if not cp_path.is_absolute():
            cp_path = project_cwd / cp_path
        resume = read_checkpoint(cp_path.resolve())
        if (resume.get("scenario") != args.problem or int(resume.get("seed", -1)) != args.seed
                or Path(resume["source_result"]).resolve() != source_path
                or base.hash_file(source_path) != resume.get("source_result_sha256")
                or int(resume.get("official_command_limit", -1)) != command_limit):
            raise ValueError("Checkpoint scenario, seed, source, or command limit does not match.")
        expected = {"beam_width": args.beam_width,
                    "focus_count": args.focus_count, "focus_radius": args.focus_radius,
                    "helpers_per_focus": args.helpers_per_focus,
                    "global_helper_limit": args.global_helper_limit,
                    "route_node_limit": args.route_node_limit,
                    "route_proposal_limit": args.route_proposal_limit,
                    "pivot_focus_limit": args.pivot_focus_limit,
                    "pivot_beam_width": args.pivot_beam_width,
                    "pivot_depth": args.pivot_depth,
                    "pivot_proposal_limit": args.pivot_proposal_limit}
        saved_parameters = dict(resume.get("parameters", {}))
        saved_depth_limit = int(saved_parameters.pop("depth", -1))
        expandable_parameters = {name: int(saved_parameters.pop(name, -1)) for name in
                                 ("focus_count", "pivot_depth", "pivot_proposal_limit", "route_node_limit",
                                  "route_proposal_limit", "pivot_focus_limit", "pivot_beam_width")}
        for name in expandable_parameters:
            expected.pop(name)
        requested_parameters = {"focus_count": args.focus_count,
                                "pivot_depth": args.pivot_depth,
                                "pivot_proposal_limit": args.pivot_proposal_limit,
                                "route_node_limit": args.route_node_limit,
                                "route_proposal_limit": args.route_proposal_limit,
                                "pivot_focus_limit": args.pivot_focus_limit,
                                "pivot_beam_width": args.pivot_beam_width}
        if (saved_parameters != expected
                or any(requested_parameters[name] < saved
                       for name, saved in expandable_parameters.items())
                or args.depth < int(resume.get("depth", 0))):
            raise ValueError("Resume parameters differ from the saved multi-cut frontier.")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output_root = args.output_root if args.output_root.is_absolute() else project_cwd / args.output_root
    out_dir = output_root / f"multi_cut_{args.problem}_seed_{args.seed}_{stamp}"
    checkpoint_dir = out_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed)
    fitness_calls = 1
    proposals = accepted = rejected = connectivity_skips = geometry_skips = 0
    route_attempt_count = route_success_count = 0
    attempted_routes: set[str] = set()
    elapsed_before = 0.0
    attempts: list[dict[str, Any]] = []
    focus_ids: list[int]
    focus_goal_map: dict[int, tuple[int, int, int]]
    root_moves: list[tuple[int, int]]
    root_state: Any
    frontier: list[GlobalNode]
    visited: set[str]
    depth = 0
    best_moves = list(source_moves)
    best_positions = source_sim.cube_position.copy()
    best_matches = source_score
    best_fitness = source_fit
    best_witness: dict[str, Any] = {}

    if resume is None:
        root_moves = list(source_moves)
        root_state = base.snapshot(source_sim)
        focus_rows = bridge.diagnostics(root_state[0], cube_types, target_sets, root_state)
        focus_ids = select_focus_ids(focus_rows, root_state, args.focus_count)
        assigned = bridge.assignments_for_state(root_state[0], cube_types, target_sets)
        focus_goal_map = {focus: assigned[focus] for focus in focus_ids if focus in assigned}
        assignment_cache: dict[str, int] = {}
        dependency_cache: dict[str, float] = {}
        root_node = make_node(root_state, tuple(), focus_ids, cube_types, target_sets,
                              focus_goal_map, assignment_cache, dependency_cache)
        frontier = [root_node]
        visited = {root_node.state_hash}
    else:
        expected = {"beam_width": args.beam_width,
                    "focus_count": args.focus_count, "focus_radius": args.focus_radius,
                    "helpers_per_focus": args.helpers_per_focus,
                    "global_helper_limit": args.global_helper_limit,
                    "route_node_limit": args.route_node_limit,
                    "route_proposal_limit": args.route_proposal_limit,
                    "pivot_focus_limit": args.pivot_focus_limit,
                    "pivot_beam_width": args.pivot_beam_width,
                    "pivot_depth": args.pivot_depth,
                    "pivot_proposal_limit": args.pivot_proposal_limit}
        saved_parameters = dict(resume.get("parameters", {}))
        saved_parameters.pop("depth", None)
        expandable_parameters = {name: int(saved_parameters.pop(name, -1)) for name in
                                 ("focus_count", "pivot_depth", "pivot_proposal_limit", "route_node_limit",
                                  "route_proposal_limit", "pivot_focus_limit", "pivot_beam_width")}
        for name in expandable_parameters:
            expected.pop(name)
        requested_parameters = {"focus_count": args.focus_count,
                                "pivot_depth": args.pivot_depth,
                                "pivot_proposal_limit": args.pivot_proposal_limit,
                                "route_node_limit": args.route_node_limit,
                                "route_proposal_limit": args.route_proposal_limit,
                                "pivot_focus_limit": args.pivot_focus_limit,
                                "pivot_beam_width": args.pivot_beam_width}
        if (saved_parameters != expected
                or any(requested_parameters[name] < saved
                       for name, saved in expandable_parameters.items())
                or args.depth < int(resume.get("depth", 0))):
            raise ValueError("Resume parameters differ from the saved multi-cut frontier.")
        best = resume["global_best"]
        best_moves = [(int(a), int(b)) for a, b in best["moves"]]
        best_sim, _ = base.replay(initial, best_moves)
        best_positions = best_sim.cube_position.copy()
        best_matches = base.exact_matches(best_positions, cube_types, target_sets)
        if best_matches != int(best["matches"]) or not np.array_equal(best_positions, np.asarray(best["positions"])):
            raise ValueError("Checkpoint global best differs from independent replay.")
        best_fitness = float(udp.fitness(base.make_chromosome(best_moves))[0])
        # The source result and global-best checkpoint are both reevaluated
        # with UDP on resume, so count both calls in the cumulative total.
        fitness_calls = int(resume.get("fitness_calls", 1)) + 2
        if not np.array_equal(udp.final_cube_positions, best_positions):
            raise ValueError("Checkpoint global best differs from official UDP state.")
        if not np.isclose(best_fitness, float(best["fitness"]), atol=1e-12, rtol=0.0):
            raise ValueError("Checkpoint global-best fitness changed.")
        root_moves = [(int(a), int(b)) for a, b in resume["root_moves"]]
        root_state, frontier, visited = validate_checkpoint(
            resume, initial, input_hashes, moveset_hash, cube_types, target_sets, command_limit)
        focus_ids = [int(v) for v in resume["focus_ids"]]
        assigned = bridge.assignments_for_state(root_state[0], cube_types, target_sets)
        focus_goal_map = {focus: assigned[focus] for focus in focus_ids if focus in assigned}
        depth = int(resume["depth"])
        rng.bit_generator.state = resume["rng_state"]
        proposals = int(resume["budget"]["proposals"])
        accepted = int(resume["budget"]["accepted"])
        rejected = int(resume["budget"]["rejected"])
        connectivity_skips = int(resume["budget"]["connectivity_skips"])
        geometry_skips = int(resume["budget"]["geometry_skips"])
        elapsed_before = float(resume.get("cumulative_elapsed_seconds", 0.0))
        attempts = list(resume.get("attempts", []))
        best_witness = dict(resume.get("best_witness", {}))
        attempted_routes = set(str(value) for value in resume.get("attempted_routes", []))
        route_attempt_count = int(resume.get("route_attempt_count", 0))
        route_success_count = int(resume.get("route_success_count", 0))
        print(f"{args.problem}: validated multi-cut frontier depth={depth}, "
              f"nodes={len(frontier)}, foci={len(focus_ids)}, visited={len(visited)}", flush=True)
        if root_moves != best_moves:
            # The validated frontier was produced before the stored global best.
            # Preserve its checkpoint on disk, but continue from the newer
            # independently verified arrangement instead of searching around
            # a stale root configuration.
            root_moves = list(best_moves)
            best_sim, _ = base.replay(initial, root_moves)
            root_state = base.snapshot(best_sim)
            focus_rows = bridge.diagnostics(root_state[0], cube_types, target_sets, root_state)
            focus_ids = select_focus_ids(focus_rows, root_state, args.focus_count)
            assigned = bridge.assignments_for_state(root_state[0], cube_types, target_sets)
            focus_goal_map = {focus: assigned[focus] for focus in focus_ids if focus in assigned}
            assignment_cache = {}
            dependency_cache = {}
            root_node = make_node(root_state, tuple(), focus_ids, cube_types,
                                  target_sets, focus_goal_map, assignment_cache, dependency_cache)
            frontier = [root_node]
            visited = {root_node.state_hash}
            depth = 0
            print(f"{args.problem}: rebased validated search root to global best "
                  f"{best_matches}/{len(initial)} ({len(root_moves)} commands); "
                  f"previous frontier remains preserved", flush=True)
        else:
            # Refresh focus tasks under the current policy.  Re-score the
            # already replay-validated frontier rather than discarding its
            # paths when task selection expands to directly movable cubes.
            refreshed_rows = bridge.diagnostics(root_state[0], cube_types,
                                                target_sets, root_state)
            refreshed_focus_ids = select_focus_ids(refreshed_rows, root_state,
                                                   args.focus_count)
            if refreshed_focus_ids != focus_ids:
                focus_ids = refreshed_focus_ids
                assigned = bridge.assignments_for_state(root_state[0], cube_types,
                                                        target_sets)
                focus_goal_map = {focus: assigned[focus] for focus in focus_ids
                                  if focus in assigned}
                assignment_cache = {}
                dependency_cache = {}
                frontier = [make_node(node.state, node.relative_moves, focus_ids,
                                      cube_types, target_sets, focus_goal_map,
                                      assignment_cache, dependency_cache,
                                      node.assignment_lower_bound,
                                      node.target_progress)
                            for node in frontier]
                print(f"{args.problem}: refreshed focus set and re-scored "
                      f"{len(frontier)} saved frontier nodes without dropping paths",
                      flush=True)

    total_limit = args.max_proposals if resume is None else proposals + int(resume["budget"]["remaining_proposals"]) + args.extend_proposals
    seconds_left = args.time_limit_seconds if resume is None else float(resume["budget"]["remaining_time_seconds"]) + args.extend_time_seconds
    if resume is not None and args.resume_time_cap_seconds is not None:
        seconds_left = min(seconds_left, args.resume_time_cap_seconds)
    budget = base.Budget(total_limit, perf_counter() + seconds_left, proposals, accepted,
                         rejected, connectivity_skips, geometry_skips)
    assignment_cache: dict[str, int] = locals().get("assignment_cache", {})
    dependency_cache: dict[str, float] = locals().get("dependency_cache", {})
    checkpoint_n = 0
    result_n = 0

    def save_frontier(reason: str) -> Path:
        nonlocal checkpoint_n
        checkpoint_n += 1
        payload = {"format": "multi-cut-global-frontier-v1", "scoring_version": 3,
                   "scenario": args.problem,
                   "algorithm": "global multi-cut beam with interleaved cooperative target routing",
                   "seed": args.seed, "saved_at_utc": datetime.now(timezone.utc).isoformat(),
                   "source_result": str(source_path), "source_result_sha256": base.hash_file(source_path),
                   "input_sha256": input_hashes, "moveset_sha256": moveset_hash,
                   "official_command_limit": command_limit,
                   "parameters": {"beam_width": args.beam_width, "depth": args.depth,
                                  "focus_count": args.focus_count, "focus_radius": args.focus_radius,
                                  "helpers_per_focus": args.helpers_per_focus,
                                  "global_helper_limit": args.global_helper_limit,
                                  "route_node_limit": args.route_node_limit,
                                  "route_proposal_limit": args.route_proposal_limit,
                                  "pivot_focus_limit": args.pivot_focus_limit,
                                  "pivot_beam_width": args.pivot_beam_width,
                                  "pivot_depth": args.pivot_depth,
                                  "pivot_proposal_limit": args.pivot_proposal_limit},
                   "root_moves": [list(move) for move in root_moves],
                   "root_state": base.serialize_state(root_state, moveset_hash),
                   "focus_ids": focus_ids, "depth": depth,
                   "focus_target_assignments": {str(cube): list(goal)
                                                for cube, goal in focus_goal_map.items()},
                   "frontier": [serialize_global_node(n, root_moves, moveset_hash) for n in frontier],
                   "visited_state_hashes": sorted(visited), "rng_state": rng.bit_generator.state,
                   "budget": {"proposal_limit": total_limit, "proposals": budget.proposals,
                              "accepted": budget.accepted, "rejected": budget.rejected,
                              "connectivity_skips": budget.prefiltered_connectivity,
                              "geometry_skips": budget.prefiltered_geometry,
                              "remaining_proposals": max(0, total_limit-budget.proposals),
                              "remaining_time_seconds": max(0.0,budget.deadline-perf_counter())},
                   "global_best": {"moves": [list(move) for move in best_moves],
                                   "positions": best_positions.tolist(), "matches": best_matches,
                                   "fitness": best_fitness},
                   "attempted_routes": sorted(attempted_routes),
                   "route_attempt_count": route_attempt_count,
                   "route_success_count": route_success_count,
                   "fitness_calls": fitness_calls, "attempts": attempts,
                   "best_witness": best_witness,
                   "cumulative_elapsed_seconds": elapsed_before+perf_counter()-started,
                   "reason": reason}
        path = checkpoint_dir / f"frontier_{checkpoint_n:05d}_depth_{depth:03d}.json.gz"
        write_checkpoint(path, payload)
        print(f"{args.problem}: saved multi-cut checkpoint depth={depth} nodes={len(frontier)} "
              f"proposals={budget.proposals}/{total_limit} path={path}", flush=True)
        return path

    def save_best(reason: str) -> Path:
        nonlocal result_n
        result_n += 1
        sim, _ = base.replay(initial, best_moves)
        if not np.array_equal(sim.cube_position, best_positions):
            raise RuntimeError("Best path replay differs from its saved state.")
        fit = float(udp.fitness(base.make_chromosome(best_moves))[0])
        nonlocal fitness_calls
        fitness_calls += 1
        if not np.array_equal(udp.final_cube_positions, sim.cube_position):
            raise RuntimeError("Official UDP state differs from best-path replay.")
        all_match = base.complete_match(sim.cube_position, cube_types, targets, target_types)
        mis = bridge.diagnostics(sim.cube_position, cube_types, target_sets, base.snapshot(sim))
        payload = {"algorithm": "global multi-cut beam with interleaved cooperative target routing",
                   "scenario": args.problem, "seed": args.seed, "cube_count": len(initial),
                   "official_command_limit": command_limit, "source_result": str(source_path),
                   "source_correct_cubes": source_score,
                   "parameters": {"max_proposals": args.max_proposals,
                                  "time_limit_seconds": args.time_limit_seconds,
                                  "resume_time_cap_seconds": args.resume_time_cap_seconds,
                                  "beam_width": args.beam_width, "depth": args.depth,
                                  "focus_count": args.focus_count, "focus_radius": args.focus_radius,
                                  "helpers_per_focus": args.helpers_per_focus,
                                  "global_helper_limit": args.global_helper_limit,
                                  "route_node_limit": args.route_node_limit,
                                  "route_proposal_limit": args.route_proposal_limit,
                                  "pivot_focus_limit": args.pivot_focus_limit,
                                  "pivot_beam_width": args.pivot_beam_width,
                                  "pivot_depth": args.pivot_depth,
                                  "pivot_proposal_limit": args.pivot_proposal_limit},
                   "search": {"stop_reason": reason, "proposals": budget.proposals,
                              "accepted_proposals": budget.accepted,
                              "rejected_proposals": budget.rejected,
                              "connectivity_prefiltered_moves": budget.prefiltered_connectivity,
                              "pivot_pattern_prefiltered_moves": budget.prefiltered_geometry,
                              "route_attempts": route_attempt_count,
                              "successful_route_attempts": route_success_count,
                              "fitness_calls": fitness_calls,
                              "elapsed_seconds": elapsed_before+perf_counter()-started,
                              "attempts": attempts, "best_macro_witness": best_witness},
                   "remaining_misplacements_by_assignment": bridge.target_assignment_rows(mis),
                   "best_verified_official_result": {
                       "correct_cubes": best_matches, "incorrect_cubes": len(initial)-best_matches,
                       "match_percent": 100.0*best_matches/len(initial),
                       "all_positions_and_types_match_target": all_match,
                       "commands": len(best_moves), "fitness": fit,
                       "chromosome": base.make_chromosome(best_moves).tolist(),
                       "final_positions": sim.cube_position.tolist(),
                       "replay_status": "PASS", "udp_position_match": True},
                   "complete": all_match}
        file_stamp = datetime.now(timezone.utc).strftime("%H%M%S_%fZ")
        path = out_dir / f"{args.problem.lower()}_{best_matches}_verified_{result_n:03d}_{file_stamp}.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved verified result: {path}", flush=True)
        return path

    def rebase_after_verified_improvement() -> None:
        """Start the next beam from the latest independently verified best."""
        nonlocal root_moves, root_state, focus_ids, focus_goal_map, depth, frontier, visited
        nonlocal assignment_cache, attempted_routes
        nonlocal dependency_cache
        nonlocal route_attempt_count, route_success_count
        sim, _ = base.replay(initial, best_moves)
        if not np.array_equal(sim.cube_position, best_positions):
            raise RuntimeError("Cannot rebase: best result failed replay.")
        root_moves = list(best_moves)
        root_state = base.snapshot(sim)
        rows = bridge.diagnostics(root_state[0], cube_types, target_sets, root_state)
        focus_ids = select_focus_ids(rows, root_state, args.focus_count)
        assigned = bridge.assignments_for_state(root_state[0], cube_types, target_sets)
        focus_goal_map = {focus: assigned[focus] for focus in focus_ids if focus in assigned}
        assignment_cache = {}
        dependency_cache = {}
        node = make_node(root_state, tuple(), focus_ids, cube_types,
                         target_sets, focus_goal_map, assignment_cache, dependency_cache)
        frontier = [node]
        visited = {node.state_hash}
        depth = 0
        attempted_routes = set()
        route_attempt_count = 0
        route_success_count = 0
        print(f"{args.problem}: rebased beam at verified {best_matches}/{len(initial)} "
              f"with {len(root_moves)} commands and {len(focus_ids)} new articulation foci",
              flush=True)

    def promote_frontier_candidate(node: FrontierCandidate | GlobalNode,
                                   reason: str) -> bool:
        """Promote a frontier gain only after full replay and official UDP evaluation."""
        nonlocal best_moves, best_positions, best_matches, best_fitness
        nonlocal best_witness, fitness_calls
        if int(node.matches) <= best_matches:
            return False
        candidate = root_moves + list(node.relative_moves)
        if len(candidate) > command_limit:
            return False
        replayed, _ = base.replay(initial, candidate)
        if not np.array_equal(replayed.cube_position, node.state[0]):
            raise RuntimeError("Frontier candidate differs from independent replay.")
        actual_matches = base.exact_matches(replayed.cube_position, cube_types, target_sets)
        if actual_matches <= best_matches:
            return False
        fit = float(udp.fitness(base.make_chromosome(candidate))[0])
        fitness_calls += 1
        if not np.array_equal(udp.final_cube_positions, replayed.cube_position):
            raise RuntimeError("Official UDP state differs from frontier candidate replay.")
        best_moves = candidate
        best_positions = replayed.cube_position.copy()
        best_matches = actual_matches
        best_fitness = fit
        best_witness = {"kind": "replayed_frontier_improvement",
                        "frontier_reason": reason,
                        "relative_moves": [list(move) for move in node.relative_moves]}
        attempts.append({"status": "verified_frontier_improvement",
                         "matches": actual_matches,
                         "commands": len(candidate),
                         "reason": reason})
        print(f"{args.problem}: replay-verified frontier improved to "
              f"{actual_matches}/{len(initial)}; commands={len(candidate)}; "
              f"proposals={budget.proposals}", flush=True)
        save_best("verified_frontier_improvement")
        return True

    def try_route(node: GlobalNode) -> bool:
        nonlocal best_moves, best_positions, best_matches, best_fitness, best_witness
        nonlocal fitness_calls, route_attempt_count, route_success_count
        profiles = [(focus, bridge.bridge_profile(node.state, focus)) for focus in focus_ids]
        open_foci = [focus for focus, prof in profiles
                     if prof[0] == 1 and tuple(map(int, node.state[0][focus]))
                     not in target_sets[int(cube_types[focus])]]
        if not open_foci:
            return False
        for focus in open_foci:
            route_key = f"{node.state_hash}:{focus}"
            if route_key in attempted_routes:
                continue
            attempted_routes.add(route_key)
            route_attempt_count += 1
            occupied = {tuple(map(int, p)) for p in node.state[0]}
            goals = target_sets[int(cube_types[focus])] - occupied
            if not goals:
                attempts.append({"status": "route_skipped_no_empty_goal", "focus_cube": focus,
                                 "state_hash": node.state_hash})
                continue
            budget.context = "multi_cut_route"
            route, routed_state, _expanded = base.route_one_cube(
                node.state, focus, goals, budget, args.route_node_limit,
                args.route_proposal_limit)
            if route is None or routed_state is None:
                attempts.append({"status": "route_not_found", "focus_cube": focus,
                                 "state_hash": node.state_hash, "expanded": _expanded})
                continue
            route_success_count += 1
            sim = base.restore(routed_state)
            route_score = base.exact_matches(sim.cube_position, cube_types, target_sets)
            best_partial_score = route_score
            best_restore_moves: list[tuple[int, int]] = []
            best_candidate = root_moves + list(node.relative_moves) + [(focus, int(m)) for m in route]
            best_candidate_positions = sim.cube_position.copy()
            budget.context = "multi_cut_restore"
            for cube_id, move_id in reversed(node.relative_moves):
                inverse = (cube_id, move_id ^ 1)
                if budget.apply(sim, *inverse) != 1:
                    break
                best_restore_moves.append(inverse)
                partial_score = base.exact_matches(sim.cube_position, cube_types, target_sets)
                if partial_score > best_partial_score:
                    best_partial_score = partial_score
                    best_candidate = (root_moves + list(node.relative_moves)
                                      + [(focus, int(m)) for m in route]
                                      + list(best_restore_moves))
                    best_candidate_positions = sim.cube_position.copy()
            if len(best_candidate) > command_limit:
                attempts.append({"status": "route_exceeds_command_limit", "focus_cube": focus,
                                 "state_hash": node.state_hash, "commands": len(best_candidate)})
                continue
            if best_partial_score <= best_matches:
                attempts.append({"status": "route_found_no_improvement", "focus_cube": focus,
                                 "state_hash": node.state_hash,
                                 "score_after_route": route_score,
                                 "best_partial_restore_score": best_partial_score,
                                 "restore_commands": len(best_restore_moves)})
                continue
            replayed, _ = base.replay(initial, best_candidate)
            if not np.array_equal(replayed.cube_position, best_candidate_positions):
                raise RuntimeError("Global multi-cut macro failed replay comparison.")
            fit = float(udp.fitness(base.make_chromosome(best_candidate))[0])
            fitness_calls += 1
            if not np.array_equal(udp.final_cube_positions, replayed.cube_position):
                raise RuntimeError("Official UDP state differs from multi-cut replay.")
            best_moves = best_candidate
            best_positions = replayed.cube_position.copy()
            best_matches = best_partial_score
            best_fitness = fit
            final_restore_count = len(best_candidate) - len(root_moves) - len(node.relative_moves) - len(route)
            selected_restore_moves = list(best_restore_moves[:final_restore_count])
            best_witness = {"focus_cube": focus,
                            "helper_moves": [list(m) for m in node.relative_moves],
                            "route_moves": [[focus, int(m)] for m in route],
                            "restore_moves": [list(m) for m in selected_restore_moves]}
            attempts.append({"status": "verified_improvement", "matches": best_partial_score,
                             **best_witness})
            print(f"{args.problem}: multi-cut beam improved to {best_partial_score}/{len(initial)}; "
                  f"focus={focus}, joint_helpers={len(node.relative_moves)}, "
                  f"proposals={budget.proposals}", flush=True)
            save_best("verified_multi_cut_improvement")
            return True
        return False

    def try_assigned_target_route(state: Any, relative_moves: tuple[tuple[int, int], ...],
                                  focus: int, goal: tuple[int, int, int],
                                  route_kind: str, proposal_limit: int,
                                  candidate_sink: list[FrontierCandidate] | None = None) -> bool:
        """Try and independently verify a full-state route for one focus cube."""
        nonlocal best_moves, best_positions, best_matches, best_fitness, best_witness
        nonlocal fitness_calls, route_attempt_count, route_success_count
        goal_key = tuple(map(int, goal))
        state_digest = base.state_hash(state[0])
        route_key = f"focus-route:{state_digest}:{focus}:{goal_key}"
        if route_key in attempted_routes:
            return False
        remaining = max(0, proposal_limit - budget.proposals)
        route_budget = min(args.route_proposal_limit, remaining)
        if route_budget <= 0:
            return False
        attempted_routes.add(route_key)
        route_attempt_count += 1
        budget.context = route_kind
        route, routed_state, expanded, partial_routes = route_cooperative_focus(
            state, focus, goal_key, budget, args.route_node_limit, route_budget,
            max_depth=min(args.pivot_depth, 12),
            beam_width=args.pivot_beam_width,
            helper_limit=min(12, args.helpers_per_focus),
            radius=args.focus_radius, cube_types=cube_types,
            target_sets=target_sets)
        if candidate_sink is not None:
            for partial_path, partial_state, partial_matches, partial_progress in partial_routes:
                combined = tuple(relative_moves) + tuple(partial_path)
                if (partial_progress and partial_matches >= best_matches - 2
                        and len(root_moves) + len(combined) <= command_limit):
                    candidate_sink.append(FrontierCandidate(
                        partial_state, combined, partial_matches,
                        nearest_target_lower_bound(partial_state[0], cube_types, target_sets),
                        True, base.state_hash(partial_state[0])))
        if route is not None and routed_state is not None and candidate_sink is not None:
            route_matches = base.exact_matches(routed_state[0], cube_types, target_sets)
            if route_matches >= best_matches - 2 and len(root_moves) + len(relative_moves) + len(route) <= command_limit:
                candidate_sink.append(FrontierCandidate(
                    routed_state, tuple(relative_moves) + tuple(route), route_matches,
                    nearest_target_lower_bound(routed_state[0], cube_types, target_sets),
                    True, base.state_hash(routed_state[0])))
        if route is None or routed_state is None:
            attempts.append({"status": f"{route_kind}_not_found", "focus_cube": focus,
                             "assigned_target": list(goal_key),
                             "route_nodes_expanded": int(expanded),
                             "state_hash": state_digest})
            return False
        route_success_count += 1
        candidate = root_moves + list(relative_moves) + list(route)
        if len(candidate) > command_limit:
            attempts.append({"status": f"{route_kind}_exceeds_command_limit",
                             "focus_cube": focus, "commands": len(candidate)})
            return False
        candidate_matches = base.exact_matches(routed_state[0], cube_types, target_sets)
        if candidate_matches <= best_matches:
            attempts.append({"status": f"{route_kind}_no_exact_match_gain",
                             "focus_cube": focus, "assigned_target": list(goal_key),
                             "matches": candidate_matches, "route_moves": len(route),
                             "route_nodes_expanded": int(expanded)})
            return False
        replayed, _ = base.replay(initial, candidate)
        if not np.array_equal(replayed.cube_position, routed_state[0]):
            raise RuntimeError("Full-state target route differs from independent replay.")
        fit = float(udp.fitness(base.make_chromosome(candidate))[0])
        fitness_calls += 1
        if not np.array_equal(udp.final_cube_positions, replayed.cube_position):
            raise RuntimeError("Official UDP state differs from full-state target route replay.")
        best_moves = candidate
        best_positions = replayed.cube_position.copy()
        best_matches = candidate_matches
        best_fitness = fit
        best_witness = {"kind": route_kind, "focus_cube": focus,
                        "assigned_target": list(goal_key),
                        "helper_moves": [list(item) for item in relative_moves],
                        "cooperative_route_actions": [list(item) for item in route],
                        "route_nodes_expanded": int(expanded)}
        attempts.append({"status": f"verified_{route_kind}_improvement",
                         "matches": best_matches, **best_witness})
        print(f"{args.problem}: full-state route improved to {best_matches}/{len(initial)}; "
              f"focus={focus}, helper_moves={len(relative_moves)}, route_moves={len(route)}, "
              f"proposals={budget.proposals}", flush=True)
        save_best(f"verified_{route_kind}_improvement")
        return True

    def search_pivot_successors(parent: GlobalNode, proposal_limit: int | None = None
                                ) -> tuple[list[FrontierCandidate], bool]:
        """Try bounded helper chains that satisfy an assigned cube's next ESA pivot."""
        nonlocal best_moves, best_positions, best_matches, best_fitness, best_witness
        nonlocal fitness_calls
        nonlocal route_attempt_count, route_success_count, attempted_routes
        generated: list[FrontierCandidate] = []
        start_proposals = budget.proposals
        pivot_cap = args.pivot_proposal_limit if proposal_limit is None else min(
            args.pivot_proposal_limit, max(1, int(proposal_limit)))
        # Same-type assignments depend on the current arrangement. Recompute
        # them for each saved frontier parent rather than reusing the root map.
        assignments = bridge.assignments_for_state(parent.state[0], cube_types, target_sets)
        occupied_at = {tuple(map(int, point)): cube_id
                       for cube_id, point in enumerate(parent.state[0])}
        tasks: list[tuple[int, float, int, int, int, float, int,
                          tuple[int, int, int]]] = []
        for focus in focus_ids:
            cube_type = int(cube_types[focus])
            if tuple(map(int, parent.state[0][focus])) in target_sets[cube_type]:
                continue
            goal = assignments.get(focus)
            if goal is None:
                continue
            needs = unlock._pattern_needs(parent.state[0], focus, goal, parent.state[3])
            if not needs:
                debt = 16.0 + float(np.abs(parent.state[0][focus] - np.asarray(goal)).sum())
            else:
                delta = tuple(int(v) for v in np.asarray(goal) - parent.state[0][focus])
                exact = [need.cost for need in needs if need.displacement == delta]
                debt = min(exact) if exact else min(float(need.cost) for need in needs)
            distance = int(np.abs(parent.state[0][focus] - np.asarray(goal)).sum())
            components, gap, _near, bridge_cells = articulation_bridge_info(parent.state, focus)
            if components <= 1:
                cut_debt = 0.0
            elif bridge_cells:
                cut_debt = float(1 + 20 * (components - 2))
            else:
                cut_debt = float(20 * (components - 1) + min(20, gap))
            occupant = occupied_at.get(tuple(map(int, goal)))
            occupied_target = int(occupant is not None and occupant != focus)
            blocker_mobility = 0
            blocker_vacant_goals = 0
            if occupied_target:
                blocker_id = int(occupant)
                blocker_mobility = len(base.predicted_legal_moves(parent.state,
                                                                  blocker_id)[0])
                blocker_type = int(cube_types[blocker_id])
                occupied_cells = {tuple(map(int, point))
                                  for point in parent.state[0]}
                blocker_vacant_goals = len(target_sets[blocker_type] - occupied_cells)
            # Prefer tasks with an easy one-cube bypass cell when pivot debts
            # are otherwise similar.  candidate_helpers supplies cubes near
            # such cells; this ordering avoids spending the bounded task
            # budget first on cuts with no direct bridge opportunity.
            tasks.append((occupied_target, cut_debt, -blocker_mobility,
                          -min(3, blocker_vacant_goals), distance,
                          float(debt), focus, goal))
        # For occupied goals, test blockers with direct legal mobility and a
        # vacant own-type target before geometry-heavy articulated blockers.
        # Once those release options are exhausted, lower articulation debt
        # remains the primary ordering signal.
        tasks.sort(key=lambda item: (-item[0], item[2], item[3], item[1],
                                     item[4], item[5], item[6]))
        print(f"{args.problem}: pivot task order "
              f"{[(item[6], item[0], item[1], -item[2]) for item in tasks[:args.pivot_focus_limit]]}",
              flush=True)

        def rank_task(state: Any, focus: int, goal: tuple[int, int, int],
                      root_matches: int, matches: int) -> float:
            distance = int(np.abs(state[0][focus] - np.asarray(goal)).sum())
            needs = unlock._pattern_needs(state[0], focus, goal, state[3])
            if not needs:
                debt = 16.0 + distance
            else:
                delta = tuple(int(v) for v in np.asarray(goal) - state[0][focus])
                exact = [need.cost for need in needs if need.displacement == delta]
                debt = min(exact) if exact else min(float(need.cost) for need in needs)
            components, gap, _near, bridge_cells = articulation_bridge_info(state, focus)
            if components <= 1:
                cut_debt = 0.0
            elif bridge_cells:
                cut_debt = float(1 + 20 * (components - 2))
            else:
                cut_debt = float(20 * (components - 1) + min(20, gap))
            return -(2.5 * distance + debt + cut_debt
                     + 0.65 * max(0, root_matches - matches))

        def try_release_occupied_target(task_node: GlobalNode | FrontierCandidate,
                                        focus: int, goal: tuple[int, int, int],
                                        task_limit: int) -> bool:
            """Route a wrong-type target occupant to its own vacant target first.

            This explicitly models the two-cube dependency that the ordinary
            focus route only sees indirectly: the incoming cube needs the
            assigned target, while its current occupant may itself be frozen.
            The first route may use helpers; the second starts from that exact
            resulting simulator state. Every action goes through ESA's move
            application and a promoted path is replayed from Initial.
            """
            nonlocal route_attempt_count, route_success_count
            nonlocal best_moves, best_positions, best_matches, best_fitness, best_witness
            nonlocal fitness_calls
            if not budget.available():
                return False

            goal_key = tuple(map(int, goal))
            occupants = np.flatnonzero(np.all(
                task_node.state[0] == np.asarray(goal_key, dtype=np.int64), axis=1))
            blocker = next((int(value) for value in occupants if int(value) != focus), None)
            if blocker is None:
                return False
            blocker_type = int(cube_types[blocker])
            blocker_position = tuple(map(int, task_node.state[0][blocker]))
            if blocker_position in target_sets[blocker_type]:
                # An exactly placed cube cannot be occupying a different
                # type's target in a valid target assignment.
                return False

            root_occupied = {tuple(map(int, point)): i
                              for i, point in enumerate(task_node.state[0])}
            root_empty_goals = [point for point in target_sets[blocker_type]
                                if point not in root_occupied]
            root_chained_goals = [
                point for point in target_sets[blocker_type]
                if point in root_occupied
                and int(cube_types[root_occupied[point]]) != blocker_type
            ]
            distance_from_blocker = lambda point: int(np.abs(
                task_node.state[0][blocker] - np.asarray(point, dtype=np.int64)).sum())
            # Empty own-type targets are direct relocation destinations. Try
            # them before occupied targets, which require a dependency chain.
            # A nearest target is not necessarily reachable: pivot precedence,
            # articulation cuts, and occupied cells can make equally near
            # destinations behave very differently. Try a small set of
            # alternatives while the per-task proposal cap keeps this bounded.
            destinations = (sorted(root_empty_goals,
                                   key=lambda point: (distance_from_blocker(point), point))[:3]
                            if root_empty_goals else
                            sorted(root_chained_goals,
                                   key=lambda point: (distance_from_blocker(point), point))[:2])
            chain_stats = {"cycles": 0, "depth_limit": 0, "protected_occupants": 0,
                           "route_failures": 0, "max_depth": 0}
            if not destinations:
                attempts.append({"status": "occupied_target_no_relocation_goal",
                                 "focus_cube": focus, "blocker_cube": blocker,
                                 "assigned_target": list(goal_key),
                                 "state_hash": task_node.state_hash})
                return False

            def move_cube_through_target_chain(
                    start_state: Any, cube_id: int,
                    destination: tuple[int, int, int],
                    active: frozenset[tuple[int, tuple[int, int, int]]],
                    chain_depth: int = 0,
                    path_prefix: tuple[tuple[int, int], ...] = tuple()
                    ) -> tuple[tuple[tuple[int, int], ...] | None, Any | None,
                               int, list[int]]:
                """Free occupied same-type goals recursively, ending at a vacant goal.

                A route is bounded to six occupied-goal dependencies. Cycles
                are rejected; every accepted relocation route itself is still
                generated by route_cooperative_focus through ESA's simulator.
                """
                nonlocal route_attempt_count, route_success_count
                destination_key = tuple(map(int, destination))
                chain_stats["max_depth"] = max(chain_stats["max_depth"], chain_depth)
                if not budget.available():
                    return None, None, 0, []
                if tuple(map(int, start_state[0][cube_id])) == destination_key:
                    return tuple(), start_state, 0, []
                dependency = (int(cube_id), destination_key)
                if (dependency in active
                        or any(active_cube == int(cube_id)
                               for active_cube, _active_goal in active)):
                    chain_stats["cycles"] += 1
                    return None, None, 0, []
                if chain_depth >= 6:
                    chain_stats["depth_limit"] += 1
                    return None, None, 0, []

                current_state = start_state
                prefix: tuple[tuple[int, int], ...] = tuple()
                expanded_total = 0
                moved_cubes: list[int] = []
                destination_occupants = np.flatnonzero(np.all(
                    current_state[0] == np.asarray(destination_key, dtype=np.int64), axis=1))
                occupant = next((int(value) for value in destination_occupants
                                 if int(value) != cube_id), None)
                if occupant is not None:
                    occupant_type = int(cube_types[occupant])
                    occupant_position = tuple(map(int, current_state[0][occupant]))
                    if occupant_position in target_sets[occupant_type]:
                        # This can occur only for overlapping target sets; keep
                        # the safety guard explicit instead of displacing a
                        # cube that already satisfies its own typed target.
                        chain_stats["protected_occupants"] += 1
                        return None, None, 0, []
                    currently_occupied = {tuple(map(int, point)): index
                                          for index, point in enumerate(current_state[0])}
                    next_empty = [point for point in target_sets[occupant_type]
                                  if point not in currently_occupied]
                    next_chained = [
                        point for point in target_sets[occupant_type]
                        if point in currently_occupied
                        and int(cube_types[currently_occupied[point]]) != occupant_type]
                    goal_distance = lambda point: int(np.abs(
                        current_state[0][occupant] - np.asarray(point, dtype=np.int64)).sum())
                    next_targets = (sorted(next_empty,
                                           key=lambda point: (goal_distance(point), point))[:2]
                                    if next_empty else
                                    sorted(next_chained,
                                           key=lambda point: (goal_distance(point), point))[:2])
                    relocated = False
                    for next_goal in next_targets:
                        child_path, child_state, child_expanded, child_chain = \
                            move_cube_through_target_chain(
                                current_state, occupant, next_goal,
                                active | {dependency}, chain_depth + 1,
                                path_prefix + prefix)
                        expanded_total += child_expanded
                        if child_path is None or child_state is None:
                            continue
                        prefix += child_path
                        current_state = child_state
                        moved_cubes.extend(child_chain)
                        moved_cubes.append(occupant)
                        relocated = True
                        break
                    if not relocated:
                        return None, None, expanded_total, moved_cubes

                remaining_budget = max(0, task_limit - budget.proposals)
                if remaining_budget <= 0:
                    return None, None, expanded_total, moved_cubes
                route_cap = min(args.route_proposal_limit,
                                max(1, remaining_budget // 3))
                route_key = (f"chain-target:{base.state_hash(current_state[0])}:"
                             f"{cube_id}:{destination_key}")
                if route_key in attempted_routes:
                    return None, None, expanded_total, moved_cubes
                attempted_routes.add(route_key)
                route_attempt_count += 1
                budget.context = "occupied_target_dependency_chain_route"
                route, routed_state, expanded, route_partials = route_cooperative_focus(
                    current_state, cube_id, destination_key, budget,
                    args.route_node_limit, route_cap,
                    max_depth=min(args.pivot_depth, 12),
                    beam_width=args.pivot_beam_width,
                    helper_limit=min(12, args.helpers_per_focus),
                    radius=args.focus_radius, cube_types=cube_types,
                    target_sets=target_sets)
                expanded_total += int(expanded)
                partial_saved = 0
                for partial_path, partial_state, partial_matches, partial_progress in route_partials:
                    partial_relative = (tuple(task_node.relative_moves) + path_prefix
                                        + prefix + tuple(partial_path))
                    if (partial_progress and partial_matches >= best_matches - 2
                            and len(root_moves) + len(partial_relative) <= command_limit):
                        generated.append(FrontierCandidate(
                            partial_state, partial_relative, int(partial_matches),
                            nearest_target_lower_bound(partial_state[0], cube_types,
                                                       target_sets),
                            True, base.state_hash(partial_state[0])))
                        partial_saved += 1
                if partial_saved:
                    attempts.append({"status": "occupied_target_blocker_partial_routes_saved",
                                     "focus_cube": focus, "blocker_cube": cube_id,
                                     "assigned_target": list(goal_key),
                                     "blocker_destination": list(destination_key),
                                     "partial_states": partial_saved,
                                     "dependency_chain": list(moved_cubes)})
                if route is None or routed_state is None:
                    chain_stats["route_failures"] += 1
                    return None, None, expanded_total, moved_cubes
                route_success_count += 1
                if tuple(map(int, routed_state[0][cube_id])) != destination_key:
                    raise RuntimeError("Dependency-chain route missed its target cell.")
                prefix += tuple(route)
                return prefix, routed_state, expanded_total, moved_cubes

            for destination in destinations:
                remaining = max(0, task_limit - budget.proposals)
                if remaining <= 0:
                    break
                release_key = (f"release-target:{task_node.state_hash}:{focus}:"
                               f"{blocker}:{destination}")
                if release_key in attempted_routes:
                    continue
                attempted_routes.add(release_key)
                release_path, released_state, release_expanded, dependency_chain = \
                    move_cube_through_target_chain(
                        task_node.state, blocker, destination, frozenset())
                if release_path is None or released_state is None:
                    attempts.append({"status": "occupied_target_blocker_route_not_found",
                                     "focus_cube": focus, "blocker_cube": blocker,
                                     "assigned_target": list(goal_key),
                                     "blocker_destination": list(destination),
                                     "expanded": int(release_expanded),
                                     "dependency_chain": dependency_chain,
                                     "dependency_diagnostics": dict(chain_stats),
                                     "state_hash": task_node.state_hash})
                    continue
                if tuple(map(int, released_state[0][blocker])) != tuple(destination):
                    raise RuntimeError("Blocker route ended outside its requested target.")
                route_success_count += 1
                release_relative = tuple(task_node.relative_moves) + tuple(release_path)
                release_matches = base.exact_matches(
                    released_state[0], cube_types, target_sets)
                if (len(root_moves) + len(release_relative) <= command_limit
                        and release_matches >= best_matches - 2):
                    generated.append(FrontierCandidate(
                        released_state, release_relative, release_matches,
                        nearest_target_lower_bound(released_state[0], cube_types, target_sets),
                        True, base.state_hash(released_state[0])))

                attempts.append({"status": "occupied_target_blocker_relocated",
                                 "focus_cube": focus, "blocker_cube": blocker,
                                 "assigned_target": list(goal_key),
                                 "blocker_destination": list(destination),
                                 "blocker_route_moves": [list(move) for move in release_path],
                                 "dependency_chain": dependency_chain,
                                 "matches_after_release": release_matches,
                                 "expanded": int(release_expanded)})
                print(f"{args.problem}: released target for focus={focus} by routing "
                      f"blocker={blocker} to {destination}; matches={release_matches}; "
                      f"proposals={budget.proposals}", flush=True)

                # Now the assigned target is vacant. Route the incoming cube
                # from this exact state, while allowing the simulator-legal
                # helpers to move again if the release route changed pivots.
                remaining = max(0, task_limit - budget.proposals)
                if remaining > 0:
                    focus_limit = min(args.route_proposal_limit, remaining)
                    route_attempt_count += 1
                    budget.context = "occupied_target_incoming_cube_route"
                    focus_path, final_state, focus_expanded, focus_partials = route_cooperative_focus(
                        released_state, focus, goal_key, budget,
                        args.route_node_limit, focus_limit,
                        max_depth=min(args.pivot_depth, 12),
                        beam_width=args.pivot_beam_width,
                        helper_limit=min(12, args.helpers_per_focus),
                        radius=args.focus_radius, cube_types=cube_types,
                        target_sets=target_sets)
                    for partial_path, partial_state, partial_matches, partial_progress in focus_partials:
                        partial_relative = release_relative + tuple(partial_path)
                        if (partial_progress and partial_matches >= best_matches - 2
                                and len(root_moves) + len(partial_relative) <= command_limit):
                            generated.append(FrontierCandidate(
                                partial_state, partial_relative, partial_matches,
                                nearest_target_lower_bound(partial_state[0], cube_types, target_sets),
                                True, base.state_hash(partial_state[0])))
                    complete_matches: int | None = None
                    if focus_path is not None and final_state is not None:
                        route_success_count += 1
                        complete_relative = release_relative + tuple(focus_path)
                        complete_matches = base.exact_matches(
                            final_state[0], cube_types, target_sets)
                        # Try to restore helper movements in reverse order.
                        # The route can place the blocker and incoming cube
                        # while temporarily displacing correctly placed
                        # helpers; legally undoing those helper actions can
                        # turn a neutral macro into a net placement gain.
                        best_macro_matches = complete_matches
                        best_macro_state = final_state
                        best_restore_suffix: list[tuple[int, int]] = []
                        restore_sim = base.restore(final_state)
                        restore_suffix: list[tuple[int, int]] = []
                        macro_actions = list(release_path) + list(focus_path)
                        for actor, move_id in reversed(macro_actions):
                            if actor in (focus, blocker) or not budget.available():
                                continue
                            inverse = (int(actor), int(move_id) ^ 1)
                            if budget.apply(restore_sim, *inverse) != 1:
                                continue
                            restore_suffix.append(inverse)
                            restored_matches = base.exact_matches(
                                restore_sim.cube_position, cube_types, target_sets)
                            if restored_matches > best_macro_matches:
                                best_macro_matches = restored_matches
                                best_macro_state = base.snapshot(restore_sim)
                                best_restore_suffix = list(restore_suffix)

                        macro_relative = complete_relative + tuple(best_restore_suffix)
                        if (len(root_moves) + len(macro_relative) <= command_limit
                                and best_macro_matches >= best_matches - 2):
                            generated.append(FrontierCandidate(
                                best_macro_state, macro_relative, best_macro_matches,
                                nearest_target_lower_bound(best_macro_state[0], cube_types,
                                                           target_sets),
                                True, base.state_hash(best_macro_state[0])))
                        if best_macro_matches > best_matches:
                            candidate = root_moves + list(macro_relative)
                            replayed, _ = base.replay(initial, candidate)
                            if not np.array_equal(replayed.cube_position, best_macro_state[0]):
                                raise RuntimeError("Occupied-target release/restore macro differs from replay.")
                            fit = float(udp.fitness(base.make_chromosome(candidate))[0])
                            fitness_calls += 1
                            if not np.array_equal(udp.final_cube_positions, replayed.cube_position):
                                raise RuntimeError("Official UDP differs after release/restore macro.")
                            best_moves = candidate
                            best_positions = replayed.cube_position.copy()
                            best_matches = best_macro_matches
                            best_fitness = fit
                            best_witness = {"kind": "occupied_target_release_route_restore_helpers",
                                            "focus_cube": focus, "blocker_cube": blocker,
                                            "assigned_target": list(goal_key),
                                            "blocker_destination": list(destination),
                                            "blocker_route": [list(move) for move in release_path],
                                            "incoming_route": [list(move) for move in focus_path],
                                            "helper_restore_moves": [list(move)
                                                                     for move in best_restore_suffix]}
                            attempts.append({"status": "verified_occupied_target_chain_improvement",
                                             "matches": best_matches, **best_witness})
                            print(f"{args.problem}: release/route/restore improved to "
                                  f"{best_matches}/{len(initial)}; focus={focus}, "
                                  f"blocker={blocker}; proposals={budget.proposals}", flush=True)
                            save_best("verified_occupied_target_release_restore_chain")
                            return True
                        attempts.append({"status": "occupied_target_release_route_no_gain",
                                         "focus_cube": focus, "blocker_cube": blocker,
                                         "assigned_target": list(goal_key),
                                         "matches_after_release": release_matches,
                                         "matches_after_incoming_route": complete_matches,
                                         "matches_after_helper_restore": best_macro_matches,
                                         "helper_restore_moves": best_restore_suffix,
                                         "incoming_route_moves": len(focus_path) if focus_path is not None else None,
                                         "expanded": int(focus_expanded)})

                # If the blocker itself reached one of its own target cells,
                # preserve that verified placement gain even when the second
                # route could not be completed in this bounded branch.
                if release_matches > best_matches:
                    candidate = root_moves + list(release_relative)
                    replayed, _ = base.replay(initial, candidate)
                    if not np.array_equal(replayed.cube_position, released_state[0]):
                        raise RuntimeError("Blocker-only release differs from independent replay.")
                    fit = float(udp.fitness(base.make_chromosome(candidate))[0])
                    fitness_calls += 1
                    if not np.array_equal(udp.final_cube_positions, replayed.cube_position):
                        raise RuntimeError("Official UDP differs after blocker-only release.")
                    best_moves = candidate
                    best_positions = replayed.cube_position.copy()
                    best_matches = release_matches
                    best_fitness = fit
                    best_witness = {"kind": "occupied_target_blocker_relocated",
                                    "focus_cube": focus, "blocker_cube": blocker,
                                    "assigned_target": list(goal_key),
                                    "blocker_destination": list(destination),
                                    "blocker_route": [list(move) for move in release_path],
                                    "dependency_chain": dependency_chain}
                    attempts.append({"status": "verified_occupied_target_blocker_improvement",
                                     "matches": best_matches, **best_witness})
                    print(f"{args.problem}: blocker relocation improved to "
                          f"{best_matches}/{len(initial)}; blocker={blocker}; "
                          f"proposals={budget.proposals}", flush=True)
                    save_best("verified_occupied_target_blocker_relocation")
                    return True

            # A closed dependency cycle can have no currently vacant own-type
            # target along its short chain. Break that cycle with a temporary
            # non-target empty cell, then route the incoming cube through the
            # released cell. Such buffer states are retained in the frontier
            # even when the second route does not fit in this budget slice.
            remaining = max(0, task_limit - budget.proposals)
            if remaining > 0:
                occupied_cells = {tuple(map(int, point)) for point in task_node.state[0]}
                all_target_cells = set().union(*target_sets)
                displacements = np.asarray(task_node.state[3].displacements,
                                           dtype=np.int64)
                candidate_buffers = {
                    tuple(map(int, task_node.state[0][blocker] + displacement))
                    for displacement in displacements
                }
                buffer_cells = sorted(
                    (cell for cell in candidate_buffers
                     if cell not in occupied_cells and cell not in all_target_cells),
                    key=lambda cell: (int(np.abs(task_node.state[0][blocker]
                                                 - np.asarray(cell)).sum()), cell))[:1]
                for buffer_cell in buffer_cells:
                    remaining = max(0, task_limit - budget.proposals)
                    if remaining <= 0:
                        break
                    route_key = (f"target-buffer:{task_node.state_hash}:{focus}:"
                                 f"{blocker}:{buffer_cell}")
                    if route_key in attempted_routes:
                        continue
                    attempted_routes.add(route_key)
                    buffer_budget = min(args.route_proposal_limit,
                                        max(1, remaining // max(2, len(buffer_cells) + 1)))
                    route_attempt_count += 1
                    budget.context = "occupied_target_temporary_buffer_route"
                    buffer_path, buffer_state, buffer_expanded, _partials = \
                        route_cooperative_focus(
                            task_node.state, blocker, buffer_cell, budget,
                            args.route_node_limit, buffer_budget,
                            max_depth=min(args.pivot_depth, 12),
                            beam_width=args.pivot_beam_width,
                            helper_limit=min(12, args.helpers_per_focus),
                            radius=args.focus_radius, cube_types=cube_types,
                            target_sets=target_sets)
                    if buffer_path is None or buffer_state is None:
                        attempts.append({"status": "occupied_target_buffer_route_not_found",
                                         "focus_cube": focus, "blocker_cube": blocker,
                                         "buffer_cell": list(buffer_cell),
                                         "expanded": int(buffer_expanded),
                                         "state_hash": task_node.state_hash})
                        continue
                    route_success_count += 1
                    buffer_relative = tuple(task_node.relative_moves) + tuple(buffer_path)
                    buffer_matches = base.exact_matches(
                        buffer_state[0], cube_types, target_sets)
                    if (len(root_moves) + len(buffer_relative) <= command_limit
                            and buffer_matches >= best_matches - 2):
                        generated.append(FrontierCandidate(
                            buffer_state, buffer_relative, buffer_matches,
                            nearest_target_lower_bound(buffer_state[0], cube_types,
                                                       target_sets),
                            True, base.state_hash(buffer_state[0])))
                    attempts.append({"status": "occupied_target_temporarily_buffered",
                                     "focus_cube": focus, "blocker_cube": blocker,
                                     "assigned_target": list(goal_key),
                                     "buffer_cell": list(buffer_cell),
                                     "buffer_route": [list(move) for move in buffer_path],
                                     "matches_after_buffer": buffer_matches,
                                     "expanded": int(buffer_expanded)})

                    remaining = max(0, task_limit - budget.proposals)
                    if remaining <= 0:
                        continue
                    focus_route_budget = min(args.route_proposal_limit, remaining)
                    route_attempt_count += 1
                    budget.context = "occupied_target_after_buffer_incoming_route"
                    focus_path, final_state, focus_expanded, _partials = \
                        route_cooperative_focus(
                            buffer_state, focus, goal_key, budget,
                            args.route_node_limit, focus_route_budget,
                            max_depth=min(args.pivot_depth, 12),
                            beam_width=args.pivot_beam_width,
                            helper_limit=min(12, args.helpers_per_focus),
                            radius=args.focus_radius, cube_types=cube_types,
                            target_sets=target_sets)
                    if focus_path is not None and final_state is not None:
                        route_success_count += 1
                        full_relative = buffer_relative + tuple(focus_path)
                        full_matches = base.exact_matches(
                            final_state[0], cube_types, target_sets)
                        if full_matches > best_matches:
                            candidate = root_moves + list(full_relative)
                            replayed, _ = base.replay(initial, candidate)
                            if not np.array_equal(replayed.cube_position, final_state[0]):
                                raise RuntimeError("Temporary-buffer chain differs from replay.")
                            fit = float(udp.fitness(base.make_chromosome(candidate))[0])
                            fitness_calls += 1
                            if not np.array_equal(udp.final_cube_positions, replayed.cube_position):
                                raise RuntimeError("Official UDP differs after temporary-buffer route.")
                            best_moves = candidate
                            best_positions = replayed.cube_position.copy()
                            best_matches = full_matches
                            best_fitness = fit
                            best_witness = {"kind": "occupied_target_temporary_buffer_then_focus",
                                            "focus_cube": focus, "blocker_cube": blocker,
                                            "assigned_target": list(goal_key),
                                            "buffer_cell": list(buffer_cell),
                                            "buffer_route": [list(move) for move in buffer_path],
                                            "incoming_route": [list(move) for move in focus_path]}
                            attempts.append({"status": "verified_occupied_target_buffer_improvement",
                                             "matches": best_matches, **best_witness})
                            print(f"{args.problem}: temporary buffer opened focus={focus}; "
                                  f"improved to {best_matches}/{len(initial)}; "
                                  f"proposals={budget.proposals}", flush=True)
                            save_best("verified_occupied_target_temporary_buffer_chain")
                            return True
                        attempts.append({"status": "occupied_target_buffer_no_exact_gain",
                                         "focus_cube": focus, "blocker_cube": blocker,
                                         "buffer_cell": list(buffer_cell),
                                         "matches": full_matches,
                                         "incoming_route_moves": len(focus_path),
                                         "expanded": int(focus_expanded)})
            return False

        def try_bridge_slot_route(task_node: GlobalNode | FrontierCandidate,
                                  focus: int, goal: tuple[int, int, int],
                                  task_limit: int) -> bool:
            """Move a helper into an observed empty bypass slot, then route focus."""
            nonlocal route_attempt_count, route_success_count
            if not budget.available():
                return False
            components, _gap, _near, bridge_cells = articulation_bridge_info(
                task_node.state, focus)
            if components <= 1 or not bridge_cells:
                return False
            positions = task_node.state[0]
            occupied_cells = {tuple(map(int, point)) for point in positions}
            for cell in bridge_cells[:2]:
                if tuple(map(int, cell)) in occupied_cells:
                    continue
                route_key = f"bridge-slot:{task_node.state_hash}:{focus}:{tuple(cell)}"
                if route_key in attempted_routes:
                    continue
                attempted_routes.add(route_key)
                remaining = max(0, task_limit - budget.proposals)
                if remaining <= 0:
                    return False
                distances = np.abs(positions - np.asarray(cell, dtype=np.int64)).sum(axis=1)
                sources = sorted((cube for cube in range(len(positions)) if cube != focus),
                                 key=lambda cube: (int(distances[cube]),
                                                   tuple(map(int, positions[cube])), cube))
                legal_sources: list[int] = []
                for source in sources[:12]:
                    possible, cskip, gskip = base.predicted_legal_moves(task_node.state, source)
                    budget.prefiltered_connectivity += cskip
                    budget.prefiltered_geometry += gskip
                    if possible:
                        legal_sources.append(source)
                    if len(legal_sources) >= 2:
                        break
                if not legal_sources:
                    attempts.append({"status": "bridge_slot_no_mobile_source",
                                     "focus_cube": focus, "bridge_cell": list(cell),
                                     "state_hash": task_node.state_hash})
                    continue
                per_source = max(1, min(36, remaining // len(legal_sources)))
                for source in legal_sources:
                    if budget.proposals >= task_limit:
                        break
                    route_attempt_count += 1
                    budget.context = "bridge_slot_helper_route"
                    helper_route, bridge_state, expanded, partials = route_cooperative_focus(
                        task_node.state, source, tuple(map(int, cell)), budget,
                        min(args.route_node_limit, 160), per_source,
                        max_depth=min(args.pivot_depth, 10),
                        beam_width=min(args.pivot_beam_width, 6),
                        helper_limit=min(4, args.helpers_per_focus),
                        radius=args.focus_radius, cube_types=cube_types,
                        target_sets=target_sets)
                    for partial_path, partial_state, partial_matches, partial_progress in partials:
                        partial_relative = tuple(task_node.relative_moves) + tuple(partial_path)
                        if (partial_progress and partial_matches >= best_matches - 2
                                and len(root_moves) + len(partial_relative) <= command_limit):
                            generated.append(FrontierCandidate(
                                partial_state, partial_relative, partial_matches,
                                nearest_target_lower_bound(partial_state[0], cube_types, target_sets),
                                True, base.state_hash(partial_state[0])))
                    if helper_route is None or bridge_state is None:
                        attempts.append({"status": "bridge_slot_route_not_found",
                                         "focus_cube": focus, "source_cube": source,
                                         "bridge_cell": list(cell), "expanded": int(expanded)})
                        continue
                    route_success_count += 1
                    helper_relative = tuple(task_node.relative_moves) + tuple(helper_route)
                    after_components = articulation_bridge_info(bridge_state, focus)[0]
                    helper_matches = base.exact_matches(bridge_state[0], cube_types, target_sets)
                    if len(root_moves) + len(helper_relative) <= command_limit:
                        generated.append(FrontierCandidate(
                            bridge_state, helper_relative, helper_matches,
                            nearest_target_lower_bound(bridge_state[0], cube_types, target_sets),
                            True, base.state_hash(bridge_state[0])))
                    attempts.append({"status": "bridge_slot_filled",
                                     "focus_cube": focus, "source_cube": source,
                                     "bridge_cell": list(cell),
                                     "components_before": components,
                                     "components_after": after_components,
                                     "helper_actions": [list(move) for move in helper_route],
                                     "expanded": int(expanded)})
                    print(f"{args.problem}: bridge slot filled for focus={focus} "
                          f"by cube={source}; components={components}->{after_components}; "
                          f"proposals={budget.proposals}", flush=True)
                    if after_components == 1 and budget.proposals < task_limit:
                        target_budget = min(args.route_proposal_limit,
                                            task_limit - budget.proposals)
                        route_attempt_count += 1
                        budget.context = "bridge_slot_focus_route"
                        focus_route, final_state, focus_expanded, focus_partials = route_cooperative_focus(
                            bridge_state, focus, goal, budget, args.route_node_limit,
                            target_budget, max_depth=min(args.pivot_depth, 12),
                            beam_width=args.pivot_beam_width,
                            helper_limit=min(6, args.helpers_per_focus),
                            radius=args.focus_radius, cube_types=cube_types,
                            target_sets=target_sets)
                        for partial_path, partial_state, partial_matches, partial_progress in focus_partials:
                            full_relative = helper_relative + tuple(partial_path)
                            if (partial_progress and partial_matches >= best_matches - 2
                                    and len(root_moves) + len(full_relative) <= command_limit):
                                generated.append(FrontierCandidate(
                                    partial_state, full_relative, partial_matches,
                                    nearest_target_lower_bound(partial_state[0], cube_types, target_sets),
                                    True, base.state_hash(partial_state[0])))
                        if focus_route is not None and final_state is not None:
                            route_success_count += 1
                            full_relative = helper_relative + tuple(focus_route)
                            macro = FrontierCandidate(
                                final_state, full_relative,
                                base.exact_matches(final_state[0], cube_types, target_sets),
                                nearest_target_lower_bound(final_state[0], cube_types, target_sets),
                                True, base.state_hash(final_state[0]))
                            if promote_frontier_candidate(macro, "bridge_slot_cooperative_route"):
                                return True
                            if len(root_moves) + len(full_relative) <= command_limit:
                                generated.append(macro)
                                attempts.append({"status": "bridge_slot_focus_route_reached_target",
                                                 "focus_cube": focus, "source_cube": source,
                                                 "bridge_cell": list(cell),
                                                 "matches": macro.matches,
                                                 "commands_from_root": len(full_relative),
                                                 "expanded": int(focus_expanded)})
                    if budget.proposals >= task_limit:
                        return False
            return False

        # The saved runs showed target-release routes were starved when the
        # budget was split across 16 tasks. Also, after a blocker is moved, the
        # incoming cube's target becomes empty and must remain a priority task.
        # Pair one occupied-target task with one now-free assigned goal task.
        occupied_tasks = [item for item in tasks if item[0] > 0]
        free_goal_tasks = [item for item in tasks
                           if item[0] == 0 and item[7] not in occupied_at]
        if occupied_tasks:
            selected_tasks = occupied_tasks[:1]
            if free_goal_tasks and len(selected_tasks) < args.pivot_focus_limit:
                selected_tasks.extend(free_goal_tasks[:1])
        else:
            selected_tasks = (free_goal_tasks[:min(args.pivot_focus_limit, 2)]
                              or tasks[:min(args.pivot_focus_limit, 2)])
        proposals_available = max(0, budget.limit - budget.proposals)
        pivot_budget_available = min(pivot_cap, proposals_available)
        per_focus_limit = max(1, pivot_budget_available // max(1, len(selected_tasks)))
        for (_occupied_target, _cut_debt, _blocker_mobility, _vacant_goal_count,
             _distance, _debt, focus, goal) in selected_tasks:
            if (not budget.available()
                    or budget.proposals - start_proposals >= pivot_cap):
                break
            focus_task_start = budget.proposals
            focus_proposal_limit = min(start_proposals + pivot_cap,
                                       focus_task_start + per_focus_limit)
            root_matches = parent.matches
            root_cut = articulation_bridge_info(parent.state, focus)[:2]
            task_seen = {parent.state_hash}
            beam: list[GlobalNode | FrontierCandidate] = [parent]
            focus_progress = 0
            cut_progress = 0
            connected_focus_moves = 0
            for task_depth in range(args.pivot_depth + 1):
                next_nodes: list[FrontierCandidate] = []
                for task_node in beam:
                    if (not budget.available()
                            or budget.proposals >= focus_proposal_limit):
                        break
                    before_distance = int(np.abs(
                        task_node.state[0][focus] - np.asarray(goal)).sum())
                    needs = unlock._pattern_needs(task_node.state[0], focus, goal,
                                                  task_node.state[3])
                    goal_commands = {int(need.command) for need in needs}
                    parent_cut_open = articulation_bridge_info(task_node.state, focus)[0] == 1
                    if try_release_occupied_target(
                            task_node, focus, goal, focus_proposal_limit):
                        return generated, True
                    direct_route_limit = budget.proposals + max(
                        1, (focus_proposal_limit - budget.proposals) // 2)
                    if parent_cut_open and try_assigned_target_route(
                            task_node.state, task_node.relative_moves, focus, goal,
                            "direct_focus_assigned_target_route", direct_route_limit,
                            generated):
                        return generated, True
                    if try_bridge_slot_route(task_node, focus, goal, focus_proposal_limit):
                        return generated, True
                    focus_legal, cskip, gskip = base.predicted_legal_moves(task_node.state, focus)
                    budget.prefiltered_connectivity += cskip
                    budget.prefiltered_geometry += gskip
                    if parent_cut_open:
                        connected_focus_moves += len(focus_legal)
                    before_rank = rank_task(task_node.state, focus, goal,
                                            root_matches, task_node.matches)
                    for move_id in sorted(focus_legal):
                        if budget.proposals >= focus_proposal_limit:
                            break
                        branch = base.restore(task_node.state)
                        budget.context = "target_pivot_focus_move"
                        if budget.apply(branch, focus, int(move_id)) != 1:
                            continue
                        after_distance = int(np.abs(
                            branch.cube_position[focus] - np.asarray(goal)).sum())
                        state = base.snapshot(branch)
                        relative = task_node.relative_moves + ((focus, int(move_id)),)
                        node = make_candidate(task_node, state, relative, focus,
                                              cube_types, target_sets,
                                              target_progress=True)
                        after_rank = rank_task(state, focus, goal, root_matches, node.matches)
                        target_progress = after_distance < before_distance
                        keeps_cut_open = (parent_cut_open
                                          and articulation_bridge_info(state, focus)[0] == 1)
                        # A focus cube may need one legal temporary relocation
                        # before the target-directed pivot becomes available.
                        # Retain such a move only if it improves the ESA pivot
                        # debt enough to justify moving away or sideways.
                        if (not target_progress and after_rank <= before_rank + 0.25
                                and not keeps_cut_open):
                            continue
                        key = base.state_hash(state[0])
                        if key in task_seen:
                            continue
                        task_seen.add(key)
                        next_nodes.append(node)
                        focus_progress += int(target_progress)
                        # Keep a focus-directed route even if this arrangement
                        # was previously seen through an undirected helper path.
                        # Its state is reusable, but the target-pivot role must
                        # survive fast shortlist pruning.
                        generated.append(node)
                        if node.matches > best_matches:
                            candidate = root_moves + list(relative)
                            if len(candidate) > command_limit:
                                continue
                            replayed, _ = base.replay(initial, candidate)
                            if not np.array_equal(replayed.cube_position, state[0]):
                                raise RuntimeError("Target-pivot path differs from independent replay.")
                            fit = float(udp.fitness(base.make_chromosome(candidate))[0])
                            fitness_calls += 1
                            if not np.array_equal(udp.final_cube_positions, replayed.cube_position):
                                raise RuntimeError("Official UDP state differs from target-pivot replay.")
                            best_moves = candidate
                            best_positions = replayed.cube_position.copy()
                            best_matches = node.matches
                            best_fitness = fit
                            best_witness = {"kind": "target_pivot_unlock",
                                            "focus_cube": focus,
                                            "assigned_target": list(goal),
                                            "prefix_relocations_and_helpers": [list(m) for m in relative[:-1]],
                                            "focus_move": list(relative[-1]),
                                            "helper_depth": len(relative) - len(parent.relative_moves) - 1}
                            attempts.append({"status": "verified_target_pivot_improvement",
                                             "matches": best_matches, **best_witness})
                            print(f"{args.problem}: target-pivot search improved to "
                                  f"{best_matches}/{len(initial)}; focus={focus}, "
                                  f"helpers={len(relative)-len(parent.relative_moves)-1}; "
                                  f"proposals={budget.proposals}", flush=True)
                            save_best("verified_target_pivot_improvement")
                            return generated, True

                    if task_depth >= args.pivot_depth:
                        continue
                    helpers = candidate_helpers(
                        task_node.state, [focus], args.focus_radius,
                        min(args.helpers_per_focus, 32), min(args.global_helper_limit, 64),
                        cube_types, target_sets,
                        bridge.assignments_for_state(task_node.state[0], cube_types, target_sets))
                    for helper in helpers:
                        if budget.proposals >= focus_proposal_limit:
                            break
                        possible, cskip, gskip = base.predicted_legal_moves(task_node.state, helper)
                        budget.prefiltered_connectivity += cskip
                        budget.prefiltered_geometry += gskip
                        for move_id in possible:
                            if budget.proposals >= focus_proposal_limit:
                                break
                            branch = base.restore(task_node.state)
                            budget.context = "target_pivot_helper_move"
                            if budget.apply(branch, helper, int(move_id)) != 1:
                                continue
                            state = base.snapshot(branch)
                            after_cut = articulation_bridge_info(state, focus)[:2]
                            cut_progress += int(after_cut[0] < root_cut[0]
                                                or (after_cut[0] == root_cut[0]
                                                    and after_cut[1] < root_cut[1]))
                            key = base.state_hash(state[0])
                            relative = task_node.relative_moves + ((helper, int(move_id)),)

                            # If this helper action has opened the focus's
                            # articulation cut, immediately try a bounded
                            # official-simulator route to its assigned target.
                            # The earlier beam only carried these states into
                            # later layers, where they could be discarded
                            # before the focus's longer route was completed.
                            if after_cut[0] == 1:
                                route_key = f"focus-route:{key}:{focus}:{tuple(map(int, goal))}"
                                if route_key not in attempted_routes:
                                    remaining_focus = max(0, focus_proposal_limit - budget.proposals)
                                    if task_depth < args.pivot_depth:
                                        remaining_focus = max(1, remaining_focus // 2)
                                    route_budget = min(args.route_proposal_limit, remaining_focus)
                                    if route_budget > 0:
                                        attempted_routes.add(route_key)
                                        route_attempt_count += 1
                                        budget.context = "pivot_open_cut_target_route"
                                        route, routed_state, expanded, partial_routes = route_cooperative_focus(
                                            state, focus, tuple(map(int, goal)), budget,
                                            args.route_node_limit, route_budget,
                                            max_depth=min(args.pivot_depth, 12),
                                            beam_width=args.pivot_beam_width,
                                            helper_limit=min(6, args.helpers_per_focus),
                                            radius=args.focus_radius,
                                            cube_types=cube_types,
                                            target_sets=target_sets)
                                        for partial_path, partial_state, partial_matches, partial_progress in partial_routes:
                                            partial_relative = tuple(relative) + tuple(partial_path)
                                            if (partial_progress and partial_matches >= best_matches - 2
                                                    and len(root_moves) + len(partial_relative) <= command_limit):
                                                generated.append(FrontierCandidate(
                                                    partial_state, partial_relative, partial_matches,
                                                    nearest_target_lower_bound(partial_state[0], cube_types, target_sets),
                                                    True, base.state_hash(partial_state[0])))
                                        if route is not None and routed_state is not None:
                                            route_success_count += 1
                                            candidate = root_moves + list(relative) + list(route)
                                            if len(candidate) <= command_limit:
                                                candidate_matches = base.exact_matches(
                                                    routed_state[0], cube_types, target_sets)
                                                if candidate_matches > best_matches:
                                                    replayed, _ = base.replay(initial, candidate)
                                                    if not np.array_equal(replayed.cube_position,
                                                                          routed_state[0]):
                                                        raise RuntimeError(
                                                            "Open-cut target route differs from independent replay.")
                                                    fit = float(udp.fitness(
                                                        base.make_chromosome(candidate))[0])
                                                    fitness_calls += 1
                                                    if not np.array_equal(udp.final_cube_positions,
                                                                          replayed.cube_position):
                                                        raise RuntimeError(
                                                            "Official UDP state differs from open-cut route replay.")
                                                    best_moves = candidate
                                                    best_positions = replayed.cube_position.copy()
                                                    best_matches = candidate_matches
                                                    best_fitness = fit
                                                    best_witness = {
                                                        "kind": "articulation_bridge_then_assigned_target_route",
                                                        "focus_cube": focus,
                                                        "assigned_target": list(goal),
                                                        "helper_moves": [list(item) for item in relative],
                                                        "cooperative_route_actions": [list(item) for item in route],
                                                        "route_nodes_expanded": int(expanded)}
                                                    attempts.append({
                                                        "status": "verified_open_cut_target_route_improvement",
                                                        "matches": best_matches, **best_witness})
                                                    print(f"{args.problem}: open-cut route improved to "
                                                          f"{best_matches}/{len(initial)}; focus={focus}, "
                                                          f"helper_moves={len(relative)}, route_moves={len(route)}, "
                                                          f"proposals={budget.proposals}", flush=True)
                                                    save_best("verified_open_cut_target_route_improvement")
                                                    return generated, True
                                                attempts.append({
                                                    "status": "open_cut_route_no_exact_match_gain",
                                                    "focus_cube": focus, "assigned_target": list(goal),
                                                    "matches": candidate_matches,
                                                    "route_moves": len(route),
                                                    "route_nodes_expanded": int(expanded)})
                                                if (candidate_matches >= best_matches - 2
                                                        and len(candidate) <= command_limit):
                                                    generated.append(FrontierCandidate(
                                                        routed_state, tuple(relative) + tuple(route),
                                                        candidate_matches,
                                                        nearest_target_lower_bound(routed_state[0], cube_types, target_sets),
                                                        True, base.state_hash(routed_state[0])))
                                        else:
                                            attempts.append({
                                                "status": "open_cut_assigned_target_route_not_found",
                                                "focus_cube": focus, "assigned_target": list(goal),
                                                "route_nodes_expanded": int(expanded),
                                                "state_hash": key})
                            if key in task_seen:
                                continue
                            task_seen.add(key)
                            node = make_candidate(task_node, state, relative, helper,
                                                  cube_types, target_sets)
                            next_nodes.append(node)
                next_nodes.sort(key=lambda node: (
                    rank_task(node.state, focus, goal, root_matches, node.matches),
                    node.matches, -node.assignment_lower_bound,
                    node.state_hash), reverse=True)
                beam = next_nodes[:args.pivot_beam_width]
                if not beam or budget.proposals >= focus_proposal_limit:
                    break
            attempts.append({"status": "target_pivot_task_finished", "focus_cube": focus,
                             "target": list(goal), "focus_progress_states": focus_progress,
                             "cut_progress_states": cut_progress,
                             "connected_focus_moves_considered": connected_focus_moves,
                             "helper_chain_depth": args.pivot_depth,
                             "proposal_delta": budget.proposals - focus_task_start})
            print(f"{args.problem}: focus={focus} target-progress={focus_progress} "
                  f"cut-progress={cut_progress} connected-focus-moves={connected_focus_moves} proposals="
                  f"{budget.proposals-focus_task_start}", flush=True)
        return generated, False

    # A saved frontier can contain a verified placement gain that was not yet
    # promoted to global_best before the previous run stopped. Recover it first.
    if resume is not None and frontier:
        resumed_frontier_best = max(frontier, key=lambda item: item.matches)
        if promote_frontier_candidate(resumed_frontier_best, "validated_resumed_frontier"):
            rebase_after_verified_improvement()
            save_frontier("rebased_after_recovered_frontier_improvement")

    # Fresh runs save a replay-validated root frontier before searching.
    if resume is None:
        save_frontier("root_initialized")
    stop_reason = "depth_or_budget_exhausted"
    while budget.available() and depth < args.depth:
        previous_frontier = frontier
        children: list[FrontierCandidate] = []
        interrupted = False
        improved = False
        pivot_nodes: list[FrontierCandidate] = []
        pivot_improved = False
        pivot_phase_start = budget.proposals
        pivot_parent_count = min(2, len(frontier))
        for parent_index, pivot_parent in enumerate(frontier[:pivot_parent_count]):
            phase_remaining = args.pivot_proposal_limit - (budget.proposals - pivot_phase_start)
            if phase_remaining <= 0 or not budget.available():
                break
            parents_left = pivot_parent_count - parent_index
            parent_cap = max(1, phase_remaining // max(1, parents_left))
            parent_nodes, parent_improved = search_pivot_successors(
                pivot_parent, parent_cap)
            pivot_nodes.extend(parent_nodes)
            if parent_improved:
                pivot_improved = True
                break
        for pivot_node in sorted(pivot_nodes, key=lambda item: item.matches, reverse=True):
            if promote_frontier_candidate(pivot_node, "cooperative_route_frontier"):
                pivot_improved = True
                break
        for pivot_node in pivot_nodes:
            existing_index = next((index for index, item in enumerate(children)
                                   if item.state_hash == pivot_node.state_hash), None)
            if existing_index is not None:
                if pivot_node.target_progress and not children[existing_index].target_progress:
                    children[existing_index] = pivot_node
            elif pivot_node.target_progress or pivot_node.state_hash not in visited:
                visited.add(pivot_node.state_hash)
                children.append(pivot_node)
        if pivot_improved:
            improved = True
        print(f"{args.problem}: target-pivot phase searched {min(pivot_parent_count, parent_index + 1) if frontier else 0} "
              f"frontier parents and produced {len(pivot_nodes)} focus-progress states; proposals="
              f"{budget.proposals}", flush=True)
        for parent in frontier:
            if improved:
                break
            if not budget.available():
                interrupted = True
                break
            parent_assignments = bridge.assignments_for_state(
                parent.state[0], cube_types, target_sets)
            helpers = candidate_helpers(parent.state, focus_ids, args.focus_radius,
                                        args.helpers_per_focus, args.global_helper_limit,
                                        cube_types, target_sets, parent_assignments)
            # Search joint helper/focus moves directly. The older macro shortcut
            # routed a focus while freezing every other cube; that cannot cross
            # a chain where a helper must move again during the focus route.
            action_cubes = sorted(set(helpers).union(focus_ids))
            for action_cube in action_cubes:
                if not budget.available():
                    interrupted = True
                    break
                possible, cskip, gskip = base.predicted_legal_moves(parent.state, action_cube)
                budget.prefiltered_connectivity += cskip
                budget.prefiltered_geometry += gskip
                for move_id in possible:
                    if not budget.available():
                        interrupted = True
                        break
                    branch = base.restore(parent.state)
                    budget.context = "global_joint_move"
                    if budget.apply(branch, action_cube, int(move_id)) != 1:
                        continue
                    state = base.snapshot(branch)
                    key = base.state_hash(state[0])
                    if key in visited:
                        continue
                    visited.add(key)
                    relative = parent.relative_moves + ((action_cube, int(move_id)),)
                    child = make_candidate(parent, state, relative, action_cube,
                                           cube_types, target_sets)
                    children.append(child)
                    if child.matches > best_matches:
                        candidate = root_moves + list(relative)
                        if len(candidate) > command_limit:
                            raise RuntimeError("Joint move path exceeded the official command limit.")
                        replayed, _ = base.replay(initial, candidate)
                        if not np.array_equal(replayed.cube_position, state[0]):
                            raise RuntimeError("Joint-move candidate differs from independent replay.")
                        fit = float(udp.fitness(base.make_chromosome(candidate))[0])
                        fitness_calls += 1
                        if not np.array_equal(udp.final_cube_positions, replayed.cube_position):
                            raise RuntimeError("Official UDP state differs from joint-move replay.")
                        best_moves = candidate
                        best_positions = replayed.cube_position.copy()
                        best_matches = child.matches
                        best_fitness = fit
                        best_witness = {"kind": "direct_joint_move",
                                        "moves_from_warm_start": [list(m) for m in relative],
                                        "frontier_depth": depth + 1}
                        attempts.append({"status": "verified_joint_move_improvement",
                                         "matches": best_matches,
                                         "moves_from_warm_start": [list(m) for m in relative]})
                        print(f"{args.problem}: global joint search improved to "
                              f"{best_matches}/{len(initial)} at depth {depth + 1}; "
                              f"proposals={budget.proposals}", flush=True)
                        save_best("verified_joint_move_improvement")
                        improved = True
                        break
                if interrupted or improved:
                    break
            if interrupted or improved:
                break
        if improved:
            rebase_after_verified_improvement()
            save_frontier("rebased_after_verified_improvement")
            continue
        if interrupted:
            stop_reason = "proposal_or_time_limit"
            # A partial layer is still useful search work. Retain a beam from
            # its already-discovered legal children instead of discarding them
            # and replaying the same action proposals after restart.
            if children:
                depth += 1
                frontier = score_candidate_beam(children, args.beam_width, rng,
                                                focus_ids, cube_types, target_sets,
                                                focus_goal_map, assignment_cache, dependency_cache)
            else:
                frontier = previous_frontier
            save_frontier("budget_stopped_during_depth")
            break
        if not children:
            stop_reason = "frontier_exhausted"
            break
        depth += 1
        frontier = score_candidate_beam(children, args.beam_width, rng,
                                        focus_ids, cube_types, target_sets,
                                        focus_goal_map, assignment_cache, dependency_cache)
        save_frontier("completed_depth")
        print(f"{args.problem}: global beam depth={depth} nodes={len(frontier)} "
              f"best_matches={max(n.matches for n in frontier)} "
              f"best_open_cuts={max(n.opened_cuts for n in frontier)}", flush=True)

    # Independent final replay and official objective evaluation.
    final_sim, _ = base.replay(initial, best_moves)
    if not np.array_equal(final_sim.cube_position, best_positions):
        raise RuntimeError("Final global-search chromosome does not replay to saved positions.")
    final_fit = float(udp.fitness(base.make_chromosome(best_moves))[0])
    fitness_calls += 1
    if not np.array_equal(udp.final_cube_positions, final_sim.cube_position):
        raise RuntimeError("Final global-search UDP evaluation differs from replay.")
    best_fitness = final_fit
    result_path = save_best(stop_reason)
    print(f"{args.problem}: {best_matches}/{len(initial)}; commands={len(best_moves)}/{command_limit}; "
          f"proposals={budget.proposals}; accepted={budget.accepted}; rejected={budget.rejected}; "
          f"fitness={final_fit:.12f}; replay=PASS; "
          f"complete={base.complete_match(final_sim.cube_position,cube_types,targets,target_types)}", flush=True)
    return result_path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = run(args)
    print(f"Saved {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
