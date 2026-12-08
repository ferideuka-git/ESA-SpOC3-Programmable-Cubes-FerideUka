"""Dependency-based temporary relocation planning for ESA SpOC-3 cubes.

The planner treats a blocked same-type target as a sequence-planning task:
temporarily relocate candidate blockers using simulator-validated routes, try
the target cube route in the changed structure, then restore displaced cubes
where possible. A blocker dependency is recorded only after a legal relocation
changes the target route search (or its reachable frontier).
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime, timezone
import itertools
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
ESA_CHALLENGE_DIR = PROJECT_DIR / "SpOC3-main" / "Challenge 3 Programmable Cubes"
sys.path.insert(0, str(ESA_CHALLENGE_DIR))

from advanced_optimizer import _global_assignment  # noqa: E402
from programmable_cubes_UDP import (  # noqa: E402
    ProgrammableCubes,
    check_connectivity_of_cubes,
    programmable_cubes_UDP,
)


PROBLEMS = ("ISS", "JWST", "Enterprise")
OFFSETS_6 = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


@dataclass(frozen=True)
class TargetTask:
    cube_id: int
    cube_type: int
    goal: tuple[int, int, int]
    manhattan: int
    wrong_occupant: int
    local_occupancy: int
    score: float


@dataclass(frozen=True)
class ParkRecord:
    cube_id: int
    original: tuple[int, int, int]
    parked_at: tuple[int, int, int]
    was_exact: bool


@dataclass
class RouteResult:
    path: tuple[tuple[int, int], ...] | None
    positions: np.ndarray | None
    visited_positions: tuple[tuple[int, int, int], ...]
    best_distance: int
    expanded: int
    found: bool
    stopped_by_budget: bool = False


@dataclass
class DependencyState:
    positions: np.ndarray
    moves: tuple[tuple[int, int], ...]
    parked: tuple[ParkRecord, ...]
    expanded_blockers: frozenset[int]
    route: RouteResult
    digest: bytes


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plan legal blocker relocations and target routes using the ESA simulator."
    )
    parser.add_argument("--problem", choices=PROBLEMS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--start-result", type=Path, required=True,
                        help="Previously verified warm-start JSON for this scenario.")
    parser.add_argument("--max-proposals", type=int, default=3000)
    parser.add_argument("--time-limit-seconds", type=float, default=180.0)
    parser.add_argument("--max-route-nodes", type=int, default=32)
    parser.add_argument("--max-route-depth", type=int, default=8)
    parser.add_argument("--max-parking-nodes", type=int, default=32)
    parser.add_argument("--max-parking-depth", type=int, default=7)
    parser.add_argument("--max-plan-nodes", type=int, default=12)
    parser.add_argument("--max-dependency-depth", type=int, default=3)
    parser.add_argument("--max-blocker-candidates", type=int, default=8)
    parser.add_argument("--parking-alternatives", type=int, default=2)
    parser.add_argument("--max-plan-attempts", type=int, default=100)
    parser.add_argument("--output-root", type=Path,
                        default=PROJECT_DIR / "results" / "dependency_relocation_runs")
    args = parser.parse_args(argv)
    positive = (
        args.max_proposals, args.max_route_nodes, args.max_route_depth,
        args.max_parking_nodes, args.max_parking_depth, args.max_plan_nodes,
        args.max_dependency_depth, args.max_blocker_candidates,
        args.parking_alternatives, args.max_plan_attempts,
    )
    if min(positive) < 1 or args.time_limit_seconds <= 0:
        parser.error("Search limits and time limit must be positive")
    if args.max_dependency_depth > 5:
        parser.error("--max-dependency-depth is capped at 5 to bound restoration permutations")
    return args


def _digest(
    positions: np.ndarray,
    parked: tuple[ParkRecord, ...] = (),
    expanded_blockers: frozenset[int] = frozenset(),
) -> bytes:
    state = np.ascontiguousarray(positions).view(np.uint8).tobytes()
    # Canonicalize records so a different exploration order does not create a
    # false new state. Expanded blockers affect future search options.
    park_key = repr(tuple(sorted(
        (p.cube_id, p.original, p.parked_at) for p in parked
    ))).encode("ascii")
    expanded_key = repr(tuple(sorted(expanded_blockers))).encode("ascii")
    import hashlib
    return hashlib.blake2b(state + park_key + expanded_key, digest_size=16).digest()


def _flat(moves: list[tuple[int, int]] | tuple[tuple[int, int], ...]) -> np.ndarray:
    return np.asarray([v for pair in moves for v in pair] + [-1], dtype=np.int64)


def _extract_moves(chromosome: list[int] | np.ndarray) -> list[tuple[int, int]]:
    flat = np.asarray(chromosome, dtype=np.int64)
    stop_indices = np.flatnonzero(flat == -1)
    if len(stop_indices) == 0:
        raise ValueError("Warm-start chromosome has no ESA STOP marker (-1).")
    stop = int(stop_indices[0])
    if stop % 2:
        raise ValueError("Warm-start STOP marker is not at a cube-id position.")
    if (stop % 2) != 0:
        raise ValueError("Invalid chromosome pair layout.")
    return [(int(flat[i]), int(flat[i + 1])) for i in range(0, stop, 2)]


def _replay(initial: np.ndarray, moves: list[tuple[int, int]]) -> np.ndarray:
    simulator = ProgrammableCubes(initial.copy())
    for step, (cube_id, move_id) in enumerate(moves):
        if simulator.apply_single_update_step(cube_id, move_id, step=step) != 1:
            raise RuntimeError(f"Replay rejected command {step}: cube {cube_id}, move {move_id}.")
    return simulator.cube_position.copy()


def _matches_by_type(
    positions: np.ndarray,
    cube_types: np.ndarray,
    targets_by_type: list[np.ndarray],
    target_sets: list[set[tuple[int, int, int]]],
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for cube_type, targets in enumerate(targets_by_type):
        actual = {
            tuple(map(int, positions[i]))
            for i in np.flatnonzero(cube_types == cube_type)
        }
        correct = len(actual & target_sets[cube_type])
        result[str(cube_type)] = {
            "cubes": int(np.count_nonzero(cube_types == cube_type)),
            "target_positions": len(targets),
            "correct": correct,
            "incorrect": len(targets) - correct,
            "all_positions_match": actual == target_sets[cube_type],
        }
    return result


def _match_count(
    positions: np.ndarray,
    cube_types: np.ndarray,
    target_sets: list[set[tuple[int, int, int]]],
) -> int:
    return int(sum(
        tuple(map(int, positions[i])) in target_sets[int(cube_types[i])]
        for i in range(len(positions))
    ))


def _assignment(
    positions: np.ndarray,
    cube_types: np.ndarray,
    targets_by_type: list[np.ndarray],
    target_index_by_type: list[dict[tuple[int, int, int], int]],
) -> tuple[int, int, np.ndarray]:
    return _global_assignment(positions, cube_types, targets_by_type, target_index_by_type)


def _target_tasks(
    positions: np.ndarray,
    cube_types: np.ndarray,
    targets_by_type: list[np.ndarray],
    target_index_by_type: list[dict[tuple[int, int, int], int]],
    all_target_types: dict[tuple[int, int, int], int],
    rng: np.random.Generator,
) -> list[TargetTask]:
    """Build same-type target tasks; geometry only prioritizes tasks, not blockers."""
    _, _, assigned = _assignment(positions, cube_types, targets_by_type, target_index_by_type)
    occupancy = {tuple(map(int, p)): i for i, p in enumerate(positions)}
    tasks: list[TargetTask] = []
    for cube_id, target_point in enumerate(assigned):
        goal = tuple(map(int, target_point))
        if tuple(map(int, positions[cube_id])) == goal:
            continue
        cube_type = int(cube_types[cube_id])
        occupant = occupancy.get(goal)
        wrong_occupant = int(
            occupant is not None and int(cube_types[occupant]) != cube_type
        )
        local_occupancy = sum(
            int(np.max(np.abs(positions[i] - np.asarray(goal))) <= 2)
            for i in range(len(positions))
            if i != cube_id
        )
        manhattan = int(np.abs(positions[cube_id] - np.asarray(goal)).sum())
        # Wrong occupants and crowded goal shells rise in priority, but whether
        # any particular cube blocks a route is verified later with legal routes.
        score = 40.0 * wrong_occupant + 1.25 * local_occupancy - 0.08 * manhattan
        score += 0.001 * rng.random()
        tasks.append(TargetTask(
            cube_id=cube_id,
            cube_type=cube_type,
            goal=goal,
            manhattan=manhattan,
            wrong_occupant=wrong_occupant,
            local_occupancy=local_occupancy,
            score=score,
        ))
    tasks.sort(key=lambda task: task.score, reverse=True)
    return tasks


class DependencyRelocationPlanner:
    def __init__(
        self,
        args: argparse.Namespace,
        initial: np.ndarray,
        cube_types: np.ndarray,
        targets_by_type: list[np.ndarray],
        target_index_by_type: list[dict[tuple[int, int, int], int]],
        target_sets: list[set[tuple[int, int, int]]],
        target_type_at: dict[tuple[int, int, int], int],
        command_limit: int,
        started: float,
    ) -> None:
        self.args = args
        self.initial = initial
        self.cube_types = cube_types
        self.targets_by_type = targets_by_type
        self.target_index_by_type = target_index_by_type
        self.target_sets = target_sets
        self.target_type_at = target_type_at
        self.command_limit = command_limit
        self.started = started
        self.rng = np.random.default_rng(args.seed)
        self.simulator = ProgrammableCubes(initial.copy())
        self.stats: dict[str, Any] = {
            "proposals": 0,
            "legal_proposals": 0,
            "rejected_proposals": 0,
            "connectivity_rejections": 0,
            "collision_or_pivot_rejections": 0,
            "internal_inverse_calls": 0,
            "internal_inverse_failures": 0,
            "parking_prefix_replay_calls": 0,
            "parking_prefix_replay_failures": 0,
            "dependency_route_checks_after_moves": 0,
            "route_searches": 0,
            "route_nodes_expanded": 0,
            "parking_searches": 0,
            "parking_nodes_expanded": 0,
            "restore_searches": 0,
            "restore_nodes_expanded": 0,
            "dependency_states_expanded": 0,
            "blocker_candidates_considered": 0,
            "plans_attempted": 0,
            "complete_target_sequences": 0,
            "successful_sequences": 0,
            "failed_sequences": 0,
            "failed_sequence_reasons": {},
            "dependency_edges": [],
            "dependency_cycles": [],
            "dependency_history": [],
            "accepted_plans": [],
            "parking_locations_selected": [],
            "restored_blockers": 0,
            "retained_unrestored_blockers": 0,
            "phase_proposals": {"target_route": 0, "temporary_parking": 0, "restore": 0},
            "phase_legal": {"target_route": 0, "temporary_parking": 0, "restore": 0},
            "phase_rejected": {"target_route": 0, "temporary_parking": 0, "restore": 0},
        }
        self.edge_pairs: set[tuple[int, int]] = set()
        self.edge_evidence: dict[tuple[int, int], list[dict[str, Any]]] = {}
        self.route_cache: dict[tuple[bytes, int, tuple[int, int, int], str], RouteResult] = {}
        self.parking_cache: dict[tuple[Any, ...], list[tuple[tuple[tuple[int, int], ...], np.ndarray, tuple[int, int, int], float]]] = {}

    def _time_left(self) -> bool:
        return perf_counter() - self.started < self.args.time_limit_seconds

    def _can_probe(self) -> bool:
        return self.stats["proposals"] < self.args.max_proposals and self._time_left()

    def _failure(self, reason: str) -> None:
        counts = self.stats["failed_sequence_reasons"]
        counts[reason] = counts.get(reason, 0) + 1

    def _proposal(self, simulator: ProgrammableCubes, cube_id: int, move_id: int, phase: str) -> int | None:
        if not self._can_probe():
            return None
        can_detach = bool(check_connectivity_of_cubes(simulator.cube_neighbours, cube_id))
        self.stats["proposals"] += 1
        self.stats["phase_proposals"][phase] += 1
        result = int(simulator.apply_single_update_step(cube_id, move_id))
        if result == 1:
            self.stats["legal_proposals"] += 1
            self.stats["phase_legal"][phase] += 1
        else:
            self.stats["rejected_proposals"] += 1
            self.stats["phase_rejected"][phase] += 1
            if can_detach:
                self.stats["collision_or_pivot_rejections"] += 1
            else:
                self.stats["connectivity_rejections"] += 1
        return result

    def _successors(
        self,
        positions: np.ndarray,
        cube_id: int,
        phase: str,
    ) -> list[tuple[int, np.ndarray]]:
        """Enumerate legal single-cube actions; reverse each probe to restore state."""
        parent = np.asarray(positions, dtype=np.int64)
        self.simulator.reset(parent.copy())
        successors: list[tuple[int, np.ndarray]] = []
        for move_id in range(6):
            result = self._proposal(self.simulator, cube_id, move_id, phase)
            if result is None:
                break
            if result == 0:
                continue
            child = self.simulator.cube_position.copy()
            successors.append((move_id, child))
            # CubeMoveset defines each paired command as the inverse rotation.
            # The inverse is applied by the official simulator; reset is a safe
            # fallback if a data inconsistency ever breaks reversibility.
            self.stats["internal_inverse_calls"] += 1
            undo = int(self.simulator.apply_single_update_step(cube_id, move_id ^ 1))
            if undo != 1 or not np.array_equal(self.simulator.cube_position, parent):
                self.stats["internal_inverse_failures"] += 1
                self.simulator.reset(parent.copy())
        return successors

    def _route_search(
        self,
        start_positions: np.ndarray,
        cube_id: int,
        goal: tuple[int, int, int],
        phase: str = "target_route",
    ) -> RouteResult:
        """BFS through legal pivot states for one cube, holding all others fixed."""
        if phase == "target_route":
            self.stats["route_searches"] += 1
            node_limit, depth_limit = self.args.max_route_nodes, self.args.max_route_depth
        elif phase == "restore":
            self.stats["restore_searches"] += 1
            node_limit, depth_limit = self.args.max_route_nodes, self.args.max_route_depth
        else:
            self.stats["parking_searches"] += 1
            node_limit, depth_limit = self.args.max_parking_nodes, self.args.max_parking_depth

        start_key = tuple(map(int, start_positions[cube_id]))
        goal_key = tuple(map(int, goal))
        cache_key = (_digest(start_positions), cube_id, goal_key, phase)
        if phase != "temporary_parking" and cache_key in self.route_cache:
            return self.route_cache[cache_key]
        queue = deque([(np.asarray(start_positions, dtype=np.int64).copy(), tuple())])
        visited = {start_key}
        frontier_points = [start_key]
        best_distance = int(np.abs(np.asarray(start_key) - np.asarray(goal_key)).sum())
        expanded = 0
        stopped = False
        while queue and expanded < node_limit and self._can_probe():
            positions, path = queue.popleft()
            point = tuple(map(int, positions[cube_id]))
            distance = int(np.abs(np.asarray(point) - np.asarray(goal_key)).sum())
            best_distance = min(best_distance, distance)
            if point == goal_key:
                result = RouteResult(path, positions.copy(), tuple(frontier_points), 0, expanded, True, False)
                if phase != "temporary_parking":
                    self.route_cache[cache_key] = result
                return result
            if len(path) >= depth_limit:
                continue
            expanded += 1
            if phase == "target_route":
                self.stats["route_nodes_expanded"] += 1
            elif phase == "restore":
                self.stats["restore_nodes_expanded"] += 1
            else:
                self.stats["parking_nodes_expanded"] += 1
            successors = self._successors(positions, cube_id, phase)
            for move_id, child in successors:
                child_key = tuple(map(int, child[cube_id]))
                if child_key in visited:
                    continue
                visited.add(child_key)
                frontier_points.append(child_key)
                queue.append((child, path + ((cube_id, move_id),)))
            if not self._can_probe():
                stopped = True
                break
        result = RouteResult(None, None, tuple(frontier_points), best_distance, expanded, False, stopped)
        if phase != "temporary_parking":
            self.route_cache[cache_key] = result
        return result

    def _parking_routes(
        self,
        positions: np.ndarray,
        cube_id: int,
        focus_goal: tuple[int, int, int],
        active_goals: set[tuple[int, int, int]],
    ) -> list[tuple[tuple[tuple[int, int], ...], np.ndarray, tuple[int, int, int], float]]:
        """Find legal parking endpoints, preferring cells that preserve target access."""
        state_key = _digest(positions)
        # Endpoint rankings depend on the active goals and focus goal.
        cache_key = (
            state_key,
            cube_id,
            focus_goal,
            tuple(sorted(active_goals)),
            self.args.max_parking_nodes,
            self.args.max_parking_depth,
            self.args.parking_alternatives,
        )
        if cache_key in self.parking_cache:
            return self.parking_cache[cache_key]
        queue = deque([(np.asarray(positions, dtype=np.int64).copy(), tuple())])
        start = tuple(map(int, positions[cube_id]))
        visited = {start}
        candidates: list[tuple[float, tuple[tuple[int, int], ...], np.ndarray, tuple[int, int, int]]] = []
        expanded = 0
        while queue and expanded < self.args.max_parking_nodes and self._can_probe():
            current, path = queue.popleft()
            point = tuple(map(int, current[cube_id]))
            if path:
                type_targets = self.target_sets[int(self.cube_types[cube_id])]
                # Parking quality combines target-shell pressure, whether it
                # accidentally completes a same-type target, move availability,
                # target-cell type, and route length. Legal reachability was
                # already checked by BFS. Target cells are penalized, not banned:
                # a vacant target may be the only safe temporary location.
                pressure = sum(
                    1 for target in active_goals
                    if max(abs(target[a] - point[a]) for a in range(3)) <= 2
                )
                exact_gain = int(point in type_targets)
                target_type = self.target_type_at.get(point)
                wrong_type_target = target_type is not None and target_type != int(self.cube_types[cube_id])
                unfilled_same_type_target = point in active_goals and bool(exact_gain)
                goal_shell = sum(
                    1 for off in OFFSETS_6
                    if (focus_goal[0] + off[0], focus_goal[1] + off[1], focus_goal[2] + off[2]) == point
                )
                score = (
                    6.0 * exact_gain
                    - 3.0 * pressure
                    - 0.5 * goal_shell
                    - 0.05 * len(path)
                    - 20.0 * int(wrong_type_target)
                    - 2.0 * int(unfilled_same_type_target)
                )
                candidates.append((score, path, current.copy(), point))
            if len(path) >= self.args.max_parking_depth:
                continue
            expanded += 1
            self.stats["parking_nodes_expanded"] += 1
            for move_id, child in self._successors(current, cube_id, "temporary_parking"):
                child_key = tuple(map(int, child[cube_id]))
                if child_key in visited:
                    continue
                visited.add(child_key)
                queue.append((child, path + ((cube_id, move_id),)))
            if not self._can_probe():
                break
        candidates.sort(key=lambda item: (item[0], -len(item[1])), reverse=True)
        selected: list[tuple[tuple[tuple[int, int], ...], np.ndarray, tuple[int, int, int], float]] = []
        endpoints: set[tuple[int, int, int]] = set()
        for score, path, final_positions, endpoint in candidates:
            if endpoint in endpoints:
                continue
            endpoints.add(endpoint)
            selected.append((path, final_positions, endpoint, score))
            if len(selected) >= self.args.parking_alternatives:
                break
        self.parking_cache[cache_key] = selected
        return selected

    def _blocker_candidates(
        self,
        positions: np.ndarray,
        task: TargetTask,
        route: RouteResult,
        parked_ids: set[int],
        failed_blocker_ids: set[int],
    ) -> list[int]:
        """Rank suspects from simulator reachability frontiers; confirm by planning."""
        occupancy = {tuple(map(int, point)): i for i, point in enumerate(positions)}
        candidate_scores: dict[int, float] = {}
        mover = task.cube_id
        goal_array = np.asarray(task.goal)
        wrong_occupant = occupancy.get(task.goal)
        if wrong_occupant is not None and int(self.cube_types[wrong_occupant]) != task.cube_type:
            candidate_scores[wrong_occupant] = 1000.0

        # The simulator's surroundings are distance < 3.5, the same neighborhood
        # its pivot collision test examines. These cubes are candidates only;
        # none is called a blocker until a legal relocation changes route search.
        self.simulator.reset(np.asarray(positions).copy())
        spatial_ids = set(map(int, self.simulator.cube_surroundings[mover]))
        for cube_id, point in enumerate(positions):
            if cube_id == mover or cube_id in parked_ids:
                continue
            d_goal = int(np.abs(point - goal_array).sum())
            d_mover = int(np.abs(point - positions[mover]).sum())
            d_frontier = min(
                (int(np.abs(point - np.asarray(frontier)).sum()) for frontier in route.visited_positions),
                default=99,
            )
            if cube_id in spatial_ids or d_goal <= 4 or d_frontier <= 4:
                exact = tuple(map(int, point)) in self.target_sets[int(self.cube_types[cube_id])]
                score = 12.0 * (cube_id in spatial_ids)
                score += max(0, 5 - d_goal) * 2.0
                score += max(0, 5 - d_frontier) * 1.5
                score += max(0, 4 - d_mover) * 0.25
                score += 5.0 * exact
                if cube_id in failed_blocker_ids:
                    score += 3.0
                candidate_scores[cube_id] = max(candidate_scores.get(cube_id, 0.0), score)
        ids = sorted(candidate_scores, key=lambda i: (candidate_scores[i], -i), reverse=True)
        return ids[:self.args.max_blocker_candidates]

    def _active_goals_for_state(self, positions: np.ndarray) -> set[tuple[int, int, int]]:
        """Recompute unfilled target cells after every relocation state change."""
        occupied_by_type = [
            {
                tuple(map(int, positions[i]))
                for i in np.flatnonzero(self.cube_types == cube_type)
            }
            for cube_type in range(len(self.targets_by_type))
        ]
        return {
            tuple(map(int, point))
            for cube_type, targets in enumerate(self.targets_by_type)
            for point in targets
            if tuple(map(int, point)) not in occupied_by_type[cube_type]
        }

    def _replay_parking_prefixes(
        self,
        start_positions: np.ndarray,
        path: tuple[tuple[int, int], ...],
    ) -> list[np.ndarray]:
        """Replay a legal parking route and expose every intermediate state."""
        self.simulator.reset(np.asarray(start_positions, dtype=np.int64).copy())
        prefixes: list[np.ndarray] = []
        for step, (cube_id, move_id) in enumerate(path):
            self.stats["parking_prefix_replay_calls"] += 1
            if self.simulator.apply_single_update_step(cube_id, move_id, step=step) != 1:
                self.stats["parking_prefix_replay_failures"] += 1
                raise RuntimeError(
                    f"Generated parking route failed legal replay at prefix step {step}."
                )
            prefixes.append(self.simulator.cube_position.copy())
        return prefixes

    def _strong_components(self) -> list[list[int]]:
        graph: dict[int, list[int]] = {}
        for left, right in self.edge_pairs:
            graph.setdefault(left, []).append(right)
            graph.setdefault(right, [])
        index = 0
        stack: list[int] = []
        on_stack: set[int] = set()
        indices: dict[int, int] = {}
        low: dict[int, int] = {}
        components: list[list[int]] = []

        def visit(node: int) -> None:
            nonlocal index
            indices[node] = index
            low[node] = index
            index += 1
            stack.append(node)
            on_stack.add(node)
            for nxt in graph.get(node, []):
                if nxt not in indices:
                    visit(nxt)
                    low[node] = min(low[node], low[nxt])
                elif nxt in on_stack:
                    low[node] = min(low[node], indices[nxt])
            if low[node] == indices[node]:
                component: list[int] = []
                while True:
                    item = stack.pop()
                    on_stack.remove(item)
                    component.append(item)
                    if item == node:
                        break
                if len(component) > 1:
                    components.append(sorted(component))

        for node in graph:
            if node not in indices:
                visit(node)
        return components

    def _add_dependency(
        self,
        blocker_id: int,
        mover_id: int,
        task: TargetTask,
        evidence: str,
        before: RouteResult,
        after: RouteResult,
        parked_at: tuple[int, int, int],
        depth: int,
    ) -> None:
        edge = (blocker_id, mover_id)
        self.edge_pairs.add(edge)
        details = {
            "blocker_cube_id": blocker_id,
            "dependent_cube_id": mover_id,
            "target_type": task.cube_type,
            "target_position": list(task.goal),
            "evidence": evidence,
            "frontier_distance_before": before.best_distance,
            "frontier_distance_after": after.best_distance,
            "frontier_count_before": len(before.visited_positions),
            "frontier_count_after": len(after.visited_positions),
            "parked_at": list(parked_at),
            "dependency_depth": depth,
        }
        self.edge_evidence.setdefault(edge, []).append(details)
        if not any(
            existing["blocker_cube_id"] == blocker_id
            and existing["dependent_cube_id"] == mover_id
            and existing["target_position"] == list(task.goal)
            and existing["parked_at"] == list(parked_at)
            for existing in self.stats["dependency_edges"]
        ):
            self.stats["dependency_edges"].append(details)
        components = self._strong_components()
        for component in components:
            if component not in self.stats["dependency_cycles"]:
                self.stats["dependency_cycles"].append(component)

    def _route_improved(self, before: RouteResult, after: RouteResult) -> tuple[bool, str]:
        if after.found and not before.found:
            return True, "target route became reachable after legal blocker relocation"
        if after.best_distance < before.best_distance:
            return True, "legal relocation improved the reachable frontier distance"
        new_frontier = set(after.visited_positions) - set(before.visited_positions)
        if new_frontier:
            return True, (
                "legal relocation exposed new reachable cube positions "
                f"({len(new_frontier)} new frontier points)"
            )
        return False, "no observed route-frontier improvement"

    def _restore_variants(
        self,
        positions: np.ndarray,
        moves: tuple[tuple[int, int], ...],
        parked: tuple[ParkRecord, ...],
        baseline_matches: int,
    ) -> tuple[list[tuple[int, int]], np.ndarray, int, list[int], list[int]] | None:
        """Try restoration orders and subsets; only return a net match gain."""
        if not parked:
            matches = _match_count(positions, self.cube_types, self.target_sets)
            if matches > baseline_matches:
                return list(moves), positions.copy(), matches, [], []
            return None
        best: tuple[list[tuple[int, int]], np.ndarray, int, list[int], list[int]] | None = None
        orders = list(itertools.permutations(range(len(parked))))
        for order in orders:
            frontier = [(positions.copy(), list(moves), [], [])]
            for index in order:
                record = parked[index]
                next_frontier = []
                for current, current_moves, restored, left_parked in frontier:
                    if tuple(map(int, current[record.cube_id])) == record.original:
                        next_frontier.append((current, current_moves, restored + [record.cube_id], left_parked))
                        continue
                    # Keep the temporary location as an explicit branch even
                    # when restoring is legal; it may preserve access for a
                    # later blocker or target route.
                    next_frontier.append((
                        current,
                        current_moves,
                        restored,
                        left_parked + [record.cube_id],
                    ))
                    route = self._route_search(current, record.cube_id, record.original, "restore")
                    if route.found and route.path is not None and route.positions is not None:
                        next_frontier.append((
                            route.positions,
                            current_moves + list(route.path),
                            restored + [record.cube_id],
                            left_parked,
                        ))
                    else:
                        self._failure("blocker_restore_route_unavailable")
                frontier = next_frontier
            for current, current_moves, restored, left_parked in frontier:
                matches = _match_count(current, self.cube_types, self.target_sets)
                if matches <= baseline_matches:
                    continue
                candidate = (current_moves, current.copy(), matches, restored, left_parked)
                if best is None or (candidate[2], -len(candidate[0])) > (best[2], -len(best[0])):
                    best = candidate
        return best

    def _dependency_plan(
        self,
        start_positions: np.ndarray,
        task: TargetTask,
        start_route: RouteResult,
        baseline_matches: int,
    ) -> tuple[list[tuple[int, int]], np.ndarray, list[int], list[int]] | None:
        """Search legal blocker sequences, target route, then restoration variants."""
        root = DependencyState(
            positions=np.asarray(start_positions, dtype=np.int64).copy(),
            moves=(),
            parked=(),
            expanded_blockers=frozenset(),
            route=start_route,
            digest=_digest(start_positions),
        )
        queue: deque[DependencyState] = deque([root])
        seen = {root.digest}
        plan_nodes = 0
        best_plan = None
        while queue and plan_nodes < self.args.max_plan_nodes and self._can_probe():
            state = queue.popleft()
            plan_nodes += 1
            self.stats["dependency_states_expanded"] += 1
            if state.route.found and state.route.path is not None and state.route.positions is not None:
                self.stats["complete_target_sequences"] += 1
                target_moves = state.moves + state.route.path
                target_positions = state.route.positions.copy()
                restored = self._restore_variants(
                    target_positions, target_moves, state.parked, baseline_matches
                )
                if restored is not None:
                    moves, final_positions, matches, restored_ids, left_ids = restored
                    self.stats["successful_sequences"] += 1
                    if best_plan is None or (matches, -len(moves)) > (best_plan[2], -len(best_plan[0])):
                        best_plan = (moves, final_positions, matches, restored_ids, left_ids)
                    # The best route to this task was found; continue other queued
                    # blocker orders only while proposal/time budget remains.
                else:
                    self._failure("target_reached_but_no_net_match_gain_after_restoration")
                continue
            if len(state.parked) >= self.args.max_dependency_depth:
                self._failure("maximum_dependency_depth_reached")
                continue

            parked_ids = {record.cube_id for record in state.parked}
            active_goals = self._active_goals_for_state(state.positions)
            candidates = self._blocker_candidates(
                state.positions, task, state.route, parked_ids,
                set(state.expanded_blockers),
            )
            self.stats["blocker_candidates_considered"] += len(candidates)
            if not candidates:
                self._failure("no_blocker_candidates_from_reachable_frontier")
                continue
            any_child = False
            for blocker_id in candidates:
                if blocker_id in state.expanded_blockers or not self._can_probe():
                    continue
                current_point = tuple(map(int, state.positions[blocker_id]))
                was_exact = current_point in self.target_sets[int(self.cube_types[blocker_id])]
                parking_routes = self._parking_routes(
                    state.positions, blocker_id, task.goal, active_goals
                )
                if not parking_routes:
                    self._failure("no_safe_legal_parking_position")
                    continue
                for parking_path, _parked_positions, _endpoint, _parking_score in parking_routes:
                    # A long relocation may open a route at an intermediate
                    # position and close it again at the chosen parking endpoint.
                    # Replay every legal prefix and refresh the dependency edge
                    # against the target cube's route at that exact state.
                    prefix_positions = self._replay_parking_prefixes(
                        state.positions, parking_path
                    )
                    for prefix_length, parked_positions in enumerate(prefix_positions, start=1):
                        endpoint = tuple(map(int, parked_positions[blocker_id]))
                        record = ParkRecord(blocker_id, current_point, endpoint, was_exact)
                        parked_chain = state.parked + (record,)
                        self.stats["dependency_route_checks_after_moves"] += 1
                        route_after = self._route_search(
                            parked_positions, task.cube_id, task.goal, "target_route"
                        )
                        improved, evidence = self._route_improved(state.route, route_after)
                        if improved:
                            self._add_dependency(
                                blocker_id, task.cube_id, task, evidence,
                                state.route, route_after, endpoint, len(parked_chain),
                            )
                        self.stats["parking_locations_selected"].append({
                            "cube_id": blocker_id,
                            "from": list(current_point),
                            "to": list(endpoint),
                            "target_type": task.cube_type,
                            "target_position": list(task.goal),
                            "route_frontier_improved": improved,
                            "evidence": evidence,
                            "path_length": prefix_length,
                        })
                        child_moves = state.moves + parking_path[:prefix_length]
                        expanded_blockers = state.expanded_blockers | {blocker_id}
                        child = DependencyState(
                            positions=parked_positions.copy(),
                            moves=child_moves,
                            parked=parked_chain,
                            expanded_blockers=expanded_blockers,
                            route=route_after,
                            digest=_digest(parked_positions, parked_chain, expanded_blockers),
                        )
                        if child.digest not in seen:
                            seen.add(child.digest)
                            queue.append(child)
                            self.stats["plans_attempted"] += 1
                            any_child = True
            if not any_child and not self._can_probe():
                self._failure("proposal_or_time_budget_exhausted")
        if queue and plan_nodes >= self.args.max_plan_nodes:
            self._failure("dependency_plan_node_limit_reached")
        if best_plan is None:
            return None
        moves, positions, _matches, restored_ids, left_ids = best_plan
        return moves, positions, restored_ids, left_ids

    def plan_task(
        self,
        positions: np.ndarray,
        task: TargetTask,
        baseline_matches: int,
    ) -> tuple[list[tuple[int, int]], np.ndarray, list[int], list[int]] | None:
        self.stats["plans_attempted"] += 1
        route = self._route_search(positions, task.cube_id, task.goal, "target_route")
        if route.found and route.path is not None and route.positions is not None:
            self.stats["complete_target_sequences"] += 1
            matches = _match_count(route.positions, self.cube_types, self.target_sets)
            if matches > baseline_matches:
                self.stats["successful_sequences"] += 1
                return list(route.path), route.positions.copy(), [], []
            self._failure("direct_target_route_did_not_improve_global_matches")
            return None
        if not self._can_probe():
            self._failure("proposal_or_time_budget_exhausted")
            return None
        result = self._dependency_plan(positions, task, route, baseline_matches)
        if result is None:
            self._failure("no_net_improving_dependency_sequence")
        return result

    def graph_snapshot(self, macro: int) -> None:
        components = self._strong_components()
        outgoing: dict[str, list[int]] = {}
        for blocker, mover in self.edge_pairs:
            outgoing.setdefault(str(blocker), []).append(mover)
        self.stats["dependency_history"].append({
            "macro": macro,
            "edge_count": len(self.edge_pairs),
            "edges": [
                {"blocker_cube_id": b, "dependent_cube_id": m,
                 "evidence_count": len(self.edge_evidence.get((b, m), []))}
                for b, m in sorted(self.edge_pairs)
            ],
            "cycles": components,
            "blockers_enabling_multiple_cubes": {
                blocker: sorted(set(movers))
                for blocker, movers in outgoing.items() if len(set(movers)) > 1
            },
        })


def _new_run_dir(root: Path, problem: str, seed: int) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = root / f"dependency_relocation_{problem}_seed_{seed}_{stamp}"
    run_dir.mkdir()
    return run_dir


def _run(args: argparse.Namespace) -> Path:
    os.chdir(ESA_CHALLENGE_DIR)
    started = perf_counter()
    output_root = args.output_root if args.output_root.is_absolute() else PROJECT_DIR / args.output_root
    warm_path = args.start_result if args.start_result.is_absolute() else PROJECT_DIR / args.start_result
    warm = json.loads(warm_path.read_text(encoding="utf-8"))
    if warm.get("scenario") != args.problem:
        raise ValueError("Warm-start result belongs to another scenario.")
    udp = programmable_cubes_UDP(args.problem)
    setup = udp.setup
    command_limit = int(setup["max_cmds"])
    data_dir = Path(setup["path"])
    initial = np.load(data_dir / "Initial_Config.npy")
    cube_types = np.load(data_dir / "Initial_Cube_Types.npy")
    targets = np.load(data_dir / "Target_Config.npy")
    target_types = np.load(data_dir / "Target_Cube_Types.npy")
    type_count = int(setup["num_cube_types"])
    targets_by_type = [targets[target_types == typ] for typ in range(type_count)]
    target_sets = [
        {tuple(map(int, point)) for point in targets_by_type[typ]}
        for typ in range(type_count)
    ]
    target_index_by_type = [
        {tuple(map(int, point)): i for i, point in enumerate(targets_by_type[typ])}
        for typ in range(type_count)
    ]
    target_type_at = {
        tuple(map(int, point)): int(typ)
        for point, typ in zip(targets, target_types)
    }

    warm_moves = _extract_moves(warm["best"]["chromosome"])
    warm_positions = _replay(initial, warm_moves)
    if not np.array_equal(warm_positions, np.asarray(warm["best"]["final_positions"], dtype=np.int64)):
        raise RuntimeError("Warm-start replay differs from its saved final positions.")
    current_positions = warm_positions.copy()
    best_moves = list(warm_moves)
    current_matches = _match_count(current_positions, cube_types, target_sets)
    best_matches = current_matches
    baseline_fitness = float(udp.fitness(_flat([]))[0])
    planner = DependencyRelocationPlanner(
        args, initial, cube_types, targets_by_type, target_index_by_type,
        target_sets, target_type_at, command_limit, started,
    )
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = _new_run_dir(output_root, args.problem, args.seed)
    progress_path = run_dir / "progress.csv"
    checkpoint_path = run_dir / "best_checkpoint.json"
    progress_fields = [
        "macro", "task_cube_id", "cube_type", "target_position", "task_manhattan",
        "target_wrong_occupant", "target_local_occupancy", "route_directly_reachable",
        "blockers_tested", "relocation_prefixes_tested", "dependency_edges_added",
        "cycles_seen", "new_complete_target_routes",
        "restore_routes", "plan_status", "failure_reason",
        "commands_added", "start_matches", "candidate_matches", "best_matches",
        "proposals_total", "legal_total", "rejected_total", "elapsed_seconds",
    ]
    progress_rows: list[dict[str, Any]] = []
    attempted_tasks: set[tuple[bytes, int, tuple[int, int, int]]] = set()
    macro = 0
    stop_reason = "proposal_limit"
    while (
        planner._can_probe()
        and best_matches < len(initial)
        and macro < args.max_plan_attempts
    ):
        state_key = _digest(current_positions)
        tasks = _target_tasks(
            current_positions, cube_types, targets_by_type,
            target_index_by_type, target_type_at, planner.rng,
        )
        untried = [
            task for task in tasks
            if (state_key, task.cube_id, task.goal) not in attempted_tasks
        ]
        if not untried:
            stop_reason = "no_untried_target_tasks_in_current_state"
            break
        # Randomize only within the top-priority band; the seed reproducibly
        # changes exploration order without changing the ESA transition rules.
        band = untried[: min(8, len(untried))]
        task = band[int(planner.rng.integers(len(band)))]
        attempted_tasks.add((state_key, task.cube_id, task.goal))
        macro += 1
        matches_before = current_matches
        proposals_before = planner.stats["proposals"]
        edges_before = len(planner.edge_pairs)
        blockers_tested = 0
        relocation_prefixes_tested = 0
        parking_before = len(planner.stats["parking_locations_selected"])
        blocker_candidates_before = planner.stats["blocker_candidates_considered"]
        route_completions_before = planner.stats["complete_target_sequences"]
        restore_before = planner.stats["restore_searches"]
        direct_route = planner._route_search(current_positions, task.cube_id, task.goal, "target_route")
        # Reuse the direct route search result instead of repeating it.
        plan = None
        failure_reason = ""
        if direct_route.found and direct_route.path is not None and direct_route.positions is not None:
            planner.stats["plans_attempted"] += 1
            planner.stats["complete_target_sequences"] += 1
            if _match_count(direct_route.positions, cube_types, target_sets) > matches_before:
                planner.stats["successful_sequences"] += 1
                plan = (list(direct_route.path), direct_route.positions.copy(), [], [])
            else:
                failure_reason = "direct_target_route_did_not_improve_global_matches"
                planner._failure(failure_reason)
        elif planner._can_probe():
            # Dependency search starts with the already-computed unreachable route.
            plan = planner._dependency_plan(current_positions, task, direct_route, matches_before)
            blockers_tested = planner.stats["blocker_candidates_considered"] - blocker_candidates_before
            relocation_prefixes_tested = (
                len(planner.stats["parking_locations_selected"]) - parking_before
            )
            if plan is None:
                failure_reason = "no_net_improving_dependency_sequence"
                planner._failure(failure_reason)
        else:
            failure_reason = "proposal_or_time_budget_exhausted"
            planner._failure(failure_reason)

        status = "failed"
        commands_added = 0
        candidate_matches = matches_before
        if plan is not None:
            candidate_moves, candidate_positions, restored_ids, left_ids = plan
            candidate_matches = _match_count(candidate_positions, cube_types, target_sets)
            if candidate_matches <= matches_before:
                failure_reason = "candidate_did_not_increase_exact_type_aware_matches"
                planner._failure(failure_reason)
            elif len(best_moves) + len(candidate_moves) > command_limit:
                failure_reason = "ESA_command_limit_would_be_exceeded"
                planner._failure(failure_reason)
            else:
                # Independently replay this entire macro from the exact current
                # state. Only a successful replay can become the new global best.
                check = ProgrammableCubes(current_positions.copy())
                replay_ok = True
                for step, (cube_id, move_id) in enumerate(candidate_moves):
                    if check.apply_single_update_step(cube_id, move_id, step=step) != 1:
                        replay_ok = False
                        raise RuntimeError(f"Planned relocation macro rejected move {step} on replay.")
                if not np.array_equal(check.cube_position, candidate_positions):
                    raise RuntimeError("Planned macro replay differs from predicted positions.")
                best_moves.extend(candidate_moves)
                current_positions = candidate_positions.copy()
                current_matches = candidate_matches
                best_matches = current_matches
                commands_added = len(candidate_moves)
                status = "committed_global_match_improvement"
                attempted_tasks.clear()
                planner.stats["accepted_plans"].append({
                    "macro": macro,
                    "task_cube_id": task.cube_id,
                    "cube_type": task.cube_type,
                    "target_position": list(task.goal),
                    "start_matches": matches_before,
                    "end_matches": candidate_matches,
                    "commands_added": len(candidate_moves),
                    "restored_blocker_ids": restored_ids,
                    "retained_unrestored_blocker_ids": left_ids,
                    "moves": [list(move) for move in candidate_moves],
                    "replay_verified": replay_ok,
                })
                planner.stats["restored_blockers"] += len(restored_ids)
                planner.stats["retained_unrestored_blockers"] += len(left_ids)
                planner.route_cache.clear()
                planner.parking_cache.clear()
        if status == "failed" and not failure_reason:
            failure_reason = "no_plan_found"
        if status == "failed":
            # Count failed macro-level candidate sequences once; detailed
            # lower-level causes remain available in failed_sequence_reasons.
            planner.stats["failed_sequences"] += 1
        planner.graph_snapshot(macro)
        progress_rows.append({
            "macro": macro,
            "task_cube_id": task.cube_id,
            "cube_type": task.cube_type,
            "target_position": json.dumps(task.goal),
            "task_manhattan": task.manhattan,
            "target_wrong_occupant": task.wrong_occupant,
            "target_local_occupancy": task.local_occupancy,
            "route_directly_reachable": int(direct_route.found),
            "blockers_tested": blockers_tested,
            "relocation_prefixes_tested": relocation_prefixes_tested,
            "dependency_edges_added": len(planner.edge_pairs) - edges_before,
            "cycles_seen": len(planner.stats["dependency_cycles"]),
            "new_complete_target_routes": int(
                planner.stats["complete_target_sequences"] > route_completions_before
            ),
            "restore_routes": planner.stats["restore_searches"] - restore_before,
            "plan_status": status,
            "failure_reason": failure_reason,
            "commands_added": commands_added,
            "start_matches": matches_before,
            "candidate_matches": candidate_matches,
            "best_matches": best_matches,
            "proposals_total": planner.stats["proposals"],
            "legal_total": planner.stats["legal_proposals"],
            "rejected_total": planner.stats["rejected_proposals"],
            "elapsed_seconds": perf_counter() - started,
        })
        if not planner._can_probe():
            stop_reason = "time_limit" if not planner._time_left() else "proposal_limit"
            break
    else:
        if best_matches == len(initial):
            stop_reason = "full_target_match"
        elif macro >= args.max_plan_attempts:
            stop_reason = "plan_attempt_limit"
        elif planner.stats["proposals"] >= args.max_proposals:
            stop_reason = "proposal_limit"
        elif not planner._time_left():
            stop_reason = "time_limit"

    final_positions = _replay(initial, best_moves)
    if not np.array_equal(final_positions, current_positions):
        raise RuntimeError("Final replay differs from the planner's saved state.")
    final_chromosome = _flat(best_moves)
    official_fitness = float(udp.fitness(final_chromosome)[0])
    official_positions = np.asarray(udp.final_cube_positions, dtype=np.int64).copy()
    if not np.array_equal(official_positions, final_positions):
        raise RuntimeError("udp.fitness final positions differ from independent replay.")
    final_matches = _match_count(final_positions, cube_types, target_sets)
    if final_matches != best_matches:
        raise RuntimeError("Final type-aware match count differs from the saved planner best.")
    matches_by_type = _matches_by_type(final_positions, cube_types, targets_by_type, target_sets)
    full_target = all(item["all_positions_match"] for item in matches_by_type.values())
    elapsed = perf_counter() - started
    if planner.stats["proposals"] != planner.stats["legal_proposals"] + planner.stats["rejected_proposals"]:
        raise RuntimeError("Movement proposal accounting is inconsistent.")

    with progress_path.open("w", newline="", encoding="utf-8") as progress_file:
        import csv
        fields = list(progress_rows[0]) if progress_rows else [
            "macro", "task_cube_id", "cube_type", "target_position", "task_manhattan",
            "target_wrong_occupant", "target_local_occupancy", "route_directly_reachable",
            "blockers_tested", "relocation_prefixes_tested", "dependency_edges_added",
            "cycles_seen", "new_complete_target_routes", "restore_routes", "plan_status", "failure_reason",
            "commands_added", "start_matches", "candidate_matches", "best_matches",
            "proposals_total", "legal_total", "rejected_total", "elapsed_seconds",
        ]
        writer = csv.DictWriter(progress_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(progress_rows)

    result = {
        "algorithm": "Dependency-based blocker relocation and restoration planner",
        "scenario": args.problem,
        "seed": args.seed,
        "configuration": {
            "cube_count": len(initial),
            "cube_type_count": type_count,
            "initial_type_counts": {str(t): int(np.count_nonzero(cube_types == t)) for t in range(type_count)},
            "target_type_counts": {str(t): int(np.count_nonzero(target_types == t)) for t in range(type_count)},
            "initial_configuration_file": str((data_dir / "Initial_Config.npy").resolve()),
            "target_configuration_file": str((data_dir / "Target_Config.npy").resolve()),
            "official_command_limit": command_limit,
        },
        "warm_start": {
            "result_json": str(warm_path.resolve()),
            "correct_positions": int(warm["best"]["correct_positions"]),
            "accepted_commands": len(warm_moves),
            "replay_verified": True,
        },
        "parameters": {
            "max_proposals": args.max_proposals,
            "time_limit_seconds": args.time_limit_seconds,
            "max_route_nodes": args.max_route_nodes,
            "max_route_depth": args.max_route_depth,
            "max_parking_nodes": args.max_parking_nodes,
            "max_parking_depth": args.max_parking_depth,
            "max_plan_nodes": args.max_plan_nodes,
            "max_dependency_depth": args.max_dependency_depth,
            "max_blocker_candidates": args.max_blocker_candidates,
            "parking_alternatives": args.parking_alternatives,
            "max_plan_attempts": args.max_plan_attempts,
            "blocker_identification": "candidate cubes are selected from official simulator surroundings and target-route frontiers; a dependency is recorded only after a legal relocation changes route reachability/frontier",
            "parking_rule": "parking endpoints must be reachable by official moves; non-target cells and same-type target gains are preferred; target cells are penalized rather than categorically banned, with wrong-type target cells heavily penalized",
            "commit_rule": "commit only after a complete legal macro replay increases global exact position-and-type matches",
            "restoration": "try all bounded orders and restore/leave subsets for displaced blockers; retain only a net global match gain",
        },
        "initial": {
            "official_empty_chromosome_fitness": baseline_fitness,
            "warm_start_correct_positions": int(warm["best"]["correct_positions"]),
        },
        "best": {
            "fitness": official_fitness,
            "chromosome": final_chromosome.tolist(),
            "accepted_commands": len(best_moves),
            "commands_added_by_planner": len(best_moves) - len(warm_moves),
            "final_positions": official_positions.tolist(),
            "correct_positions": final_matches,
            "incorrect_positions": len(initial) - final_matches,
            "match_percent": 100.0 * final_matches / len(initial),
            "matches_by_cube_type": matches_by_type,
            "all_positions_and_types_match_target": bool(full_target),
            "independent_replay_all_moves_accepted": True,
            "manual_and_official_positions_match": True,
            "official_fitness_matches_saved": True,
        },
        "summary": {
            **planner.stats,
            "macros": macro,
            "stop_reason": stop_reason,
            "elapsed_seconds": elapsed,
            "official_fitness_evaluations": 2,
            "baseline_fitness_calls": 1,
            "final_fitness_verification_calls": 1,
            "proposal_accounting_consistent": True,
            "initial_match_count": int(warm["best"]["correct_positions"]),
            "final_match_count": final_matches,
            "net_match_improvement": final_matches - int(warm["best"]["correct_positions"]),
            "progress_csv": str(progress_path.resolve()),
        },
        "dependency_graph": {
            "edges": planner.stats["dependency_edges"],
            "cycles": planner.stats["dependency_cycles"],
            "history": planner.stats["dependency_history"],
            "blockers_enabling_multiple_cubes": {
                str(blocker): sorted({edge["dependent_cube_id"] for edge in planner.stats["dependency_edges"] if edge["blocker_cube_id"] == blocker})
                for blocker in sorted({edge["blocker_cube_id"] for edge in planner.stats["dependency_edges"]})
                if len({edge["dependent_cube_id"] for edge in planner.stats["dependency_edges"] if edge["blocker_cube_id"] == blocker}) > 1
            },
        },
        "progress_csv": str(progress_path.resolve()),
    }
    result_path = run_dir / f"{args.problem.lower()}_seed_{args.seed}.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    checkpoint_path.write_text(json.dumps({
        "scenario": args.problem,
        "seed": args.seed,
        "best_correct_positions": final_matches,
        "chromosome": final_chromosome.tolist(),
        "final_positions": official_positions.tolist(),
        "fitness": official_fitness,
        "result_json": str(result_path.resolve()),
    }, indent=2), encoding="utf-8")
    print(
        f"{args.problem} seed={args.seed}: {final_matches}/{len(initial)} "
        f"({100.0 * final_matches / len(initial):.2f}%), fitness={official_fitness:.12f}, "
        f"commands={len(best_moves)} (+{len(best_moves)-len(warm_moves)}), "
        f"proposals={planner.stats['proposals']} (legal={planner.stats['legal_proposals']}, "
        f"rejected={planner.stats['rejected_proposals']}), plans={planner.stats['plans_attempted']}, "
        f"dependencies={len(planner.edge_pairs)}, stop={stop_reason}, elapsed={elapsed:.1f}s"
    )
    print(f"Saved: {result_path}")
    return result_path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
