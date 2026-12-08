"""Parallel Goal-Directed Planner for the ESA SpOC-3 cube simulator.

The planner keeps a diverse beam of independent legal states. Each state is
expanded with short, simulator-validated relocation macro-actions. A macro may
temporarily lower exact matches when it makes additional same-type targets
reachable; the planner later commits only the best complete sequence found.
"""

from __future__ import annotations

import argparse
from collections import deque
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
from numba.typed import List as NumbaList

PROJECT_DIR = Path(__file__).resolve().parent
ESA_DIR = PROJECT_DIR / "SpOC3-main" / "Challenge 3 Programmable Cubes"
sys.path.insert(0, str(ESA_DIR))

from advanced_optimizer import _global_assignment  # noqa: E402
from programmable_cubes_UDP import (  # noqa: E402
    ProgrammableCubes,
    check_connectivity_of_cubes,
    programmable_cubes_UDP,
)


PROBLEMS = ("ISS", "JWST", "Enterprise")


@dataclass
class GoalTask:
    cube_id: int
    cube_type: int
    goal: tuple[int, int, int]
    distance: int
    wrong_occupant: bool
    priority: float


@dataclass
class Route:
    path: tuple[tuple[int, int], ...] | None
    positions: np.ndarray | None
    frontier: tuple[tuple[int, int, int], ...]
    expanded: int
    complete: bool = True


@dataclass
class BeamNode:
    positions: np.ndarray
    moves: tuple[tuple[int, int], ...]
    matches: int
    assignment_cost: int
    reachable_goals: int
    reachable_ids: tuple[int, ...]
    digest: bytes
    parent_digest: str
    macro: dict[str, Any] | None = None


@dataclass
class SimulatorSnapshot:
    positions: np.ndarray
    surroundings: tuple[np.ndarray, ...]
    neighbours: tuple[np.ndarray, ...]
    moveset: Any


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a diverse beam of goal-directed legal relocation macros."
    )
    parser.add_argument("--problem", choices=PROBLEMS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--start-result", type=Path, required=True,
                        help="Verified best-result JSON used as the warm start.")
    parser.add_argument("--max-proposals", type=int, default=2400)
    parser.add_argument("--time-limit-seconds", type=float, default=90.0)
    parser.add_argument("--beam-width", type=int, default=6)
    parser.add_argument("--max-beam-width", type=int, default=12)
    parser.add_argument("--max-generations", type=int, default=40)
    parser.add_argument("--proposals-per-node", type=int, default=1000)
    parser.add_argument("--focus-goals", type=int, default=4)
    parser.add_argument("--route-nodes", type=int, default=18)
    parser.add_argument("--route-depth", type=int, default=6)
    parser.add_argument("--macro-depth", type=int, default=2)
    parser.add_argument("--max-blockers", type=int, default=5)
    parser.add_argument("--max-macros-per-node", type=int, default=12)
    parser.add_argument("--stagnation-widen-after", type=int, default=3)
    parser.add_argument("--output-root", type=Path,
                        default=PROJECT_DIR / "results" / "parallel_goal_directed_runs")
    args = parser.parse_args(argv)
    positive = (
        args.max_proposals, args.beam_width, args.max_beam_width,
        args.max_generations, args.focus_goals, args.route_nodes,
        args.route_depth, args.macro_depth, args.max_blockers,
        args.max_macros_per_node, args.stagnation_widen_after,
        args.proposals_per_node,
    )
    if min(positive) < 1 or args.time_limit_seconds <= 0:
        parser.error("Search limits must be positive")
    if args.beam_width > args.max_beam_width:
        parser.error("--beam-width cannot exceed --max-beam-width")
    if args.max_beam_width > 32:
        parser.error("--max-beam-width is capped at 32 for bounded memory")
    if args.macro_depth > 4:
        parser.error("--macro-depth is capped at 4")
    return args


def _digest(positions: np.ndarray) -> bytes:
    raw = np.ascontiguousarray(positions, dtype=np.int64).view(np.uint8).tobytes()
    return hashlib.blake2b(raw, digest_size=16).digest()


def _flat(moves: tuple[tuple[int, int], ...] | list[tuple[int, int]]) -> np.ndarray:
    return np.asarray([v for pair in moves for v in pair] + [-1], dtype=np.int64)


def _extract_moves(chromosome: list[int] | np.ndarray) -> list[tuple[int, int]]:
    flat = np.asarray(chromosome, dtype=np.int64)
    stops = np.flatnonzero(flat == -1)
    if not len(stops):
        raise ValueError("Warm-start chromosome has no ESA STOP marker (-1).")
    stop = int(stops[0])
    if stop % 2 or stop != len(flat) - 1:
        raise ValueError("Warm-start chromosome has invalid cube/move/STOP layout.")
    return [(int(flat[i]), int(flat[i + 1])) for i in range(0, stop, 2)]


def _replay(initial: np.ndarray, moves: tuple[tuple[int, int], ...] | list[tuple[int, int]]) -> np.ndarray:
    simulator = ProgrammableCubes(initial.copy())
    for step, (cube_id, move_id) in enumerate(moves):
        if simulator.apply_single_update_step(cube_id, move_id, step=step) != 1:
            raise RuntimeError(f"Replay rejected command {step}: cube={cube_id}, move={move_id}.")
    return simulator.cube_position.copy()


def _exact_metrics(
    positions: np.ndarray,
    cube_types: np.ndarray,
    targets_by_type: list[np.ndarray],
    target_indices: list[dict[tuple[int, int, int], int]],
) -> tuple[int, int, np.ndarray]:
    return _global_assignment(positions, cube_types, targets_by_type, target_indices)


def _tasks(
    positions: np.ndarray,
    cube_types: np.ndarray,
    targets_by_type: list[np.ndarray],
    target_indices: list[dict[tuple[int, int, int], int]],
    target_frequency: np.ndarray,
    rng: np.random.Generator,
) -> list[GoalTask]:
    _, _, assigned = _exact_metrics(positions, cube_types, targets_by_type, target_indices)
    occupancy = {tuple(map(int, p)): i for i, p in enumerate(positions)}
    tasks: list[GoalTask] = []
    for cube_id, raw_goal in enumerate(assigned):
        goal = tuple(map(int, raw_goal))
        if tuple(map(int, positions[cube_id])) == goal:
            continue
        cube_type = int(cube_types[cube_id])
        occupant = occupancy.get(goal)
        wrong = occupant is not None and int(cube_types[occupant]) != cube_type
        distance = int(np.abs(positions[cube_id] - np.asarray(goal)).sum())
        rarity = 1.0 / max(1.0, float(target_frequency[cube_type]))
        crowded = sum(
            int(np.max(np.abs(positions[j] - np.asarray(goal))) <= 2)
            for j in range(len(positions)) if j != cube_id
        )
        priority = 100.0 * int(wrong) + 5.0 * rarity + 0.5 * crowded - 0.02 * distance
        priority += 1e-5 * rng.random()
        tasks.append(GoalTask(cube_id, cube_type, goal, distance, wrong, priority))
    tasks.sort(key=lambda t: t.priority, reverse=True)
    return tasks


def _target_sets(targets: np.ndarray, target_types: np.ndarray, type_count: int) -> list[set[tuple[int, int, int]]]:
    return [
        {tuple(map(int, point)) for point in targets[target_types == cube_type]}
        for cube_type in range(type_count)
    ]


class ParallelGoalDirectedPlanner:
    def __init__(
        self,
        args: argparse.Namespace,
        initial: np.ndarray,
        cube_types: np.ndarray,
        targets_by_type: list[np.ndarray],
        target_indices: list[dict[tuple[int, int, int], int]],
        target_sets: list[set[tuple[int, int, int]]],
        target_types_at: dict[tuple[int, int, int], int],
        started: float,
    ) -> None:
        self.args = args
        self.initial = initial
        self.cube_types = cube_types
        self.targets_by_type = targets_by_type
        self.target_indices = target_indices
        self.target_sets = target_sets
        self.target_types_at = target_types_at
        self.started = started
        self.rng = np.random.default_rng(args.seed)
        self.simulator = ProgrammableCubes(initial.copy())
        self.stats: dict[str, Any] = {
            "proposals": 0,
            "node_proposals": 0,
            "legal_proposals": 0,
            "rejected_proposals": 0,
            "connectivity_rejections": 0,
            "collision_or_pivot_rejections": 0,
            "internal_inverse_calls": 0,
            "internal_inverse_failures": 0,
            "internal_path_move_calls": 0,
            "internal_path_move_failures": 0,
            "simulator_resets": 0,
            "simulator_snapshot_loads": 0,
            "simulator_snapshots_stored": 0,
            "simulator_snapshot_evictions": 0,
            "warm_start_replay_moves": 0,
            "route_searches": 0,
            "route_cache_hits": 0,
            "route_nodes_expanded": 0,
            "parking_searches": 0,
            "parking_nodes_expanded": 0,
            "state_evaluations": 0,
            "reachability_checks": 0,
            "reachability_cache_hits": 0,
            "macro_actions_generated": 0,
            "macro_actions_pruned": 0,
            "beam_nodes_expanded": 0,
            "proposal_slices": [],
            "generations": 0,
            "unique_states_seen": 0,
            "duplicate_states_skipped": 0,
            "best_updates": [],
            "progress": [],
            "failure_reasons": {},
            "phase_proposals": {"goal_route": 0, "temporary_macro": 0},
            "phase_legal": {"goal_route": 0, "temporary_macro": 0},
            "phase_rejected": {"goal_route": 0, "temporary_macro": 0},
        }
        self.start_ts = started
        self.route_cache: dict[tuple[bytes, int, tuple[int, int, int]], Route] = {}
        self.reachability_cache: dict[tuple[bytes, int, tuple[int, int, int]], bool] = {}
        self.seen: set[bytes] = set()
        self.simulator_snapshots: dict[bytes, SimulatorSnapshot] = {}
        self.type_target_counts = np.asarray([len(x) for x in target_sets], dtype=np.int64)
        self.type_count = len(target_sets)
        self.node_proposal_cap: int | None = None
        self._store_current_snapshot()

    @staticmethod
    def _clone_typed_arrays(values: tuple[np.ndarray, ...]) -> Any:
        result = NumbaList()
        for value in values:
            result.append(np.asarray(value, dtype=np.int64).copy())
        return result

    def _store_current_snapshot(self) -> bytes:
        digest = _digest(self.simulator.cube_position)
        if digest not in self.simulator_snapshots and len(self.simulator_snapshots) >= 96:
            self.simulator_snapshots.pop(next(iter(self.simulator_snapshots)))
            self.stats["simulator_snapshot_evictions"] += 1
        self.simulator_snapshots[digest] = SimulatorSnapshot(
            positions=self.simulator.cube_position.copy(),
            surroundings=tuple(np.asarray(x, dtype=np.int64).copy() for x in self.simulator.cube_surroundings),
            neighbours=tuple(np.asarray(x, dtype=np.int64).copy() for x in self.simulator.cube_neighbours),
            moveset=self.simulator.moveset,
        )
        self.stats["simulator_snapshots_stored"] = len(self.simulator_snapshots)
        return digest

    def _load_state(self, positions: np.ndarray) -> None:
        key = _digest(positions)
        snapshot = self.simulator_snapshots.get(key)
        if snapshot is None:
            # Fallback for a cached state whose simulator snapshot was evicted.
            self.simulator.reset(np.asarray(positions, dtype=np.int64).copy())
            self.stats["simulator_resets"] += 1
            self._store_current_snapshot()
            return
        clone = object.__new__(ProgrammableCubes)
        clone.cube_position = snapshot.positions.copy()
        clone.cube_surroundings = self._clone_typed_arrays(snapshot.surroundings)
        clone.cube_neighbours = self._clone_typed_arrays(snapshot.neighbours)
        clone.moveset = snapshot.moveset
        self.simulator = clone
        self.stats["simulator_snapshot_loads"] += 1

    def seed_warm_start(
        self,
        moves: list[tuple[int, int]],
        expected_positions: np.ndarray,
    ) -> np.ndarray:
        """Load an already audited warm state; final replay validates its prefix."""
        # The historical warm-start JSON was independently replay-audited.
        # Avoid re-executing thousands of prefix commands before the search;
        # the final candidate is still replayed in full from original Initial.
        self.simulator.reset(np.asarray(expected_positions, dtype=np.int64).copy())
        self.stats["simulator_resets"] += 1
        if not np.array_equal(self.simulator.cube_position, expected_positions):
            raise RuntimeError("Simulator reset failed to load the audited warm-start positions.")
        self._store_current_snapshot()
        return self.simulator.cube_position.copy()

    def time_left(self) -> bool:
        return perf_counter() - self.start_ts < self.args.time_limit_seconds

    def can_probe(self) -> bool:
        local_ok = self.node_proposal_cap is None or self.stats["node_proposals"] < self.node_proposal_cap
        return self.stats["proposals"] < self.args.max_proposals and self.time_left() and local_ok

    def begin_node_expansion(self, proposal_cap: int) -> None:
        self.node_proposal_cap = max(1, proposal_cap)
        self.stats["node_proposals"] = 0

    def end_node_expansion(self) -> None:
        self.node_proposal_cap = None

    def _proposal(self, cube_id: int, move_id: int, phase: str) -> int | None:
        if not self.can_probe():
            return None
        detachable = bool(check_connectivity_of_cubes(self.simulator.cube_neighbours, cube_id))
        self.stats["proposals"] += 1
        self.stats["node_proposals"] += 1
        self.stats["phase_proposals"][phase] += 1
        result = int(self.simulator.apply_single_update_step(cube_id, move_id))
        if result == 1:
            self.stats["legal_proposals"] += 1
            self.stats["phase_legal"][phase] += 1
        else:
            self.stats["rejected_proposals"] += 1
            self.stats["phase_rejected"][phase] += 1
            if detachable:
                self.stats["collision_or_pivot_rejections"] += 1
            else:
                self.stats["connectivity_rejections"] += 1
        return result

    def _move_simulator_to_path(
        self,
        current_path: tuple[tuple[int, int], ...],
        target_path: tuple[tuple[int, int], ...],
    ) -> tuple[tuple[int, int], ...]:
        """Move between BFS states by applying only path suffixes and inverses."""
        common = 0
        limit = min(len(current_path), len(target_path))
        while common < limit and current_path[common] == target_path[common]:
            common += 1
        for cube_id, move_id in reversed(current_path[common:]):
            self.stats["internal_path_move_calls"] += 1
            if self.simulator.apply_single_update_step(cube_id, move_id ^ 1) != 1:
                self.stats["internal_path_move_failures"] += 1
                raise RuntimeError("ESA simulator rejected an inverse while traversing BFS states.")
        for cube_id, move_id in target_path[common:]:
            self.stats["internal_path_move_calls"] += 1
            if self.simulator.apply_single_update_step(cube_id, move_id) != 1:
                self.stats["internal_path_move_failures"] += 1
                raise RuntimeError("ESA simulator rejected a route prefix while traversing BFS states.")
        return target_path

    def successors(self, positions: np.ndarray, cube_id: int, phase: str) -> list[tuple[int, np.ndarray]]:
        """Probe all six actions in place, using legal inverse moves to restore state."""
        parent = np.asarray(positions, dtype=np.int64)
        if not np.array_equal(self.simulator.cube_position, parent):
            raise RuntimeError("Simulator state drifted before successor generation.")
        out: list[tuple[int, np.ndarray]] = []
        for move_id in range(6):
            result = self._proposal(cube_id, move_id, phase)
            if result is None:
                break
            if result == 0:
                continue
            child = self.simulator.cube_position.copy()
            out.append((move_id, child))
            self.stats["internal_inverse_calls"] += 1
            undo = int(self.simulator.apply_single_update_step(cube_id, move_id ^ 1))
            if undo != 1 or not np.array_equal(self.simulator.cube_position, parent):
                self.stats["internal_inverse_failures"] += 1
                self.simulator.reset(parent.copy())
                self.stats["simulator_resets"] += 1
        return out

    def route_search(
        self,
        positions: np.ndarray,
        cube_id: int,
        goal: tuple[int, int, int],
        phase: str = "goal_route",
        node_limit: int | None = None,
        depth_limit: int | None = None,
    ) -> Route:
        state_hash = _digest(positions)
        key = (state_hash, cube_id, goal)
        if key in self.route_cache:
            self.stats["route_cache_hits"] += 1
            return self.route_cache[key]
        self.stats["route_searches"] += 1
        node_limit = node_limit or self.args.route_nodes
        depth_limit = depth_limit or self.args.route_depth
        queue = deque([(np.asarray(positions, dtype=np.int64).copy(), tuple())])
        visited = {tuple(map(int, positions[cube_id]))}
        frontier = [tuple(map(int, positions[cube_id]))]
        expanded = 0
        self._load_state(np.asarray(positions, dtype=np.int64))
        current_path: tuple[tuple[int, int], ...] = ()
        while queue and expanded < node_limit and self.can_probe():
            state, path = queue.popleft()
            current_path = self._move_simulator_to_path(current_path, path)
            point = tuple(map(int, state[cube_id]))
            if point == goal:
                result = Route(path, state.copy(), tuple(frontier), expanded)
                self._store_current_snapshot()
                self._cache_route(key, result)
                return result
            if len(path) >= depth_limit:
                continue
            expanded += 1
            self.stats["route_nodes_expanded"] += 1
            for move_id, child in self.successors(state, cube_id, phase):
                child_point = tuple(map(int, child[cube_id]))
                if child_point in visited:
                    continue
                visited.add(child_point)
                frontier.append(child_point)
                queue.append((child, path + ((cube_id, move_id),)))
        # A local per-node proposal slice can interrupt reachability analysis.
        # Such a negative result must not poison the persistent route cache.
        result = Route(None, None, tuple(frontier), expanded, complete=self.can_probe())
        if result.complete:
            self._cache_route(key, result)
        return result

    def _cache_route(self, key: tuple[bytes, int, tuple[int, int, int]], route: Route) -> None:
        # Bound memory explicitly; FIFO eviction keeps cache behavior deterministic.
        if len(self.route_cache) >= 20_000:
            self.route_cache.pop(next(iter(self.route_cache)))
        self.route_cache[key] = route

    def parking_macros(
        self,
        positions: np.ndarray,
        cube_id: int,
        focus_goals: list[GoalTask],
    ) -> list[tuple[tuple[tuple[int, int], ...], np.ndarray]]:
        """Enumerate short legal relocation paths for one candidate blocker."""
        self.stats["parking_searches"] += 1
        queue = deque([(np.asarray(positions, dtype=np.int64).copy(), tuple())])
        start_point = tuple(map(int, positions[cube_id]))
        visited = {start_point}
        candidates: list[tuple[float, tuple[tuple[int, int], ...], np.ndarray]] = []
        expanded = 0
        self._load_state(np.asarray(positions, dtype=np.int64))
        current_path: tuple[tuple[int, int], ...] = ()
        while queue and expanded < self.args.route_nodes and self.can_probe():
            state, path = queue.popleft()
            current_path = self._move_simulator_to_path(current_path, path)
            if path:
                point = tuple(map(int, state[cube_id]))
                shell = min((sum(abs(point[a] - task.goal[a]) for a in range(3)) for task in focus_goals), default=99)
                goal_occupancy = int(point in self.target_types_at)
                same_type = int(
                    point in self.target_sets[int(self.cube_types[cube_id])]
                )
                # Prefer parking outside immediate target routes, except when it
                # completes a same-type target. This only ranks legal endpoints.
                score = 3.0 * same_type - 2.0 * goal_occupancy - 0.03 * shell - 0.05 * len(path)
                candidates.append((score, path, state.copy()))
            if len(path) >= self.args.macro_depth:
                continue
            expanded += 1
            self.stats["parking_nodes_expanded"] += 1
            for move_id, child in self.successors(state, cube_id, "temporary_macro"):
                point = tuple(map(int, child[cube_id]))
                if point in visited:
                    continue
                visited.add(point)
                queue.append((child, path + ((cube_id, move_id),)))
        candidates.sort(key=lambda item: (item[0], -len(item[1])), reverse=True)
        endpoints: set[tuple[int, int, int]] = set()
        selected = []
        for _score, path, state in candidates:
            endpoint = tuple(map(int, state[cube_id]))
            if endpoint in endpoints:
                continue
            endpoints.add(endpoint)
            selected.append((path, state))
            if len(selected) >= max(2, self.args.max_macros_per_node // max(1, self.args.max_blockers)):
                break
        # Materialize compact simulator snapshots only for selected macro
        # endpoints, rather than every node explored by the parking BFS.
        for path, _state in selected:
            self._load_state(positions)
            for cube_id, move_id in path:
                self.stats["internal_path_move_calls"] += 1
                if self.simulator.apply_single_update_step(cube_id, move_id) != 1:
                    self.stats["internal_path_move_failures"] += 1
                    raise RuntimeError("ESA rejected a selected temporary relocation while snapshotting it.")
            self._store_current_snapshot()
        return selected

    def blocker_candidates(
        self,
        positions: np.ndarray,
        task: GoalTask,
        route: Route,
        excluded: set[int],
    ) -> list[int]:
        """Rank possible blockers; route changes are verified after legal relocation."""
        mover = task.cube_id
        scores: dict[int, float] = {}
        occupied = {tuple(map(int, p)): i for i, p in enumerate(positions)}
        occupant = occupied.get(task.goal)
        if occupant is not None and occupant != mover:
            scores[occupant] = 1000.0 + int(self.cube_types[occupant] != task.cube_type) * 100.0
        differences = positions - positions[mover]
        squared_distances = np.sum(differences * differences, axis=1)
        # Official get_surrounding_cubes uses Euclidean distance 0 < d < 3.5.
        spatial = set(map(int, np.flatnonzero((squared_distances > 0) & (squared_distances < 12.25))))
        for cube_id in range(len(positions)):
            if cube_id == mover or cube_id in excluded:
                continue
            point = positions[cube_id]
            d_goal = int(np.abs(point - np.asarray(task.goal)).sum())
            d_front = min((int(np.abs(point - np.asarray(p)).sum()) for p in route.frontier), default=99)
            if cube_id in spatial or d_goal <= 4 or d_front <= 3:
                score = 8.0 * int(cube_id in spatial) + 3.0 * max(0, 5 - d_goal) + 2.0 * max(0, 4 - d_front)
                if tuple(map(int, point)) in self.target_sets[int(self.cube_types[cube_id])]:
                    score += 1.0
                scores[cube_id] = max(scores.get(cube_id, 0.0), score)
        return sorted(scores, key=lambda i: (scores[i], -i), reverse=True)[:self.args.max_blockers]

    def reachable_tasks(self, positions: np.ndarray, tasks: list[GoalTask]) -> tuple[int, tuple[int, ...]]:
        digest = _digest(positions)
        reachable: list[int] = []
        for task in tasks[: self.args.focus_goals]:
            key = (digest, task.cube_id, task.goal)
            if key in self.reachability_cache:
                self.stats["reachability_cache_hits"] += 1
                ok = self.reachability_cache[key]
            else:
                self.stats["reachability_checks"] += 1
                route = self.route_search(positions, task.cube_id, task.goal)
                ok = route.path is not None
                if route.complete:
                    if len(self.reachability_cache) >= 30_000:
                        self.reachability_cache.pop(next(iter(self.reachability_cache)))
                    self.reachability_cache[key] = ok
            if ok:
                reachable.append(task.cube_id)
        return len(reachable), tuple(reachable)

    def make_node(
        self,
        positions: np.ndarray,
        moves: tuple[tuple[int, int], ...],
        parent_digest: bytes,
        macro: dict[str, Any],
        tasks: list[GoalTask],
    ) -> BeamNode:
        matches, cost, _assigned = _exact_metrics(
            positions, self.cube_types, self.targets_by_type, self.target_indices
        )
        reachable_count, reachable_ids = self.reachable_tasks(positions, tasks)
        self.stats["state_evaluations"] += 1
        return BeamNode(
            positions=positions.copy(),
            moves=moves,
            matches=matches,
            assignment_cost=cost,
            reachable_goals=reachable_count,
            reachable_ids=reachable_ids,
            digest=_digest(positions),
            parent_digest=parent_digest.hex(),
            macro=macro,
        )

    @staticmethod
    def rank(node: BeamNode) -> tuple[float, int, int, int]:
        # Match count is dominant; reachable target count is the intentional
        # look-ahead signal that allows temporary moves with no immediate gain.
        score = 1000.0 * node.matches + 18.0 * node.reachable_goals - 0.15 * node.assignment_cost - 0.01 * len(node.moves)
        return score, node.matches, node.reachable_goals, -node.assignment_cost

    def _add_candidate(
        self,
        out: dict[bytes, BeamNode],
        parent: BeamNode,
        positions: np.ndarray,
        path: tuple[tuple[int, int], ...],
        macro: dict[str, Any],
        tasks: list[GoalTask],
        command_limit: int,
    ) -> None:
        if not path or len(parent.moves) + len(path) > command_limit:
            return
        digest = _digest(positions)
        if digest in self.seen or digest in out:
            self.stats["duplicate_states_skipped"] += 1
            return
        node = self.make_node(
            positions, parent.moves + path, parent.digest, macro, tasks
        )
        # Safe branch pruning: retain match gains, new reachable goals, and a
        # small amount of bounded neutral exploration for multi-macro plans.
        reach_gain = node.reachable_goals - parent.reachable_goals
        cost_delta = node.assignment_cost - parent.assignment_cost
        match_loss = parent.matches - node.matches
        useful = (
            node.matches > parent.matches
            or reach_gain > 0
            or (match_loss <= 1 and cost_delta <= 12 and node.reachable_goals >= parent.reachable_goals)
        )
        if not useful:
            self.stats["macro_actions_pruned"] += 1
            return
        self.stats["macro_actions_generated"] += 1
        out[digest] = node

    def expand_node(
        self,
        parent: BeamNode,
        command_limit: int,
    ) -> list[BeamNode]:
        current_tasks = _tasks(
            parent.positions, self.cube_types, self.targets_by_type,
            self.target_indices, self.type_target_counts, self.rng,
        )
        if not current_tasks:
            return []
        focus = current_tasks[: self.args.focus_goals]
        # Baseline reachability establishes which target doors a macro opens.
        base_reach, base_reachable_ids = self.reachable_tasks(parent.positions, focus)
        parent.reachable_goals = base_reach
        parent.reachable_ids = base_reachable_ids
        candidates: dict[bytes, BeamNode] = {}
        task_budget = min(len(focus), self.args.focus_goals)
        for task in focus[:task_budget]:
            if not self.can_probe() or len(candidates) >= self.args.max_macros_per_node:
                break
            before_route = self.route_search(parent.positions, task.cube_id, task.goal)
            if before_route.path is not None and before_route.positions is not None:
                self._add_candidate(
                    candidates, parent, before_route.positions, before_route.path,
                    {"kind": "direct_target_route", "cube_id": task.cube_id,
                     "cube_type": task.cube_type, "goal": list(task.goal)},
                    focus, command_limit,
                )
            if before_route.path is not None:
                # Directly movable targets have no need to displace unrelated
                # cubes; other target tasks are handled in the next beam branch.
                continue
            blockers = self.blocker_candidates(parent.positions, task, before_route, set())
            for blocker_id in blockers:
                if not self.can_probe() or len(candidates) >= self.args.max_macros_per_node:
                    break
                parking = self.parking_macros(parent.positions, blocker_id, focus)
                for relocate_path, relocated_positions in parking:
                    if not self.can_probe() or len(candidates) >= self.args.max_macros_per_node:
                        break
                    route_after = self.route_search(relocated_positions, task.cube_id, task.goal)
                    if route_after.path is not None and route_after.positions is not None:
                        complete_path = relocate_path + route_after.path
                        self._add_candidate(
                            candidates, parent, route_after.positions, complete_path,
                            {"kind": "relocate_then_place", "blocker_cube_id": blocker_id,
                             "target_cube_id": task.cube_id, "cube_type": task.cube_type,
                             "goal": list(task.goal), "temporary_moves": len(relocate_path)},
                            focus, command_limit,
                        )
                    # Keep a temporary-relocation state only if it improves the
                    # number of assigned target routes currently reachable or
                    # remains a bounded neutral step with some preserved potential.
                    after_reach, after_ids = self.reachable_tasks(relocated_positions, focus)
                    before_set, after_set = set(base_reachable_ids), set(after_ids)
                    new_ids = sorted(after_set - before_set)
                    if new_ids or (
                        after_reach >= base_reach
                        and parent.matches - _exact_metrics(
                            relocated_positions, self.cube_types,
                            self.targets_by_type, self.target_indices,
                        )[0] <= 1
                    ):
                        self._add_candidate(
                            candidates, parent, relocated_positions, relocate_path,
                            {"kind": "temporary_relocation", "blocker_cube_id": blocker_id,
                             "target_cube_id": task.cube_id, "goal": list(task.goal),
                             "newly_reachable_cube_ids": new_ids},
                            focus, command_limit,
                        )
        return list(candidates.values())

    def choose_beam(self, candidates: list[BeamNode], width: int) -> list[BeamNode]:
        # A signature cap keeps the retained beam diverse in match count and
        # reachability pattern rather than allowing near-identical leaders only.
        candidates.sort(key=self.rank, reverse=True)
        selected: list[BeamNode] = []
        signature_counts: dict[tuple[int, tuple[int, ...]], int] = {}
        for node in candidates:
            signature = (node.matches, node.reachable_ids)
            if signature_counts.get(signature, 0) >= 2:
                continue
            selected.append(node)
            signature_counts[signature] = signature_counts.get(signature, 0) + 1
            self.seen.add(node.digest)
            if len(selected) >= width:
                break
        return selected


def _new_run_dir(root: Path, problem: str, seed: int) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    result = root / f"parallel_goal_directed_{problem}_seed_{seed}_{stamp}"
    result.mkdir()
    return result


def _run(args: argparse.Namespace) -> Path:
    started = perf_counter()
    os.chdir(ESA_DIR)
    warm_path = args.start_result if args.start_result.is_absolute() else PROJECT_DIR / args.start_result
    warm = json.loads(warm_path.read_text(encoding="utf-8"))
    if warm.get("scenario") != args.problem:
        raise ValueError("Warm-start JSON scenario does not match --problem.")

    udp = programmable_cubes_UDP(args.problem)
    setup = udp.setup
    data_dir = Path(setup["path"])
    initial = np.asarray(np.load(data_dir / "Initial_Config.npy"), dtype=np.int64)
    cube_types = np.asarray(np.load(data_dir / "Initial_Cube_Types.npy"), dtype=np.int64)
    targets = np.asarray(np.load(data_dir / "Target_Config.npy"), dtype=np.int64)
    target_types = np.asarray(np.load(data_dir / "Target_Cube_Types.npy"), dtype=np.int64)
    command_limit = int(setup["max_cmds"])
    type_count = int(setup["num_cube_types"])
    if len(initial) != len(cube_types) or len(targets) != len(target_types):
        raise ValueError("ESA configuration and type-array lengths do not match.")
    targets_by_type = [targets[target_types == t] for t in range(type_count)]
    target_sets = _target_sets(targets, target_types, type_count)
    target_indices = [
        {tuple(map(int, point)): i for i, point in enumerate(targets_by_type[t])}
        for t in range(type_count)
    ]
    target_types_at = {
        tuple(map(int, point)): int(t) for point, t in zip(targets, target_types)
    }
    target_frequency = np.asarray([len(points) for points in targets_by_type], dtype=np.int64)

    warm_moves = _extract_moves(warm["best"]["chromosome"])
    saved_warm_positions = np.asarray(warm["best"]["final_positions"], dtype=np.int64)
    if len(warm_moves) > command_limit:
        raise RuntimeError("Warm-start exceeds the official ESA command limit.")

    baseline_fitness = float(udp.fitness(_flat([]))[0])
    planner = ParallelGoalDirectedPlanner(
        args, initial, cube_types, targets_by_type, target_indices,
        target_sets, target_types_at, started,
    )
    warm_positions = planner.seed_warm_start(warm_moves, saved_warm_positions)
    warm_matches, warm_cost, _ = _exact_metrics(
        warm_positions, cube_types, targets_by_type, target_indices
    )
    if warm_matches != int(warm["best"]["correct_positions"]):
        raise RuntimeError("Warm-start exact type-aware match count does not match its JSON.")
    root_node = BeamNode(
        positions=warm_positions.copy(),
        moves=tuple(warm_moves),
        matches=warm_matches,
        assignment_cost=warm_cost,
        reachable_goals=0,
        reachable_ids=(),
        digest=_digest(warm_positions),
        parent_digest="",
        macro={"kind": "verified_warm_start"},
    )
    beam = [root_node]
    best_node = root_node
    planner.seen.add(root_node.digest)
    output_root = args.output_root if args.output_root.is_absolute() else PROJECT_DIR / args.output_root
    run_dir = _new_run_dir(output_root, args.problem, args.seed)
    progress_path = run_dir / "progress.csv"
    checkpoint_path = run_dir / "best_checkpoint.json"
    progress: list[dict[str, Any]] = []
    generation = 0
    stagnant_generations = 0
    best_reach = -1
    stop_reason = "proposal_limit"
    beam_width = args.beam_width

    while (
        planner.can_probe()
        and generation < args.max_generations
        and best_node.matches < len(initial)
    ):
        generation += 1
        planner.stats["generations"] = generation
        candidates: dict[bytes, BeamNode] = {}
        expanded_this_generation = 0
        for beam_index, parent in enumerate(beam):
            if not planner.can_probe():
                break
            expanded_this_generation += 1
            planner.stats["beam_nodes_expanded"] += 1
            remaining_nodes = max(1, len(beam) - beam_index)
            remaining_proposals = max(1, args.max_proposals - planner.stats["proposals"])
            proposal_slice = min(
                args.proposals_per_node,
                max(1, remaining_proposals // remaining_nodes),
            )
            before_node_proposals = planner.stats["proposals"]
            planner.begin_node_expansion(proposal_slice)
            try:
                node_candidates = planner.expand_node(parent, command_limit)
            finally:
                planner.end_node_expansion()
            planner.stats["proposal_slices"].append({
                "generation": generation,
                "parent_digest": parent.digest.hex(),
                "cap": proposal_slice,
                "used": planner.stats["proposals"] - before_node_proposals,
            })
            for candidate in node_candidates:
                if candidate.digest in candidates:
                    planner.stats["duplicate_states_skipped"] += 1
                    continue
                candidates[candidate.digest] = candidate
        if not candidates:
            stop_reason = "no_new_legal_macro_candidates"
            break

        candidate_list = list(candidates.values())
        # Every candidate is a complete simulator-validated path extension;
        # retain the best globally even if beam diversity excludes it later.
        generation_best_matches = max(node.matches for node in candidate_list)
        prior_best_matches = best_node.matches
        generation_best = max(
            candidate_list,
            key=lambda node: (node.matches, -node.assignment_cost, -len(node.moves)),
        )
        if generation_best.matches > best_node.matches or (
            generation_best.matches == best_node.matches
            and (generation_best.assignment_cost, len(generation_best.moves))
            < (best_node.assignment_cost, len(best_node.moves))
        ):
            best_node = generation_best
            planner.stats["best_updates"].append({
                "generation": generation,
                "matches": best_node.matches,
                "assignment_cost": best_node.assignment_cost,
                "commands": len(best_node.moves),
                "macro": best_node.macro,
                "elapsed_seconds": perf_counter() - started,
            })
        if generation_best_matches > prior_best_matches:
            stagnant_generations = 0
        else:
            stagnant_generations += 1

        for candidate in candidate_list:
            planner.seen.add(candidate.digest)
        planner.stats["unique_states_seen"] = len(planner.seen)
        # Adaptive width increases only after match stagnation and is bounded.
        if stagnant_generations and stagnant_generations % args.stagnation_widen_after == 0:
            beam_width = min(args.max_beam_width, beam_width + 2)
        elif generation_best_matches > prior_best_matches:
            beam_width = max(args.beam_width, beam_width - 1)
        beam = planner.choose_beam(candidate_list, beam_width)
        max_reach = max((node.reachable_goals for node in candidate_list), default=0)
        if max_reach > best_reach:
            best_reach = max_reach
        progress.append({
            "generation": generation,
            "beam_nodes_expanded": expanded_this_generation,
            "candidate_states": len(candidate_list),
            "beam_size_next": len(beam),
            "beam_width_limit": beam_width,
            "max_exact_matches_seen": max(best_node.matches, generation_best_matches),
            "best_verified_matches": best_node.matches,
            "max_reachable_focus_goals": max_reach,
            "best_assignment_cost": best_node.assignment_cost,
            "proposals": planner.stats["proposals"],
            "legal_proposals": planner.stats["legal_proposals"],
            "rejected_proposals": planner.stats["rejected_proposals"],
            "route_cache_hits": planner.stats["route_cache_hits"],
            "unique_states_seen": len(planner.seen),
            "elapsed_seconds": perf_counter() - started,
        })
        if best_node.matches == len(initial):
            stop_reason = "full_target_match"
            break
        if not planner.time_left():
            stop_reason = "time_limit"
            break
    else:
        if best_node.matches == len(initial):
            stop_reason = "full_target_match"
        elif generation >= args.max_generations:
            stop_reason = "generation_limit"
        elif planner.stats["proposals"] >= args.max_proposals:
            stop_reason = "proposal_limit"
        elif not planner.time_left():
            stop_reason = "time_limit"

    # Independent final replay and official fitness check are required before
    # saving the candidate as a verified result.
    final_positions = _replay(initial, best_node.moves)
    if not np.array_equal(final_positions, best_node.positions):
        raise RuntimeError("Final independent replay differs from planner state.")
    final_chromosome = _flat(best_node.moves)
    official_fitness = float(udp.fitness(final_chromosome)[0])
    official_positions = np.asarray(udp.final_cube_positions, dtype=np.int64).copy()
    if not np.array_equal(official_positions, final_positions):
        raise RuntimeError("udp.fitness positions differ from independent replay.")
    final_matches, final_cost, _ = _exact_metrics(
        final_positions, cube_types, targets_by_type, target_indices
    )
    if final_matches != best_node.matches:
        raise RuntimeError("Saved match count differs from final exact type-aware evaluation.")
    if len(best_node.moves) > command_limit:
        raise RuntimeError("Final sequence exceeds the official ESA command limit.")
    if planner.stats["proposals"] != planner.stats["legal_proposals"] + planner.stats["rejected_proposals"]:
        raise RuntimeError("Proposal accounting is inconsistent.")
    matches_by_type: dict[str, dict[str, Any]] = {}
    for cube_type in range(type_count):
        actual = {
            tuple(map(int, final_positions[cube_id]))
            for cube_id in np.flatnonzero(cube_types == cube_type)
        }
        correct = len(actual & target_sets[cube_type])
        matches_by_type[str(cube_type)] = {
            "cubes": int(np.count_nonzero(cube_types == cube_type)),
            "target_positions": len(target_sets[cube_type]),
            "correct": correct,
            "incorrect": len(target_sets[cube_type]) - correct,
            "all_positions_match": actual == target_sets[cube_type],
        }
    full_target = all(info["all_positions_match"] for info in matches_by_type.values())
    elapsed = perf_counter() - started

    import csv
    with progress_path.open("w", newline="", encoding="utf-8") as f:
        fields = list(progress[0]) if progress else [
            "generation", "beam_nodes_expanded", "candidate_states", "beam_size_next",
            "beam_width_limit", "max_exact_matches_seen", "best_verified_matches",
            "max_reachable_focus_goals", "best_assignment_cost", "proposals",
            "legal_proposals", "rejected_proposals", "route_cache_hits",
            "unique_states_seen", "elapsed_seconds",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(progress)

    result = {
        "algorithm": "Parallel Goal-Directed Planner with diverse legal macro-action beam",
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
            "correct_positions": warm_matches,
            "accepted_commands": len(warm_moves),
            "source_previously_replay_audited": True,
            "prefix_replayed_in_this_run": False,
            "full_prefix_reverified_by_final_replays": True,
        },
        "parameters": {
            "max_proposals": args.max_proposals,
            "time_limit_seconds": args.time_limit_seconds,
            "beam_width_initial": args.beam_width,
            "beam_width_max": args.max_beam_width,
            "max_generations": args.max_generations,
            "proposals_per_node": args.proposals_per_node,
            "focus_goals": args.focus_goals,
            "route_nodes": args.route_nodes,
            "route_depth": args.route_depth,
            "macro_depth": args.macro_depth,
            "max_blockers": args.max_blockers,
            "max_macros_per_node": args.max_macros_per_node,
            "stagnation_widen_after": args.stagnation_widen_after,
            "blocker_detection": "candidates come from the official simulator surroundings, wrong-type target occupancy and reachable route frontier; route accessibility is rechecked after legal macro moves",
            "macro_policy": "direct placement routes and temporary blocker relocation paths up to macro_depth; temporarily worse states survive only if they preserve bounded assignment potential or expose more focus targets",
            "parallelism": "independent beam alternatives are expanded sequentially using isolated position snapshots and one private simulator; no simulator object is shared across concurrent workers",
            "movement_validation": "ProgrammableCubes.apply_single_update_step for every proposal, route, relocation and final replay",
        },
        "initial": {
            "official_empty_chromosome_fitness": baseline_fitness,
            "warm_start_correct_positions": warm_matches,
            "warm_start_assignment_cost": warm_cost,
        },
        "best": {
            "fitness": official_fitness,
            "chromosome": final_chromosome.tolist(),
            "accepted_commands": len(best_node.moves),
            "commands_added_by_planner": len(best_node.moves) - len(warm_moves),
            "final_positions": official_positions.tolist(),
            "correct_positions": final_matches,
            "incorrect_positions": len(initial) - final_matches,
            "match_percent": 100.0 * final_matches / len(initial),
            "assignment_cost": final_cost,
            "matches_by_cube_type": matches_by_type,
            "all_positions_and_types_match_target": bool(full_target),
            "independent_replay_all_moves_accepted": True,
            "manual_and_official_positions_match": True,
            "official_fitness_matches_saved": True,
            "best_macro": best_node.macro,
        },
        "summary": {
            **planner.stats,
            "stop_reason": stop_reason,
            "elapsed_seconds": elapsed,
            "official_fitness_evaluations": 2,
            "baseline_fitness_calls": 1,
            "final_fitness_verification_calls": 1,
            "initial_match_count": warm_matches,
            "final_match_count": final_matches,
            "net_match_improvement": final_matches - warm_matches,
            "progress_csv": str(progress_path.resolve()),
            "route_cache_entries": len(planner.route_cache),
            "reachability_cache_entries": len(planner.reachability_cache),
            "all_generated_state_digests_tabued": True,
        },
        "progress_csv": str(progress_path.resolve()),
    }
    result_path = run_dir / f"{args.problem.lower()}_seed_{args.seed}.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    checkpoint_path.write_text(json.dumps({
        "scenario": args.problem,
        "seed": args.seed,
        "correct_positions": final_matches,
        "chromosome": final_chromosome.tolist(),
        "final_positions": official_positions.tolist(),
        "fitness": official_fitness,
        "result_json": str(result_path.resolve()),
    }, indent=2), encoding="utf-8")
    print(
        f"{args.problem} seed={args.seed}: {final_matches}/{len(initial)} "
        f"({100.0 * final_matches / len(initial):.2f}%), fitness={official_fitness:.12f}, "
        f"commands={len(best_node.moves)} (+{len(best_node.moves)-len(warm_moves)}), "
        f"proposals={planner.stats['proposals']} (legal={planner.stats['legal_proposals']}, "
        f"rejected={planner.stats['rejected_proposals']}), generations={generation}, "
        f"beam_expansions={planner.stats['beam_nodes_expanded']}, stop={stop_reason}, elapsed={elapsed:.1f}s"
    )
    print(f"Saved: {result_path}")
    return result_path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


