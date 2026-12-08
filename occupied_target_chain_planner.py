"""Occupied-target chain planner for ESA SpOC-3 Programmable Cubes.

This search is aimed at a common deadlock in the cube scenarios: a target cell
is occupied by the wrong cube type, the incoming cube is connectivity-locked,
and the occupant is geometry-locked.  It searches short helper prefixes using
the official simulator, routes the displaced occupant and incoming cube with
bounded single-cube BFS, then tries to restore helper moves in reverse order.

Every committed result is replayed from the official Initial configuration,
checked against the official UDP fitness evaluator, and compared cube-by-cube
against Target positions and types.  This module does not change ESA sources.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import gzip
import hashlib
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
DEFAULT_STARTS = {
    "ISS": ROOT / "results/occupied_target_chain_planner/checkpoints/iss_verified_144_warm_start.json",
    "JWST": ROOT / "results/single_cube_route_sweep/single_cube_route_sweep_JWST_seed_99999_20261123T224108_508344Z/jwst_seed_99999_result.json",
    "Enterprise": ROOT / "results/single_cube_route_sweep/single_cube_route_sweep_Enterprise_seed_99999_20261123T224127_825137Z/enterprise_seed_99999_result.json",
}
sys.path.insert(0, str(ESA_DIR))
from numba.typed import List as NumbaList  # noqa: E402
from programmable_cubes_UDP import (  # noqa: E402
    ProgrammableCubes, check_if_move_is_valid, programmable_cubes_UDP,
    scan_surrounding,
)


@dataclass
class Budget:
    limit: int
    deadline: float
    proposals: int = 0
    accepted: int = 0
    rejected: int = 0
    prefiltered_connectivity: int = 0
    prefiltered_geometry: int = 0

    def available(self) -> bool:
        return self.proposals < self.limit and perf_counter() < self.deadline

    def apply(self, sim: ProgrammableCubes, cube_id: int, move_id: int) -> int | None:
        if not self.available():
            return None
        self.proposals += 1
        status = int(sim.apply_single_update_step(cube_id, move_id))
        if status == 1:
            self.accepted += 1
        elif status == 0:
            self.rejected += 1
        else:
            raise RuntimeError(f"Unexpected ESA movement status: {status}")
        return status


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search occupied-target release and repair chains.")
    parser.add_argument("--problem", choices=PROBLEMS, required=True)
    parser.add_argument("--seed", type=int, default=52123)
    parser.add_argument("--start-result", type=Path, default=None)
    parser.add_argument("--resume-checkpoint", type=Path, default=None,
                        help="Resume a validated cooperative-beam frontier checkpoint.")
    parser.add_argument("--extend-proposals", type=int, default=0,
                        help="Additional proposal budget added when resuming a checkpoint.")
    parser.add_argument("--extend-time-seconds", type=float, default=0.0,
                        help="Additional wall-time budget added when resuming a checkpoint.")
    parser.add_argument("--max-proposals", type=int, default=6000)
    parser.add_argument("--time-limit-seconds", type=float, default=90.0)
    parser.add_argument("--beam-width", type=int, default=16)
    parser.add_argument("--chain-depth", type=int, default=20)
    parser.add_argument("--finish-nodes-per-depth", type=int, default=3)
    parser.add_argument("--max-helper-depth", type=int, default=4)
    parser.add_argument("--active-radius", type=int, default=5)
    parser.add_argument("--active-limit", type=int, default=64)
    parser.add_argument("--route-node-limit", type=int, default=1200)
    parser.add_argument("--max-target-pairs", type=int, default=24)
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "occupied_target_chain_planner")
    args = parser.parse_args(argv)
    if min(args.max_proposals, args.beam_width, args.chain_depth,
           args.finish_nodes_per_depth, args.max_helper_depth,
           args.active_limit, args.route_node_limit, args.max_target_pairs) < 1:
        parser.error("proposal, beam, depth, active, route and target-pair limits must be positive")
    if (args.time_limit_seconds <= 0 or args.active_radius < 0
            or args.extend_proposals < 0 or args.extend_time_seconds < 0):
        parser.error("time must be positive; extension budgets and active radius must be nonnegative")
    if (args.extend_proposals or args.extend_time_seconds) and args.resume_checkpoint is None:
        parser.error("budget extensions require --resume-checkpoint")
    return args


def snapshot(sim: ProgrammableCubes) -> tuple[np.ndarray, tuple[np.ndarray, ...], tuple[np.ndarray, ...], Any]:
    # ESA's update_ensemble replaces neighbor arrays rather than mutating their
    # contents.  These tuple references therefore provide safe copy-on-write
    # snapshots; positions are copied because they are updated in place.
    return (sim.cube_position.copy(), tuple(sim.cube_surroundings),
            tuple(sim.cube_neighbours), sim.moveset)


def restore(state: tuple[np.ndarray, tuple[np.ndarray, ...], tuple[np.ndarray, ...], Any]) -> ProgrammableCubes:
    sim = object.__new__(ProgrammableCubes)
    sim.cube_position = state[0].copy()
    sim.cube_surroundings = NumbaList()
    sim.cube_neighbours = NumbaList()
    for values in state[1]:
        sim.cube_surroundings.append(values)
    for values in state[2]:
        sim.cube_neighbours.append(values)
    sim.moveset = state[3]
    return sim


def connectivity_allows_removal(neighbours: tuple[np.ndarray, ...] | Any,
                                cube_id: int) -> bool:
    """Pure-Python equivalent of ESA's connectivity precondition.

    This lets the planner skip six guaranteed-illegal pivot proposals for a
    connectivity articulation without calling or changing the ESA simulator.
    Final candidate moves are still accepted only by apply_single_update_step.
    """
    direct = {int(value) for value in neighbours[cube_id]}
    if len(direct) == 1:
        return True
    if not direct:
        return False
    start = next(iter(direct))
    seen: set[int] = set()
    stack = [start]
    while stack:
        current = stack.pop()
        if current == cube_id or current in seen:
            continue
        seen.add(current)
        for adjacent in neighbours[current]:
            adjacent_id = int(adjacent)
            if adjacent_id != cube_id and adjacent_id not in seen:
                stack.append(adjacent_id)
    return direct.issubset(seen)


def predicted_legal_moves(state: tuple[np.ndarray, tuple[np.ndarray, ...],
                                      tuple[np.ndarray, ...], Any],
                          cube_id: int) -> tuple[list[int], int, int]:
    """Use ESA's exact precondition functions to avoid guaranteed-invalid applies.

    The returned move IDs are still passed through apply_single_update_step
    before they can enter a chromosome. Counts are (connectivity skips,
    occupied/empty-pattern skips), not simulator movement proposals.
    """
    if not connectivity_allows_removal(state[2], cube_id):
        return [], 6, 0
    positions, surroundings, _neighbours, moveset = state
    nearby_positions = positions[np.asarray(surroundings[cube_id], dtype=np.int64)]
    legal: list[int] = []
    geometry_skips = 0
    for move_id in range(6):
        axis = move_id // 2
        direction = move_id % 2
        occupancy = scan_surrounding(
            positions[cube_id], moveset.diffs_to_surrounding[axis], nearby_positions)
        valid, _pattern_id = check_if_move_is_valid(
            direction, occupancy, moveset.move_pattern_mapping,
            moveset.move_patterns_occupied, moveset.move_patterns_empty)
        if bool(valid):
            legal.append(move_id)
        else:
            geometry_skips += 1
    return legal, 0, geometry_skips


def state_key(positions: np.ndarray) -> bytes:
    return np.ascontiguousarray(positions, dtype=np.int64).tobytes()


def state_hash(positions: np.ndarray) -> str:
    return hashlib.sha256(state_key(positions)).hexdigest()


def _add_array_hash(hasher: Any, values: Any) -> None:
    array = np.ascontiguousarray(np.asarray(values))
    hasher.update(str(array.shape).encode("ascii"))
    hasher.update(array.dtype.str.encode("ascii"))
    hasher.update(array.tobytes())


def moveset_fingerprint(moveset: Any) -> str:
    """Hash the immutable ESA pivot definitions used by every simulator state."""
    hasher = hashlib.sha256()
    for name in ("move_patterns_occupied", "move_patterns_empty", "move_pattern_mapping",
                 "displacements", "diffs_to_surrounding"):
        hasher.update(name.encode("ascii"))
        value = getattr(moveset, name)
        if name in ("displacements", "diffs_to_surrounding"):
            for item in value:
                _add_array_hash(hasher, item)
        else:
            for item in value:
                _add_array_hash(hasher, item)
    hasher.update(str(int(moveset.split)).encode("ascii"))
    hasher.update(str(int(moveset.number_moves)).encode("ascii"))
    return hasher.hexdigest()


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def serialize_state(state: tuple[np.ndarray, tuple[np.ndarray, ...], tuple[np.ndarray, ...], Any],
                    moveset_hash: str) -> dict[str, Any]:
    return {
        "positions": np.asarray(state[0], dtype=np.int64).tolist(),
        "surroundings": [np.asarray(values, dtype=np.int64).tolist() for values in state[1]],
        "neighbors": [np.asarray(values, dtype=np.int64).tolist() for values in state[2]],
        "moveset_sha256": moveset_hash,
    }


def _compare_saved_state(actual: tuple[np.ndarray, tuple[np.ndarray, ...],
                                      tuple[np.ndarray, ...], Any],
                         saved: dict[str, Any], label: str) -> None:
    if not np.array_equal(actual[0], np.asarray(saved["positions"], dtype=np.int64)):
        raise ValueError(f"Checkpoint {label}: cube positions do not match replay.")
    for field, actual_rows in (("surroundings", actual[1]), ("neighbors", actual[2])):
        saved_rows = saved[field]
        if len(actual_rows) != len(saved_rows):
            raise ValueError(f"Checkpoint {label}: {field} length does not match replay.")
        for cube_id, (actual_values, saved_values) in enumerate(zip(actual_rows, saved_rows)):
            if not np.array_equal(np.asarray(actual_values, dtype=np.int64),
                                  np.asarray(saved_values, dtype=np.int64)):
                raise ValueError(f"Checkpoint {label}: cube {cube_id} {field} do not match replay.")


def _checkpoint_digest(payload: dict[str, Any]) -> str:
    unsigned = {key: value for key, value in payload.items() if key != "payload_sha256"}
    encoded = json.dumps(_json_safe(unsigned), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_frontier_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    payload = _json_safe(payload)
    payload["payload_sha256"] = _checkpoint_digest(payload)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as raw_file:
        with gzip.GzipFile(fileobj=raw_file, mode="wb", compresslevel=5, mtime=0) as compressed:
            compressed.write(encoded)
        raw_file.flush()
        os.fsync(raw_file.fileno())
    os.replace(temporary, path)


def read_frontier_checkpoint(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    stored_digest = payload.get("payload_sha256")
    if not isinstance(stored_digest, str) or stored_digest != _checkpoint_digest(payload):
        raise ValueError("Checkpoint checksum is missing or invalid; refusing to resume it.")
    if payload.get("format") != "occupied-target-frontier-v2":
        raise ValueError("Unsupported frontier checkpoint format.")
    return payload


def hash_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def scenario_input_hashes(data_dir: Path, esa_dir: Path) -> dict[str, str]:
    paths = {
        "Initial_Config.npy": data_dir / "Initial_Config.npy",
        "Initial_Cube_Types.npy": data_dir / "Initial_Cube_Types.npy",
        "Target_Config.npy": data_dir / "Target_Config.npy",
        "Target_Cube_Types.npy": data_dir / "Target_Cube_Types.npy",
        "programmable_cubes_UDP.py": esa_dir / "programmable_cubes_UDP.py",
        "CubeMoveset.py": esa_dir / "CubeMoveset.py",
    }
    return {name: hash_file(path) for name, path in paths.items()}


def task_to_json(task: tuple[int | None, int, tuple[int, int, int]]) -> dict[str, Any]:
    occupant, source, goal = task
    return {"occupant": occupant, "source": source, "goal": list(goal)}


def task_from_json(value: dict[str, Any]) -> tuple[int | None, int, tuple[int, int, int]]:
    occupant = None if value.get("occupant") is None else int(value["occupant"])
    return occupant, int(value["source"]), tuple(map(int, value["goal"]))


def search_parameters(args: argparse.Namespace) -> dict[str, Any]:
    return {"beam_width": args.beam_width, "chain_depth": args.chain_depth,
            "finish_nodes_per_depth": args.finish_nodes_per_depth,
            "max_helper_depth": args.max_helper_depth,
            "active_radius": args.active_radius, "active_limit": args.active_limit,
            "route_node_limit": args.route_node_limit,
            "max_target_pairs": args.max_target_pairs}


def resume_parameters_compatible(saved: dict[str, Any], current: dict[str, Any]) -> bool:
    """Allow deeper continuation and a changed cap on future target branches."""
    if set(saved) != set(current):
        return False
    for key, old_value in saved.items():
        if key == "chain_depth":
            if int(current[key]) < int(old_value):
                return False
        elif key == "max_target_pairs":
            # This setting only controls how many target tasks the outer loop
            # visits; it does not alter the saved cooperative-beam frontier.
            continue
        elif current[key] != old_value:
            return False
    return True


def tasks_to_json(tasks: set[tuple[int | None, int, tuple[int, int, int]]]) -> list[dict[str, Any]]:
    return [task_to_json(task) for task in sorted(
        tasks, key=lambda row: (-1 if row[0] is None else row[0], row[1], row[2]))]


def serialize_node(node: "CooperativeNode", prefix: list[tuple[int, int]],
                   moveset_hash: str) -> dict[str, Any]:
    relative_path = [list(move) for move in node.path]
    complete_path = prefix + [tuple(move) for move in node.path]
    return {
        "state": serialize_state(node.state, moveset_hash),
        "path_from_initial": [list(move) for move in complete_path],
        "relative_path_from_root": relative_path,
        "helper_moves": [list(move) for move in node.helper_moves],
        "depth": len(node.path),
        "matches": node.matches,
        "assignment_cost": node.assignment_cost,
        "focus_distance": node.focus_distance,
        "pattern_cost": node.pattern_cost,
        "focus_connectivity_open": node.focus_connectivity_open,
    }


def make_chromosome(moves: list[tuple[int, int]]) -> np.ndarray:
    return np.asarray([value for pair in moves for value in pair] + [-1], dtype=np.int64)


def parse_chromosome(chromosome: Any, command_limit: int) -> list[tuple[int, int]]:
    values = np.asarray(chromosome, dtype=np.int64)
    stops = np.flatnonzero(values == -1)
    if len(stops) != 1 or int(stops[0]) != len(values) - 1 or int(stops[0]) % 2:
        raise ValueError("Chromosome must contain cube/move pairs followed by one final -1.")
    moves = [(int(values[i]), int(values[i + 1])) for i in range(0, len(values) - 1, 2)]
    if len(moves) > command_limit:
        raise ValueError("Warm start exceeds the official command limit.")
    return moves


def replay(initial: np.ndarray, moves: list[tuple[int, int]]) -> tuple[ProgrammableCubes, int]:
    sim = ProgrammableCubes(initial.copy())
    for index, (cube_id, move_id) in enumerate(moves):
        if sim.apply_single_update_step(cube_id, move_id, step=index) != 1:
            raise RuntimeError(f"Independent replay rejected command {index}: {(cube_id, move_id)}")
    return sim, len(moves)


def make_target_sets(targets: np.ndarray, target_types: np.ndarray, type_count: int) -> list[set[tuple[int, int, int]]]:
    return [{tuple(map(int, p)) for p in targets[target_types == cube_type]}
            for cube_type in range(type_count)]


def exact_matches(positions: np.ndarray, cube_types: np.ndarray,
                 targets_by_type: list[set[tuple[int, int, int]]]) -> int:
    return sum(tuple(map(int, positions[i])) in targets_by_type[int(cube_types[i])]
               for i in range(len(positions)))


def complete_match(positions: np.ndarray, cube_types: np.ndarray,
                   targets: np.ndarray, target_types: np.ndarray) -> bool:
    target_map = {tuple(map(int, p)): int(t) for p, t in zip(targets, target_types)}
    return len(target_map) == len(positions) and all(
        target_map.get(tuple(map(int, p))) == int(cube_types[i])
        for i, p in enumerate(positions)
    )


def target_tasks(positions: np.ndarray, cube_types: np.ndarray,
                 targets: np.ndarray, target_types: np.ndarray,
                 by_type: list[set[tuple[int, int, int]]],
                 sources_per_target: int = 3) -> list[tuple[int | None, int, tuple[int, int, int]]]:
    """Return (optional wrong-type occupant, incoming same-type cube, target).

    Empty as well as wrong-type occupied Target cells are included.  Same-type
    cubes already at any valid Target are left fixed as source candidates, while
    the occupant of a *wrong-type* cell may temporarily leave its own target and
    be routed to another free target of its type.
    """
    from articulation_rewire_planner import _articulation_ids

    occupied = {tuple(map(int, p)): i for i, p in enumerate(positions)}
    articulations = _articulation_ids(positions)
    candidates: list[tuple[int, int, int | None, int, tuple[int, int, int]]] = []
    for goal_array, target_type_raw in zip(targets, target_types):
        goal = tuple(map(int, goal_array))
        occupant = occupied.get(goal)
        target_type = int(target_type_raw)
        if occupant is not None and int(cube_types[occupant]) == target_type:
            continue
        incoming = [i for i, cube_type in enumerate(cube_types)
                    if int(cube_type) == target_type
                    and tuple(map(int, positions[i])) not in by_type[target_type]]
        source_rows = sorted((0 if i in articulations else 1,
                              int(np.abs(positions[i] - np.asarray(goal, dtype=np.int64)).sum()), i)
                             for i in incoming)[:sources_per_target]
        occupant_penalty = 0
        if occupant is not None:
            occupant_targets_open = sum(
                1 for target in by_type[int(cube_types[occupant])] if target not in occupied
            )
            occupant_penalty = 0 if occupant_targets_open else len(positions)
        for _articulation_rank, source_distance, source in source_rows:
            source_is_articulation = source in articulations
            candidates.append((0 if source_is_articulation else 1,
                               source_distance + occupant_penalty, occupant, source, goal))
    # ``occupant`` is None for an empty Target and an int for an occupied one;
    # provide an explicit tie-break so Python never compares None with int.
    candidates.sort(key=lambda row: (row[0], row[1], -1 if row[2] is None else row[2], row[3], row[4]))
    return [(occupant, source, goal)
            for _articulation_rank, _score, occupant, source, goal in candidates]


@dataclass
class BeamNode:
    state: tuple[np.ndarray, tuple[np.ndarray, ...], tuple[np.ndarray, ...], Any]
    helper_moves: tuple[tuple[int, int], ...]
    occupant_options: tuple[int, ...]
    source_option_count: int
    source_best_distance: int
    matches: int
    score: tuple[int, int, int, int]


@dataclass
class CooperativeNode:
    state: tuple[np.ndarray, tuple[np.ndarray, ...], tuple[np.ndarray, ...], Any]
    path: tuple[tuple[int, int], ...]
    helper_moves: tuple[tuple[int, int], ...]
    matches: int
    assignment_cost: int
    focus_distance: int
    pattern_cost: float
    focus_connectivity_open: bool

    @property
    def score(self) -> tuple[int, int, int, int, float, int]:
        # Connectivity release comes first: a temporarily worse placement can
        # be essential when the focus cube is an articulation point. Once it
        # is mobile, preserve the best focus route and ESA pattern readiness;
        # global assignment remains a tie-break rather than discarding a
        # promising target route for unrelated cubes.
        return (int(self.focus_connectivity_open), -self.focus_distance,
                -self.pattern_cost, self.matches, -self.assignment_cost,
                -len(self.path))


def focus_options(state: tuple[np.ndarray, tuple[np.ndarray, ...], tuple[np.ndarray, ...], Any],
                  occupant: int | None, source: int, goal: tuple[int, int, int],
                  budget: Budget) -> tuple[tuple[int, ...], int, int]:
    from precondition_unlock_planner import _pattern_needs

    occupant_moves = []
    if occupant is not None:
        possible, connectivity_skips, geometry_skips = predicted_legal_moves(state, occupant)
        budget.prefiltered_connectivity += connectivity_skips
        budget.prefiltered_geometry += geometry_skips
        for move_id in possible:
            branch = restore(state)
            if budget.apply(branch, occupant, move_id) == 1:
                if tuple(map(int, branch.cube_position[occupant])) != goal:
                    occupant_moves.append(move_id)
            if not budget.available():
                return tuple(occupant_moves), 0, 10**6

    # Cheap beam heuristic: inspect ESA occupied/empty patterns to estimate
    # which pivots could move the focus cube toward the goal. This is only a
    # ranking signal. Before any pivot becomes a route edge, route_one_cube()
    # calls the official apply_single_update_step() and keeps it only on status 1.
    current = state[0][source]
    current_distance = int(np.abs(current - np.asarray(goal, dtype=np.int64)).sum())
    needs = _pattern_needs(state[0], source, None, state[3])
    best_distance = current_distance
    for need in needs:
        destination = current + np.asarray(need.displacement, dtype=np.int64)
        best_distance = min(best_distance,
                            int(np.abs(destination - np.asarray(goal, dtype=np.int64)).sum()))
    # A pattern need can exist even when the pivot is connectivity-locked; that
    # is deliberate, since helper movement may create the alternate connection.
    source_potential = len(needs)
    return tuple(occupant_moves), source_potential, best_distance


def active_helpers(state: tuple[np.ndarray, tuple[np.ndarray, ...], tuple[np.ndarray, ...], Any],
                   occupant: int | None, source: int, goal: tuple[int, int, int],
                   radius: int, limit: int) -> list[int]:
    from precondition_unlock_planner import _pattern_needs

    positions = state[0]
    moveset = state[3]
    priority: dict[int, float] = {}

    def add(cube_id: int, score: float) -> None:
        if cube_id not in (occupant, source):
            priority[cube_id] = min(priority.get(cube_id, float("inf")), score)

    # Use ESA's own occupied/empty pivot patterns to prioritize cubes that can
    # satisfy a missing support, clear a sweep path, or change pattern precedence.
    focus = [(source, goal)]
    if occupant is not None:
        focus.append((occupant, None))
    occupied_at = {tuple(map(int, point)): i for i, point in enumerate(positions)}
    for focus_id, focus_goal in focus:
        needs = _pattern_needs(positions, focus_id, focus_goal, moveset)
        focus_position = positions[focus_id]
        for rank, need in enumerate(needs[:16]):
            base = float(rank * 2) + need.cost * 0.02
            for blocker in need.blockers:
                add(blocker, base)
            for helper in need.precedence_helpers:
                add(helper, base + 0.25)
            for support in need.missing_supports:
                cell = np.asarray(support, dtype=np.int64)
                distances = np.abs(positions - cell[None, :]).sum(axis=1)
                for helper in np.argsort(distances)[:3]:
                    add(int(helper), base + 1.0 + float(distances[helper]))
        # Include nearby cubes around the focus and destination, including cubes
        # that could affect collision occupancy or local connectivity.
        anchors = [focus_position, np.asarray(goal, dtype=np.int64)]
        for cube_id, point in enumerate(positions):
            if cube_id in (occupant, source):
                continue
            distance = min(int(np.abs(point - anchor).sum()) for anchor in anchors)
            if distance <= radius:
                add(cube_id, 20.0 + distance)

    # A target's local support cells may be outside the source's present
    # neighborhood. Seed their nearest cubes so the beam can build a route in
    # stages rather than relying on Manhattan-nearest helpers alone.
    goal_array = np.asarray(goal, dtype=np.int64)
    for axis in range(3):
        env = np.asarray(moveset.diffs_to_surrounding[axis], dtype=np.int64)
        for cell in goal_array[None, :] + env:
            distances = np.abs(positions - cell[None, :]).sum(axis=1)
            for helper in np.argsort(distances)[:2]:
                add(int(helper), 28.0 + float(distances[helper]))

    ranked = sorted(priority.items(), key=lambda item: (item[1], item[0]))
    return [cube_id for cube_id, _score in ranked[:limit]]


def select_beam(nodes: list[BeamNode], width: int) -> list[BeamNode]:
    """Keep diverse states, reserving slots for occupant/source unlock modes."""
    nodes.sort(key=lambda n: (n.score, n.matches, -len(n.helper_moves)), reverse=True)
    selected: list[BeamNode] = []
    seen: set[bytes] = set()
    # Each mode describes whether the incoming cube or target occupant is mobile.
    modes: dict[tuple[bool, bool], int] = {}
    quota = max(1, width // 4)
    for node in nodes:
        key = state_key(node.state[0])
        if key in seen:
            continue
        mode = (bool(node.occupant_options), node.source_option_count > 0)
        if modes.get(mode, 0) >= quota:
            continue
        selected.append(node)
        seen.add(key)
        modes[mode] = modes.get(mode, 0) + 1
        if len(selected) >= width:
            return selected
    for node in nodes:
        key = state_key(node.state[0])
        if key in seen:
            continue
        selected.append(node)
        seen.add(key)
        if len(selected) >= width:
            break
    return selected


def global_assignment_cost(positions: np.ndarray, cube_types: np.ndarray,
                           target_sets: list[set[tuple[int, int, int]]],
                           cap: int = 96) -> int:
    """Minimum same-type Manhattan assignment cost for small residual sets.

    The full Hungarian assignment is exact when at most ``cap`` cubes remain
    misplaced. Large residuals use a bounded nearest-goal lower-bound proxy so
    scoring a beam node stays cheap; neither score changes simulator legality.
    """
    from scipy.optimize import linear_sum_assignment

    occupied_by_type: list[set[tuple[int, int, int]]] = [set() for _ in target_sets]
    for cube_id, point in enumerate(positions):
        occupied_by_type[int(cube_types[cube_id])].add(tuple(map(int, point)))
    total = 0
    residual = 0
    data: list[tuple[np.ndarray, np.ndarray]] = []
    for cube_type, goals_set in enumerate(target_sets):
        cube_ids = [i for i, value in enumerate(cube_types)
                    if int(value) == cube_type
                    and tuple(map(int, positions[i])) not in goals_set]
        goals = sorted(goals_set - occupied_by_type[cube_type])
        if len(cube_ids) != len(goals):
            # This should be equal for valid one-cube-per-cell states. If a
            # corrupted state is seen, use a safe nearest-goal fallback.
            residual += len(cube_ids)
        if not cube_ids:
            continue
        data.append((positions[cube_ids].astype(np.int64), np.asarray(goals, dtype=np.int64)))
        residual += len(cube_ids)
    if residual <= cap:
        for cube_positions, goals in data:
            if len(cube_positions) != len(goals):
                continue
            cost = np.abs(cube_positions[:, None, :] - goals[None, :, :]).sum(axis=2)
            rows, cols = linear_sum_assignment(cost)
            total += int(cost[rows, cols].sum())
        return total
    from scipy.spatial import cKDTree
    for cube_positions, goals in data:
        if len(goals) == 0:
            continue
        tree = cKDTree(goals)
        distances, _indices = tree.query(cube_positions, k=min(8, len(goals)), p=1)
        total += int(np.asarray(distances).reshape(len(cube_positions), -1)[:, 0].sum())
    return total


def cooperative_score(state: tuple[np.ndarray, tuple[np.ndarray, ...], tuple[np.ndarray, ...], Any],
                      source: int, goal: tuple[int, int, int], cube_types: np.ndarray,
                      target_sets: list[set[tuple[int, int, int]]]
                      ) -> tuple[int, int, int, float, bool]:
    from precondition_unlock_planner import _pattern_needs

    positions = state[0]
    matches = exact_matches(positions, cube_types, target_sets)
    assignment = global_assignment_cost(positions, cube_types, target_sets)
    distance = int(np.abs(positions[source] - np.asarray(goal, dtype=np.int64)).sum())
    needs = _pattern_needs(positions, source, goal, state[3])
    exact_needs = [need.cost for need in needs
                   if tuple(map(int, positions[source] + np.asarray(need.displacement, dtype=np.int64))) == goal]
    if exact_needs:
        pattern_cost = min(exact_needs)
    elif needs:
        pattern_cost = min(need.cost + 0.75 * int(np.abs(
            positions[source] + np.asarray(need.displacement, dtype=np.int64)
            - np.asarray(goal, dtype=np.int64)).sum()) for need in needs)
    else:
        pattern_cost = 20.0 + distance
    focus_connectivity_open = connectivity_allows_removal(state[2], source)
    return matches, assignment, distance, pattern_cost, focus_connectivity_open


def replay_from_state(root_state: tuple[np.ndarray, tuple[np.ndarray, ...],
                                         tuple[np.ndarray, ...], Any],
                      moves: list[tuple[int, int]]) -> tuple[ProgrammableCubes, int]:
    sim = restore(root_state)
    for index, (cube_id, move_id) in enumerate(moves):
        if sim.apply_single_update_step(cube_id, move_id, step=index) != 1:
            raise ValueError(f"Checkpoint path contains illegal move {index}: {(cube_id, move_id)}")
    return sim, len(moves)


def validate_frontier_payload(payload: dict[str, Any], initial: np.ndarray,
                               expected_inputs: dict[str, str], expected_moveset_hash: str,
                               cube_types: np.ndarray,
                               target_sets: list[set[tuple[int, int, int]]],
                               command_limit: int
                               ) -> tuple[tuple[np.ndarray, tuple[np.ndarray, ...],
                                                tuple[np.ndarray, ...], Any],
                                          list[CooperativeNode], set[str]]:
    """Replay the saved root and every frontier path before trusting cached state."""
    if payload.get("input_sha256") != expected_inputs:
        raise ValueError("Checkpoint ESA simulator or scenario input files have changed.")
    if payload.get("moveset_sha256") != expected_moveset_hash:
        raise ValueError("Checkpoint ESA moveset fingerprint does not match this installation.")
    root_prefix = [(int(pair[0]), int(pair[1])) for pair in payload["task"]["root_prefix"]]
    saved_best_moves = [(int(pair[0]), int(pair[1]))
                        for pair in payload["global_best"]["moves"]]
    if root_prefix != saved_best_moves:
        raise ValueError("Checkpoint task root is not the saved verified global-best path.")
    if len(root_prefix) > command_limit:
        raise ValueError("Checkpoint root prefix exceeds the official command limit.")
    root_sim, _ = replay(initial, root_prefix)
    root_state = snapshot(root_sim)
    _compare_saved_state(root_state, payload["task"]["root_state"], "root")
    root_matches = exact_matches(root_state[0], cube_types, target_sets)
    if root_matches != int(payload["task"]["root_matches"]):
        raise ValueError("Checkpoint root placement count does not match replay.")

    task = payload["task"]
    source = int(task["source"])
    occupant = None if task["occupant"] is None else int(task["occupant"])
    goal = tuple(map(int, task["goal"]))
    visited_raw = payload.get("visited_state_hashes")
    if not isinstance(visited_raw, list):
        raise ValueError("Checkpoint visited-state hashes are missing.")
    visited: set[str] = set()
    for item in visited_raw:
        if not isinstance(item, str) or len(item) != 64:
            raise ValueError("Checkpoint contains a malformed visited-state hash.")
        try:
            int(item, 16)
        except ValueError as error:
            raise ValueError("Checkpoint contains a malformed visited-state hash.") from error
        visited.add(item)
    if state_hash(root_state[0]) not in visited:
        raise ValueError("Checkpoint visited set does not include its root state.")

    frontier: list[CooperativeNode] = []
    for index, raw_node in enumerate(payload.get("frontier", [])):
        relative_path = tuple((int(pair[0]), int(pair[1]))
                              for pair in raw_node["relative_path_from_root"])
        full_path = [(int(pair[0]), int(pair[1])) for pair in raw_node["path_from_initial"]]
        if full_path != root_prefix + list(relative_path):
            raise ValueError(f"Checkpoint frontier node {index} has an inconsistent complete path.")
        if len(full_path) > command_limit or int(raw_node["depth"]) != len(relative_path):
            raise ValueError(f"Checkpoint frontier node {index} has an invalid depth or command count.")
        replayed, _ = replay_from_state(root_state, list(relative_path))
        replayed_state = snapshot(replayed)
        _compare_saved_state(replayed_state, raw_node["state"], f"frontier node {index}")
        if raw_node["state"].get("moveset_sha256") != expected_moveset_hash:
            raise ValueError(f"Checkpoint frontier node {index} has a different moveset fingerprint.")
        recomputed = cooperative_score(replayed_state, source, goal, cube_types, target_sets)
        stored = (int(raw_node["matches"]), int(raw_node["assignment_cost"]),
                  int(raw_node["focus_distance"]), float(raw_node["pattern_cost"]))
        if (recomputed[:3] != stored[:3]
                or not np.isclose(recomputed[3], stored[3], rtol=0.0, atol=1e-9)
                or recomputed[4] != bool(raw_node["focus_connectivity_open"])):
            raise ValueError(f"Checkpoint frontier node {index} has inconsistent stored costs.")
        if state_hash(replayed_state[0]) not in visited:
            raise ValueError(f"Checkpoint frontier node {index} is absent from the visited set.")
        expected_helpers = tuple(move for move in relative_path if move[0] != source)
        stored_helpers = tuple((int(pair[0]), int(pair[1]))
                               for pair in raw_node.get("helper_moves", expected_helpers))
        if stored_helpers != expected_helpers:
            raise ValueError(f"Checkpoint frontier node {index} has inconsistent helper history.")
        frontier.append(CooperativeNode(replayed_state, relative_path,
                                        stored_helpers, *recomputed))

    if not payload.get("search_complete", False) and not frontier:
        raise ValueError("Incomplete checkpoint has an empty frontier; refusing to resume it.")
    return root_state, frontier, visited


def select_cooperative_beam(nodes: list[CooperativeNode], width: int,
                            focus_cube_id: int,
                            rng: np.random.Generator) -> list[CooperativeNode]:
    """Retain exact-match levels and distinct assignment/topology alternatives."""
    tie_break = {id(node): float(rng.random()) for node in nodes}
    nodes.sort(key=lambda node: (node.score, tie_break[id(node)]), reverse=True)
    selected: list[CooperativeNode] = []
    seen: set[bytes] = set()
    bands = sorted({node.matches for node in nodes}, reverse=True)
    quotas: dict[int, int] = {}
    if bands:
        quotas[bands[0]] = max(1, width // 2)
        if len(bands) > 1:
            quotas[bands[1]] = max(1, width // 4)
    for node in nodes:
        key = state_key(node.state[0])
        if key in seen or len(selected) >= width:
            continue
        quota = quotas.get(node.matches, max(1, width // max(2, len(bands))))
        current_band_count = sum(item.matches == node.matches for item in selected)
        # Distinct focus locations help preserve routes that temporarily move
        # the source away from the nearest geometric path.
        focus_key = tuple(map(int, node.state[0][focus_cube_id]))
        existing_focus = {tuple(map(int, item.state[0][focus_cube_id])) for item in selected}
        if current_band_count >= quota and len(selected) >= width // 2:
            continue
        if focus_key in existing_focus and current_band_count >= 2:
            continue
        selected.append(node)
        seen.add(key)
    if len(selected) < width:
        for node in nodes:
            key = state_key(node.state[0])
            if key in seen:
                continue
            selected.append(node)
            seen.add(key)
            if len(selected) >= width:
                break
    return selected


def cooperative_goal_search(root_state: tuple[np.ndarray, tuple[np.ndarray, ...], tuple[np.ndarray, ...], Any],
                            source: int, goal: tuple[int, int, int], occupant: int | None,
                            prefix: list[tuple[int, int]], initial: np.ndarray,
                            cube_types: np.ndarray, targets: np.ndarray, target_types: np.ndarray,
                            target_sets: list[set[tuple[int, int, int]]], command_limit: int,
                            args: argparse.Namespace, budget: Budget,
                            root_matches: int, rng: np.random.Generator,
                            resume_frontier: list[CooperativeNode] | None = None,
                            resume_visited: set[str] | None = None,
                            resume_depth: int = 0,
                            resume_metrics: dict[str, int] | None = None,
                            checkpoint_callback: Any = None
                            ) -> tuple[list[tuple[int, int]] | None, int, dict[str, Any]]:
    """Interleave focus and helper moves in one global legal-state beam.

    Unlike a route BFS that freezes every other cube, each beam edge may move
    the focus cube or a pattern-derived helper. This supports longer sequences
    where blockers must move again during the focus cube's route.
    """
    root_positions = root_state[0]
    root_score = cooperative_score(root_state, source, goal, cube_types, target_sets)
    matches, assignment, distance, pattern_cost, focus_mobile = root_score
    root = CooperativeNode(root_state, tuple(), tuple(), *root_score)
    if resume_frontier is None:
        beam = [root]
        visited = {state_hash(root_positions)}
        best_local = root_matches
        expanded = 0
        accepted_states = 0
        rejected = 0
        max_depth_reached = 0
        route_probes = 0
        route_nodes_expanded = 0
        next_depth = 1
        if checkpoint_callback is not None:
            checkpoint_callback(beam, visited, 0, False,
                                {"expanded": expanded, "accepted_states": accepted_states,
                                 "rejected_actions": rejected, "max_depth_reached": max_depth_reached,
                                 "route_probes": route_probes,
                                 "route_nodes_expanded": route_nodes_expanded})
    else:
        beam = resume_frontier
        visited = set(resume_visited or ())
        best_local = max((node.matches for node in beam), default=root_matches)
        metrics = resume_metrics or {}
        expanded = int(metrics.get("expanded", 0))
        accepted_states = int(metrics.get("accepted_states", 0))
        rejected = int(metrics.get("rejected_actions", 0))
        max_depth_reached = int(metrics.get("max_depth_reached", resume_depth))
        route_probes = int(metrics.get("route_probes", 0))
        route_nodes_expanded = int(metrics.get("route_nodes_expanded", 0))
        next_depth = resume_depth + 1
        print(f"{args.problem}: validated resume frontier at depth {resume_depth}; "
              f"nodes={len(beam)} visited={len(visited)}", flush=True)

    for depth in range(next_depth, args.chain_depth + 1):
        if not budget.available():
            break
        children: list[CooperativeNode] = []
        for node in beam:
            if len(prefix) + len(node.path) >= command_limit:
                continue
            helpers = active_helpers(node.state, occupant, source, goal,
                                     args.active_radius, args.active_limit)
            active = [source]
            if occupant is not None:
                active.append(occupant)
            active.extend(helper for helper in helpers if helper not in active)
            for cube_id in active:
                possible, connectivity_skips, geometry_skips = predicted_legal_moves(
                    node.state, cube_id)
                budget.prefiltered_connectivity += connectivity_skips
                budget.prefiltered_geometry += geometry_skips
                for move_id in possible:
                    branch = restore(node.state)
                    status = budget.apply(branch, cube_id, move_id)
                    if status is None:
                        break
                    if status == 0:
                        rejected += 1
                        continue
                    child_state = snapshot(branch)
                    digest = state_hash(child_state[0])
                    if digest in visited:
                        continue
                    visited.add(digest)
                    accepted_states += 1
                    child_path = node.path + ((cube_id, move_id),)
                    child_helper_moves = node.helper_moves
                    if cube_id != source:
                        child_helper_moves += ((cube_id, move_id),)
                    scored = cooperative_score(child_state, source, goal, cube_types, target_sets)
                    child = CooperativeNode(child_state, child_path,
                                            child_helper_moves, *scored)
                    if len(prefix) + len(child_path) <= command_limit and child.matches > best_local:
                        candidate = prefix + list(child_path)
                        replay_sim, _ = replay(initial, candidate)
                        replay_score = exact_matches(replay_sim.cube_position, cube_types, target_sets)
                        if replay_score != child.matches or not np.array_equal(replay_sim.cube_position, child_state[0]):
                            raise RuntimeError("Cooperative beam child failed independent replay.")
                        return list(child_path), replay_score, {
                            "search_kind": "interleaved_global_legal_move_beam",
                            "cooperative_depth": depth,
                            "beam_nodes_expanded": expanded,
                            "accepted_states": accepted_states,
                            "rejected_actions": rejected,
                            "assignment_cost": child.assignment_cost,
                            "focus_distance": child.focus_distance,
                            "pattern_cost": child.pattern_cost,
                            "replay_status": "PASS",
                        }
                    best_local = max(best_local, child.matches)
                    children.append(child)
                if not budget.available():
                    break
            if not budget.available():
                break
        if not children:
            beam = []
            if checkpoint_callback is not None:
                checkpoint_callback([], visited, depth, True,
                                    {"expanded": expanded, "accepted_states": accepted_states,
                                     "rejected_actions": rejected, "max_depth_reached": max_depth_reached,
                                     "route_probes": route_probes,
                                     "route_nodes_expanded": route_nodes_expanded})
            break
        beam = select_cooperative_beam(children, args.beam_width, source, rng)
        expanded += len(beam)
        max_depth_reached = depth

        # Finish the focus route from a few diverse promising states before
        # spending another full beam layer. This uses the same official move
        # checker and keeps the other cubes fixed during the bounded BFS.
        for node in beam[:args.finish_nodes_per_depth]:
            occupied_now = {tuple(map(int, point)): cube_id
                            for cube_id, point in enumerate(node.state[0])}
            goal_occupant = occupied_now.get(goal)
            if goal_occupant is not None and goal_occupant != source:
                continue
            if not budget.available():
                break
            route_probes += 1
            remaining_for_routes = max(1, budget.limit - budget.proposals)
            route_cap = max(6, min(120, remaining_for_routes //
                                   max(1, args.finish_nodes_per_depth)))
            route_path, routed_state, route_expanded = route_one_cube(
                node.state, source, {goal}, budget, args.route_node_limit, route_cap)
            route_nodes_expanded += route_expanded
            if route_path is None or routed_state is None:
                continue
            route_actions = [(source, move_id) for move_id in route_path]
            variants: list[tuple[Any, list[tuple[int, int]], int]] = []
            direct_finish = restore(routed_state)
            direct_matches = exact_matches(direct_finish.cube_position, cube_types, target_sets)
            variants.append((snapshot(direct_finish), [], direct_matches))

            restored_finish = restore(routed_state)
            restored_actions: list[tuple[int, int]] = []
            for helper_id, helper_move in reversed(node.helper_moves):
                inverse = (helper_id, helper_move ^ 1)
                if budget.apply(restored_finish, *inverse) != 1:
                    break
                restored_actions.append(inverse)
                restored_matches = exact_matches(
                    restored_finish.cube_position, cube_types, target_sets)
                # Keep each legal prefix of the reverse sequence. A later
                # helper may be temporarily impossible to restore, while an
                # earlier prefix already recovers more correctly placed cubes.
                variants.append((snapshot(restored_finish),
                                 list(restored_actions), restored_matches))

            variants.sort(key=lambda row: row[2], reverse=True)
            for final_state_snapshot, restore_actions, route_matches in variants:
                candidate_length = (len(prefix) + len(node.path) + len(route_path)
                                    + len(restore_actions))
                if candidate_length > command_limit or route_matches <= root_matches:
                    continue
                final_state = restore(final_state_snapshot)
                full_candidate = prefix + list(node.path) + route_actions + restore_actions
                replay_sim, _ = replay(initial, full_candidate)
                replay_matches = exact_matches(replay_sim.cube_position, cube_types, target_sets)
                if (replay_matches != route_matches
                        or not np.array_equal(replay_sim.cube_position, final_state.cube_position)):
                    raise RuntimeError("Cooperative route and helper-restore macro failed replay.")
                return list(node.path) + route_actions + restore_actions, replay_matches, {
                    "search_kind": "cooperative_legal_beam_route_and_reverse_helper_restore",
                    "cooperative_depth": depth,
                    "beam_nodes_expanded": expanded,
                    "accepted_states": accepted_states,
                    "rejected_actions": rejected,
                    "route_probes": route_probes,
                    "route_nodes_expanded": route_nodes_expanded,
                    "helper_restore_attempts": len(node.helper_moves),
                    "helper_restore_count": len(restore_actions),
                    "assignment_cost": global_assignment_cost(
                        replay_sim.cube_position, cube_types, target_sets),
                    "focus_distance": int(np.abs(
                        replay_sim.cube_position[source] - np.asarray(goal, dtype=np.int64)).sum()),
                    "replay_status": "PASS",
                }
        if checkpoint_callback is not None:
            checkpoint_callback(beam, visited, depth, False,
                                {"expanded": expanded, "accepted_states": accepted_states,
                                 "rejected_actions": rejected, "max_depth_reached": max_depth_reached,
                                 "route_probes": route_probes,
                                 "route_nodes_expanded": route_nodes_expanded})
        print(f"{args.problem}: dependency-chain frontier depth={depth} nodes={len(beam)} "
              f"visited={len(visited)} accepted_states={accepted_states}", flush=True)
    search_complete = (not beam or max_depth_reached >= args.chain_depth)
    if checkpoint_callback is not None and search_complete and beam:
        checkpoint_callback(beam, visited, max_depth_reached, True,
                            {"expanded": expanded, "accepted_states": accepted_states,
                             "rejected_actions": rejected, "max_depth_reached": max_depth_reached,
                             "route_probes": route_probes,
                             "route_nodes_expanded": route_nodes_expanded})
    return None, root_matches, {
        "search_kind": "interleaved_global_legal_move_beam",
        "cooperative_depth": max_depth_reached,
        "beam_nodes_expanded": expanded,
        "accepted_states": accepted_states,
        "rejected_actions": rejected,
        "route_probes": route_probes,
        "route_nodes_expanded": route_nodes_expanded,
        "best_focus_distance": min((node.focus_distance for node in beam), default=distance),
        "best_assignment_cost": min((node.assignment_cost for node in beam), default=assignment),
        "best_pattern_cost": min((node.pattern_cost for node in beam), default=pattern_cost),
        "search_complete": search_complete,
    }


def route_one_cube(start: tuple[np.ndarray, tuple[np.ndarray, ...], tuple[np.ndarray, ...], Any],
                   cube_id: int, goals: set[tuple[int, int, int]], budget: Budget,
                   node_limit: int, proposal_cap: int) -> tuple[tuple[int, ...] | None,
                                             tuple[np.ndarray, tuple[np.ndarray, ...], tuple[np.ndarray, ...], Any] | None,
                                             int]:
    """BFS over one cube while freezing all other cubes; every edge is ESA-tested."""
    if tuple(map(int, start[0][cube_id])) in goals:
        return tuple(), start, 0
    if not connectivity_allows_removal(start[2], cube_id):
        return None, None, 0
    queue = deque([(start, tuple())])
    seen = {tuple(map(int, start[0][cube_id]))}
    expanded = 0
    start_proposals = budget.proposals
    while (queue and expanded < node_limit and budget.available()
           and budget.proposals - start_proposals < proposal_cap):
        state, path = queue.popleft()
        expanded += 1
        possible, connectivity_skips, geometry_skips = predicted_legal_moves(state, cube_id)
        budget.prefiltered_connectivity += connectivity_skips
        budget.prefiltered_geometry += geometry_skips
        for move_id in possible:
            branch = restore(state)
            status = budget.apply(branch, cube_id, move_id)
            if status != 1:
                if not budget.available():
                    break
                continue
            position = tuple(map(int, branch.cube_position[cube_id]))
            if position in goals:
                return path + (move_id,), snapshot(branch), expanded
            if position not in seen:
                seen.add(position)
                queue.append((snapshot(branch), path + (move_id,)))
            if not budget.available():
                break
    return None, None, expanded


def finish_chain(node: BeamNode, occupant: int | None, source: int, goal: tuple[int, int, int],
                 helper_moves: tuple[tuple[int, int], ...],
                 root_matches: int, initial: np.ndarray, cube_types: np.ndarray,
                 targets: np.ndarray, target_types: np.ndarray,
                 target_sets: list[set[tuple[int, int, int]]], prefix: list[tuple[int, int]],
                 command_limit: int, route_node_limit: int,
                 budget: Budget) -> tuple[list[tuple[int, int]] | None, int, dict[str, Any]]:
    """Route the wrong-type occupant away (if present), place source, restore helpers."""
    best_moves = None
    best_matches = root_matches
    details: dict[str, Any] = {"exit_move": None, "occupant_route_length": 0,
                               "source_route_length": 0, "helper_restore_count": 0}
    exits: tuple[int | None, ...] = node.occupant_options if occupant is not None else (None,)
    for exit_move in exits:
        state_after_exit = node.state
        occupant_path: tuple[int, ...] = tuple()
        expanded_occupant = 0
        if occupant is not None:
            branch = restore(node.state)
            if budget.apply(branch, occupant, int(exit_move)) != 1:
                continue
            after_exit = snapshot(branch)
            occupied = {tuple(map(int, p)) for p in after_exit[0]}
            occupant_type = int(cube_types[occupant])
            occupant_goals = target_sets[occupant_type] - occupied
            if not occupant_goals:
                continue
            route_cap = max(24, min(180, budget.limit // 20))
            occupant_path_result, after_occupant, expanded_occupant = route_one_cube(
                after_exit, occupant, occupant_goals, budget, route_node_limit, route_cap)
            if occupant_path_result is None or after_occupant is None:
                continue
            occupant_path = occupant_path_result
            state_after_exit = after_occupant

        source_path, after_source, expanded_source = route_one_cube(
            state_after_exit, source, {goal}, budget, route_node_limit,
            max(24, min(180, budget.limit // 20)))
        if source_path is None or after_source is None:
            continue
        final_sim = restore(after_source)
        restored = 0
        restore_path: list[tuple[int, int]] = []
        restore_ok = True
        for helper_id, helper_move in reversed(helper_moves):
            inverse = (helper_id, helper_move ^ 1)
            if budget.apply(final_sim, *inverse) != 1:
                restore_ok = False
                break
            restored += 1
            restore_path.append(inverse)
        if not restore_ok:
            continue
        final_score = exact_matches(final_sim.cube_position, cube_types, target_sets)
        combined_suffix = list(helper_moves)
        if occupant is not None:
            combined_suffix.append((occupant, int(exit_move)))
            combined_suffix += [(occupant, move_id) for move_id in occupant_path]
        combined_suffix += [(source, move_id) for move_id in source_path]
        combined_suffix += restore_path
        if len(prefix) + len(combined_suffix) > command_limit or final_score <= root_matches:
            continue
        candidate = prefix + combined_suffix
        replay_sim, _ = replay(initial, candidate)
        replay_score = exact_matches(replay_sim.cube_position, cube_types, target_sets)
        if replay_score != final_score or not np.array_equal(replay_sim.cube_position, final_sim.cube_position):
            raise RuntimeError("Full replay differs from the planned chain state.")
        if replay_score > best_matches:
            best_matches = replay_score
            best_moves = combined_suffix
            details = {
                "exit_move": exit_move,
                "occupant_route_length": len(occupant_path),
                "source_route_length": len(source_path),
                "occupant_route_expanded": expanded_occupant,
                "source_route_expanded": expanded_source,
                "helper_restore_count": restored,
                "final_replay": "PASS",
            }
    return best_moves, best_matches, details


def search_pair(positions: np.ndarray, sim: ProgrammableCubes,
                occupant: int | None, source: int, goal: tuple[int, int, int],
                prefix: list[tuple[int, int]], initial: np.ndarray,
                cube_types: np.ndarray, targets: np.ndarray, target_types: np.ndarray,
                target_sets: list[set[tuple[int, int, int]]], command_limit: int,
                args: argparse.Namespace, budget: Budget,
                rng: np.random.Generator,
                resume_search: dict[str, Any] | None = None,
                checkpoint_callback: Any = None) -> tuple[list[tuple[int, int]] | None,
                                                                    int, dict[str, Any]]:
    root = snapshot(sim)
    root_matches = exact_matches(positions, cube_types, target_sets)
    path, score, details = cooperative_goal_search(
        root, source, goal, occupant, prefix, initial, cube_types, targets,
        target_types, target_sets, command_limit, args, budget, root_matches, rng,
        None if resume_search is None else resume_search["frontier"],
        None if resume_search is None else resume_search["visited"],
        0 if resume_search is None else int(resume_search["depth"]),
        None if resume_search is None else resume_search.get("metrics"),
        checkpoint_callback)
    if path is not None or not budget.available():
        return path, score, details
    occupant_opts, source_count, source_best_distance = focus_options(root, occupant, source, goal, budget)
    root_node = BeamNode(
        root, tuple(), occupant_opts, source_count, source_best_distance, root_matches,
        (int(source_best_distance < int(np.abs(positions[source] - np.asarray(goal)).sum())),
         int(source_count > 0), int(occupant is None or bool(occupant_opts)),
         min(6, len(occupant_opts) + source_count)),
    )
    beam = [root_node]
    visited = {state_key(positions)}
    attempt_details: dict[str, Any] = {"helper_depth_reached": 0, "beam_nodes": 0}

    for depth in range(0, args.max_helper_depth + 1):
        # Routing from every beam node consumed most of the budget before the
        # helper beam could grow beyond one or two layers.  Route only from the
        # best few diverse states at each depth; reserve the remaining budget
        # for longer coordinated helper chains.
        for node in beam[:args.finish_nodes_per_depth]:
            if node.source_option_count and (occupant is None or node.occupant_options):
                suffix, score, details = finish_chain(
                    node, occupant, source, goal, node.helper_moves, root_matches,
                    initial, cube_types, targets, target_types, target_sets, prefix,
                    command_limit, args.route_node_limit, budget)
                if suffix is not None:
                    return suffix, score, {**attempt_details, **details}
                if not budget.available():
                    return None, root_matches, attempt_details
        if depth == args.max_helper_depth or not budget.available():
            break
        children: list[BeamNode] = []
        for parent in beam:
            parent_state = parent.state
            helpers = active_helpers(parent_state, occupant, source, goal,
                                     args.active_radius, args.active_limit)
            for helper_id in helpers:
                possible, connectivity_skips, geometry_skips = predicted_legal_moves(
                    parent_state, helper_id)
                budget.prefiltered_connectivity += connectivity_skips
                budget.prefiltered_geometry += geometry_skips
                for move_id in possible:
                    branch = restore(parent_state)
                    status = budget.apply(branch, helper_id, move_id)
                    if status != 1:
                        if not budget.available():
                            break
                        continue
                    child_state = snapshot(branch)
                    key = state_key(child_state[0])
                    if key in visited:
                        continue
                    visited.add(key)
                    occ_opts, src_count, source_distance = focus_options(child_state, occupant, source, goal, budget)
                    matches = exact_matches(child_state[0], cube_types, target_sets)
                    source_progress = int(source_distance < parent.source_best_distance)
                    score = (source_progress, int(src_count > 0),
                             int(occupant is None or bool(occ_opts)), min(6, len(occ_opts) + src_count))
                    child = BeamNode(child_state, parent.helper_moves + ((helper_id, move_id),),
                                     occ_opts, src_count, source_distance, matches, score)
                    children.append(child)
                    if not budget.available():
                        break
                if not budget.available():
                    break
            if not budget.available():
                break
        if not children:
            break
        beam = select_beam(children, args.beam_width)
        attempt_details["beam_nodes"] += len(children)
        attempt_details["helper_depth_reached"] = depth + 1
    return None, root_matches, attempt_details


def run(args: argparse.Namespace) -> Path:
    started = perf_counter()
    os.chdir(ESA_DIR)
    resume_payload = None
    resume_path = None
    if args.resume_checkpoint is not None:
        resume_path = args.resume_checkpoint.expanduser()
        if not resume_path.is_absolute():
            resume_path = ROOT / resume_path
        resume_path = resume_path.resolve()
        resume_payload = read_frontier_checkpoint(resume_path)
        if str(resume_payload.get("scenario", "")).lower() != args.problem.lower():
            raise ValueError("Resume checkpoint belongs to a different ESA scenario.")
        if int(resume_payload.get("seed", -1)) != args.seed:
            raise ValueError("Resume seed differs from the checkpoint seed.")

    udp = programmable_cubes_UDP(args.problem)
    data_dir = Path(udp.setup["path"])
    initial = np.asarray(np.load(data_dir / "Initial_Config.npy"), dtype=np.int64)
    cube_types = np.asarray(np.load(data_dir / "Initial_Cube_Types.npy"), dtype=np.int64)
    targets = np.asarray(np.load(data_dir / "Target_Config.npy"), dtype=np.int64)
    target_types = np.asarray(np.load(data_dir / "Target_Cube_Types.npy"), dtype=np.int64)
    command_limit = int(udp.setup["max_cmds"])
    type_count = int(max(cube_types.max(), target_types.max())) + 1
    target_sets = make_target_sets(targets, target_types, type_count)
    input_hashes = scenario_input_hashes(data_dir, ESA_DIR)
    official_empty_sim = ProgrammableCubes(initial.copy())
    moveset_hash = moveset_fingerprint(official_empty_sim.moveset)
    if resume_payload is not None:
        if int(resume_payload.get("official_command_limit", -1)) != command_limit:
            raise ValueError("Official command limit differs from the frontier checkpoint.")
        if not resume_parameters_compatible(resume_payload.get("search_parameters", {}),
                                            search_parameters(args)):
            raise ValueError("Search parameters differ from the frontier checkpoint.")

    if resume_payload is not None:
        stored_source = Path(resume_payload["source_result"])
        source_path = args.start_result or stored_source
        if not source_path.is_absolute():
            source_path = ROOT / source_path
        if source_path.resolve() != stored_source.resolve():
            raise ValueError("--start-result differs from the source recorded in the checkpoint.")
        if hash_file(source_path) != resume_payload.get("source_result_sha256"):
            raise ValueError("Warm-start result changed since the frontier checkpoint was saved.")
    else:
        source_path = args.start_result or DEFAULT_STARTS[args.problem]
    if not source_path.is_absolute():
        source_path = ROOT / source_path
    source_path = source_path.resolve()
    source_json = json.loads(source_path.read_text(encoding="utf-8"))
    source_best = source_json.get("best_verified_official_result", source_json.get("best"))
    if source_best is None and "chromosome" in source_json:
        source_best = source_json
    if not isinstance(source_best, dict) or str(source_json.get("scenario", "")).lower() != args.problem.lower():
        raise ValueError("Warm-start JSON is invalid for the requested scenario.")
    seed_moves = parse_chromosome(source_best["chromosome"], command_limit)
    seed_sim, _ = replay(initial, seed_moves)
    if not np.array_equal(seed_sim.cube_position, np.asarray(source_best["final_positions"], dtype=np.int64)):
        raise RuntimeError("Warm-start failed independent replay comparison.")
    source_matches = exact_matches(seed_sim.cube_position, cube_types, target_sets)

    validated_resume = None
    if resume_payload is not None:
        root_state, resume_frontier, resume_visited = validate_frontier_payload(
            resume_payload, initial, input_hashes, moveset_hash, cube_types,
            target_sets, command_limit)
        if resume_payload.get("source_result_sha256") != hash_file(source_path):
            raise ValueError("Checkpoint warm-start checksum does not match.")
        task_data = resume_payload["task"]
        validated_resume = {
            "root_state": root_state,
            "frontier": resume_frontier,
            "visited": resume_visited,
            "depth": int(resume_payload["depth"]),
            "metrics": resume_payload.get("search_metrics", {}),
            "task": task_from_json(task_data),
            "search_complete": bool(resume_payload.get("search_complete", False)),
        }
        global_best = resume_payload["global_best"]
        best_moves = [(int(pair[0]), int(pair[1])) for pair in global_best["moves"]]
        best_sim, _ = replay(initial, best_moves)
        best_positions = best_sim.cube_position.copy()
        if not np.array_equal(best_positions,
                              np.asarray(global_best["positions"], dtype=np.int64)):
            raise ValueError("Checkpoint global-best positions do not match independent replay.")
        best_matches = exact_matches(best_positions, cube_types, target_sets)
        if best_matches != int(global_best["matches"]):
            raise ValueError("Checkpoint global-best match count is inconsistent.")
        baseline_matches = int(resume_payload["baseline_matches"])
        fitness_calls = int(resume_payload.get("fitness_calls", 0))
        prior_budget = resume_payload["budget"]
        prior_attempts = list(resume_payload.get("attempts", []))
        tried_tasks = {task_from_json(item) for item in resume_payload.get("tried_tasks", [])}
        task_attempt_count = int(resume_payload.get("task_attempt_count", 0))
        accumulated_elapsed = float(resume_payload.get("cumulative_elapsed_seconds", 0.0))
        rng = np.random.default_rng(args.seed)
        try:
            rng.bit_generator.state = resume_payload["rng_state"]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Checkpoint random-generator state is invalid.") from error
    else:
        best_moves = list(seed_moves)
        best_positions = seed_sim.cube_position.copy()
        best_matches = source_matches
        baseline_matches = best_matches
        fitness_calls = 0
        prior_attempts = []
        tried_tasks = set()
        task_attempt_count = 0
        accumulated_elapsed = 0.0
        prior_budget = None
        rng = np.random.default_rng(args.seed)  # Stable tie-breaking across identical runs.

    output_root = args.output_root if args.output_root.is_absolute() else ROOT / args.output_root
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_label = f"occupied_target_chain_{args.problem}_seed_{args.seed}_{stamp}"
    if resume_payload is not None:
        run_label += "_resume"
    out_dir = output_root / run_label
    checkpoint_dir = out_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_number = 0
    frontier_number = 0

    def verify_official(candidate_moves: list[tuple[int, int]],
                        expected_positions: np.ndarray | None = None) -> tuple[np.ndarray, float, int]:
        nonlocal fitness_calls
        if len(candidate_moves) > command_limit:
            raise RuntimeError("Candidate exceeds the official command limit.")
        replay_sim, _ = replay(initial, candidate_moves)
        if expected_positions is not None and not np.array_equal(replay_sim.cube_position, expected_positions):
            raise RuntimeError("Independent replay differs from candidate simulator positions.")
        score = exact_matches(replay_sim.cube_position, cube_types, target_sets)
        fit = float(udp.fitness(make_chromosome(candidate_moves))[0])
        fitness_calls += 1
        if not np.array_equal(udp.final_cube_positions, replay_sim.cube_position):
            raise RuntimeError("udp.fitness final positions differ from independent replay.")
        return replay_sim.cube_position.copy(), fit, score

    def save_checkpoint(candidate_moves: list[tuple[int, int]], positions: np.ndarray,
                        matches: int, fitness: float, kind: str) -> Path:
        nonlocal checkpoint_number
        checkpoint_number += 1
        complete = complete_match(positions, cube_types, targets, target_types)
        payload = {
            "algorithm": "occupied-target release, same-type reroute, and reversible helper-chain planner",
            "scenario": args.problem,
            "seed": args.seed,
            "search_parameters": search_parameters(args),
            "checkpoint": checkpoint_number,
            "checkpoint_kind": kind,
            "cube_count": len(initial),
            "official_command_limit": command_limit,
            "source_result": str(source_path.resolve()),
            "correct_cubes": matches,
            "incorrect_cubes": len(initial) - matches,
            "match_percent": 100.0 * matches / len(initial),
            "all_positions_and_types_match_target": complete,
            "commands": len(candidate_moves),
            "fitness": fitness,
            "chromosome": make_chromosome(candidate_moves).tolist(),
            "final_positions": positions.tolist(),
            "replay_status": "PASS",
            "udp_position_match": True,
        }
        path = checkpoint_dir / f"checkpoint_{checkpoint_number:04d}_{matches}_of_{len(initial)}.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    seed_positions, current_fitness, seed_score = verify_official(best_moves, best_positions)
    if seed_score != best_matches:
        raise RuntimeError("Warm-start exact-match score changed during official verification.")
    if resume_payload is not None and not np.isclose(
            current_fitness, float(resume_payload["global_best"]["fitness"]), rtol=0.0, atol=1e-12):
        raise ValueError("Checkpoint fitness differs from the current official UDP evaluation.")
    seed_checkpoint = save_checkpoint(best_moves, seed_positions, seed_score, current_fitness,
                                     "verified_resume_start" if resume_payload is not None
                                     else "verified_warm_start")

    if resume_payload is None:
        overall_proposal_limit = args.max_proposals
        deadline = perf_counter() + args.time_limit_seconds
        budget = Budget(overall_proposal_limit, deadline)
    else:
        saved_proposals = int(prior_budget["proposals"])
        saved_remaining = int(prior_budget["remaining_proposals"])
        overall_proposal_limit = saved_proposals + saved_remaining + args.extend_proposals
        remaining_seconds = float(prior_budget["remaining_time_seconds"]) + args.extend_time_seconds
        budget = Budget(overall_proposal_limit, perf_counter() + remaining_seconds,
                        saved_proposals, int(prior_budget["accepted"]),
                        int(prior_budget["rejected"]),
                        int(prior_budget.get("prefiltered_connectivity", 0)),
                        int(prior_budget.get("prefiltered_geometry", 0)))
    attempts: list[dict[str, Any]] = prior_attempts
    stop_reason = "target_tasks_exhausted"
    can_resume_depth_limited_beam = bool(
        validated_resume is not None and validated_resume["frontier"]
        and args.chain_depth > int(resume_payload["search_parameters"]["chain_depth"])
    )
    pending_resume = (validated_resume if validated_resume is not None
                      and (not validated_resume["search_complete"]
                           or can_resume_depth_limited_beam) else None)

    def save_frontier(beam: list[CooperativeNode], visited: set[str], depth: int,
                      search_complete: bool, metrics: dict[str, int],
                      task: tuple[int | None, int, tuple[int, int, int]],
                      root_state: tuple[np.ndarray, tuple[np.ndarray, ...],
                                         tuple[np.ndarray, ...], Any],
                      root_prefix: list[tuple[int, int]]) -> Path:
        nonlocal frontier_number
        frontier_number += 1
        payload = {
            "format": "occupied-target-frontier-v2",
            "algorithm": "occupied-target-chain cooperative global-move beam",
            "beam_ranking_revision": 2,
            "scenario": args.problem,
            "seed": args.seed,
            "search_parameters": search_parameters(args),
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_result": str(source_path),
            "source_result_sha256": hash_file(source_path),
            "input_sha256": input_hashes,
            "moveset_sha256": moveset_hash,
            "official_command_limit": command_limit,
            "baseline_matches": baseline_matches,
            "task": {**task_to_json(task),
                     "root_prefix": [list(move) for move in root_prefix],
                     "root_matches": exact_matches(root_state[0], cube_types, target_sets),
                     "root_state": serialize_state(root_state, moveset_hash)},
            "depth": int(depth),
            "search_complete": bool(search_complete),
            "search_metrics": metrics,
            "frontier": [serialize_node(node, root_prefix, moveset_hash) for node in beam],
            "visited_state_hashes": sorted(visited),
            "rng_state": rng.bit_generator.state,
            "budget": {
                "proposal_limit": overall_proposal_limit,
                "proposals": budget.proposals,
                "accepted": budget.accepted,
                "rejected": budget.rejected,
                "prefiltered_connectivity": budget.prefiltered_connectivity,
                "prefiltered_geometry": budget.prefiltered_geometry,
                "remaining_proposals": max(0, overall_proposal_limit - budget.proposals),
                "remaining_time_seconds": max(0.0, budget.deadline - perf_counter()),
            },
            "fitness_calls": fitness_calls,
            "global_best": {"moves": [list(move) for move in best_moves],
                            "positions": best_positions.tolist(),
                            "matches": best_matches, "fitness": current_fitness},
            "tried_tasks": tasks_to_json(tried_tasks),
            "task_attempt_count": task_attempt_count,
            "attempts": attempts,
            "cumulative_elapsed_seconds": accumulated_elapsed + perf_counter() - started,
            "frontier_sequence": frontier_number,
        }
        path = checkpoint_dir / f"frontier_{frontier_number:05d}_depth_{depth:03d}.json.gz"
        write_frontier_checkpoint(path, payload)
        print(f"{args.problem}: saved resumable checkpoint depth={depth} nodes={len(beam)} "
              f"visited={len(visited)} proposals={budget.proposals}/{overall_proposal_limit} "
              f"path={path}", flush=True)
        return path

    while budget.available() and (pending_resume is not None
                                  or task_attempt_count < args.max_target_pairs):
        if pending_resume is not None:
            task = pending_resume["task"]
        else:
            tasks = target_tasks(best_positions, cube_types, targets, target_types, target_sets)
            task = next((candidate for candidate in tasks if candidate not in tried_tasks), None)
        if task is None:
            stop_reason = "no_untried_missing_target_source_pair"
            break
        occupant, source, goal = task
        if pending_resume is None:
            tried_tasks.add(task)
            task_attempt_count += 1
        occupied = {tuple(map(int, p)): i for i, p in enumerate(best_positions)}
        if occupant != occupied.get(goal):
            # A preceding improvement changed which cube occupies this goal.
            pending_resume = None
            continue
        if tuple(map(int, best_positions[source])) in target_sets[int(cube_types[source])]:
            pending_resume = None
            continue

        root_matches = best_matches
        # Rebuild a clean live root from the retained global best. This is done
        # once per target task, never once per candidate move.
        current_sim, _ = replay(initial, best_moves)
        current_positions = current_sim.cube_position.copy()
        if not np.array_equal(current_positions, best_positions):
            raise RuntimeError("Retained global best changed before a target search.")
        full_proposal_limit = budget.limit
        remaining_task_slots = max(1, args.max_target_pairs - task_attempt_count + 1)
        remaining_proposals = max(1, full_proposal_limit - budget.proposals)
        per_task_limit = max(1, remaining_proposals // remaining_task_slots)
        task_proposal_limit = min(full_proposal_limit, budget.proposals + per_task_limit)
        proposal_start = budget.proposals
        accepted_start = budget.accepted
        rejected_start = budget.rejected
        connectivity_prefilter_start = budget.prefiltered_connectivity
        geometry_prefilter_start = budget.prefiltered_geometry
        budget.limit = task_proposal_limit
        root_state = snapshot(current_sim)

        def checkpoint_callback(beam: list[CooperativeNode], visited: set[str], depth: int,
                                search_complete: bool, metrics: dict[str, int]) -> None:
            save_frontier(beam, visited, depth, search_complete, metrics, task,
                          root_state, best_moves)

        try:
            suffix, score, detail = search_pair(
                current_positions, current_sim, occupant, source, goal, best_moves,
                initial, cube_types, targets, target_types, target_sets, command_limit,
                args, budget, rng,
                None if pending_resume is None else {
                    "frontier": pending_resume["frontier"],
                    "visited": pending_resume["visited"],
                    "depth": pending_resume["depth"],
                    "metrics": pending_resume["metrics"],
                }, checkpoint_callback)
        finally:
            budget.limit = full_proposal_limit
        pending_resume = None
        record: dict[str, Any] = {
            "target": list(goal), "occupant_cube_id": occupant,
            "incoming_cube_id": source, "matches_before": root_matches,
            "matches_after": score,
            "proposals": budget.proposals - proposal_start,
            "accepted_proposals": budget.accepted - accepted_start,
            "rejected_proposals": budget.rejected - rejected_start,
            "prefiltered_connectivity_moves": (
                budget.prefiltered_connectivity - connectivity_prefilter_start),
            "prefiltered_geometry_moves": budget.prefiltered_geometry - geometry_prefilter_start,
            **detail,
        }
        if suffix is not None and score > best_matches:
            candidate_moves = best_moves + suffix
            verified_positions, official_fitness, verified_score = verify_official(
                candidate_moves)
            if verified_score != score:
                raise RuntimeError("Candidate exact-match score differs from independent replay.")
            best_moves = candidate_moves
            best_positions = verified_positions
            best_matches = verified_score
            current_fitness = official_fitness
            checkpoint_path = save_checkpoint(best_moves, best_positions, best_matches,
                                              official_fitness, "verified_global_improvement")
            record.update({"status": "verified_improvement", "replay_status": "PASS",
                           "commands": len(best_moves), "fitness": official_fitness,
                           "checkpoint": str(checkpoint_path.resolve())})
            print(f"{args.problem}: best improved to {best_matches}/{len(initial)}; "
                  f"commands={len(best_moves)} proposals={budget.proposals}; "
                  f"checkpoint={checkpoint_path}", flush=True)
            # Search other current target tasks from this newly verified state.
            tried_tasks.clear()
        else:
            record.update({"status": "no_improving_chain", "replay_status": "not_applicable"})
            print(f"{args.problem}: abandoned target branch {goal} / source cube {source}; "
                  f"no verified improvement (task consumed {record['proposals']} proposals).", flush=True)
        attempts.append(record)
        print(f"{args.problem}: target={goal} source={source} occupant={occupant} "
              f"score={root_matches}->{best_matches} task_proposals={record['proposals']} "
              f"depth={record.get('helper_depth_reached', 0)}", flush=True)
        if best_matches == len(initial):
            stop_reason = "complete_target_reached"
            break
    if not budget.available() and best_matches < len(initial):
        stop_reason = "proposal_or_time_limit"

    final_positions, final_fitness, final_matches = verify_official(best_moves, best_positions)
    all_match = complete_match(final_positions, cube_types, targets, target_types)
    elapsed_current = perf_counter() - started
    elapsed = accumulated_elapsed + elapsed_current
    output = out_dir / f"{args.problem.lower()}_result.json"
    if output.exists():
        output = out_dir / f"{args.problem.lower()}_result_{datetime.now(timezone.utc).strftime('%H%M%S_%fZ')}.json"
    payload = {
        "algorithm": "occupied-target release, same-type reroute, and reversible helper-chain planner",
        "scenario": args.problem,
        "seed": args.seed,
        "cube_count": len(initial),
        "official_command_limit": command_limit,
        "baseline": {"source_result": str(source_path.resolve()),
                     "verified_checkpoint": str(seed_checkpoint.resolve()),
                     "correct_cubes": baseline_matches, "commands": len(seed_moves)},
        "parameters": {"max_proposals": args.max_proposals,
                       "time_limit_seconds": args.time_limit_seconds,
                       "extend_proposals": args.extend_proposals,
                       "extend_time_seconds": args.extend_time_seconds,
                       "beam_width": args.beam_width,
                       "chain_depth": args.chain_depth,
                       "finish_nodes_per_depth": args.finish_nodes_per_depth,
                       "max_helper_depth": args.max_helper_depth,
                       "active_radius": args.active_radius,
                       "active_limit": args.active_limit,
                       "route_node_limit": args.route_node_limit,
                       "max_target_pairs": args.max_target_pairs},
        "search": {"stop_reason": stop_reason, "proposals": budget.proposals,
                   "accepted_proposals": budget.accepted, "rejected_proposals": budget.rejected,
                   "prefiltered_connectivity_moves": budget.prefiltered_connectivity,
                   "prefiltered_geometry_moves": budget.prefiltered_geometry,
                   "fitness_calls": fitness_calls, "elapsed_seconds": elapsed,
                   "proposals_limit": overall_proposal_limit,
                   "resumed_from": None if resume_path is None else str(resume_path),
                   "attempts": attempts},
        "best_verified_official_result": {
            "correct_cubes": final_matches, "incorrect_cubes": len(initial) - final_matches,
            "match_percent": 100.0 * final_matches / len(initial),
            "all_positions_and_types_match_target": all_match,
            "commands": len(best_moves), "fitness": final_fitness,
            "chromosome": make_chromosome(best_moves).tolist(),
            "final_positions": final_positions.tolist(),
            "replay_status": "PASS", "udp_position_match": True,
        },
        "complete": all_match,
    }
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {output}", flush=True)
    print(f"{args.problem}: {final_matches}/{len(initial)} ({100*final_matches/len(initial):.2f}%), "
          f"fitness={final_fitness:.12f}, commands={len(best_moves)}/{command_limit}, "
          f"proposals={budget.proposals}, accepted={budget.accepted}, rejected={budget.rejected}, "
          f"fitness_calls={fitness_calls}, elapsed={elapsed:.2f}s, replay=PASS, complete={all_match}",
          flush=True)
    return output


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
