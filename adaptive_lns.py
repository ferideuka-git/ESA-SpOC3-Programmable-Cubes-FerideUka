"""Adaptive group-level LNS for ESA Programmable Cubes.

Each neighborhood is a legal sequence of simulator moves applied to a selected
group of cubes.  A destroy phase temporarily rearranges that group; a repair
phase biases it toward unfilled same-type targets.  Candidate endpoints are
scored globally, and simulated annealing plus a diverse state archive prevents
the search from following only one greedy path.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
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
PROBLEMS = ("ISS", "JWST", "Enterprise")
SEEDS = (52123, 12345, 2026, 77777, 99999)
NEAR_OFFSETS = tuple(
    (dx, dy, dz)
    for dx in range(-3, 4)
    for dy in range(-3, 4)
    for dz in range(-3, 4)
    if 0 < dx * dx + dy * dy + dz * dz < 3.5 * 3.5
)

sys.path.insert(0, str(ESA_CHALLENGE_DIR))
from programmable_cubes_UDP import ProgrammableCubes, programmable_cubes_UDP  # noqa: E402
from advanced_optimizer import _global_assignment  # noqa: E402


@dataclass
class SearchState:
    positions: np.ndarray
    moves: tuple[tuple[int, int], ...]
    matches: int
    blockers: int
    assignment_cost: int
    access_pressure: float
    assigned_targets: np.ndarray
    digest: bytes

    def rank(self) -> tuple[int, int, int, float, int]:
        return (
            self.matches,
            -self.blockers,
            -self.assignment_cost,
            -self.access_pressure,
            -len(self.moves),
        )

    def energy(self, cube_count: int) -> float:
        return (
            -float(self.matches)
            + 0.32 * self.blockers
            + 0.10 * self.assignment_cost / max(1, cube_count)
            + 0.035 * self.access_pressure
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run adaptive group-level large-neighborhood search with legal ESA moves."
    )
    parser.add_argument("--problem", choices=PROBLEMS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--start-result", type=Path, default=None,
                        help="Optional independently verified warm-start result JSON.")
    parser.add_argument("--start-mode", choices=("warm", "initial", "mixed"), default="warm",
                        help="Starting chain; initial and warm states both enter the diverse archive.")
    parser.add_argument("--max-proposals", type=int, default=3000,
                        help="Maximum individual simulator movement proposals.")
    parser.add_argument("--max-iterations", type=int, default=100,
                        help="Maximum destroy/repair neighborhoods.")
    parser.add_argument("--time-limit-seconds", type=float, default=120.0)
    parser.add_argument("--max-sequence-length", type=int, default=10000)
    parser.add_argument("--group-min", type=int, default=None)
    parser.add_argument("--group-max", type=int, default=None)
    parser.add_argument("--macro-min-moves", type=int, default=None)
    parser.add_argument("--macro-max-moves", type=int, default=None)
    parser.add_argument("--destroy-fraction", type=float, default=None)
    parser.add_argument("--archive-size", type=int, default=12)
    parser.add_argument("--restart-after", type=int, default=8,
                        help="No-best macros before selecting another diverse archive state.")
    parser.add_argument("--initial-temperature", type=float, default=None)
    parser.add_argument("--minimum-temperature", type=float, default=0.12)
    parser.add_argument("--output-root", type=Path,
                        default=PROJECT_DIR / "results" / "adaptive_lns_runs")
    args = parser.parse_args(argv)
    if args.max_proposals < 1 or args.max_iterations < 1 or args.time_limit_seconds <= 0:
        parser.error("Proposal, iteration, and time budgets must be positive")
    if args.max_sequence_length < 1 or args.archive_size < 2 or args.restart_after < 1:
        parser.error("Sequence, archive, and restart limits must be positive")
    if args.group_min is not None and args.group_min < 1:
        parser.error("--group-min must be positive")
    if args.group_max is not None and args.group_max < 1:
        parser.error("--group-max must be positive")
    if args.macro_min_moves is not None and args.macro_min_moves < 1:
        parser.error("--macro-min-moves must be positive")
    if args.macro_max_moves is not None and args.macro_max_moves < 1:
        parser.error("--macro-max-moves must be positive")
    if args.destroy_fraction is not None and not 0.15 <= args.destroy_fraction <= 0.9:
        parser.error("--destroy-fraction must be between 0.15 and 0.9")
    if args.start_mode != "initial" and args.start_result is None:
        parser.error("--start-result is required for warm or mixed start mode")
    return args


def _scenario_parameters(problem: str, args: argparse.Namespace) -> dict[str, float | int]:
    defaults: dict[str, dict[str, float | int]] = {
        # Small structure: allow longer coordinated group paths and deeper annealing.
        "ISS": {"group_min": 4, "group_max": 14, "macro_min": 18, "macro_max": 48,
                "destroy_fraction": 0.50, "temperature": 1.8},
        # Dense, type-diverse structure: prioritize wrong-type blockers and broader groups.
        "JWST": {"group_min": 12, "group_max": 40, "macro_min": 28, "macro_max": 72,
                 "destroy_fraction": 0.68, "temperature": 2.4},
        # Large structure: regional groups and longer destroy/repair passes.
        "Enterprise": {"group_min": 24, "group_max": 64, "macro_min": 36, "macro_max": 88,
                       "destroy_fraction": 0.72, "temperature": 2.0},
    }
    d = defaults[problem]
    return {
        "group_min": args.group_min if args.group_min is not None else int(d["group_min"]),
        "group_max": args.group_max if args.group_max is not None else int(d["group_max"]),
        "macro_min": args.macro_min_moves if args.macro_min_moves is not None else int(d["macro_min"]),
        "macro_max": args.macro_max_moves if args.macro_max_moves is not None else int(d["macro_max"]),
        "destroy_fraction": args.destroy_fraction if args.destroy_fraction is not None else float(d["destroy_fraction"]),
        "temperature": args.initial_temperature if args.initial_temperature is not None else float(d["temperature"]),
    }


def _flat(moves: tuple[tuple[int, int], ...] | list[tuple[int, int]]) -> np.ndarray:
    return np.asarray([v for pair in moves for v in pair] + [-1], dtype=np.int64)


def _digest(positions: np.ndarray) -> bytes:
    return hashlib.blake2b(np.ascontiguousarray(positions).view(np.uint8), digest_size=16).digest()


def _replay(initial: np.ndarray, moves: tuple[tuple[int, int], ...] | list[tuple[int, int]]) -> np.ndarray:
    sim = ProgrammableCubes(initial.copy())
    for step, (cube_id, move_id) in enumerate(moves):
        result = sim.apply_single_update_step(cube_id, move_id, step=step)
        if result != 1:
            raise RuntimeError(f"Replay rejected command {step} (cube {cube_id}, move {move_id}).")
    return sim.cube_position.copy()


def _read_moves(chromosome: Any, max_commands: int) -> tuple[tuple[int, int], ...]:
    values = np.asarray(chromosome, dtype=np.int64)
    stops = np.flatnonzero(values == -1)
    if len(stops) != 1 or int(stops[0]) != len(values) - 1 or int(stops[0]) % 2:
        raise ValueError("Warm-start chromosome must end with one pair-aligned -1 marker.")
    count = int(stops[0] // 2)
    if count > max_commands:
        raise ValueError("Warm-start chromosome exceeds ESA's official command limit.")
    return tuple((int(values[2*i]), int(values[2*i+1])) for i in range(count))


def _loop_erase(
    initial: np.ndarray, moves: tuple[tuple[int, int], ...]
) -> tuple[tuple[tuple[int, int], ...], int]:
    sim = ProgrammableCubes(initial.copy())
    kept: list[tuple[int, int]] = []
    stack = [sim.cube_position.copy()]
    index = {_digest(stack[0]): 0}
    removed = 0
    for step, (cube_id, move_id) in enumerate(moves):
        if sim.apply_single_update_step(cube_id, move_id, step=step) != 1:
            raise RuntimeError(f"Loop-erasure replay rejected command {step}.")
        key = _digest(sim.cube_position)
        if key in index:
            prior = index[key]
            removed += len(kept) - prior + 1
            kept = kept[:prior]
            stack = stack[:prior + 1]
            index = {_digest(state): i for i, state in enumerate(stack)}
        else:
            kept.append((cube_id, move_id))
            stack.append(sim.cube_position.copy())
            index[key] = len(stack) - 1
    if not np.array_equal(_replay(initial, kept), sim.cube_position):
        raise RuntimeError("Loop erasure changed the final configuration.")
    return tuple(kept), removed


def _measure(
    positions: np.ndarray,
    moves: tuple[tuple[int, int], ...] | list[tuple[int, int]],
    cube_types: np.ndarray,
    targets_by_type: list[np.ndarray],
    target_index: list[dict[tuple[int, int, int], int]],
    target_sets: list[set[tuple[int, int, int]]],
    target_type_at: dict[tuple[int, int, int], int],
    offsets: tuple[tuple[int, int, int], ...],
) -> SearchState:
    # The Hungarian helper fixes already-correct cubes and assigns the rest
    # one-to-one to targets of their own type.
    matches, assignment_cost, assigned = _global_assignment(
        positions, cube_types, targets_by_type, target_index
    )
    occupancy = {tuple(map(int, point)): i for i, point in enumerate(positions)}
    blockers = 0
    exact_keys: set[tuple[int, int, int]] = set()
    for cube_id, point in enumerate(positions):
        key = tuple(map(int, point))
        typ = int(cube_types[cube_id])
        if key in target_sets[typ]:
            exact_keys.add(key)
        elif key in target_type_at:
            blockers += 1
    if len(exact_keys) != matches:
        raise RuntimeError("Direct type-aware target count disagrees with global assignment.")

    # Approximate local unlock effort: count non-correct cubes in pivot-relevant
    # neighborhoods of missing targets. It is a search hint, not a claim that
    # those cubes are all physical obstacles.
    pressure_total = 0
    missing_count = 0
    for typ, targets in enumerate(targets_by_type):
        for target in targets:
            goal = tuple(map(int, target))
            if goal in exact_keys:
                continue
            missing_count += 1
            for dx, dy, dz in offsets:
                cube_id = occupancy.get((goal[0] + dx, goal[1] + dy, goal[2] + dz))
                if cube_id is not None:
                    cube_key = tuple(map(int, positions[cube_id]))
                    if cube_key not in target_sets[int(cube_types[cube_id])]:
                        pressure_total += 1
    access_pressure = pressure_total / max(1, missing_count)
    return SearchState(
        positions=np.asarray(positions, dtype=np.int64).copy(),
        moves=tuple(moves),
        matches=int(matches),
        blockers=int(blockers),
        assignment_cost=int(assignment_cost),
        access_pressure=float(access_pressure),
        assigned_targets=assigned,
        digest=_digest(positions),
    )


def _zone(point: tuple[int, int, int], center: np.ndarray) -> int:
    return (int(point[0] > center[0]) << 2) | (int(point[1] > center[1]) << 1) | int(point[2] > center[2])


def _position_maps(
    positions: np.ndarray,
    cube_types: np.ndarray,
    target_sets: list[set[tuple[int, int, int]]],
    target_type_at: dict[tuple[int, int, int], int],
    center: np.ndarray,
) -> tuple[dict[tuple[int, int, int], int], np.ndarray, np.ndarray, np.ndarray]:
    occupancy = {tuple(map(int, p)): i for i, p in enumerate(positions)}
    exact = np.asarray(
        [tuple(map(int, positions[i])) in target_sets[int(cube_types[i])] for i in range(len(positions))],
        dtype=bool,
    )
    wrong = np.asarray(
        [tuple(map(int, positions[i])) in target_type_at
         and target_type_at[tuple(map(int, positions[i]))] != int(cube_types[i])
         for i in range(len(positions))], dtype=bool,
    )
    zones = np.asarray([_zone(tuple(map(int, p)), center) for p in positions], dtype=np.int8)
    return occupancy, exact, wrong, zones


def _missing_targets_by_zone(
    occupancy: dict[tuple[int, int, int], int],
    cube_types: np.ndarray,
    targets_by_type: list[np.ndarray],
    target_sets: list[set[tuple[int, int, int]]],
    target_type_at: dict[tuple[int, int, int], int],
    target_zones: dict[tuple[int, int, int], int],
) -> tuple[list[list[tuple[tuple[int, int, int], int, int | None]]], list[int]]:
    missing: list[list[tuple[tuple[int, int, int], int, int | None]]] = [[] for _ in range(8)]
    blockers_by_zone = [0] * 8
    for typ, targets in enumerate(targets_by_type):
        for target in targets:
            goal = tuple(map(int, target))
            occupant = occupancy.get(goal)
            if occupant is not None and int(cube_types[occupant]) == typ:
                continue
            zone_id = target_zones[goal]
            missing[zone_id].append((goal, typ, occupant))
            if occupant is not None:
                blockers_by_zone[zone_id] += 1
    return missing, blockers_by_zone


def _choose_group(
    state: SearchState,
    operator: str,
    rng: np.random.Generator,
    group_min: int,
    group_max: int,
    cube_types: np.ndarray,
    targets_by_type: list[np.ndarray],
    target_sets: list[set[tuple[int, int, int]]],
    target_type_at: dict[tuple[int, int, int], int],
    target_zones: dict[tuple[int, int, int], int],
    center: np.ndarray,
    offsets: tuple[tuple[int, int, int], ...],
) -> tuple[list[int], int, tuple[int, int, int]]:
    positions = state.positions
    occupancy, exact, wrong, zones = _position_maps(
        positions, cube_types, target_sets, target_type_at, center
    )
    missing, blocker_counts = _missing_targets_by_zone(
        occupancy, cube_types, targets_by_type, target_sets, target_type_at, target_zones
    )
    rarity = np.asarray([1.0 / math.sqrt(max(1, len(t))) for t in targets_by_type])
    zone_weights = np.asarray([
        len(missing[z]) + 3.0 * blocker_counts[z]
        + sum(rarity[typ] for _, typ, _ in missing[z])
        for z in range(8)
    ], dtype=float)
    if zone_weights.sum() <= 0:
        zone_weights[:] = 1.0
    focus_zone = int(rng.choice(8, p=zone_weights / zone_weights.sum()))
    focus_items = missing[focus_zone]
    if focus_items:
        goal_weights = np.asarray([
            1.0 + (4.0 if occupant is not None else 0.0)
            + rarity[typ] + 0.002 * sum(
                1 for dx, dy, dz in offsets
                if (goal[0] + dx, goal[1] + dy, goal[2] + dz) in occupancy
            )
            for goal, typ, occupant in focus_items
        ], dtype=float)
        focus_goal = focus_items[int(rng.choice(len(focus_items), p=goal_weights / goal_weights.sum()))][0]
    else:
        misplaced = np.flatnonzero(~exact)
        if misplaced.size:
            focus_goal = tuple(map(int, state.assigned_targets[int(rng.choice(misplaced))]))
        else:
            focus_goal = tuple(map(int, positions[int(rng.integers(len(positions)))]))

    if operator == "random_cluster":
        candidates = np.flatnonzero(~exact)
        center_cube = int(rng.choice(candidates)) if candidates.size else int(rng.integers(len(positions)))
        cluster_center = tuple(map(int, positions[center_cube]))
    else:
        cluster_center = focus_goal

    nearby_ids: set[int] = set()
    for dx, dy, dz in offsets:
        cube_id = occupancy.get((cluster_center[0] + dx, cluster_center[1] + dy, cluster_center[2] + dz))
        if cube_id is not None:
            nearby_ids.add(cube_id)
    direct_occupant = occupancy.get(cluster_center)
    if direct_occupant is not None:
        nearby_ids.add(direct_occupant)

    prioritized: list[int] = []
    if operator == "blocker_cluster":
        prioritized.extend(int(i) for i in np.flatnonzero(wrong))
    prioritized.extend(sorted(nearby_ids))
    prioritized.extend(int(i) for i in np.flatnonzero((zones == focus_zone) & (~exact)))
    assigned_zone_ids = [
        i for i in range(len(positions))
        if _zone(tuple(map(int, state.assigned_targets[i])), center) == focus_zone and not exact[i]
    ]
    prioritized.extend(assigned_zone_ids)
    prioritized.extend(int(i) for i in np.flatnonzero(~exact))
    prioritized = list(dict.fromkeys(prioritized))

    desired = int(rng.integers(group_min, group_max + 1))
    if len(prioritized) > desired:
        fixed = [i for i in prioritized if wrong[i] or i in nearby_ids]
        rest = [i for i in prioritized if i not in fixed]
        selected = fixed[:desired]
        if len(selected) < desired and rest:
            probs = np.asarray([
                1.0 + (2.0 if _zone(tuple(map(int, state.assigned_targets[i])), center) == focus_zone else 0.0)
                + float(np.abs(positions[i] - state.assigned_targets[i]).sum()) / 20.0
                for i in rest
            ], dtype=float)
            take = min(desired - len(selected), len(rest))
            selected.extend(int(i) for i in rng.choice(rest, size=take, replace=False, p=probs / probs.sum()))
        prioritized = selected
    return prioritized, focus_zone, focus_goal


def _repair_pool(
    group: list[int],
    focus_zone: int,
    focus_goal: tuple[int, int, int],
    positions: np.ndarray,
    state: SearchState,
    cube_types: np.ndarray,
    target_sets: list[set[tuple[int, int, int]]],
    center: np.ndarray,
    offsets: tuple[tuple[int, int, int], ...],
) -> list[int]:
    pool = set(group)
    occupancy = {tuple(map(int, p)): i for i, p in enumerate(positions)}
    for dx, dy, dz in offsets:
        cube_id = occupancy.get((focus_goal[0] + dx, focus_goal[1] + dy, focus_goal[2] + dz))
        if cube_id is not None:
            pool.add(cube_id)
    for cube_id, point in enumerate(positions):
        key = tuple(map(int, point))
        if key not in target_sets[int(cube_types[cube_id])] and (
            _zone(tuple(map(int, state.assigned_targets[cube_id])), center) == focus_zone
            or cube_id in group
        ):
            pool.add(cube_id)
    return sorted(pool)


def _choose_cube(
    pool: list[int],
    phase: str,
    positions: np.ndarray,
    assigned: np.ndarray,
    cube_types: np.ndarray,
    target_sets: list[set[tuple[int, int, int]]],
    target_type_at: dict[tuple[int, int, int], int],
    center: np.ndarray,
    focus_zone: int,
    rng: np.random.Generator,
    tried: set[int],
) -> int | None:
    available = [i for i in pool if i not in tried]
    if not available:
        return None
    weights = []
    for cube_id in available:
        key = tuple(map(int, positions[cube_id]))
        typ = int(cube_types[cube_id])
        correct = key in target_sets[typ]
        wrong_blocker = key in target_type_at and target_type_at[key] != typ
        distance = int(np.abs(positions[cube_id] - assigned[cube_id]).sum())
        goal_in_zone = _zone(tuple(map(int, assigned[cube_id])), center) == focus_zone
        if phase == "destroy":
            weight = 1.0 + 7.0 * wrong_blocker + 2.2 * (correct and goal_in_zone) + 1.3 * goal_in_zone
        else:
            weight = 0.5 + min(distance, 60) / 12.0 + 1.8 * goal_in_zone + 0.2 * wrong_blocker
            if correct:
                weight *= 0.12
        weights.append(weight)
    probs = np.asarray(weights, dtype=float)
    if probs.sum() <= 0:
        probs[:] = 1.0
    return int(rng.choice(available, p=probs / probs.sum()))


def _move_order(
    cube_id: int,
    positions: np.ndarray,
    assigned: np.ndarray,
    phase: str,
    rng: np.random.Generator,
) -> np.ndarray:
    if phase == "destroy":
        weights = np.ones(6, dtype=float)
    else:
        delta = np.abs(assigned[cube_id] - positions[cube_id])
        axis_weights = np.asarray([
            1.0 + 2.0 * int(delta[0] + delta[1] > 0),
            1.0 + 2.0 * int(delta[1] + delta[2] > 0),
            1.0 + 2.0 * int(delta[0] + delta[2] > 0),
        ], dtype=float)
        weights = np.repeat(axis_weights, 2)
    return rng.choice(6, size=6, replace=False, p=weights / weights.sum())


def _probe_and_commit_group_move(
    simulator: ProgrammableCubes,
    cube_id: int,
    phase: str,
    assigned: np.ndarray,
    initial_types: np.ndarray,
    targets_by_type: list[np.ndarray],
    target_sets: list[set[tuple[int, int, int]]],
    target_type_at: dict[tuple[int, int, int], int],
    focus_goal: tuple[int, int, int],
    rng: np.random.Generator,
    stats: dict[str, Any],
    max_proposals: int,
    local_proposals: int,
    local_limit: int,
    started: float,
    time_limit: float,
) -> tuple[int, int] | None:
    """Probe all six ESA moves from one saved state, reset, then commit one.

    This is where the repair operators choose among actually legal successors.
    Accepted probes are restored with the official reset API before another
    alternative is tested; only the selected successor stays in the macro.
    """
    saved_positions = simulator.cube_position.copy()
    old_position = saved_positions[cube_id].copy()
    typ = int(initial_types[cube_id])
    old_key = tuple(map(int, old_position))
    old_correct = old_key in target_sets[typ]
    old_wrong = old_key in target_type_at and target_type_at[old_key] != typ
    old_in_any_target = old_key in target_type_at
    old_assigned_dist = int(np.abs(old_position - assigned[cube_id]).sum())
    old_nearest_dist = int(np.abs(targets_by_type[typ] - old_position).sum(axis=1).min())
    old_focus_dist = sum(abs(int(old_position[a]) - focus_goal[a]) for a in range(3))
    options: list[tuple[float, int, np.ndarray]] = []

    for move_id in range(6):
        if (stats["proposals"] >= max_proposals or local_proposals >= local_limit
                or perf_counter() - started >= time_limit):
            break
        stats["proposals"] += 1
        stats["simulator_api_calls"] += 1
        result = simulator.apply_single_update_step(cube_id, move_id)
        if result == 0:
            stats["rejected_proposals"] += 1
            continue
        if result != 1:
            raise RuntimeError(f"Unexpected ESA movement result {result!r}.")
        stats["legal_proposals"] += 1
        destination = simulator.cube_position[cube_id].copy()
        new_key = tuple(map(int, destination))
        new_correct = new_key in target_sets[typ]
        new_wrong = new_key in target_type_at and target_type_at[new_key] != typ
        new_in_any_target = new_key in target_type_at
        new_assigned_dist = int(np.abs(destination - assigned[cube_id]).sum())
        new_nearest_dist = int(np.abs(targets_by_type[typ] - destination).sum(axis=1).min())
        new_focus_dist = sum(abs(int(destination[a]) - focus_goal[a]) for a in range(3))
        match_delta = int(new_correct) - int(old_correct)
        blocker_clear = int(old_wrong) - int(new_wrong)
        assigned_gain = old_assigned_dist - new_assigned_dist
        nearest_gain = old_nearest_dist - new_nearest_dist
        focus_gain = old_focus_dist - new_focus_dist
        opens_target = int(old_in_any_target and not new_in_any_target)
        enters_target = int(new_in_any_target and not old_in_any_target)
        if phase == "destroy":
            # Clear wrong-type occupants and target cells near the focus region,
            # while allowing temporary loss of a correct placement when needed.
            score = 24.0 * blocker_clear + 6.0 * opens_target + 0.18 * focus_gain
            score += 2.0 * enters_target - 8.0 * max(0, -match_delta)
        else:
            score = 110.0 * match_delta + 28.0 * blocker_clear
            score += 4.0 * assigned_gain + 1.3 * nearest_gain + 0.25 * focus_gain
            score -= 18.0 * max(0, -match_delta)
        options.append((score, move_id, destination))
        # Each accepted probe is restored to the exact saved configuration.
        simulator.reset(saved_positions.copy())
        stats["reset_calls_after_accepted_probes"] += 1

    if not options:
        return None
    scores = np.asarray([option[0] for option in options], dtype=float)
    scores -= scores.max()
    local_temperature = 7.0 if phase == "destroy" else 3.5
    probabilities = np.exp(np.clip(scores / local_temperature, -40.0, 0.0))
    probabilities /= probabilities.sum()
    selected = options[int(rng.choice(len(options), p=probabilities))]
    chosen_move = int(selected[1])
    stats["simulator_api_calls"] += 1
    committed = simulator.apply_single_update_step(cube_id, chosen_move)
    if committed != 1:
        raise RuntimeError("A legal move selected after reset failed when committed.")
    if not np.array_equal(simulator.cube_position[cube_id], selected[2]):
        raise RuntimeError("Selected simulator successor changed between probe and commit.")
    return cube_id, chosen_move


def _novelty(candidate: SearchState, states: list[SearchState]) -> float:
    if not states:
        return 1.0
    return min(
        float(np.count_nonzero(np.any(candidate.positions != state.positions, axis=1)))
        / max(1, len(candidate.positions))
        for state in states
    )


def _add_to_archive(
    archive: list[SearchState], candidate: SearchState, limit: int,
    protected: tuple[SearchState, ...] = (),
) -> list[SearchState]:
    if any(state.digest == candidate.digest for state in archive):
        return archive
    pool = archive + [candidate]
    for state in protected:
        if not any(item.digest == state.digest for item in pool):
            pool.append(state)
    # Keep the best state, then greedily retain states that are both useful and
    # spatially different. The archive acts as a small diverse beam.
    pool.sort(key=lambda state: state.rank(), reverse=True)
    chosen = [pool[0]]
    while len(chosen) < min(limit, len(pool)):
        remaining = [state for state in pool if all(state.digest != s.digest for s in chosen)]
        if not remaining:
            break
        best_matches = chosen[0].matches
        eligible = [state for state in remaining if state.matches >= best_matches - 12]
        if not eligible:
            eligible = remaining
        chosen.append(max(
            eligible,
            key=lambda state: (
                state.matches + 4.0 * _novelty(state, chosen)
                - 0.30 * state.blockers
                - 0.02 * state.assignment_cost / max(1, len(state.positions))
                - 0.0001 * len(state.moves)
            ),
        ))
    return chosen


def _checkpoint(path: Path, state: SearchState, scenario: str, seed: int, proposals: int) -> None:
    obj = {
        "scenario": scenario,
        "seed": seed,
        "proposals_at_checkpoint": proposals,
        "best": {
            "correct_positions": state.matches,
            "incorrect_positions": len(state.positions) - state.matches,
            "wrong_type_target_occupants": state.blockers,
            "minimum_assignment_manhattan_cost": state.assignment_cost,
            "access_pressure_proxy": state.access_pressure,
            "accepted_commands": len(state.moves),
            "chromosome": _flat(state.moves).tolist(),
            "final_positions": state.positions.tolist(),
            "official_fitness": None,
        },
    }
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj), encoding="utf-8")
    temp.replace(path)


def _run(args: argparse.Namespace) -> Path:
    os.chdir(ESA_CHALLENGE_DIR)
    started = perf_counter()
    rng = np.random.default_rng(args.seed)
    udp = programmable_cubes_UDP(args.problem)
    setup = udp.setup
    cube_count = int(setup["num_cubes"])
    type_count = int(setup["num_cube_types"])
    official_command_limit = int(setup["max_cmds"])
    sequence_limit = min(official_command_limit, args.max_sequence_length)
    data_dir = Path(setup["path"])
    initial = np.load(data_dir / "Initial_Config.npy")
    initial_types = np.load(data_dir / "Initial_Cube_Types.npy")
    targets = np.load(data_dir / "Target_Config.npy")
    target_types = np.load(data_dir / "Target_Cube_Types.npy")
    if initial.shape != (cube_count, 3) or targets.shape != (cube_count, 3):
        raise RuntimeError("Official cube position arrays do not match the scenario setup.")
    if not np.array_equal(np.bincount(initial_types), np.bincount(target_types)):
        raise RuntimeError("Initial and target cube-type counts do not match.")

    targets_by_type = [targets[target_types == t] for t in range(type_count)]
    target_sets = [
        {tuple(map(int, point)) for point in targets_by_type[t]} for t in range(type_count)
    ]
    target_type_at = {
        tuple(map(int, point)): int(target_types[i]) for i, point in enumerate(targets)
    }
    target_center = targets.astype(float).mean(axis=0)
    target_zones = {
        tuple(map(int, point)): _zone(tuple(map(int, point)), target_center)
        for point in targets
    }
    target_index = [
        {tuple(map(int, point)): i for i, point in enumerate(targets_by_type[t])}
        for t in range(type_count)
    ]
    scenario = _scenario_parameters(args.problem, args)
    if int(scenario["group_min"]) > int(scenario["group_max"]):
        raise ValueError("group-min cannot exceed group-max")
    if int(scenario["macro_min"]) > int(scenario["macro_max"]):
        raise ValueError("macro-min-moves cannot exceed macro-max-moves")

    initial_state = _measure(
        initial, (), initial_types, targets_by_type, target_index,
        target_sets, target_type_at, NEAR_OFFSETS,
    )
    warm_state: SearchState | None = None
    warm_source: str | None = None
    if args.start_result is not None:
        start_path = args.start_result if args.start_result.is_absolute() else PROJECT_DIR / args.start_result
        source = json.loads(start_path.read_text(encoding="utf-8"))
        if str(source.get("scenario", "")).lower() != args.problem.lower():
            raise ValueError("Warm-start result is for another scenario.")
        warm_moves = _read_moves(source["best"]["chromosome"], official_command_limit)
        warm_positions = _replay(initial, warm_moves)
        if not np.array_equal(warm_positions, np.asarray(source["best"]["final_positions"], dtype=np.int64)):
            raise RuntimeError("Warm-start independent replay disagrees with saved positions.")
        warm_state = _measure(
            warm_positions, warm_moves, initial_types, targets_by_type, target_index,
            target_sets, target_type_at, NEAR_OFFSETS,
        )
        warm_source = str(start_path.resolve())
    if args.start_mode == "initial" or warm_state is None:
        current = initial_state
    elif args.start_mode == "mixed":
        current = warm_state if rng.random() < 0.5 else initial_state
    else:
        current = warm_state
    search_start_matches = current.matches
    best = max([initial_state, *([warm_state] if warm_state is not None else [])], key=lambda state: state.rank())
    archive: list[SearchState] = []
    archive = _add_to_archive(archive, best, args.archive_size, (initial_state, current))
    if warm_state is not None:
        archive = _add_to_archive(archive, warm_state, args.archive_size, (initial_state, current, best))

    baseline_fitness = float(udp.fitness(_flat([]))[0])
    output_root = args.output_root if args.output_root.is_absolute() else PROJECT_DIR / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = output_root / f"alns_{args.problem}_seed_{args.seed}_{stamp}"
    run_dir.mkdir()
    checkpoint_path = run_dir / "best_checkpoint.json"
    _checkpoint(checkpoint_path, best, args.problem, args.seed, 0)
    progress_path = run_dir / "progress.csv"

    destroy_ops = ("blocker_cluster", "regional_cluster", "random_cluster")
    repair_ops = ("assignment_batch", "target_frontier", "cross_zone")
    destroy_weights = {op: 1.0 for op in destroy_ops}
    repair_weights = {op: 1.0 for op in repair_ops}
    stats: dict[str, Any] = {
        "proposals": 0,
        "legal_proposals": 0,
        "rejected_proposals": 0,
        "iterations": 0,
        "nonempty_neighborhoods": 0,
        "annealing_accepts": 0,
        "annealing_rejections": 0,
        "archive_restarts": 0,
        "archive_duplicate_states": 0,
        "global_best_rank_improvements": 0,
        "assignment_evaluations": 2 + int(warm_state is not None),
        "max_group_size": 0,
        "committed_destroy_moves": 0,
        "committed_repair_moves": 0,
        "destroy_phase_proposals": 0,
        "repair_phase_proposals": 0,
        "neighborhoods_entering_repair": 0,
        "simulator_api_calls": 0,
        "reset_calls_after_accepted_probes": 0,
        "destroy_operator_uses": {op: 0 for op in destroy_ops},
        "repair_operator_uses": {op: 0 for op in repair_ops},
        "operator_rewards": {"destroy": {op: 0.0 for op in destroy_ops},
                             "repair": {op: 0.0 for op in repair_ops}},
    }
    simulator = ProgrammableCubes(initial.copy())
    macros_without_best = 0
    stop_reason = "proposal_limit"
    alpha = 0.22
    progress_fields = [
        "iteration", "proposals", "legal", "rejected", "destroy_operator", "repair_operator",
        "group_size", "macro_accepted_moves", "current_matches", "best_matches", "current_blockers",
        "best_blockers", "assignment_cost", "temperature", "annealing_accepted", "new_global_best_rank",
        "destroy_weight", "repair_weight", "archive_size",
    ]

    with progress_path.open("w", encoding="utf-8", newline="") as progress_file:
        import csv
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
            if macros_without_best >= args.restart_after or rng.random() < 0.12:
                # Select among several archived basins; the current best remains protected.
                candidates = archive[:]
                if candidates:
                    scores = np.asarray([
                        0.5 + state.matches - 0.22 * state.blockers
                        - 0.02 * state.assignment_cost / max(1, cube_count)
                        + 5.0 * _novelty(state, [s for s in candidates if s.digest != state.digest])
                        for state in candidates
                    ], dtype=float)
                    scores -= scores.max()
                    probs = np.exp(scores / 2.5)
                    probs /= probs.sum()
                    current = candidates[int(rng.choice(len(candidates), p=probs))]
                    stats["archive_restarts"] += 1
                macros_without_best = 0

            destroy_probs = np.asarray([destroy_weights[op] for op in destroy_ops], dtype=float)
            destroy_probs /= destroy_probs.sum()
            repair_probs = np.asarray([repair_weights[op] for op in repair_ops], dtype=float)
            repair_probs /= repair_probs.sum()
            destroy_op = destroy_ops[int(rng.choice(len(destroy_ops), p=destroy_probs))]
            repair_op = repair_ops[int(rng.choice(len(repair_ops), p=repair_probs))]
            stats["destroy_operator_uses"][destroy_op] += 1
            stats["repair_operator_uses"][repair_op] += 1

            parent = current
            simulator.reset(parent.positions.copy())
            group, focus_zone, focus_goal = _choose_group(
                parent, destroy_op, rng, int(scenario["group_min"]), int(scenario["group_max"]),
                initial_types, targets_by_type, target_sets, target_type_at, target_zones,
                target_center, NEAR_OFFSETS,
            )
            stats["max_group_size"] = max(stats["max_group_size"], len(group))
            if not group:
                continue
            desired_moves = int(rng.integers(int(scenario["macro_min"]), int(scenario["macro_max"]) + 1))
            destroy_goal = max(1, int(round(desired_moves * float(scenario["destroy_fraction"]))))
            macro_moves: list[tuple[int, int]] = []
            phase = "destroy"
            tried: set[int] = set()
            phase_pool = list(group)
            local_proposals = 0
            local_limit = min(max(80, desired_moves * 14), args.max_proposals - stats["proposals"])
            local_limit = max(1, local_limit)
            destroy_proposal_cap = max(1, int(round(local_limit * float(scenario["destroy_fraction"]))))

            while (
                len(macro_moves) < desired_moves
                and local_proposals < local_limit
                and stats["proposals"] < args.max_proposals
                and len(parent.moves) + len(macro_moves) < sequence_limit
                and perf_counter() - started < args.time_limit_seconds
            ):
                if phase == "destroy" and (
                    len(macro_moves) >= destroy_goal or local_proposals >= destroy_proposal_cap
                ):
                    phase = "repair"
                    stats["neighborhoods_entering_repair"] += 1
                    # Recompute unique target assignment once after the destructive group move.
                    _, _, phase_assignment = _global_assignment(
                        simulator.cube_position, initial_types, targets_by_type, target_index
                    )
                    stats["assignment_evaluations"] += 1
                    if repair_op == "assignment_batch":
                        phase_pool = sorted(set(group) | set(int(i) for i in np.argsort(
                            -np.abs(simulator.cube_position - phase_assignment).sum(axis=1)
                        )[: max(8, len(group))]))
                    elif repair_op == "target_frontier":
                        phase_pool = _repair_pool(
                            group, focus_zone, focus_goal, simulator.cube_position, parent,
                            initial_types, target_sets, target_center, NEAR_OFFSETS,
                        )
                    else:  # cross-zone repair deliberately widens beyond the destroyed group.
                        zone_ids = [i for i in range(cube_count)
                                    if _zone(tuple(map(int, phase_assignment[i])), target_center) != focus_zone]
                        sample_count = min(len(zone_ids), max(12, len(group)))
                        sampled_zone_ids = (
                            [int(i) for i in rng.choice(zone_ids, size=sample_count, replace=False)]
                            if sample_count else []
                        )
                        phase_pool = sorted(set(group) | set(sampled_zone_ids))
                    tried.clear()

                pool = phase_pool
                cube_id = _choose_cube(
                    pool, phase, simulator.cube_position,
                    parent.assigned_targets if phase == "destroy" else phase_assignment,
                    initial_types, target_sets, target_type_at, target_center,
                    focus_zone, rng, tried,
                )
                if cube_id is None:
                    # Widen the neighborhood to cubes at the boundary of the chosen region.
                    untried = [i for i in range(cube_count) if i not in tried]
                    if not untried:
                        break
                    phase_pool = untried
                    tried.clear()
                    continue
                proposals_before = stats["proposals"]
                phase_remaining = (
                    destroy_proposal_cap - local_proposals
                    if phase == "destroy" else local_limit - local_proposals
                )
                selected_move = _probe_and_commit_group_move(
                    simulator, cube_id, phase,
                    parent.assigned_targets if phase == "destroy" else phase_assignment,
                    initial_types, targets_by_type, target_sets, target_type_at,
                    focus_goal, rng, stats, args.max_proposals,
                    0, max(1, phase_remaining),
                    started, args.time_limit_seconds,
                )
                used_proposals = stats["proposals"] - proposals_before
                local_proposals += used_proposals
                if phase == "destroy":
                    stats["destroy_phase_proposals"] += used_proposals
                else:
                    stats["repair_phase_proposals"] += used_proposals
                if selected_move is not None:
                    macro_moves.append(selected_move)
                    if phase == "destroy":
                        stats["committed_destroy_moves"] += 1
                    else:
                        stats["committed_repair_moves"] += 1
                    tried.clear()
                else:
                    tried.add(cube_id)

            if not macro_moves:
                macros_without_best += 1
                continue
            stats["nonempty_neighborhoods"] += 1
            candidate_moves = parent.moves + tuple(macro_moves)
            candidate = _measure(
                simulator.cube_position.copy(), candidate_moves, initial_types,
                targets_by_type, target_index, target_sets, target_type_at, NEAR_OFFSETS,
            )
            stats["assignment_evaluations"] += 1
            duplicate = any(state.digest == candidate.digest for state in archive)
            if duplicate:
                stats["archive_duplicate_states"] += 1
            is_new_best = candidate.rank() > best.rank()
            delta = candidate.energy(cube_count) - parent.energy(cube_count)
            stagnation_fraction = min(1.0, macros_without_best / max(1, args.restart_after))
            temperature = max(
                args.minimum_temperature,
                float(scenario["temperature"]) * math.exp(-1.8 * stagnation_fraction),
            )
            accept = is_new_best or delta <= 0 or rng.random() < math.exp(-min(60.0, delta / temperature))
            if accept:
                current = candidate
                stats["annealing_accepts"] += 1
            else:
                stats["annealing_rejections"] += 1

            archive = _add_to_archive(
                archive, candidate, args.archive_size,
                (best, initial_state, current),
            )
            reward = 0.15
            if is_new_best:
                best = candidate
                macros_without_best = 0
                stats["global_best_rank_improvements"] += 1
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
                macros_without_best += 1
            destroy_weights[destroy_op] = max(0.05, (1.0 - alpha) * destroy_weights[destroy_op] + alpha * reward)
            repair_weights[repair_op] = max(0.05, (1.0 - alpha) * repair_weights[repair_op] + alpha * reward)
            stats["operator_rewards"]["destroy"][destroy_op] += reward
            stats["operator_rewards"]["repair"][repair_op] += reward

            writer.writerow({
                "iteration": iteration,
                "proposals": stats["proposals"],
                "legal": stats["legal_proposals"],
                "rejected": stats["rejected_proposals"],
                "destroy_operator": destroy_op,
                "repair_operator": repair_op,
                "group_size": len(group),
                "macro_accepted_moves": len(macro_moves),
                "current_matches": current.matches,
                "best_matches": best.matches,
                "current_blockers": current.blockers,
                "best_blockers": best.blockers,
                "assignment_cost": candidate.assignment_cost,
                "temperature": round(temperature, 6),
                "annealing_accepted": int(accept),
                "new_global_best_rank": int(is_new_best),
                "destroy_weight": round(destroy_weights[destroy_op], 6),
                "repair_weight": round(repair_weights[repair_op], 6),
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
    best_positions = _replay(initial, best_moves)
    if not np.array_equal(best_positions, best.positions):
        raise RuntimeError("Loop-erased best chromosome changed its final positions.")
    if len(best_moves) > official_command_limit:
        raise RuntimeError("Best chromosome exceeds the official ESA command limit.")
    chromosome = _flat(best_moves)
    final_fitness = float(udp.fitness(chromosome)[0])
    official_positions = np.asarray(udp.final_cube_positions, dtype=np.int64).copy()
    if not np.array_equal(official_positions, best_positions):
        raise RuntimeError("Official UDP replay disagrees with independent final replay.")
    verified = _measure(
        official_positions, best_moves, initial_types, targets_by_type, target_index,
        target_sets, target_type_at, NEAR_OFFSETS,
    )
    stats["assignment_evaluations"] += 1
    if verified.matches != best.matches:
        raise RuntimeError("Final type-aware placement count changed during replay.")
    by_type: dict[str, dict[str, int | bool]] = {}
    all_types_match = True
    for typ in range(type_count):
        current_set = {tuple(map(int, p)) for p in official_positions[initial_types == typ]}
        target_set = {tuple(map(int, p)) for p in targets[target_types == typ]}
        correct = len(current_set & target_set)
        exact_type = current_set == target_set
        all_types_match = all_types_match and exact_type
        by_type[str(typ)] = {
            "cube_count": int(np.count_nonzero(initial_types == typ)),
            "target_count": len(target_set),
            "correct_positions": correct,
            "incorrect_positions": len(target_set) - correct,
            "all_positions_match": exact_type,
        }
    all_match = all_types_match and verified.matches == cube_count
    if verified.matches != sum(int(item["correct_positions"]) for item in by_type.values()):
        raise RuntimeError("Independent per-type count disagrees with global assignment.")
    final_elapsed = perf_counter() - started
    summary = {
        **stats,
        "baseline_fitness_calls": 1,
        "final_verification_fitness_calls": 1,
        "fitness_evaluations": 2,
        "proposal_limit": args.max_proposals,
        "proposal_accounting_consistent": stats["proposals"] == stats["legal_proposals"] + stats["rejected_proposals"],
        "proposals_legal": stats["legal_proposals"],
        "accepted_commands_in_best": len(best_moves),
        "loop_commands_removed": loops_removed,
        "stop_reason": stop_reason,
        "elapsed_seconds": final_elapsed,
        "archive_size_final": len(archive),
        "destroy_operator_final_weights": destroy_weights,
        "repair_operator_final_weights": repair_weights,
    }
    result = {
        "algorithm": "Adaptive Group LNS: ruin-and-repair operators + simulated annealing + diverse beam archive",
        "scenario": args.problem,
        "seed": args.seed,
        "configuration": {
            "cube_count": cube_count,
            "cube_type_count": type_count,
            "initial_type_counts": {str(t): int(np.count_nonzero(initial_types == t)) for t in range(type_count)},
            "target_type_counts": {str(t): int(np.count_nonzero(target_types == t)) for t in range(type_count)},
            "initial_configuration_file": str((data_dir / "Initial_Config.npy").resolve()),
            "target_configuration_file": str((data_dir / "Target_Config.npy").resolve()),
            "official_command_limit": official_command_limit,
            "sequence_limit": sequence_limit,
        },
        "start": {
            "mode": args.start_mode if warm_state is not None else "initial",
            "warm_start_json": warm_source,
            "initial_correct_positions": initial_state.matches,
            "warm_start_correct_positions": warm_state.matches if warm_state is not None else None,
            "search_start_correct_positions": search_start_matches,
            "final_annealing_chain_correct_positions": current.matches,
            "baseline_official_empty_fitness": baseline_fitness,
        },
        "parameters": {
            "max_proposals": args.max_proposals,
            "max_iterations": args.max_iterations,
            "time_limit_seconds": args.time_limit_seconds,
            "group_min": scenario["group_min"],
            "group_max": scenario["group_max"],
            "macro_min_moves": scenario["macro_min"],
            "macro_max_moves": scenario["macro_max"],
            "destroy_fraction": scenario["destroy_fraction"],
            "initial_temperature": scenario["temperature"],
            "minimum_temperature": args.minimum_temperature,
            "archive_size": args.archive_size,
            "restart_after": args.restart_after,
            "destroy_operators": list(destroy_ops),
            "repair_operators": list(repair_ops),
            "destroy_meaning": "legal temporary moves of a selected regional/blocker group; cubes are never deleted",
            "movement_validation": "ProgrammableCubes.apply_single_update_step for every proposal and committed move",
            "group_crosses_regions": True,
        },
        "best": {
            "fitness": final_fitness,
            "chromosome": chromosome.tolist(),
            "accepted_commands": len(best_moves),
            "final_positions": official_positions.tolist(),
            "correct_positions": verified.matches,
            "incorrect_positions": cube_count - verified.matches,
            "match_percent": 100.0 * verified.matches / cube_count,
            "wrong_type_target_occupants": verified.blockers,
            "minimum_assignment_manhattan_cost": verified.assignment_cost,
            "access_pressure_proxy": verified.access_pressure,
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
    _checkpoint(checkpoint_path, verified, args.problem, args.seed, stats["proposals"])
    print(
        f"{args.problem} seed={args.seed}: {verified.matches}/{cube_count} "
        f"({100*verified.matches/cube_count:.2f}%), fitness={final_fitness:.12f}, "
        f"commands={len(best_moves)}, proposals={stats['proposals']} "
        f"(legal={stats['legal_proposals']}, rejected={stats['rejected_proposals']}), "
        f"macros={stats['iterations']}, archive={len(archive)}, stop={stop_reason}, "
        f"elapsed={final_elapsed:.2f}s"
    )
    print(f"Saved: {result_path}")
    return result_path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
