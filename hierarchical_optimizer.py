"""Target-region macro search with legal destroy/repair and annealing.

This search is separate from the existing Random Search, Hill Climbing, CEM,
target_optimizer, and Beam Search scripts.  Every proposed transition is made
by ESA's ProgrammableCubes simulator.  Search states are ranked first by the
number of correctly occupied target cells (with cube type respected).
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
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
sys.path.insert(0, str(ESA_CHALLENGE_DIR))

from programmable_cubes_UDP import (  # noqa: E402
    ProgrammableCubes,
    programmable_cubes_UDP,
)

# Reuse the already checked Hungarian implementation from the separate Beam
# Search module.  The search strategy and state management below are new.
from advanced_optimizer import _global_assignment  # noqa: E402


PROBLEMS = ("ISS", "JWST", "Enterprise")
SEEDS = (52123, 12345, 2026, 77777, 99999)


@dataclass(slots=True)
class SearchState:
    positions: np.ndarray
    moves: tuple[tuple[int, int], ...]
    matches: int
    blockers: int
    assignment_cost: int
    assigned_targets: np.ndarray
    zone_correct: tuple[int, ...]
    digest: bytes


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run hierarchical target-region macro search with legal ESA moves."
    )
    parser.add_argument("--problem", choices=PROBLEMS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--start-result", type=Path, required=True,
                        help="Verified target_optimizer JSON used as a common warm start.")
    parser.add_argument("--max-proposals", type=int, default=5000)
    parser.add_argument("--time-limit-seconds", type=float, default=60.0)
    parser.add_argument("--macro-min-moves", type=int, default=4)
    parser.add_argument("--macro-max-moves", type=int, default=20)
    parser.add_argument("--macro-proposal-limit", type=int, default=240,
                        help="Maximum movement proposals in one macro candidate.")
    parser.add_argument("--archive-size", type=int, default=24)
    parser.add_argument("--tabu-size", type=int, default=1500)
    parser.add_argument("--restart-after", type=int, default=12)
    parser.add_argument("--initial-temperature", type=float, default=0.8)
    parser.add_argument("--minimum-temperature", type=float, default=0.08)
    parser.add_argument("--destroy-fraction", type=float, default=0.4)
    parser.add_argument("--output-root", type=Path,
                        default=PROJECT_DIR / "results" / "hierarchical_runs")
    args = parser.parse_args(argv)
    if args.max_proposals < 1 or args.time_limit_seconds <= 0:
        parser.error("Proposal and time budgets must be positive")
    if args.macro_min_moves < 1 or args.macro_max_moves < args.macro_min_moves:
        parser.error("Macro move limits are invalid")
    if min(args.macro_proposal_limit, args.archive_size, args.tabu_size, args.restart_after) < 1:
        parser.error("Macro, archive, tabu, and restart limits must be positive")
    if args.initial_temperature <= 0 or args.minimum_temperature <= 0:
        parser.error("Temperatures must be positive")
    if not 0.0 <= args.destroy_fraction <= 1.0:
        parser.error("Destroy fraction must be between zero and one")
    return args


def _digest(positions: np.ndarray) -> bytes:
    return hashlib.blake2b(
        np.ascontiguousarray(positions).view(np.uint8), digest_size=16
    ).digest()


def _flat_chromosome(moves: tuple[tuple[int, int], ...] | list[tuple[int, int]]) -> np.ndarray:
    flat = [value for pair in moves for value in pair]
    return np.asarray(flat + [-1], dtype=np.int64)


def _read_moves(chromosome: Any, max_commands: int) -> tuple[tuple[int, int], ...]:
    values = np.asarray(chromosome, dtype=np.int64)
    stops = np.flatnonzero(values == -1)
    if len(stops) != 1 or int(stops[0]) != len(values) - 1 or int(stops[0]) % 2:
        raise ValueError("Warm-start chromosome must end in one pair-aligned -1 marker.")
    count = int(stops[0] // 2)
    if count > max_commands:
        raise ValueError("Warm-start chromosome exceeds the official command limit.")
    return tuple((int(values[2 * i]), int(values[2 * i + 1])) for i in range(count))


def _replay(
    initial_positions: np.ndarray,
    moves: tuple[tuple[int, int], ...] | list[tuple[int, int]],
) -> np.ndarray:
    simulator = ProgrammableCubes(initial_positions.copy())
    for step, (cube_id, move_id) in enumerate(moves):
        if simulator.apply_single_update_step(cube_id, move_id, step=step) != 1:
            raise RuntimeError(f"Command {step} was rejected during independent replay.")
    return simulator.cube_position.copy()


def _loop_erase(
    initial_positions: np.ndarray,
    moves: tuple[tuple[int, int], ...] | list[tuple[int, int]],
) -> tuple[tuple[tuple[int, int], ...], int]:
    """Remove cycles in the full configuration path without changing its end."""
    simulator = ProgrammableCubes(initial_positions.copy())
    kept: list[tuple[int, int]] = []
    states = [simulator.cube_position.copy()]
    by_digest = {_digest(states[0]): 0}
    removed = 0
    for step, move in enumerate(moves):
        if simulator.apply_single_update_step(move[0], move[1], step=step) != 1:
            raise RuntimeError(f"Command {step} was rejected while removing path cycles.")
        digest = _digest(simulator.cube_position)
        if digest in by_digest:
            prior = by_digest[digest]
            removed += len(kept) - prior + 1
            kept = kept[:prior]
            states = states[:prior + 1]
            by_digest = {_digest(state): index for index, state in enumerate(states)}
        else:
            kept.append(move)
            states.append(simulator.cube_position.copy())
            by_digest[digest] = len(states) - 1
    final = simulator.cube_position.copy()
    check = _replay(initial_positions, kept)
    if not np.array_equal(final, check):
        raise RuntimeError("Cycle removal changed the final configuration.")
    return tuple(kept), removed


def _build_zones(targets: np.ndarray) -> tuple[dict[tuple[int, int, int], int], np.ndarray]:
    """Split the target bounding box into up to eight spatial planning zones."""
    low = targets.min(axis=0)
    high = targets.max(axis=0)
    middle = (low + high) / 2.0
    mapping: dict[tuple[int, int, int], int] = {}
    for point in targets:
        key = tuple(map(int, point))
        zone = (
            (4 if point[0] > middle[0] else 0)
            + (2 if point[1] > middle[1] else 0)
            + (1 if point[2] > middle[2] else 0)
        )
        mapping[key] = zone
    return mapping, middle


def _make_state(
    positions: np.ndarray,
    moves: tuple[tuple[int, int], ...],
    cube_types: np.ndarray,
    targets_by_type: list[np.ndarray],
    target_index_by_type: list[dict[tuple[int, int, int], int]],
    target_sets: list[set[tuple[int, int, int]]],
    target_types_by_position: dict[tuple[int, int, int], int],
    target_zone: dict[tuple[int, int, int], int],
) -> SearchState:
    matches, assignment_cost, assigned = _global_assignment(
        positions, cube_types, targets_by_type, target_index_by_type
    )
    occupancy = {tuple(map(int, p)): i for i, p in enumerate(positions)}
    correct_by_zone = [0] * 8
    blockers = 0
    for cube_id, point in enumerate(positions):
        key = tuple(map(int, point))
        if key in target_types_by_position:
            if target_types_by_position[key] == int(cube_types[cube_id]):
                correct_by_zone[target_zone[key]] += 1
            else:
                blockers += 1
    # This independent set membership check protects against assignment or row-order bugs.
    direct_matches = sum(
        tuple(map(int, positions[i])) in target_sets[int(cube_types[i])]
        for i in range(len(positions))
    )
    if direct_matches != matches:
        raise RuntimeError("Hungarian assignment and type-aware exact count disagree.")
    if sum(correct_by_zone) != matches:
        raise RuntimeError("Zone count and type-aware exact count disagree.")
    del occupancy
    return SearchState(
        positions=positions.copy(),
        moves=moves,
        matches=int(matches),
        blockers=int(blockers),
        assignment_cost=int(assignment_cost),
        assigned_targets=assigned.copy(),
        zone_correct=tuple(correct_by_zone),
        digest=_digest(positions),
    )


def _zone_profile(
    positions: np.ndarray,
    cube_types: np.ndarray,
    target_records: list[tuple[tuple[int, int, int], int, int]],
) -> tuple[list[int], list[int], list[list[tuple[tuple[int, int, int], int]]]]:
    occupancy = {tuple(map(int, point)): i for i, point in enumerate(positions)}
    deficits = [0] * 8
    blocked = [0] * 8
    missing: list[list[tuple[tuple[int, int, int], int]]] = [[] for _ in range(8)]
    for point, target_type, zone in target_records:
        cube_id = occupancy.get(point)
        if cube_id is None or int(cube_types[cube_id]) != target_type:
            deficits[zone] += 1
            missing[zone].append((point, target_type))
            if cube_id is not None:
                blocked[zone] += 1
    return deficits, blocked, missing


def _choose_zone(
    deficits: list[int],
    blocked: list[int],
    missing: list[list[tuple[tuple[int, int, int], int]]],
    rarity: np.ndarray,
    rng: np.random.Generator,
) -> int:
    weights = np.zeros(8, dtype=np.float64)
    for zone in range(8):
        if not deficits[zone]:
            continue
        type_need = sum(float(rarity[target_type]) for _, target_type in missing[zone])
        weights[zone] = type_need + 2.5 * blocked[zone] + 0.01
    if weights.sum() <= 0:
        return int(rng.integers(8))
    return int(rng.choice(8, p=weights / weights.sum()))


def _nearby_offsets() -> tuple[tuple[int, int, int], ...]:
    # ESA regards cubes within distance < 3.5 as relevant to a pivot's local grid.
    values = []
    for dx in range(-3, 4):
        for dy in range(-3, 4):
            for dz in range(-3, 4):
                distance2 = dx * dx + dy * dy + dz * dz
                if 0 < distance2 < 3.5 * 3.5:
                    values.append((dx, dy, dz))
    return tuple(values)


def _cube_weights(
    positions: np.ndarray,
    cube_types: np.ndarray,
    assigned_targets: np.ndarray,
    chosen_zone: int,
    missing: list[tuple[tuple[int, int, int], int]],
    phase: str,
    target_sets: list[set[tuple[int, int, int]]],
    target_types_by_position: dict[tuple[int, int, int], int],
    target_zone: dict[tuple[int, int, int], int],
    rarity: np.ndarray,
    offsets: tuple[tuple[int, int, int], ...],
) -> np.ndarray:
    occupancy = {tuple(map(int, point)): i for i, point in enumerate(positions)}
    weights = np.zeros(len(positions), dtype=np.float64)
    for cube_id, point in enumerate(positions):
        key = tuple(map(int, point))
        typ = int(cube_types[cube_id])
        if key in target_types_by_position and target_types_by_position[key] != typ:
            # Wrong-type target occupants should be cleared to open that goal cell.
            weights[cube_id] += 7.0 * float(rarity[target_types_by_position[key]])
        assigned_key = tuple(map(int, assigned_targets[cube_id]))
        distance = int(np.abs(point - assigned_targets[cube_id]).sum())
        is_correct = key in target_sets[typ]
        if target_zone.get(assigned_key, -1) == chosen_zone and not is_correct:
            weights[cube_id] += 1.5 + min(distance, 24) / 8.0
        if phase == "destroy" and is_correct:
            # A correctly placed cube near an unsatisfied zone may be a temporary blocker.
            weights[cube_id] += 0.12
    for target_point, required_type in missing:
        goal_weight = float(rarity[required_type])
        blocker_id = occupancy.get(target_point)
        if blocker_id is not None and int(cube_types[blocker_id]) != required_type:
            weights[blocker_id] += 6.0 * goal_weight
        for dx, dy, dz in offsets:
            nearby = (target_point[0] + dx, target_point[1] + dy, target_point[2] + dz)
            cube_id = occupancy.get(nearby)
            if cube_id is not None:
                weights[cube_id] += (0.24 if phase == "repair" else 0.48) * goal_weight
    if not np.any(weights > 0):
        for cube_id, point in enumerate(positions):
            if tuple(map(int, point)) not in target_sets[int(cube_types[cube_id])]:
                weights[cube_id] = 1.0
    if not np.any(weights > 0):
        weights[:] = 1.0
    return weights / weights.sum()


def _move_order(
    cube_id: int,
    positions: np.ndarray,
    assigned_targets: np.ndarray,
    phase: str,
    rng: np.random.Generator,
) -> np.ndarray:
    delta = np.abs(assigned_targets[cube_id] - positions[cube_id])
    axis_weights = np.asarray(
        [1.0 + 2.0 * int(delta[0] + delta[1] > 0),
         1.0 + 2.0 * int(delta[1] + delta[2] > 0),
         1.0 + 2.0 * int(delta[0] + delta[2] > 0)],
        dtype=np.float64,
    )
    if phase == "destroy":
        axis_weights[:] = 1.0
    move_weights = np.repeat(axis_weights, 2)
    return rng.choice(6, size=6, replace=False, p=move_weights / move_weights.sum())


def _rank(state: SearchState) -> tuple[int, int, int, int]:
    # Exact same-type target occupancy is the primary, lexicographic objective.
    return (state.matches, -state.blockers, -state.assignment_cost, -len(state.moves))


def _energy(state: SearchState, cube_count: int) -> float:
    # The annealing energy permits temporary degradation; the saved best still
    # uses the strict lexicographic objective above.
    return -state.matches + 0.20 * state.blockers + 0.08 * state.assignment_cost / cube_count


def _archive_add(
    archive: list[SearchState],
    candidate: SearchState,
    limit: int,
) -> tuple[list[SearchState], bool]:
    for index, existing in enumerate(archive):
        if existing.digest == candidate.digest:
            if _rank(candidate) > _rank(existing):
                archive[index] = candidate
            break
    else:
        archive.append(candidate)
    # Keep a strong representative from each target-zone occupancy pattern first.
    archive.sort(key=_rank, reverse=True)
    chosen: list[SearchState] = []
    signatures: set[tuple[int, ...]] = set()
    for state in archive:
        if state.zone_correct not in signatures:
            chosen.append(state)
            signatures.add(state.zone_correct)
            if len(chosen) == limit:
                break
    if len(chosen) < limit:
        chosen_digests = {state.digest for state in chosen}
        for state in archive:
            if state.digest not in chosen_digests:
                chosen.append(state)
                chosen_digests.add(state.digest)
                if len(chosen) == limit:
                    break
    kept = {state.digest for state in chosen}
    return [state for state in archive if state.digest in kept], len(chosen) > 0


def _new_run_dir(output_root: Path, problem: str, seed: int, label: str) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    result = output_root / f"hierarchical_{problem}_{label}_seed_{seed}_{stamp}"
    result.mkdir()
    return result


def run_one(args: argparse.Namespace) -> Path:
    started = perf_counter()
    rng = np.random.default_rng(args.seed)
    udp = programmable_cubes_UDP(args.problem)
    setup = udp.setup
    cube_count = int(setup["num_cubes"])
    type_count = int(setup["num_cube_types"])
    max_commands = int(setup["max_cmds"])
    data_dir = Path(setup["path"])
    initial_path = data_dir / "Initial_Config.npy"
    target_path = data_dir / "Target_Config.npy"
    initial_positions = np.load(initial_path)
    initial_types = np.load(data_dir / "Initial_Cube_Types.npy")
    target_positions = np.load(target_path)
    target_types = np.load(data_dir / "Target_Cube_Types.npy")
    if initial_positions.shape != (cube_count, 3) or target_positions.shape != (cube_count, 3):
        raise RuntimeError("Official position arrays disagree with the problem setup.")
    if not np.array_equal(np.bincount(initial_types), np.bincount(target_types)):
        raise RuntimeError("Initial and target cube-type counts differ.")

    targets_by_type = [target_positions[target_types == t] for t in range(type_count)]
    target_sets = [
        {tuple(map(int, point)) for point in targets_by_type[t]} for t in range(type_count)
    ]
    target_index_by_type = [
        {tuple(map(int, point)): index for index, point in enumerate(targets_by_type[t])}
        for t in range(type_count)
    ]
    target_types_by_position = {
        tuple(map(int, point)): int(target_types[index])
        for index, point in enumerate(target_positions)
    }
    target_zone, _ = _build_zones(target_positions)
    target_records = [
        (tuple(map(int, point)), int(target_types[index]), target_zone[tuple(map(int, point))])
        for index, point in enumerate(target_positions)
    ]
    max_type_count = max(len(values) for values in targets_by_type)
    rarity = np.asarray(
        [min(4.0, math.sqrt(max_type_count / max(1, len(values)))) for values in targets_by_type],
        dtype=np.float64,
    )
    offsets = _nearby_offsets()

    start_path = args.start_result
    if not start_path.is_absolute():
        start_path = PROJECT_DIR / start_path
    if not start_path.is_file():
        raise FileNotFoundError(f"Warm-start JSON not found: {start_path}")
    start_data = json.loads(start_path.read_text(encoding="utf-8"))
    if str(start_data.get("scenario", "")).lower() != args.problem.lower():
        raise ValueError("Warm-start result belongs to another scenario.")
    start_best = start_data.get("best", {})
    warm_moves = _read_moves(start_best.get("chromosome", []), max_commands)
    warm_positions = _replay(initial_positions, warm_moves)
    if not np.array_equal(warm_positions, np.asarray(start_best["final_positions"], dtype=np.int64)):
        raise RuntimeError("Warm-start replay does not match its saved positions.")

    initial_state = _make_state(
        initial_positions, (), initial_types, targets_by_type, target_index_by_type,
        target_sets, target_types_by_position, target_zone,
    )
    current = _make_state(
        warm_positions, warm_moves, initial_types, targets_by_type, target_index_by_type,
        target_sets, target_types_by_position, target_zone,
    )
    best = current
    if _rank(initial_state) > _rank(best):
        best = initial_state
    archive = [best]
    archive, _ = _archive_add(archive, initial_state, args.archive_size)
    archive, _ = _archive_add(archive, current, args.archive_size)

    baseline_fitness = float(udp.fitness(_flat_chromosome([]))[0])
    stats: dict[str, int] = {
        "proposals": 0,
        "legal_proposals": 0,
        "rejected_proposals": 0,
        "macro_candidates": 0,
        "nonempty_macros": 0,
        "accepted_annealing_candidates": 0,
        "annealing_rejections": 0,
        "tabu_hits": 0,
        "assignment_evaluations": 2,
        "restarts": 0,
        "zone_switches": 0,
        "accepted_macro_moves": 0,
    }
    simulator = ProgrammableCubes(initial_positions.copy())
    tabu_order: deque[bytes] = deque()
    tabu: set[bytes] = set()

    def mark_tabu(digest: bytes) -> None:
        if digest in tabu:
            return
        tabu.add(digest)
        tabu_order.append(digest)
        while len(tabu_order) > args.tabu_size:
            tabu.discard(tabu_order.popleft())

    mark_tabu(current.digest)
    mark_tabu(initial_state.digest)
    macros_since_best = 0
    macros_since_restart = 0
    stop_reason = "proposal_limit"

    while (
        stats["proposals"] < args.max_proposals
        and perf_counter() - started < args.time_limit_seconds
        and best.matches < cube_count
    ):
        stats["macro_candidates"] += 1
        macros_since_best += 1
        macros_since_restart += 1
        # Longer macros become more likely during stagnation to cross plateaus.
        low = args.macro_min_moves
        high = args.macro_max_moves
        if macros_since_best >= args.restart_after:
            low = max(low, high // 2)
        desired_moves = int(rng.integers(low, high + 1))
        destroy_steps = int(round(desired_moves * args.destroy_fraction))

        # Reset reconstructs ESA's internal neighbour/surrounding caches for
        # every independent macro candidate. Valid moves within this macro are
        # committed to its temporary sequence; the next candidate resets again.
        simulator.reset(current.positions.copy())
        candidate_moves = list(current.moves)
        accepted_in_macro = 0
        local_proposals = 0
        zone = -1
        tried_cubes: set[int] = set()

        while (
            accepted_in_macro < desired_moves
            and local_proposals < args.macro_proposal_limit
            and stats["proposals"] < args.max_proposals
            and perf_counter() - started < args.time_limit_seconds
            and len(candidate_moves) < max_commands
        ):
            live_positions = simulator.cube_position
            deficits, blocked, missing_by_zone = _zone_profile(
                live_positions, initial_types, target_records
            )
            if zone < 0 or not deficits[zone]:
                next_zone = _choose_zone(deficits, blocked, missing_by_zone, rarity, rng)
                if zone >= 0 and next_zone != zone:
                    stats["zone_switches"] += 1
                zone = next_zone
                tried_cubes.clear()
            phase = "destroy" if accepted_in_macro < destroy_steps else "repair"
            weights = _cube_weights(
                live_positions, initial_types, current.assigned_targets, zone,
                missing_by_zone[zone], phase, target_sets, target_types_by_position,
                target_zone, rarity, offsets,
            )
            available = np.asarray(
                [i for i in range(cube_count) if i not in tried_cubes], dtype=np.int64
            )
            if available.size == 0:
                # The structure has no known legal action among the focused cubes;
                # widen to all cubes and let the simulator decide legality.
                tried_cubes.clear()
                available = np.arange(cube_count, dtype=np.int64)
            local_weights = weights[available]
            if local_weights.sum() <= 0:
                local_weights = np.ones(available.size, dtype=np.float64)
            cube_id = int(rng.choice(available, p=local_weights / local_weights.sum()))
            move_order = _move_order(
                cube_id, live_positions, current.assigned_targets, phase, rng
            )
            accepted_this_step = False
            for move_id_value in move_order:
                if (
                    local_proposals >= args.macro_proposal_limit
                    or stats["proposals"] >= args.max_proposals
                    or perf_counter() - started >= args.time_limit_seconds
                ):
                    break
                move_id = int(move_id_value)
                stats["proposals"] += 1
                local_proposals += 1
                result = simulator.apply_single_update_step(cube_id, move_id)
                if result == 0:
                    stats["rejected_proposals"] += 1
                    continue
                if result != 1:
                    raise RuntimeError(f"Unexpected ESA move result: {result!r}")
                stats["legal_proposals"] += 1
                stats["accepted_macro_moves"] += 1
                candidate_moves.append((cube_id, move_id))
                accepted_in_macro += 1
                accepted_this_step = True
                tried_cubes.clear()
                break
            if not accepted_this_step:
                tried_cubes.add(cube_id)
                # No command was committed; try another cube, with a hard macro cap.
                if local_proposals >= args.macro_proposal_limit:
                    break

        if accepted_in_macro == 0:
            if macros_since_restart >= args.restart_after and archive:
                choices = archive[: max(1, min(len(archive), max(2, args.archive_size // 2)))]
                non_tabu = [state for state in choices if state.digest not in tabu]
                pool = non_tabu or choices
                current = pool[int(rng.integers(len(pool)))]
                mark_tabu(current.digest)
                macros_since_restart = 0
                stats["restarts"] += 1
            continue
        stats["nonempty_macros"] += 1
        candidate_positions = simulator.cube_position.copy()
        candidate = _make_state(
            candidate_positions, tuple(candidate_moves), initial_types,
            targets_by_type, target_index_by_type, target_sets,
            target_types_by_position, target_zone,
        )
        stats["assignment_evaluations"] += 1
        was_best = _rank(candidate) > _rank(best)
        if candidate.digest in tabu and not was_best:
            stats["tabu_hits"] += 1
            macros_since_restart += 1
        else:
            mark_tabu(candidate.digest)
            archive, _ = _archive_add(archive, candidate, args.archive_size)
            if was_best:
                best = candidate
                current = candidate
                macros_since_best = 0
                stats["accepted_annealing_candidates"] += 1
            else:
                delta = _energy(candidate, cube_count) - _energy(current, cube_count)
                progress = min(1.0, macros_since_best / max(1, args.restart_after))
                temperature = max(
                    args.minimum_temperature,
                    args.initial_temperature * math.exp(-2.3 * progress),
                )
                accept = delta <= 0 or rng.random() < math.exp(-delta / temperature)
                if accept:
                    current = candidate
                    stats["accepted_annealing_candidates"] += 1
                else:
                    stats["annealing_rejections"] += 1

        if best.matches == cube_count:
            break

        if macros_since_restart >= args.restart_after and archive:
            # Restart from a strong but zone-diverse archived state.
            choices = archive[: max(1, min(len(archive), max(2, args.archive_size // 2)))]
            non_tabu = [state for state in choices if state.digest not in tabu]
            pool = non_tabu or choices
            current = pool[int(rng.integers(len(pool)))]
            mark_tabu(current.digest)
            macros_since_restart = 0
            stats["restarts"] += 1

    if best.matches == cube_count:
        stop_reason = "full_target_match"
    elif stats["proposals"] >= args.max_proposals:
        stop_reason = "proposal_limit"
    elif perf_counter() - started >= args.time_limit_seconds:
        stop_reason = "time_limit"

    best_moves, loops_removed = _loop_erase(initial_positions, best.moves)
    chromosome = _flat_chromosome(best_moves)
    if len(best_moves) > max_commands:
        raise RuntimeError("Final chromosome exceeds the official ESA command limit.")
    manual_positions = _replay(initial_positions, best_moves)
    if not np.array_equal(manual_positions, best.positions):
        raise RuntimeError("Final independent replay differs from the selected best state.")
    fitness = float(udp.fitness(chromosome)[0])
    official_positions = np.asarray(udp.final_cube_positions, dtype=np.int64).copy()
    if not np.array_equal(official_positions, manual_positions):
        raise RuntimeError("Official UDP positions disagree with independent replay.")

    type_results: dict[str, dict[str, Any]] = {}
    all_match = True
    for cube_type in range(type_count):
        current_set = {
            tuple(map(int, point)) for point in official_positions[initial_types == cube_type]
        }
        target_set = {
            tuple(map(int, point)) for point in target_positions[target_types == cube_type]
        }
        correct = len(current_set & target_set)
        type_match = current_set == target_set
        all_match = all_match and type_match
        type_results[str(cube_type)] = {
            "cube_count": int(np.count_nonzero(initial_types == cube_type)),
            "target_count": len(target_set),
            "correct_positions": correct,
            "incorrect_positions": len(target_set) - correct,
            "all_positions_match": type_match,
        }
    final_matches = sum(item["correct_positions"] for item in type_results.values())
    if final_matches != best.matches:
        raise RuntimeError("Final type-aware count differs from the search's best count.")
    all_match = all_match and final_matches == cube_count
    final_state = _make_state(
        official_positions, best_moves, initial_types, targets_by_type,
        target_index_by_type, target_sets, target_types_by_position, target_zone,
    )
    final_deficits, final_blocked, _, = _zone_profile(
        official_positions, initial_types, target_records
    )
    elapsed = perf_counter() - started

    output_root = args.output_root
    if not output_root.is_absolute():
        output_root = PROJECT_DIR / output_root
    run_dir = _new_run_dir(output_root, args.problem, args.seed, "macro")
    result = {
        "algorithm": "Hierarchical target-region macro search with legal destroy/repair, tabu archive, and annealing",
        "scenario": args.problem,
        "seed": args.seed,
        "configuration": {
            "cube_count": cube_count,
            "cube_type_count": type_count,
            "max_commands": max_commands,
            "initial_configuration_file": str(initial_path.resolve()),
            "target_configuration_file": str(target_path.resolve()),
            "initial_cube_type_counts": {
                str(t): int(np.count_nonzero(initial_types == t)) for t in range(type_count)
            },
            "target_cube_type_counts": {
                str(t): int(np.count_nonzero(target_types == t)) for t in range(type_count)
            },
        },
        "parameters": {
            "max_proposals": args.max_proposals,
            "time_limit_seconds": args.time_limit_seconds,
            "macro_min_moves": args.macro_min_moves,
            "macro_max_moves": args.macro_max_moves,
            "macro_proposal_limit": args.macro_proposal_limit,
            "archive_size": args.archive_size,
            "tabu_size": args.tabu_size,
            "restart_after": args.restart_after,
            "initial_temperature": args.initial_temperature,
            "minimum_temperature": args.minimum_temperature,
            "destroy_fraction": args.destroy_fraction,
            "target_zones": 8,
            "target_zone_selection": "weighted by type-aware unmet target cells, with extra weight for occupied wrong-type cells",
            "cube_priority": "wrong-type target blockers, assigned cubes for active zone, and cubes within ESA's 3.5-cell pivot neighborhood",
            "global_assignment": "Hungarian minimum-cost Manhattan assignment within each cube type; recomputed after each macro",
            "primary_objective": "maximize exact target positions occupied by a cube of the same type",
            "movement_validation": "every attempted movement uses official ProgrammableCubes.apply_single_update_step",
        },
        "initial": {
            "correct_positions": initial_state.matches,
            "incorrect_positions": cube_count - initial_state.matches,
            "assignment_cost": initial_state.assignment_cost,
            "official_empty_chromosome_fitness": baseline_fitness,
        },
        "warm_start": {
            "result_json": str(start_path.resolve()),
            "accepted_commands": len(warm_moves),
            "correct_positions": current.matches,
            "assignment_cost": current.assignment_cost,
        },
        "best": {
            "fitness": fitness,
            "chromosome": chromosome.tolist(),
            "accepted_movements": len(best_moves),
            "final_positions": official_positions.tolist(),
            "correct_positions": final_matches,
            "incorrect_positions": cube_count - final_matches,
            "wrong_type_target_occupants": final_state.blockers,
            "global_assignment_manhattan_cost": final_state.assignment_cost,
            "zone_correct_counts": list(final_state.zone_correct),
            "zone_target_deficits": final_deficits,
            "zone_wrong_type_blockers": final_blocked,
            "all_positions_and_types_match_target": all_match,
            "matches_by_cube_type": type_results,
            "independent_replay_all_moves_accepted": True,
            "manual_and_official_positions_match": True,
            "cycle_commands_removed": loops_removed,
        },
        "summary": {
            **stats,
            "fitness_evaluations": 2,
            "baseline_fitness_calls": 1,
            "final_solution_verification_calls": 1,
            "proposal_limit": args.max_proposals,
            "proposal_accounting_consistent": (
                stats["proposals"] == stats["legal_proposals"] + stats["rejected_proposals"]
            ),
            "stop_reason": stop_reason,
            "elapsed_seconds": elapsed,
        },
    }
    result_path = run_dir / f"{args.problem.lower()}_seed_{args.seed}.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    percent = 100.0 * final_matches / cube_count
    print(
        f"{args.problem} seed={args.seed}: {final_matches}/{cube_count} ({percent:.2f}%), "
        f"fitness={fitness:.12f}, commands={len(best_moves)}, "
        f"proposals={stats['proposals']}, rejected={stats['rejected_proposals']}, "
        f"macros={stats['macro_candidates']}, stop={stop_reason}, elapsed={elapsed:.2f}s"
    )
    print(f"Saved: {result_path}")
    return result_path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.chdir(ESA_CHALLENGE_DIR)
    run_one(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
