"""Assignment-guided Beam Search with legal destroy-and-repair for SpOC-3.

This is a separate experimental algorithm.  It does not modify the ESA
simulator or the existing Random Search, Hill Climbing, CEM, or target search.
Every proposed/committed cube move is checked by ProgrammableCubes.
"""

from __future__ import annotations

import argparse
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
from numba import njit


PROJECT_DIR = Path(__file__).resolve().parent
ESA_CHALLENGE_DIR = PROJECT_DIR / "SpOC3-main" / "Challenge 3 Programmable Cubes"
PROBLEMS = ("ISS", "JWST", "Enterprise")

if not ESA_CHALLENGE_DIR.is_dir():
    raise FileNotFoundError(f"Could not find ESA challenge directory: {ESA_CHALLENGE_DIR}")

sys.path.insert(0, str(ESA_CHALLENGE_DIR))
from programmable_cubes_UDP import (  # noqa: E402
    ProgrammableCubes,
    programmable_cubes_UDP,
)


@njit
def _hungarian_square(cost: np.ndarray) -> tuple[np.ndarray, int]:
    """Minimum-cost one-to-one assignment for a square integer matrix.

    This is the O(n^3) Hungarian algorithm. Numba keeps the large Enterprise
    type-0 assignment practical without adding a SciPy dependency.
    """
    n = cost.shape[0]
    assignment = np.empty(n, dtype=np.int64)
    if n == 0:
        return assignment, 0

    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(n + 1, dtype=np.float64)
    p = np.zeros(n + 1, dtype=np.int64)
    way = np.zeros(n + 1, dtype=np.int64)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, np.inf, dtype=np.float64)
        used = np.zeros(n + 1, dtype=np.bool_)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    current = float(cost[i0 - 1, j - 1]) - u[i0] - v[j]
                    if current < minv[j]:
                        minv[j] = current
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    for j in range(1, n + 1):
        assignment[p[j] - 1] = j - 1
    total = 0
    for row in range(n):
        total += int(cost[row, assignment[row]])
    return assignment, total


@dataclass(slots=True)
class BeamState:
    positions: np.ndarray
    moves: tuple[tuple[int, int], ...]
    matches: int
    blockers: int
    assignment_cost: int
    assigned_targets: np.ndarray
    digest: bytes
    parent_id: int = -1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run global-assignment Beam Search with legal destroy-and-repair."
    )
    parser.add_argument("--problem", choices=PROBLEMS, required=True)
    parser.add_argument("--start-result", type=Path, required=True,
                        help="Verified target_optimizer result used as a warm start.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[52123, 12345, 2026],
                        help="One or more reproducible seeds (default: 52123 12345 2026).")
    parser.add_argument("--max-proposals", type=int, default=50_000)
    parser.add_argument("--time-limit-seconds", type=float, default=90.0)
    parser.add_argument("--beam-width", type=int, default=3)
    parser.add_argument("--beam-depth", type=int, default=4)
    parser.add_argument("--focus-cubes", type=int, default=6)
    parser.add_argument("--destroy-moves", type=int, default=2)
    parser.add_argument("--restart-limit", type=int, default=100)
    parser.add_argument("--output-root", type=Path,
                        default=PROJECT_DIR / "results" / "advanced_runs")
    args = parser.parse_args(argv)
    if args.max_proposals < 1 or args.time_limit_seconds <= 0:
        parser.error("Proposal and time budgets must be positive")
    if min(args.beam_width, args.beam_depth, args.focus_cubes, args.restart_limit) < 1:
        parser.error("Beam and restart parameters must be positive")
    if args.destroy_moves < 0:
        parser.error("--destroy-moves cannot be negative")
    return args


def _new_run_dir(root: Path, problem: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path = root / f"advanced_{problem}_{stamp}"
    path.mkdir()
    return path


def _digest(positions: np.ndarray) -> bytes:
    return hashlib.blake2b(np.ascontiguousarray(positions).view(np.uint8), digest_size=12).digest()


def _flat_chromosome(moves: tuple[tuple[int, int], ...] | list[tuple[int, int]]) -> np.ndarray:
    flat = [value for pair in moves for value in pair]
    return np.asarray(flat + [-1], dtype=np.int64)


def _loop_erase(
    initial_positions: np.ndarray,
    moves: list[tuple[int, int]],
) -> tuple[list[tuple[int, int]], set[bytes], int]:
    """Remove command loops whenever the complete cube configuration repeats."""
    simulator = ProgrammableCubes(initial_positions.copy())
    kept_moves: list[tuple[int, int]] = []
    state_stack = [simulator.cube_position.copy()]
    index_by_state = {_digest(state_stack[0]): 0}
    prefixes = {_digest(state_stack[0])}
    removed = 0
    for step, (cube_id, move_id) in enumerate(moves):
        if simulator.apply_single_update_step(cube_id, move_id, step=step) != 1:
            raise RuntimeError(f"Warm-start command {step} was rejected during loop analysis.")
        digest = _digest(simulator.cube_position)
        if digest in index_by_state:
            prior = index_by_state[digest]
            removed += len(kept_moves) - prior + 1
            kept_moves = kept_moves[:prior]
            state_stack = state_stack[: prior + 1]
            index_by_state = {_digest(state): i for i, state in enumerate(state_stack)}
        else:
            kept_moves.append((cube_id, move_id))
            state_stack.append(simulator.cube_position.copy())
            index_by_state[digest] = len(state_stack) - 1
        prefixes.add(digest)
    check = ProgrammableCubes(initial_positions.copy())
    for step, (cube_id, move_id) in enumerate(kept_moves):
        if check.apply_single_update_step(cube_id, move_id, step=step) != 1:
            raise RuntimeError("Loop-erased warm start contains an illegal movement.")
    if not np.array_equal(check.cube_position, simulator.cube_position):
        raise RuntimeError("Loop erasure changed the warm-start final configuration.")
    return kept_moves, prefixes, removed


def _flags_and_blockers(
    positions: np.ndarray,
    cube_types: np.ndarray,
    target_sets: list[set[tuple[int, int, int]]],
    all_target_positions: set[tuple[int, int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    exact = np.asarray(
        [tuple(map(int, positions[i])) in target_sets[int(cube_types[i])]
         for i in range(len(positions))],
        dtype=np.bool_,
    )
    blocker = np.asarray(
        [tuple(map(int, positions[i])) in all_target_positions and not exact[i]
         for i in range(len(positions))],
        dtype=np.bool_,
    )
    return exact, blocker


def _global_assignment(
    positions: np.ndarray,
    cube_types: np.ndarray,
    targets_by_type: list[np.ndarray],
    target_index_by_type: list[dict[tuple[int, int, int], int]],
) -> tuple[int, int, np.ndarray]:
    """Count exact placements and assign all remaining cubes to distinct targets.

    Exact same-type placements are fixed at zero cost. The Hungarian algorithm
    then finds the minimum total Manhattan distance for all remaining cubes of
    each type, so two cubes cannot claim the same nearest target point.
    """
    n_cubes = len(positions)
    assigned_targets = np.empty_like(positions)
    matches = 0
    total_cost = 0
    for cube_type, targets in enumerate(targets_by_type):
        cube_ids = np.flatnonzero(cube_types == cube_type)
        target_index = target_index_by_type[cube_type]
        occupied_target_indices: set[int] = set()
        unplaced_ids: list[int] = []
        for cube_id_value in cube_ids:
            cube_id = int(cube_id_value)
            point_key = tuple(map(int, positions[cube_id]))
            target_id = target_index.get(point_key)
            if target_id is None:
                unplaced_ids.append(cube_id)
            else:
                assigned_targets[cube_id] = targets[target_id]
                occupied_target_indices.add(target_id)
                matches += 1
        remaining_target_ids = [i for i in range(len(targets)) if i not in occupied_target_indices]
        if len(unplaced_ids) != len(remaining_target_ids):
            raise RuntimeError(f"Cube/target counts disagree for type {cube_type}.")
        if not unplaced_ids:
            continue
        current = positions[np.asarray(unplaced_ids, dtype=np.int64)]
        remaining_targets = targets[np.asarray(remaining_target_ids, dtype=np.int64)]
        cost = np.abs(current[:, None, :] - remaining_targets[None, :, :]).sum(axis=2)
        cost = np.ascontiguousarray(cost, dtype=np.int64)
        assignment, cost_value = _hungarian_square(cost)
        total_cost += int(cost_value)
        for row, cube_id in enumerate(unplaced_ids):
            assigned_targets[cube_id] = remaining_targets[int(assignment[row])]
    if assigned_targets.shape != (n_cubes, 3):
        raise RuntimeError("Global assignment produced an unexpected shape.")
    return matches, total_cost, assigned_targets


def _metrics(
    positions: np.ndarray,
    cube_types: np.ndarray,
    targets_by_type: list[np.ndarray],
    target_index_by_type: list[dict[tuple[int, int, int], int]],
    target_sets: list[set[tuple[int, int, int]]],
    all_target_positions: set[tuple[int, int, int]],
) -> tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray]:
    matches, assignment_cost, assigned_targets = _global_assignment(
        positions, cube_types, targets_by_type, target_index_by_type
    )
    exact, blockers = _flags_and_blockers(
        positions, cube_types, target_sets, all_target_positions
    )
    if int(exact.sum()) != matches:
        raise RuntimeError("Global assignment match count disagrees with type-aware exact count.")
    return matches, int(blockers.sum()), assignment_cost, assigned_targets, exact, blockers


def _independent_nearest_sum(
    positions: np.ndarray,
    cube_types: np.ndarray,
    targets_by_type: list[np.ndarray],
) -> int:
    """The old per-cube nearest-target sum, retained for diagnostic comparison."""
    total = 0
    for cube_id, point in enumerate(positions):
        targets = targets_by_type[int(cube_types[cube_id])]
        total += int(np.min(np.abs(targets - point).sum(axis=1)))
    return total


def _focus_ids(
    state: BeamState,
    exact: np.ndarray,
    blockers: np.ndarray,
    focus_count: int,
    rng: np.random.Generator,
) -> list[int]:
    """Pick distant assigned cubes and blockers, with a small random sample."""
    n = len(state.positions)
    distance = np.abs(state.positions - state.assigned_targets).sum(axis=1)
    chosen: list[int] = []
    # Include blockers, but reserve room for distant cubes so one hard-to-move
    # blocker cannot monopolize every beam expansion.
    blocker_ids = [int(i) for i in np.flatnonzero(blockers)]
    blocker_slots = min(len(blocker_ids), max(1, focus_count // 3))
    if blocker_slots:
        chosen.extend(int(i) for i in rng.choice(blocker_ids, size=blocker_slots, replace=False))
    misplaced = [int(i) for i in np.flatnonzero(~exact) if int(i) not in chosen]
    misplaced.sort(key=lambda i: int(distance[i]), reverse=True)
    deterministic_slots = min(len(misplaced), max(1, (focus_count - len(chosen)) // 2))
    chosen.extend(misplaced[:deterministic_slots])
    remaining = [i for i in misplaced[deterministic_slots:] if i not in chosen]
    if remaining and len(chosen) < focus_count:
        count = min(len(remaining), focus_count - len(chosen))
        sampled = rng.choice(remaining, size=count, replace=False)
        chosen.extend(int(i) for i in sampled)
    # Include an occasional correctly placed cube so the beam can plan a
    # temporary displacement when another cube is otherwise blocked.
    correct = [int(i) for i in np.flatnonzero(exact) if int(i) not in chosen]
    if correct and chosen and len(chosen) < focus_count and rng.random() < 0.35:
        chosen.append(int(rng.choice(correct)))
    if not chosen:
        chosen = [int(i) for i in rng.choice(n, size=min(n, focus_count), replace=False)]
    return chosen[:focus_count]


def _state_rank(state: BeamState, command_penalty: float = 0.02) -> tuple[float, int, int, int]:
    """Beam potential: global assigned distance, exact count, blockers, length."""
    potential = state.assignment_cost - 2 * state.matches + 2 * state.blockers
    potential += command_penalty * len(state.moves)
    return (potential, -state.matches, state.blockers, len(state.moves))


def _make_state(
    positions: np.ndarray,
    moves: tuple[tuple[int, int], ...],
    root_assigned_targets: np.ndarray,
    proxy_cost: int,
    parent_id: int,
    cube_types: np.ndarray,
    target_sets: list[set[tuple[int, int, int]]],
    all_target_positions: set[tuple[int, int, int]],
) -> BeamState:
    exact, blockers = _flags_and_blockers(
        positions, cube_types, target_sets, all_target_positions
    )
    return BeamState(
        positions=positions,
        moves=moves,
        matches=int(exact.sum()),
        blockers=int(blockers.sum()),
        assignment_cost=int(proxy_cost),
        assigned_targets=root_assigned_targets,
        digest=_digest(positions),
        parent_id=parent_id,
    )


def _probe(
    simulator: ProgrammableCubes,
    cube_id: int,
    move_id: int,
    statistics: dict[str, int],
) -> np.ndarray | None:
    """Probe a real ESA move, snapshot it, then canonically reset the simulator.

    Applying the inverse command returns positions but can leave the order of
    ESA's cached neighbor/surrounding lists changed. `reset()` rebuilds those
    caches from the saved positions so the next legality check sees a clean,
    canonical state.
    """
    old_positions = simulator.cube_position.copy()
    statistics["proposals"] += 1
    statistics["movement_api_calls"] += 1
    accepted = simulator.apply_single_update_step(cube_id, move_id)
    if accepted == 0:
        statistics["rejected_proposals"] += 1
        return None
    if accepted != 1:
        raise RuntimeError(f"Unexpected ESA move return value: {accepted!r}")
    destination = simulator.cube_position[cube_id].copy()
    statistics["legal_move_probes"] += 1
    statistics["probe_reset_calls"] += 1
    simulator.reset(old_positions)
    if not np.array_equal(simulator.cube_position, old_positions):
        raise RuntimeError("ESA reset did not restore a probed beam state.")
    return destination


def _official_fitness(udp: Any, moves: tuple[tuple[int, int], ...] | list[tuple[int, int]], stats: dict[str, int]) -> float:
    stats["fitness_evaluations"] += 1
    return float(udp.fitness(_flat_chromosome(moves))[0])


def _destroy(
    anchor: BeamState,
    cube_types: np.ndarray,
    target_sets: list[set[tuple[int, int, int]]],
    all_target_positions: set[tuple[int, int, int]],
    destroy_moves: int,
    max_commands: int,
    rng: np.random.Generator,
    statistics: dict[str, int],
    started: float,
    time_limit_seconds: float,
    proposal_limit: int,
    visited: set[bytes],
) -> tuple[np.ndarray, tuple[tuple[int, int], ...], int]:
    """Move several useful/target-blocking cubes to create repair opportunities."""
    simulator = ProgrammableCubes(anchor.positions.copy())
    moves = list(anchor.moves)
    accepted_destroy_moves = 0
    attempts_left = max(100 * destroy_moves, destroy_moves)
    while (
        accepted_destroy_moves < destroy_moves
        and attempts_left > 0
        and len(moves) < max_commands
        and statistics["proposals"] < proposal_limit
        and perf_counter() - started < time_limit_seconds
    ):
        attempts_left -= 1
        positions = simulator.cube_position
        exact, blockers = _flags_and_blockers(
            positions, cube_types, target_sets, all_target_positions
        )
        preferred = np.flatnonzero(blockers)
        if len(preferred) == 0:
            preferred = np.flatnonzero(exact)
        if len(preferred) == 0:
            preferred = np.arange(len(positions))
        cube_id = int(rng.choice(preferred))
        move_id = int(rng.integers(6))
        if moves and moves[-1][0] == cube_id and moves[-1][1] == (move_id ^ 1):
            continue
        old_positions = simulator.cube_position.copy()
        statistics["proposals"] += 1
        statistics["movement_api_calls"] += 1
        accepted = simulator.apply_single_update_step(cube_id, move_id)
        if accepted == 0:
            statistics["rejected_proposals"] += 1
            continue
        if accepted != 1:
            raise RuntimeError(f"Unexpected ESA move return value: {accepted!r}")
        statistics["legal_move_probes"] += 1
        digest = _digest(simulator.cube_position)
        if digest in visited:
            statistics["duplicate_states_skipped"] += 1
            statistics["probe_reset_calls"] += 1
            simulator.reset(old_positions)
            if not np.array_equal(simulator.cube_position, old_positions):
                raise RuntimeError("Reset did not undo a duplicate destroy move.")
            continue
        moves.append((cube_id, move_id))
        accepted_destroy_moves += 1
        statistics["destroy_moves"] += 1
        statistics["committed_destroy_api_moves"] += 1
        visited.add(digest)
        statistics["unique_states_seen"] += 1
    return simulator.cube_position.copy(), tuple(moves), accepted_destroy_moves


def _choose_beam(
    candidates: list[BeamState],
    width: int,
    rng: np.random.Generator,
) -> list[BeamState]:
    """Keep one strong state per parent first, then fill with diverse states."""
    candidates.sort(key=_state_rank)
    selected: list[BeamState] = []
    seen_hashes: set[bytes] = set()
    represented_parents: set[int] = set()
    for candidate in candidates:
        if candidate.parent_id not in represented_parents and candidate.digest not in seen_hashes:
            selected.append(candidate)
            represented_parents.add(candidate.parent_id)
            seen_hashes.add(candidate.digest)
            if len(selected) >= width:
                return selected
    pool = [c for c in candidates if c.digest not in seen_hashes]
    if pool and len(selected) < width:
        # Sample from the promising prefix to avoid filling the beam with copies
        # of the same greedy move family.
        pool = pool[: max(width * 3, width)]
        while pool and len(selected) < width:
            index = int(rng.integers(len(pool)))
            candidate = pool.pop(index)
            if candidate.digest not in seen_hashes:
                selected.append(candidate)
                seen_hashes.add(candidate.digest)
    return selected


def _run_one(
    problem: str,
    seed: int,
    start_result_path: Path,
    run_dir: Path,
    max_proposals: int,
    time_limit_seconds: float,
    beam_width: int,
    beam_depth: int,
    focus_cubes: int,
    destroy_moves: int,
    restart_limit: int,
) -> Path:
    started = perf_counter()
    rng = np.random.default_rng(seed)
    udp = programmable_cubes_UDP(problem)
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
        raise RuntimeError(f"{problem}: position arrays disagree with the official setup.")
    if initial_types.shape != (cube_count,) or target_types.shape != (cube_count,):
        raise RuntimeError(f"{problem}: cube-type arrays have an invalid shape.")
    if not np.array_equal(np.bincount(initial_types), np.bincount(target_types)):
        raise RuntimeError(f"{problem}: initial/target type counts disagree.")

    targets_by_type = [target_positions[target_types == t] for t in range(type_count)]
    target_sets = [
        {tuple(map(int, point)) for point in targets_by_type[t]}
        for t in range(type_count)
    ]
    target_index_by_type = [
        {tuple(map(int, point)): i for i, point in enumerate(targets_by_type[t])}
        for t in range(type_count)
    ]
    all_target_positions = {tuple(map(int, point)) for point in target_positions}

    start_json = json.loads(start_result_path.read_text(encoding="utf-8"))
    if start_json.get("scenario", "").lower() != problem.lower():
        raise ValueError("Warm-start result scenario does not match --problem.")
    start_best = start_json.get("best", {})
    if "chromosome" not in start_best or "final_positions" not in start_best:
        raise ValueError("Warm-start JSON lacks its chromosome/final positions.")
    chromosome = np.asarray(start_best["chromosome"], dtype=np.int64)
    terminators = np.flatnonzero(chromosome == -1)
    if len(terminators) == 0 or int(terminators[0]) % 2:
        raise ValueError("Warm-start chromosome has an invalid ESA -1 terminator.")
    start_command_count = int(terminators[0] // 2)
    if start_command_count > max_commands:
        raise ValueError("Warm-start chromosome exceeds ESA's command limit.")
    start_moves = [
        (int(chromosome[2 * i]), int(chromosome[2 * i + 1]))
        for i in range(start_command_count)
    ]
    warm_moves, visited, removed_loop_moves = _loop_erase(initial_positions, start_moves)
    warm_sim = ProgrammableCubes(initial_positions.copy())
    for step, (cube_id, move_id) in enumerate(warm_moves):
        if warm_sim.apply_single_update_step(cube_id, move_id, step=step) != 1:
            raise RuntimeError(f"Loop-erased warm-start command {step} is illegal.")
    warm_positions = warm_sim.cube_position.copy()
    if not np.array_equal(warm_positions, np.asarray(start_best["final_positions"], dtype=np.int64)):
        raise RuntimeError("Loop erasure did not preserve the saved warm-start final state.")

    stats = {
        "proposals": 0,
        "legal_move_probes": 0,
        "rejected_proposals": 0,
        "probe_reset_calls": 0,
        "movement_api_calls": 0,
        "destroy_moves": 0,
        "committed_destroy_api_moves": 0,
        "duplicate_states_skipped": 0,
        "unique_states_seen": len(visited),
        "assignment_evaluations": 0,
        "beam_nodes_expanded": 0,
        "beam_layers": 0,
        "restarts": 0,
        "best_candidate_replay_commands": 0,
        "invalid_candidate_paths_discarded": 0,
        "fitness_evaluations": 0,
    }
    assignment_seconds = 0.0

    baseline_fitness = _official_fitness(udp, [], stats)
    initial_exact, initial_blocker_flags = _flags_and_blockers(
        initial_positions, initial_types, target_sets, all_target_positions
    )
    initial_matches = int(initial_exact.sum())
    initial_blockers = int(initial_blocker_flags.sum())
    initial_nearest_sum = _independent_nearest_sum(
        initial_positions, initial_types, targets_by_type
    )
    metric_start = perf_counter()
    matches, blockers, assignment_cost, assigned_targets, exact, blocker_flags = _metrics(
        warm_positions, initial_types, targets_by_type, target_index_by_type,
        target_sets, all_target_positions,
    )
    assignment_seconds += perf_counter() - metric_start
    stats["assignment_evaluations"] += 1

    anchor = BeamState(
        positions=warm_positions.copy(), moves=tuple(warm_moves), matches=matches,
        blockers=blockers, assignment_cost=assignment_cost,
        assigned_targets=assigned_targets, digest=_digest(warm_positions),
    )
    best_moves = tuple(warm_moves)
    best_positions = warm_positions.copy()
    best_matches = matches
    best_fitness: float | None = None

    def consider_best(state: BeamState) -> None:
        nonlocal best_moves, best_positions, best_matches
        better = state.matches > best_matches or (
            state.matches == best_matches and len(state.moves) < len(best_moves)
        )
        if not better:
            return
        if len(state.moves) > max_commands:
            raise RuntimeError("Search constructed a chromosome over ESA's command limit.")
        replay = ProgrammableCubes(initial_positions.copy())
        for step, (cube_id, move_id) in enumerate(state.moves):
            if replay.apply_single_update_step(cube_id, move_id, step=step) != 1:
                stats["invalid_candidate_paths_discarded"] += 1
                print(f"{problem}: discarded candidate; command {step} failed independent replay")
                return
            stats["best_candidate_replay_commands"] += 1
        if not np.array_equal(replay.cube_position, state.positions):
            stats["invalid_candidate_paths_discarded"] += 1
            print(f"{problem}: discarded candidate; replay state did not match candidate")
            return
        best_moves = state.moves
        best_positions = state.positions.copy()
        best_matches = state.matches
        print(
            f"{problem}: best={best_matches}/{cube_count}, commands={len(best_moves)}, "
            f"assignment-potential={state.assignment_cost}, proposals={stats['proposals']}"
        )

    def evaluate_assignment(state: BeamState) -> BeamState:
        nonlocal assignment_seconds
        metric_start_local = perf_counter()
        m, b, c, assignment, _, _ = _metrics(
            state.positions, initial_types, targets_by_type, target_index_by_type,
            target_sets, all_target_positions,
        )
        assignment_seconds += perf_counter() - metric_start_local
        stats["assignment_evaluations"] += 1
        if m != state.matches:
            raise RuntimeError("Incremental beam match count disagrees with global assignment.")
        state.matches = m
        state.blockers = b
        state.assignment_cost = c
        state.assigned_targets = assignment
        return state

    stop_reason = "proposal_limit"
    while (
        stats["proposals"] < max_proposals
        and stats["restarts"] < restart_limit
        and perf_counter() - started < time_limit_seconds
        and best_matches < cube_count
    ):
        stats["restarts"] += 1
        destroyed_positions, destroyed_moves, destroyed_count = _destroy(
            anchor, initial_types, target_sets, all_target_positions,
            destroy_moves, max_commands, rng, stats, started,
            time_limit_seconds, max_proposals, visited,
        )
        if stats["proposals"] >= max_proposals or perf_counter() - started >= time_limit_seconds:
            break
        if destroyed_count == 0:
            # A zero-destroy restart still explores the anchor's legal neighborhood.
            pass
        root_exact, root_blockers = _flags_and_blockers(
            destroyed_positions, initial_types, target_sets, all_target_positions
        )
        root = BeamState(
            positions=destroyed_positions.copy(), moves=destroyed_moves,
            matches=int(root_exact.sum()), blockers=int(root_blockers.sum()), assignment_cost=0,
            assigned_targets=np.empty_like(destroyed_positions),
            digest=_digest(destroyed_positions),
        )
        root = evaluate_assignment(root)
        consider_best(root)
        beam = [root]
        for depth in range(beam_depth):
            if stats["proposals"] >= max_proposals or perf_counter() - started >= time_limit_seconds:
                break
            candidates: list[BeamState] = []
            for parent_index, parent in enumerate(beam):
                stats["beam_nodes_expanded"] += 1
                simulator = ProgrammableCubes(parent.positions.copy())
                exact_parent, blockers_parent = _flags_and_blockers(
                    parent.positions, initial_types, target_sets, all_target_positions
                )
                focus = _focus_ids(
                    parent, exact_parent, blockers_parent, focus_cubes, rng
                )
                for cube_id in focus:
                    if stats["proposals"] >= max_proposals or perf_counter() - started >= time_limit_seconds:
                        break
                    if len(parent.moves) >= max_commands:
                        break
                    for move_id in range(6):
                        if stats["proposals"] >= max_proposals or perf_counter() - started >= time_limit_seconds:
                            break
                        if parent.moves and parent.moves[-1][0] == cube_id and parent.moves[-1][1] == (move_id ^ 1):
                            continue
                        destination = _probe(simulator, cube_id, move_id, stats)
                        if destination is None:
                            continue
                        next_positions = parent.positions.copy()
                        next_positions[cube_id] = destination
                        digest = _digest(next_positions)
                        if digest in visited:
                            stats["duplicate_states_skipped"] += 1
                            continue
                        visited.add(digest)
                        stats["unique_states_seen"] += 1
                        old_exact = bool(exact_parent[cube_id])
                        point = tuple(map(int, destination))
                        new_exact = point in target_sets[int(initial_types[cube_id])]
                        new_blocker = point in all_target_positions and not new_exact
                        old_blocker = bool(blockers_parent[cube_id])
                        new_matches = parent.matches + int(new_exact) - int(old_exact)
                        new_blockers = parent.blockers + int(new_blocker) - int(old_blocker)
                        assigned = parent.assigned_targets[cube_id]
                        old_distance = int(np.abs(parent.positions[cube_id] - assigned).sum())
                        new_distance = int(np.abs(destination - assigned).sum())
                        proxy_cost = parent.assignment_cost - old_distance + new_distance
                        child_moves = parent.moves + ((cube_id, move_id),)
                        child = BeamState(
                            positions=next_positions,
                            moves=child_moves,
                            matches=new_matches,
                            blockers=new_blockers,
                            assignment_cost=proxy_cost,
                            assigned_targets=parent.assigned_targets,
                            digest=digest,
                            parent_id=parent_index,
                        )
                        candidates.append(child)
                        consider_best(child)
            if not candidates:
                break
            beam = _choose_beam(candidates, beam_width, rng)
            stats["beam_layers"] += 1
        if beam:
            # Choose the most promising repaired state as the next destroy anchor.
            beam = [evaluate_assignment(state) for state in beam]
            beam.sort(key=lambda s: (s.matches, -s.assignment_cost, -s.blockers, -len(s.moves)), reverse=True)
            if (beam[0].matches, -beam[0].assignment_cost, -beam[0].blockers) > (
                anchor.matches, -anchor.assignment_cost, -anchor.blockers
            ):
                anchor = beam[0]
            for state in beam:
                consider_best(state)

    if best_matches == cube_count:
        stop_reason = "full_target_match"
    elif stats["proposals"] >= max_proposals:
        stop_reason = "proposal_limit"
    elif stats["restarts"] >= restart_limit:
        stop_reason = "restart_limit"
    elif perf_counter() - started >= time_limit_seconds:
        stop_reason = "time_limit"

    # Final loop erasure can shorten the sequence without changing its final state.
    best_moves_list, _, final_loops_removed = _loop_erase(initial_positions, list(best_moves))
    best_moves = tuple(best_moves_list)
    best_chromosome = _flat_chromosome(best_moves)
    if len(best_moves) > max_commands:
        raise RuntimeError("Final solution exceeds ESA's command limit.")
    best_fitness = _official_fitness(udp, best_moves, stats)
    official_positions = udp.final_cube_positions.copy()
    manual = ProgrammableCubes(initial_positions.copy())
    for step, (cube_id, move_id) in enumerate(best_moves):
        if manual.apply_single_update_step(cube_id, move_id, step=step) != 1:
            raise RuntimeError(f"Final command {step} was rejected during independent replay.")
    if not np.array_equal(manual.cube_position, official_positions):
        raise RuntimeError("Official UDP and independent replay produced different positions.")
    if not np.array_equal(official_positions, best_positions):
        raise RuntimeError("Loop-erased best positions differ from the saved best state.")
    final_matches, final_blockers, final_assignment_cost, _, final_exact, _ = _metrics(
        official_positions, initial_types, targets_by_type, target_index_by_type,
        target_sets, all_target_positions,
    )
    by_type: dict[str, dict[str, Any]] = {}
    for cube_type in range(type_count):
        current = {tuple(map(int, p)) for p in official_positions[initial_types == cube_type]}
        target = target_sets[cube_type]
        by_type[str(cube_type)] = {
            "target_cubes": len(target),
            "correct_positions": len(current & target),
            "incorrect_positions": len(target - current),
            "all_positions_match": current == target,
        }
    all_match = final_matches == cube_count and all(x["all_positions_match"] for x in by_type.values())
    if final_matches != int(final_exact.sum()):
        raise RuntimeError("Final exact match count disagrees with independent type-wise check.")
    elapsed = perf_counter() - started

    result = {
        "algorithm": "Global-assignment Beam Search with legal destroy-and-repair",
        "scenario": problem,
        "seed": seed,
        "configuration": {
            "cube_count": cube_count,
            "cube_type_count": type_count,
            "max_commands": max_commands,
            "initial_configuration_file": str(initial_path.resolve()),
            "target_configuration_file": str(target_path.resolve()),
        },
        "parameters": {
            "max_proposals": max_proposals,
            "time_limit_seconds": time_limit_seconds,
            "beam_width": beam_width,
            "beam_depth": beam_depth,
            "focus_cubes_per_parent": focus_cubes,
            "destroy_moves": destroy_moves,
            "restart_limit": restart_limit,
            "state_diversification": "BLAKE2 visited-state tabu plus parent diversity in each beam",
            "global_target_metric": "per-type minimum-cost Manhattan assignment via Hungarian algorithm",
            "movement_validation": "official ProgrammableCubes.apply_single_update_step only",
        },
        "initial": {
            "fitness": baseline_fitness,
            "correct_positions": initial_matches,
            "wrong_type_target_occupants": initial_blockers,
            "independent_nearest_manhattan_sum": initial_nearest_sum,
            "minimum_assignment_manhattan_cost": None,
        },
        "warm_start": {
            "result_json": str(start_result_path.resolve()),
            "commands_before_loop_erasure": start_command_count,
            "commands_after_loop_erasure": len(warm_moves),
            "repeated-state_loop_commands_removed": removed_loop_moves,
            "correct_positions": matches,
            "minimum_assignment_manhattan_cost": assignment_cost,
            "independent_nearest_manhattan_sum": _independent_nearest_sum(
                warm_positions, initial_types, targets_by_type
            ),
        },
        "best": {
            "fitness": best_fitness,
            "chromosome": best_chromosome.tolist(),
            "accepted_movements": len(best_moves),
            "final_positions": official_positions.tolist(),
            "correct_positions": final_matches,
            "incorrect_positions": cube_count - final_matches,
            "wrong_type_target_occupants": final_blockers,
            "minimum_assignment_manhattan_cost": final_assignment_cost,
            "all_positions_and_types_match_target": all_match,
            "matches_by_cube_type": by_type,
            "independent_replay_all_moves_accepted": True,
            "manual_and_official_positions_match": True,
            "final_loop_commands_removed": final_loops_removed,
        },
        "summary": {
            **stats,
            "assignment_time_seconds": assignment_seconds,
            "baseline_fitness_calls": 1,
            "final_verification_fitness_calls": 1,
            "stop_reason": stop_reason,
            "elapsed_seconds": elapsed,
            "final_fitness_verified_by_udp": True,
        },
    }
    path = run_dir / f"advanced_{problem.lower()}_seed_{seed}.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    percent = 100.0 * final_matches / cube_count
    print(
        f"{problem} seed={seed}: {final_matches}/{cube_count} ({percent:.2f}%), "
        f"fitness={best_fitness:.12f}, commands={len(best_moves)}, "
        f"proposals={stats['proposals']}, rejected={stats['rejected_proposals']}, "
        f"stop={stop_reason}, elapsed={elapsed:.2f}s"
    )
    print(f"Saved: {path}")
    return path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    start_result = args.start_result
    if not start_result.is_absolute():
        start_result = PROJECT_DIR / start_result
    if not start_result.is_file():
        raise FileNotFoundError(f"Warm-start JSON not found: {start_result}")
    output_root = args.output_root
    if not output_root.is_absolute():
        output_root = PROJECT_DIR / output_root
    run_dir = _new_run_dir(output_root.resolve(), args.problem)
    previous = Path.cwd()
    try:
        os.chdir(ESA_CHALLENGE_DIR)
        print(f"Advanced-search results: {run_dir}")
        for seed in args.seeds:
            _run_one(
                problem=args.problem,
                seed=seed,
                start_result_path=start_result,
                run_dir=run_dir,
                max_proposals=args.max_proposals,
                time_limit_seconds=args.time_limit_seconds,
                beam_width=args.beam_width,
                beam_depth=args.beam_depth,
                focus_cubes=args.focus_cubes,
                destroy_moves=args.destroy_moves,
                restart_limit=args.restart_limit,
            )
    finally:
        os.chdir(previous)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
