"""Target-directed legal-move search for ESA SpOC-3 cube scenarios.

The earlier Random Search, Hill Climbing, and CEM scripts are kept intact.
This scenario-general search uses exact same-type target occupancy as its
primary objective, with nearest same-type target distance as a guide between
exact placements. All committed moves are accepted by the official simulator.
"""

from __future__ import annotations

import argparse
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
ESA_CHALLENGE_DIR = PROJECT_DIR / "SpOC3-main" / "Challenge 3 Programmable Cubes"
PROBLEMS = ("ISS", "JWST", "Enterprise")
DEFAULT_CANDIDATE_CUBES = {"ISS": 24, "JWST": 12, "Enterprise": 8}

if not ESA_CHALLENGE_DIR.is_dir():
    raise FileNotFoundError(f"Could not find the ESA challenge directory: {ESA_CHALLENGE_DIR}")

sys.path.insert(0, str(ESA_CHALLENGE_DIR))
from programmable_cubes_UDP import (  # noqa: E402
    ProgrammableCubes,
    programmable_cubes_UDP,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search for legal cube moves that match an ESA target configuration."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--problem", choices=PROBLEMS, help="Run one scenario.")
    group.add_argument("--all-problems", action="store_true", help="Run ISS, JWST, and Enterprise.")
    parser.add_argument("--seed", type=int, default=52123, help="Random seed (default: 52123).")
    parser.add_argument(
        "--max-proposals",
        type=int,
        default=100_000,
        help="Maximum new movement proposals for each scenario (default: 100000).",
    )
    parser.add_argument(
        "--candidate-cubes",
        type=int,
        default=None,
        help="Misplaced/near-target cubes sampled per search step; scenario default if omitted.",
    )
    parser.add_argument(
        "--stagnation-limit",
        type=int,
        default=40,
        help="Search steps without a new global best before perturbing the best state.",
    )
    parser.add_argument(
        "--perturb-moves",
        type=int,
        default=6,
        help="Legal random moves used to leave a stalled state (default: 6).",
    )
    parser.add_argument(
        "--wrong-target-priority-weight",
        type=int,
        default=0,
        help="Extra priority for vacating a wrong-type target cell (default: 0).",
    )
    parser.add_argument(
        "--start-run-dir",
        type=Path,
        default=None,
        help="Continue from same-seed, verified result JSONs in this prior run folder.",
    )
    parser.add_argument(
        "--start-result",
        type=Path,
        default=None,
        help="Continue one scenario from a specific verified result JSON.",
    )
    parser.add_argument(
        "--time-limit-seconds",
        type=float,
        default=180.0,
        help="Wall-clock cap per scenario (default: 180 seconds).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_DIR / "results" / "target_guided_runs",
        help="Parent folder for a new, timestamped result directory.",
    )
    args = parser.parse_args(argv)
    if args.problem is None and not args.all_problems:
        args.problem = "ISS"
    if args.max_proposals < 1:
        parser.error("--max-proposals must be at least 1")
    if args.candidate_cubes is not None and args.candidate_cubes < 1:
        parser.error("--candidate-cubes must be at least 1")
    if args.stagnation_limit < 1:
        parser.error("--stagnation-limit must be at least 1")
    if args.perturb_moves < 0:
        parser.error("--perturb-moves cannot be negative")
    if args.wrong_target_priority_weight < 0:
        parser.error("--wrong-target-priority-weight cannot be negative")
    if args.start_run_dir is not None and args.start_result is not None:
        parser.error("Use either --start-run-dir or --start-result, not both")
    if args.start_result is not None and args.all_problems:
        parser.error("--start-result can be used only with one --problem")
    if args.time_limit_seconds <= 0:
        parser.error("--time-limit-seconds must be positive")
    return args


def _new_run_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    base = f"target_guided_{stamp}"
    suffix = 0
    while True:
        folder = root / (base if suffix == 0 else f"{base}_{suffix}")
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            suffix += 1


def _target_distance(point: np.ndarray, target_positions: np.ndarray) -> int:
    """Manhattan distance to the closest target cell of this cube's type."""
    return int(np.min(np.abs(target_positions - point).sum(axis=1)))


def _all_distances(
    positions: np.ndarray,
    cube_types: np.ndarray,
    targets_by_type: list[np.ndarray],
) -> np.ndarray:
    return np.asarray(
        [
            _target_distance(positions[index], targets_by_type[int(cube_types[index])])
            for index in range(len(positions))
        ],
        dtype=np.int32,
    )


def _exact_flags(
    positions: np.ndarray,
    cube_types: np.ndarray,
    target_sets: list[set[tuple[int, int, int]]],
) -> np.ndarray:
    return np.asarray(
        [
            tuple(map(int, positions[index])) in target_sets[int(cube_types[index])]
            for index in range(len(positions))
        ],
        dtype=bool,
    )


def _wrong_target_flags(
    positions: np.ndarray,
    cube_types: np.ndarray,
    all_target_positions: set[tuple[int, int, int]],
    target_sets: list[set[tuple[int, int, int]]],
) -> np.ndarray:
    """Mark a cube occupying a target cell reserved for a different type."""
    flags = []
    for index, point in enumerate(positions):
        key = tuple(map(int, point))
        flags.append(
            key in all_target_positions
            and key not in target_sets[int(cube_types[index])]
        )
    return np.asarray(flags, dtype=bool)


def _target_counts(
    positions: np.ndarray,
    initial_types: np.ndarray,
    targets: np.ndarray,
    target_types: np.ndarray,
    num_types: int,
) -> dict[str, Any]:
    """Count occupied target positions by type, matching ESA's interchangeability rule."""
    per_type: dict[str, dict[str, int]] = {}
    total_matches = 0
    for cube_type in range(num_types):
        current = {
            tuple(map(int, point))
            for point in positions[initial_types == cube_type]
        }
        wanted = {
            tuple(map(int, point))
            for point in targets[target_types == cube_type]
        }
        matched = len(current & wanted)
        total_matches += matched
        per_type[str(cube_type)] = {
            "target_cubes": len(wanted),
            "cubes_of_type": len(current),
            "correct_positions": matched,
            "incorrect_positions": len(wanted) - matched,
            "all_positions_match": current == wanted,
        }
    target_sets = [
        {tuple(map(int, point)) for point in targets[target_types == typ]}
        for typ in range(num_types)
    ]
    blockers = _wrong_target_flags(
        positions,
        initial_types,
        {tuple(map(int, point)) for point in targets},
        target_sets,
    )
    return {
        "correct_positions": total_matches,
        "incorrect_positions": len(positions) - total_matches,
        "wrong_type_target_occupants": int(blockers.sum()),
        "all_positions_and_types_match": total_matches == len(positions)
        and all(item["all_positions_match"] for item in per_type.values()),
        "by_cube_type": per_type,
    }


def _flat_chromosome(pairs: list[tuple[int, int]]) -> np.ndarray:
    flat = [value for pair in pairs for value in pair]
    return np.asarray(flat + [-1], dtype=int)


def _probe_move(
    simulator: ProgrammableCubes,
    cube_id: int,
    move_id: int,
    stats: dict[str, int],
) -> np.ndarray | None:
    """Try one official move, record its destination, and undo it officially.

    ESA documents the moveset as reversible. The inverse command (same axis,
    opposite direction) is applied immediately so every probe leaves the live
    simulator at the exact state where the probe started.
    """
    old_position = simulator.cube_position[cube_id].copy()
    stats["movement_api_calls"] += 1
    stats["candidate_proposals"] += 1
    accepted = simulator.apply_single_update_step(cube_id, move_id)
    if accepted == 0:
        stats["rejected_proposals"] += 1
        return None
    if accepted != 1:
        raise RuntimeError(f"Unexpected ESA move result: {accepted!r}")

    destination = simulator.cube_position[cube_id].copy()
    stats["legal_move_probes"] += 1
    stats["movement_api_calls"] += 1
    stats["probe_inverse_calls"] += 1
    restored = simulator.apply_single_update_step(cube_id, move_id ^ 1)
    if restored != 1 or not np.array_equal(simulator.cube_position[cube_id], old_position):
        # Restore by using the official reset API rather than allowing a probe
        # to corrupt the state used by subsequent search decisions.
        recovered_positions = simulator.cube_position.copy()
        recovered_positions[cube_id] = old_position
        simulator.reset(recovered_positions)
        raise RuntimeError(
            f"ESA inverse move failed to restore cube {cube_id}, move {move_id}."
        )
    return destination


def _best_key(
    matches: int,
    wrong_target_occupants: int,
    distance_sum: int,
    command_count: int,
    blocker_priority_weight: int,
) -> tuple[int, int, int, int]:
    """Prioritize exact matches; optionally prioritize blockers before proximity."""
    return (
        matches,
        -blocker_priority_weight * wrong_target_occupants,
        -distance_sum,
        -command_count,
    )


def run_target_search(
    problem: str,
    seed: int,
    max_proposals: int,
    candidate_cubes_per_step: int,
    stagnation_limit: int,
    perturb_moves: int,
    wrong_target_priority_weight: int,
    time_limit_seconds: float,
    run_dir: Path,
    start_result_path: Path | None = None,
) -> Path:
    started = perf_counter()
    udp = programmable_cubes_UDP(problem)
    setup = udp.setup
    cube_count = int(setup["num_cubes"])
    num_types = int(setup["num_cube_types"])
    max_commands = int(setup["max_cmds"])
    data_dir = Path(setup["path"])
    initial_path = data_dir / "Initial_Config.npy"
    target_path = data_dir / "Target_Config.npy"
    initial_positions = np.load(initial_path)
    target_positions = np.load(target_path)
    initial_types = np.load(data_dir / "Initial_Cube_Types.npy")
    target_types = np.load(data_dir / "Target_Cube_Types.npy")

    if initial_positions.shape != (cube_count, 3) or target_positions.shape != (cube_count, 3):
        raise RuntimeError(f"{problem}: configuration dimensions disagree with its JSON setup.")
    if initial_types.shape != (cube_count,) or target_types.shape != (cube_count,):
        raise RuntimeError(f"{problem}: cube type data has an unexpected shape.")
    if not np.array_equal(np.bincount(initial_types), np.bincount(target_types)):
        raise RuntimeError(f"{problem}: initial and target cube type counts differ.")

    targets_by_type = [target_positions[target_types == typ] for typ in range(num_types)]
    target_sets = [
        {tuple(map(int, point)) for point in targets_by_type[typ]}
        for typ in range(num_types)
    ]
    all_target_positions = {tuple(map(int, point)) for point in target_positions}
    rng = np.random.default_rng(seed)
    simulator = ProgrammableCubes(initial_positions.copy())
    initial_distances = _all_distances(initial_positions, initial_types, targets_by_type)
    initial_exact = _exact_flags(initial_positions, initial_types, target_sets)
    initial_wrong_target = _wrong_target_flags(
        initial_positions, initial_types, all_target_positions, target_sets
    )
    initial_matches = int(initial_exact.sum())
    initial_wrong_target_occupants = int(initial_wrong_target.sum())
    initial_distance_sum = int(initial_distances.sum())

    current_pairs: list[tuple[int, int]] = []
    if start_result_path is not None:
        start_result = json.loads(start_result_path.read_text(encoding="utf-8"))
        if start_result.get("scenario", "").lower() != problem.lower():
            raise ValueError(f"Warm-start result does not belong to {problem}.")
        start_best = start_result.get("best", {})
        if "chromosome" not in start_best or "final_positions" not in start_best:
            raise ValueError("Warm-start result is missing its chromosome or final positions.")
        start_chromosome = np.asarray(start_best["chromosome"], dtype=np.int64)
        start_markers = np.flatnonzero(start_chromosome == -1)
        if len(start_markers) == 0 or int(start_markers[0]) % 2 != 0:
            raise ValueError("Warm-start chromosome has an invalid ESA terminator.")
        start_move_count = int(start_markers[0] // 2)
        if start_move_count > max_commands:
            raise ValueError("Warm-start chromosome exceeds ESA's command limit.")
        for index in range(start_move_count):
            cube_id = int(start_chromosome[2 * index])
            move_id = int(start_chromosome[2 * index + 1])
            accepted = simulator.apply_single_update_step(cube_id, move_id, step=index)
            if accepted != 1:
                raise RuntimeError(f"Warm-start command {index} is illegal for {problem}.")
            current_pairs.append((cube_id, move_id))
        if not np.array_equal(
            simulator.cube_position, np.asarray(start_best["final_positions"], dtype=np.int64)
        ):
            raise RuntimeError("Warm-start replay did not match its saved final positions.")

    distances = _all_distances(simulator.cube_position, initial_types, targets_by_type)
    exact = _exact_flags(simulator.cube_position, initial_types, target_sets)
    wrong_target = _wrong_target_flags(
        simulator.cube_position, initial_types, all_target_positions, target_sets
    )
    matches = int(exact.sum())
    wrong_target_occupants = int(wrong_target.sum())
    distance_sum = int(distances.sum())
    warm_start_command_count = len(current_pairs)
    search_start_matches = matches
    search_start_wrong_target_occupants = wrong_target_occupants
    search_start_distance_sum = distance_sum

    # Keep the original ISS/JWST/Enterprise state as a valid fallback; a warm
    # start replaces it only if its target score is better.
    best_pairs: list[tuple[int, int]] = []
    best_positions = initial_positions.copy()
    best_distances = initial_distances.copy()
    best_matches = initial_matches
    best_wrong_target_occupants = initial_wrong_target_occupants
    best_distance_sum = initial_distance_sum
    best_key = _best_key(
        initial_matches,
        initial_wrong_target_occupants,
        initial_distance_sum,
        0,
        wrong_target_priority_weight,
    )
    current_key = _best_key(
        matches,
        wrong_target_occupants,
        distance_sum,
        len(current_pairs),
        wrong_target_priority_weight,
    )
    if current_key > best_key:
        best_key = current_key
        best_pairs = current_pairs.copy()
        best_positions = simulator.cube_position.copy()
        best_distances = distances.copy()
        best_matches = matches
        best_wrong_target_occupants = wrong_target_occupants
        best_distance_sum = distance_sum

    baseline = float(udp.fitness(_flat_chromosome([]))[0])
    statistics = {
        "candidate_proposals": 0,
        "legal_move_probes": 0,
        "rejected_proposals": 0,
        "probe_inverse_calls": 0,
        "movement_api_calls": 0,
        "committed_moves": 0,
        "restarts_from_best": 0,
        "random_perturb_moves": 0,
        "best_improvements": 0,
    }

    print(
        f"{problem}: cubes={cube_count}, types={num_types}, max_cmds={max_commands}, "
        f"search-start exact={matches}/{cube_count}, wrong-type target occupants="
        f"{wrong_target_occupants}, fitness={baseline:.12f}"
    )
    print(
        f"Search settings: seed={seed}, max_proposals={max_proposals}, "
        f"candidate_cubes/step={candidate_cubes_per_step}, "
        f"stagnation_limit={stagnation_limit}, time_limit={time_limit_seconds}s"
    )

    stagnation = 0
    stop_reason = "proposal_limit"
    while statistics["candidate_proposals"] < max_proposals:
        elapsed = perf_counter() - started
        if elapsed >= time_limit_seconds:
            stop_reason = "time_limit"
            break
        if len(current_pairs) >= max_commands:
            stop_reason = "official_command_limit"
            break
        if best_matches == cube_count:
            stop_reason = "full_target_match"
            break

        # Sample cubes with a bias toward nearby same-type target cells. A small
        # weight remains for already-correct cubes, which may need to move during
        # a deliberate random perturbation/restart.
        weights = 1.0 / (1.0 + distances.astype(float))
        # A wrong-type cube on a target cell can block its intended occupant.
        weights[wrong_target] *= 1.0 + (wrong_target_priority_weight / 3.0)
        weights[exact] *= 0.04 if stagnation < stagnation_limit // 2 else 0.20
        weights /= weights.sum()
        sample_count = min(candidate_cubes_per_step, cube_count)
        sampled_cubes = rng.choice(
            cube_count, size=sample_count, replace=False, p=weights
        )

        actions: list[dict[str, Any]] = []
        for cube_id_value in sampled_cubes:
            cube_id = int(cube_id_value)
            old_distance = int(distances[cube_id])
            old_exact = bool(exact[cube_id])
            old_wrong_target = bool(wrong_target[cube_id])
            for move_id in range(6):
                if statistics["candidate_proposals"] >= max_proposals:
                    break
                if len(current_pairs) >= max_commands:
                    break
                destination = _probe_move(simulator, cube_id, move_id, statistics)
                if destination is None:
                    continue
                new_distance = _target_distance(
                    destination, targets_by_type[int(initial_types[cube_id])]
                )
                new_exact = tuple(map(int, destination)) in target_sets[int(initial_types[cube_id])]
                new_wrong_target = (
                    tuple(map(int, destination)) in all_target_positions and not new_exact
                )
                # Exact matches remain primary. The smaller blocker term can
                # select a move that frees a target cell, even if its distance
                # heuristic is temporarily worse.
                score = (
                    10 * (int(new_exact) - int(old_exact))
                    + wrong_target_priority_weight
                    * (int(old_wrong_target) - int(new_wrong_target))
                    + old_distance
                    - new_distance
                )
                actions.append(
                    {
                        "cube_id": cube_id,
                        "move_id": move_id,
                        "score": int(score),
                        "new_wrong_target": bool(new_wrong_target),
                    }
                )
            if statistics["candidate_proposals"] >= max_proposals:
                break

        chosen: dict[str, Any] | None = None
        if actions:
            best_action_score = max(int(action["score"]) for action in actions)
            if best_action_score > 0:
                top_actions = [
                    action for action in actions if int(action["score"]) == best_action_score
                ]
                chosen = top_actions[int(rng.integers(len(top_actions)))]

        if chosen is not None:
            cube_id = int(chosen["cube_id"])
            move_id = int(chosen["move_id"])
            old_position = simulator.cube_position[cube_id].copy()
            old_exact = bool(exact[cube_id])
            old_wrong_target = bool(wrong_target[cube_id])
            old_distance = int(distances[cube_id])
            statistics["movement_api_calls"] += 1
            committed = simulator.apply_single_update_step(cube_id, move_id)
            if committed != 1:
                raise RuntimeError(
                    f"A previously legal probe became illegal at {problem} cube {cube_id}."
                )
            new_position = simulator.cube_position[cube_id].copy()
            new_distance = _target_distance(
                new_position, targets_by_type[int(initial_types[cube_id])]
            )
            new_exact = tuple(map(int, new_position)) in target_sets[int(initial_types[cube_id])]
            new_wrong_target = (
                tuple(map(int, new_position)) in all_target_positions and not new_exact
            )
            distances[cube_id] = new_distance
            exact[cube_id] = new_exact
            wrong_target[cube_id] = new_wrong_target
            matches += int(new_exact) - int(old_exact)
            wrong_target_occupants += int(new_wrong_target) - int(old_wrong_target)
            distance_sum += old_distance - new_distance
            current_pairs.append((cube_id, move_id))
            statistics["committed_moves"] += 1

            current_key = _best_key(
                matches,
                wrong_target_occupants,
                distance_sum,
                len(current_pairs),
                wrong_target_priority_weight,
            )
            if current_key > best_key:
                best_key = current_key
                best_matches = matches
                best_wrong_target_occupants = wrong_target_occupants
                best_distance_sum = distance_sum
                best_pairs = current_pairs.copy()
                best_positions = simulator.cube_position.copy()
                best_distances = distances.copy()
                statistics["best_improvements"] += 1
                stagnation = 0
                print(
                    f"{problem}: best exact={best_matches}/{cube_count}, "
                    f"wrong_target_occupants={best_wrong_target_occupants}, "
                    f"distance_sum={best_distance_sum}, "
                    f"commands={len(best_pairs)}, proposals="
                    f"{statistics['candidate_proposals']}"
                )
            else:
                stagnation += 1
        else:
            stagnation += 1

        if stagnation >= stagnation_limit and statistics["candidate_proposals"] < max_proposals:
            # Restart from the best known legal state, then add a few legal
            # random moves. This crosses barriers without losing the saved best.
            simulator.reset(best_positions.copy())
            current_pairs = best_pairs.copy()
            distances = best_distances.copy()
            exact = _exact_flags(best_positions, initial_types, target_sets)
            wrong_target = _wrong_target_flags(
                best_positions, initial_types, all_target_positions, target_sets
            )
            matches = best_matches
            wrong_target_occupants = best_wrong_target_occupants
            distance_sum = best_distance_sum
            statistics["restarts_from_best"] += 1
            stagnation = 0

            accepted_perturbations = 0
            attempts_left = max(perturb_moves * 100, perturb_moves)
            while (
                accepted_perturbations < perturb_moves
                and attempts_left > 0
                and statistics["candidate_proposals"] < max_proposals
                and len(current_pairs) < max_commands
                and perf_counter() - started < time_limit_seconds
            ):
                attempts_left -= 1
                cube_id = int(rng.integers(cube_count))
                move_id = int(rng.integers(6))
                statistics["candidate_proposals"] += 1
                statistics["movement_api_calls"] += 1
                accepted = simulator.apply_single_update_step(cube_id, move_id)
                if accepted == 0:
                    statistics["rejected_proposals"] += 1
                    continue
                if accepted != 1:
                    raise RuntimeError(f"Unexpected ESA move result: {accepted!r}")

                accepted_perturbations += 1
                statistics["random_perturb_moves"] += 1
                statistics["committed_moves"] += 1
                current_pairs.append((cube_id, move_id))
                distance = _target_distance(
                    simulator.cube_position[cube_id],
                    targets_by_type[int(initial_types[cube_id])],
                )
                is_exact = tuple(map(int, simulator.cube_position[cube_id])) in target_sets[
                    int(initial_types[cube_id])
                ]
                is_wrong_target = (
                    tuple(map(int, simulator.cube_position[cube_id])) in all_target_positions
                    and not is_exact
                )
                distances[cube_id] = distance
                exact[cube_id] = is_exact
                wrong_target[cube_id] = is_wrong_target
                matches = int(exact.sum())
                wrong_target_occupants = int(wrong_target.sum())
                distance_sum = int(distances.sum())

                current_key = _best_key(
                    matches,
                    wrong_target_occupants,
                    distance_sum,
                    len(current_pairs),
                    wrong_target_priority_weight,
                )
                if current_key > best_key:
                    best_key = current_key
                    best_matches = matches
                    best_wrong_target_occupants = wrong_target_occupants
                    best_distance_sum = distance_sum
                    best_pairs = current_pairs.copy()
                    best_positions = simulator.cube_position.copy()
                    best_distances = distances.copy()
                    statistics["best_improvements"] += 1
                    print(
                        f"{problem}: perturbation best exact={best_matches}/{cube_count}, "
                        f"wrong_target_occupants={best_wrong_target_occupants}, "
                        f"commands={len(best_pairs)}"
                    )

    # Evaluate the saved best with ESA's official fitness, then independently
    # replay every command from the original scenario to verify legality.
    best_chromosome = _flat_chromosome(best_pairs)
    if len(best_pairs) > max_commands:
        raise RuntimeError("Saved chromosome exceeds ESA's official command limit.")
    fitness = float(udp.fitness(best_chromosome)[0])
    official_positions = udp.final_cube_positions.copy()
    if not np.array_equal(official_positions, best_positions):
        raise RuntimeError("Official fitness replay disagrees with the saved best state.")

    replay_simulator = ProgrammableCubes(initial_positions.copy())
    for step, (cube_id, move_id) in enumerate(best_pairs):
        accepted = replay_simulator.apply_single_update_step(cube_id, move_id, step=step)
        if accepted != 1:
            raise RuntimeError(
                f"Saved command {step} is illegal during independent replay for {problem}."
            )
    manual_positions = replay_simulator.cube_position.copy()
    if not np.array_equal(manual_positions, official_positions):
        raise RuntimeError("Manual replay disagrees with the official UDP final positions.")

    final_counts = _target_counts(
        manual_positions, initial_types, target_positions, target_types, num_types
    )
    initial_counts = _target_counts(
        initial_positions, initial_types, target_positions, target_types, num_types
    )
    if final_counts["correct_positions"] != best_matches:
        raise RuntimeError("Incremental target score disagrees with final exact position check.")
    if final_counts["wrong_type_target_occupants"] != best_wrong_target_occupants:
        raise RuntimeError("Incremental target-blocker count disagrees with final configuration.")
    elapsed_seconds = perf_counter() - started
    result = {
        "algorithm": "Target-directed legal-move search with perturbation restarts",
        "scenario": problem,
        "seed": seed,
        "configuration": {
            "cube_count": cube_count,
            "cube_type_count": num_types,
            "max_commands": max_commands,
            "initial_configuration_file": str(initial_path.resolve()),
            "target_configuration_file": str(target_path.resolve()),
            "initial_configuration_sha256": hashlib.sha256(initial_path.read_bytes()).hexdigest(),
            "target_configuration_sha256": hashlib.sha256(target_path.read_bytes()).hexdigest(),
            "initial_cube_type_counts": {
                str(int(typ)): int(count)
                for typ, count in zip(*np.unique(initial_types, return_counts=True))
            },
            "target_cube_type_counts": {
                str(int(typ)): int(count)
                for typ, count in zip(*np.unique(target_types, return_counts=True))
            },
        },
        "parameters": {
            "max_candidate_proposals": max_proposals,
            "candidate_cubes_per_step": candidate_cubes_per_step,
            "stagnation_limit": stagnation_limit,
            "random_perturb_moves": perturb_moves,
            "time_limit_seconds": time_limit_seconds,
            "target_match_priority_weight": 10,
            "primary_objective": "maximize exact positions occupied by a cube of the target type",
            "secondary_heuristic": "minimize summed Manhattan distance to nearest same-type target",
            "additional_heuristic": "clear target cells currently occupied by a different cube type",
            "wrong_target_occupant_priority_weight": wrong_target_priority_weight,
            "movement_validation": "only committed moves with official return value 1",
        },
        "initial": {
            "fitness": baseline,
            **initial_counts,
        },
        "search_start": {
            "warm_start_result": str(start_result_path) if start_result_path else None,
            "accepted_commands_from_warm_start": warm_start_command_count,
            "correct_positions": search_start_matches,
            "wrong_type_target_occupants": search_start_wrong_target_occupants,
            "nearest_target_distance_sum": search_start_distance_sum,
        },
        "best": {
            "fitness": fitness,
            "chromosome": best_chromosome.tolist(),
            "accepted_movements": len(best_pairs),
            "final_positions": manual_positions.tolist(),
            "correct_positions": final_counts["correct_positions"],
            "incorrect_positions": final_counts["incorrect_positions"],
            "all_positions_and_types_match_target": final_counts[
                "all_positions_and_types_match"
            ],
            "matches_by_cube_type": final_counts["by_cube_type"],
            "independent_replay_all_moves_accepted": True,
            "manual_and_official_positions_match": True,
        },
        "summary": {
            **statistics,
            "fitness_evaluations": 2,
            "baseline_fitness_calls": 1,
            "final_solution_verification_calls": 1,
            "stop_reason": stop_reason,
            "elapsed_seconds": elapsed_seconds,
            "candidate_proposal_budget_used": statistics["candidate_proposals"],
            "proposal_limit": max_proposals,
            "official_command_limit": max_commands,
            "replay_verified": True,
        },
    }
    result_path = run_dir / f"{problem.lower()}_seed_{seed}.json"
    with result_path.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")

    print(
        f"{problem} finished: {final_counts['correct_positions']}/{cube_count} correct, "
        f"fitness={fitness:.12f}, commands={len(best_pairs)}, "
        f"stop={stop_reason}, elapsed={elapsed_seconds:.2f}s"
    )
    print(f"Saved: {result_path}")
    return result_path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_root = args.output_root
    if not output_root.is_absolute():
        output_root = PROJECT_DIR / output_root
    start_run_dir = args.start_run_dir
    if start_run_dir is not None and not start_run_dir.is_absolute():
        start_run_dir = PROJECT_DIR / start_run_dir
    start_result_path = args.start_result
    if start_result_path is not None and not start_result_path.is_absolute():
        start_result_path = PROJECT_DIR / start_result_path
    scenarios = PROBLEMS if args.all_problems else (args.problem,)
    if start_result_path is not None and not start_result_path.is_file():
        raise FileNotFoundError(f"Warm-start result does not exist: {start_result_path}")
    if start_run_dir is not None:
        missing = [
            str(start_run_dir / f"{problem.lower()}_seed_{args.seed}.json")
            for problem in scenarios
            if not (start_run_dir / f"{problem.lower()}_seed_{args.seed}.json").is_file()
        ]
        if missing:
            raise FileNotFoundError("Missing warm-start result(s): " + ", ".join(missing))
    run_dir = _new_run_dir(output_root.resolve())

    previous_directory = Path.cwd()
    try:
        os.chdir(ESA_CHALLENGE_DIR)
        print(f"Target-search results: {run_dir}")
        for problem in scenarios:
            candidate_count = args.candidate_cubes or DEFAULT_CANDIDATE_CUBES[problem]
            run_target_search(
                problem=problem,
                seed=args.seed,
                max_proposals=args.max_proposals,
                candidate_cubes_per_step=candidate_count,
                stagnation_limit=args.stagnation_limit,
                perturb_moves=args.perturb_moves,
                wrong_target_priority_weight=args.wrong_target_priority_weight,
                time_limit_seconds=args.time_limit_seconds,
                run_dir=run_dir,
                start_result_path=(
                    start_result_path
                    if start_result_path is not None
                    else
                    start_run_dir / f"{problem.lower()}_seed_{args.seed}.json"
                    if start_run_dir is not None
                    else None
                ),
            )
    finally:
        os.chdir(previous_directory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
