"""First-improvement Hill Climbing for ESA SpOC 3, ISS.

This file uses the official ESA simulator without changing ESA's source files.
Candidate chromosomes contain only movements accepted by the simulator and
end with ESA's ``-1`` chromosome terminator.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent
ESA_CHALLENGE_DIR = PROJECT_DIR / "SpOC3-main" / "Challenge 3 Programmable Cubes"

if not ESA_CHALLENGE_DIR.is_dir():
    raise FileNotFoundError(f"Could not find the ESA challenge folder: {ESA_CHALLENGE_DIR}")

# ESA's UDP imports CubeMoveset from its own folder.
sys.path.insert(0, str(ESA_CHALLENGE_DIR))
from programmable_cubes_UDP import (  # noqa: E402
    ProgrammableCubes,
    programmable_cubes_UDP,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read Hill Climbing settings from the command line."""
    parser = argparse.ArgumentParser(
        description="Run first-improvement Hill Climbing with legal moves on ISS."
    )
    parser.add_argument("--restarts", type=int, default=5,
                        help="Number of fresh random legal starting candidates (default: 5).")
    parser.add_argument("--max-neighbor-trials", type=int, default=50,
                        help="Maximum neighbor proposals per current solution (default: 50).")
    parser.add_argument("--max-moves", type=int, default=100,
                        help="Maximum accepted moves in each starting candidate (default: 100).")
    parser.add_argument("--max-proposals-per-restart", type=int, default=10000,
                        help="Limit random movement proposals for each restart (default: 10000).")
    parser.add_argument("--max-iterations-per-restart", type=int, default=100,
                        help="Safety limit on accepted Hill Climbing steps per restart (default: 100).")
    parser.add_argument("--seed", type=int, default=52123,
                        help="Seed for reproducible random choices (default: 52123).")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "results",
                        help="Folder for a new JSON result file (default: project/results).")
    args = parser.parse_args(argv)

    if args.restarts < 1:
        parser.error("--restarts must be at least 1")
    if args.max_neighbor_trials < 1:
        parser.error("--max-neighbor-trials must be at least 1")
    if args.max_moves < 0:
        parser.error("--max-moves cannot be negative")
    if args.max_proposals_per_restart < 1:
        parser.error("--max-proposals-per-restart must be at least 1")
    if args.max_iterations_per_restart < 1:
        parser.error("--max-iterations-per-restart must be at least 1")
    return args


def _chromosome(pairs: list[tuple[int, int]]) -> np.ndarray:
    """Flatten (cube_id, move) pairs and append ESA's -1 terminator."""
    flattened = [value for pair in pairs for value in pair]
    return np.asarray(flattened + [-1], dtype=int)


def _replay_prefix(
    simulator: ProgrammableCubes,
    pairs: list[tuple[int, int]],
    end: int,
) -> None:
    """Replay a known-legal prefix; fail loudly if it is no longer legal."""
    for index, (cube_id, move) in enumerate(pairs[:end]):
        accepted = simulator.apply_single_update_step(cube_id, move, step=index)
        if accepted != 1:
            raise RuntimeError(
                f"Stored legal prefix movement {index} was rejected during replay."
            )


def _generate_legal_start(
    initial_positions: np.ndarray,
    cube_count: int,
    wanted_moves: int,
    max_proposals: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Build a Random Search style start, keeping only ESA-accepted moves."""
    simulator = ProgrammableCubes(initial_positions.copy())
    pairs: list[tuple[int, int]] = []
    proposals = 0
    rejected = 0

    while len(pairs) < wanted_moves and proposals < max_proposals:
        cube_id = int(rng.integers(cube_count))
        move = int(rng.integers(6))
        proposals += 1
        accepted = simulator.apply_single_update_step(cube_id, move)
        if accepted == 1:
            pairs.append((cube_id, move))
        elif accepted == 0:
            rejected += 1
        else:
            raise RuntimeError(
                "ESA apply_single_update_step returned an unexpected value: "
                f"{accepted!r}"
            )

    accepted_moves = len(pairs)
    if proposals != accepted_moves + rejected:
        raise RuntimeError("Starting-candidate proposal counts do not add up.")
    return {
        "pairs": pairs,
        "simulator": simulator,
        "proposals": proposals,
        "accepted_movements": accepted_moves,
        "rejected_proposals": rejected,
        "completed": accepted_moves == wanted_moves,
    }


def _make_neighbor(
    current_pairs: list[tuple[int, int]],
    initial_positions: np.ndarray,
    cube_count: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Change one gene and legally replay its suffix from the changed state.

    The selected prefix is replayed from the original ISS state. One different
    random cube/move pair is tried at that location. If ESA accepts it, the old
    suffix is replayed in order and only suffix commands ESA accepts are kept.
    """
    if not current_pairs:
        return {
            "pairs": None,
            "simulator": None,
            "movement_proposals": 0,
            "accepted_movements": 0,
            "rejected_proposals": 0,
            "position": None,
        }

    position = int(rng.integers(len(current_pairs)))
    simulator = ProgrammableCubes(initial_positions.copy())
    _replay_prefix(simulator, current_pairs, position)

    old_pair = current_pairs[position]
    cube_id = int(rng.integers(cube_count))
    move = int(rng.integers(6))
    while (cube_id, move) == old_pair:
        cube_id = int(rng.integers(cube_count))
        move = int(rng.integers(6))

    movement_proposals = 1
    rejected = 0
    accepted = simulator.apply_single_update_step(cube_id, move, step=position)
    if accepted == 0:
        return {
            "pairs": None,
            "simulator": None,
            "movement_proposals": movement_proposals,
            "accepted_movements": 0,
            "rejected_proposals": 1,
            "position": position,
        }
    if accepted != 1:
        raise RuntimeError(
            "ESA apply_single_update_step returned an unexpected value: "
            f"{accepted!r}"
        )

    neighbor_pairs = current_pairs[:position] + [(cube_id, move)]
    accepted_movements = 1

    # The changed move can make later old commands illegal. Recheck them in
    # order, keeping only the commands accepted in this new simulator state.
    for suffix_index, (suffix_cube, suffix_move) in enumerate(
        current_pairs[position + 1 :], start=position + 1
    ):
        movement_proposals += 1
        suffix_accepted = simulator.apply_single_update_step(
            suffix_cube, suffix_move, step=suffix_index
        )
        if suffix_accepted == 1:
            neighbor_pairs.append((suffix_cube, suffix_move))
            accepted_movements += 1
        elif suffix_accepted == 0:
            rejected += 1
        else:
            raise RuntimeError(
                "ESA apply_single_update_step returned an unexpected value: "
                f"{suffix_accepted!r}"
            )

    if movement_proposals != accepted_movements + rejected:
        raise RuntimeError("Neighbor movement proposal counts do not add up.")
    return {
        "pairs": neighbor_pairs,
        "simulator": simulator,
        "movement_proposals": movement_proposals,
        "accepted_movements": accepted_movements,
        "rejected_proposals": rejected,
        "position": position,
    }


def _unique_result_path(results_dir: Path, seed: int) -> Path:
    """Find a new result name without replacing an earlier experiment."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    base = f"hill_climbing_ISS_seed_{seed}_{timestamp}"
    path = results_dir / f"{base}.json"
    suffix = 1
    while path.exists():
        path = results_dir / f"{base}_{suffix}.json"
        suffix += 1
    return path


def run_hill_climbing(
    restarts: int,
    max_neighbor_trials: int,
    max_moves: int,
    max_proposals_per_restart: int,
    max_iterations_per_restart: int,
    seed: int,
    results_dir: Path,
) -> Path:
    """Run first-improvement Hill Climbing and save one new JSON result."""
    udp = programmable_cubes_UDP("ISS")
    cube_count = int(udp.setup["num_cubes"])
    max_commands = int(udp.setup["max_cmds"])
    if max_moves > max_commands:
        raise ValueError(
            f"--max-moves is {max_moves}, but ISS permits at most {max_commands} commands."
        )

    initial_positions = np.load(Path(udp.setup["path"]) / "Initial_Config.npy")
    rng = np.random.default_rng(seed)
    started_at = perf_counter()

    # Keep the no-movement solution as the initial global best.
    baseline_chromosome = np.asarray([-1], dtype=int)
    baseline_fitness = float(udp.fitness(baseline_chromosome)[0])
    best_chromosome = baseline_chromosome.copy()
    best_fitness = baseline_fitness
    best_positions = initial_positions.copy()
    best_source = "no_move_baseline"

    neighbor_trials = 0
    neighbors_tested = 0  # Legal neighbor chromosomes passed to udp.fitness().
    neighbors_accepted = 0  # Strictly lower-fitness neighbors accepted.
    neighbor_movement_proposals = 0
    neighbor_accepted_movements = 0
    neighbor_rejected_proposals = 0
    restart_records: list[dict[str, Any]] = []

    print(f"ISS no-movement baseline fitness: {baseline_fitness:.12f}")
    print(
        "Settings: "
        f"restarts={restarts}, max_moves={max_moves}, "
        f"max_neighbor_trials={max_neighbor_trials}, seed={seed}"
    )

    for restart_index in range(1, restarts + 1):
        # Each random start gets a new simulator built from the original ISS
        # positions. No previous restart's state is reused.
        start = _generate_legal_start(
            initial_positions=initial_positions,
            cube_count=cube_count,
            wanted_moves=max_moves,
            max_proposals=max_proposals_per_restart,
            rng=rng,
        )
        current_pairs = list(start["pairs"])
        current_chromosome = _chromosome(current_pairs)
        current_fitness = float(udp.fitness(current_chromosome)[0])
        current_positions = start["simulator"].cube_position.copy()
        if not np.array_equal(current_positions, udp.final_cube_positions):
            raise RuntimeError(
                f"Restart {restart_index} did not replay from the original ISS state."
            )

        if current_fitness < best_fitness:
            best_fitness = current_fitness
            best_chromosome = current_chromosome.copy()
            best_positions = current_positions.copy()
            best_source = f"restart_{restart_index}_initial_candidate"

        restart_record: dict[str, Any] = {
            "restart_index": restart_index,
            "start_proposals": start["proposals"],
            "start_accepted_movements": start["accepted_movements"],
            "start_rejected_proposals": start["rejected_proposals"],
            "start_completed": start["completed"],
            "initial_fitness": current_fitness,
            "initial_chromosome": current_chromosome.tolist(),
            "neighbor_trials": 0,
            "neighbors_tested": 0,
            "neighbors_accepted": 0,
            "neighbor_movement_proposals": 0,
            "neighbor_accepted_movements": 0,
            "neighbor_rejected_proposals": 0,
            "iterations_completed": 0,
            "final_fitness": current_fitness,
            "final_chromosome": current_chromosome.tolist(),
        }

        for iteration in range(1, max_iterations_per_restart + 1):
            if not current_pairs:
                break
            improved = False

            # First Improvement: stop the current neighborhood scan as soon
            # as one tested neighbor has strictly lower fitness.
            for _ in range(max_neighbor_trials):
                neighbor_trials += 1
                restart_record["neighbor_trials"] += 1
                neighbor = _make_neighbor(
                    current_pairs=current_pairs,
                    initial_positions=initial_positions,
                    cube_count=cube_count,
                    rng=rng,
                )
                neighbor_movement_proposals += neighbor["movement_proposals"]
                neighbor_accepted_movements += neighbor["accepted_movements"]
                neighbor_rejected_proposals += neighbor["rejected_proposals"]
                restart_record["neighbor_movement_proposals"] += neighbor[
                    "movement_proposals"
                ]
                restart_record["neighbor_accepted_movements"] += neighbor[
                    "accepted_movements"
                ]
                restart_record["neighbor_rejected_proposals"] += neighbor[
                    "rejected_proposals"
                ]

                if neighbor["pairs"] is None:
                    continue  # The replacement movement was illegal.

                neighbor_chromosome = _chromosome(neighbor["pairs"])
                neighbor_fitness = float(udp.fitness(neighbor_chromosome)[0])
                neighbors_tested += 1
                restart_record["neighbors_tested"] += 1
                if not np.array_equal(
                    neighbor["simulator"].cube_position, udp.final_cube_positions
                ):
                    raise RuntimeError(
                        "A legal neighbor's manual state disagrees with udp.fitness()."
                    )

                if neighbor_fitness < current_fitness:
                    neighbors_accepted += 1
                    restart_record["neighbors_accepted"] += 1
                    current_pairs = list(neighbor["pairs"])
                    current_chromosome = neighbor_chromosome.copy()
                    current_fitness = neighbor_fitness
                    current_positions = neighbor["simulator"].cube_position.copy()
                    restart_record["iterations_completed"] = iteration
                    improved = True

                    if current_fitness < best_fitness:
                        best_fitness = current_fitness
                        best_chromosome = current_chromosome.copy()
                        best_positions = current_positions.copy()
                        best_source = f"restart_{restart_index}_neighbor"
                    break

            if not improved:
                break

        restart_record["final_fitness"] = current_fitness
        restart_record["final_chromosome"] = current_chromosome.tolist()
        restart_record["final_accepted_movements"] = len(current_pairs)
        restart_records.append(restart_record)
        print(
            f"Restart {restart_index}/{restarts}: "
            f"start_fitness={restart_record['initial_fitness']:.12f}, "
            f"final_fitness={current_fitness:.12f}, "
            f"neighbor_trials={restart_record['neighbor_trials']}, "
            f"neighbors_tested={restart_record['neighbors_tested']}, "
            f"neighbors_accepted={restart_record['neighbors_accepted']}"
        )

    # Replay the global best through ESA from its default original ISS state.
    verified_fitness = float(udp.fitness(best_chromosome)[0])
    verified_positions = udp.final_cube_positions.copy()
    fitness_matches = bool(
        np.isclose(verified_fitness, best_fitness, rtol=0.0, atol=1e-12)
    )
    positions_match = bool(np.array_equal(verified_positions, best_positions))
    if not fitness_matches or not positions_match:
        raise RuntimeError(
            "The global best did not verify: "
            f"fitness_matches={fitness_matches}, positions_match={positions_match}."
        )

    elapsed_seconds = perf_counter() - started_at
    results = {
        "algorithm": "First-improvement Hill Climbing with legal moves and restarts",
        "scenario": "ISS",
        "seed": seed,
        "parameters": {
            "restarts_requested": restarts,
            "max_neighbor_trials_per_current_solution": max_neighbor_trials,
            "max_accepted_moves_per_restart_start": max_moves,
            "max_random_proposals_per_restart_start": max_proposals_per_restart,
            "max_iterations_per_restart": max_iterations_per_restart,
            "iss_max_commands": max_commands,
            "cube_count": cube_count,
            "move_ids": [0, 1, 2, 3, 4, 5],
            "chromosome_terminator": -1,
        },
        "initial_fitness": baseline_fitness,
        "best": {
            "fitness": best_fitness,
            "source": best_source,
            "chromosome": best_chromosome.tolist(),
            "accepted_movements": int((len(best_chromosome) - 1) // 2),
            "final_positions": verified_positions.tolist(),
            "verified_fitness": verified_fitness,
            "fitness_matches_udp_fitness": fitness_matches,
            "positions_match_manual_replay": positions_match,
        },
        "summary": {
            "restarts_completed": len(restart_records),
            "neighbor_trials": neighbor_trials,
            "neighbors_tested_with_udp_fitness": neighbors_tested,
            "neighbors_accepted": neighbors_accepted,
            "neighbor_movement_proposals": neighbor_movement_proposals,
            "neighbor_accepted_movements": neighbor_accepted_movements,
            "neighbor_rejected_proposals": neighbor_rejected_proposals,
            "elapsed_seconds": elapsed_seconds,
            "best_solution_replay_verified": True,
        },
        "restart_statistics": restart_records,
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    result_path = _unique_result_path(results_dir, seed)
    # Exclusive creation protects existing experiment files from overwriting.
    with result_path.open("x", encoding="utf-8") as output_file:
        json.dump(results, output_file, indent=2)
        output_file.write("\n")

    print(f"Best fitness: {best_fitness:.12f} ({best_source})")
    print(
        f"Neighbors tested/accepted: {neighbors_tested}/{neighbors_accepted}; "
        f"neighbor trials={neighbor_trials}"
    )
    print(
        f"Best replay verified: fitness={verified_fitness:.12f}, "
        f"positions_match={positions_match}"
    )
    print(f"Elapsed seconds: {elapsed_seconds:.6f}")
    print(f"Results saved to: {result_path}")
    return result_path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    results_dir = args.output_dir
    if not results_dir.is_absolute():
        results_dir = PROJECT_DIR / results_dir
    results_dir = results_dir.resolve()

    # ESA reads problems/ISS.json and data/ISS relative to its challenge folder.
    previous_directory = Path.cwd()
    try:
        os.chdir(ESA_CHALLENGE_DIR)
        run_hill_climbing(
            restarts=args.restarts,
            max_neighbor_trials=args.max_neighbor_trials,
            max_moves=args.max_moves,
            max_proposals_per_restart=args.max_proposals_per_restart,
            max_iterations_per_restart=args.max_iterations_per_restart,
            seed=args.seed,
            results_dir=results_dir,
        )
    finally:
        os.chdir(previous_directory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
