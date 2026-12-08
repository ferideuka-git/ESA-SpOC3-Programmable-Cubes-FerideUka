"""Random Search with Legal Moves for the ESA SpOC 3 ISS scenario.

ESA's reference files are imported and used as-is. This script keeps its own
search code and result files outside the ``SpOC3-main`` checkout.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent
ESA_CHALLENGE_DIR = (
    PROJECT_DIR / "SpOC3-main" / "Challenge 3 Programmable Cubes"
)

if not ESA_CHALLENGE_DIR.is_dir():
    raise FileNotFoundError(
        "Could not find the ESA challenge folder at: "
        f"{ESA_CHALLENGE_DIR}"
    )

# The ESA UDP imports CubeMoveset from its own folder.
sys.path.insert(0, str(ESA_CHALLENGE_DIR))
from programmable_cubes_UDP import ProgrammableCubes, programmable_cubes_UDP  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the search settings supplied on the command line."""
    parser = argparse.ArgumentParser(
        description="Run Random Search with Legal Moves on ESA's ISS scenario."
    )
    parser.add_argument(
        "--candidates",
        type=int,
        default=10,
        help="Number of independently initialized candidate sequences (default: 10).",
    )
    parser.add_argument(
        "--legal-moves",
        type=int,
        default=100,
        help="Accepted legal moves requested for each candidate (default: 100).",
    )
    parser.add_argument(
        "--max-proposals",
        type=int,
        default=10000,
        help="Maximum random proposals allowed per candidate (default: 10000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=52123,
        help="Fixed seed for reproducible random choices (default: 52123).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_DIR / "results",
        help="Directory for the JSON result file (default: project/results).",
    )
    args = parser.parse_args(argv)

    if args.candidates < 1:
        parser.error("--candidates must be at least 1")
    if args.legal_moves < 0:
        parser.error("--legal-moves cannot be negative")
    if args.max_proposals < 1:
        parser.error("--max-proposals must be at least 1")

    return args


def run_search(
    candidate_count: int,
    legal_moves_per_candidate: int,
    max_proposals: int,
    seed: int,
    results_dir: Path,
) -> Path:
    """Generate, evaluate, verify, and save legal-move candidates."""
    udp = programmable_cubes_UDP("ISS")
    num_cubes = int(udp.setup["num_cubes"])
    max_commands = int(udp.setup["max_cmds"])

    if legal_moves_per_candidate > max_commands:
        raise ValueError(
            f"Requested {legal_moves_per_candidate} legal moves, but ISS allows "
            f"at most {max_commands} commands."
        )

    initial_path = Path(udp.setup["path"]) / "Initial_Config.npy"
    initial_positions = np.load(initial_path)
    rng = np.random.default_rng(seed)

    # Include the unchanged solution as a reference and as a safe initial best.
    baseline_chromosome = np.array([-1], dtype=int)
    baseline_fitness = float(udp.fitness(baseline_chromosome)[0])
    best_chromosome = baseline_chromosome.copy()
    best_fitness = baseline_fitness
    best_final_positions = initial_positions.copy()
    best_details: dict[str, object] = {
        "source": "no_move_baseline",
        "candidate_index": None,
        "fitness": baseline_fitness,
        "chromosome": best_chromosome.tolist(),
        "accepted_movements": 0,
        "proposals": 0,
        "rejected_proposals": 0,
        "completed": True,
    }

    candidate_statistics: list[dict[str, object]] = []
    total_proposals = 0
    total_accepted = 0
    total_rejected = 0
    started_at = perf_counter()

    print(f"ISS no-move baseline fitness: {baseline_fitness:.12f}")
    print(
        f"Settings: candidates={candidate_count}, "
        f"legal_moves_per_candidate={legal_moves_per_candidate}, "
        f"max_proposals_per_candidate={max_proposals}, seed={seed}"
    )

    for candidate_index in range(1, candidate_count + 1):
        # A new simulator is constructed for every candidate so no candidate
        # starts from the state left by an earlier one.
        simulator = ProgrammableCubes(initial_positions.copy())
        accepted_pairs: list[int] = []
        proposals = 0
        accepted = 0
        rejected = 0

        while accepted < legal_moves_per_candidate and proposals < max_proposals:
            cube_id = int(rng.integers(num_cubes))
            move = int(rng.integers(6))
            proposals += 1

            was_applied = simulator.apply_single_update_step(cube_id, move)
            if was_applied == 1:
                accepted_pairs.extend([cube_id, move])
                accepted += 1
            elif was_applied == 0:
                rejected += 1
            else:
                raise RuntimeError(
                    "ESA apply_single_update_step returned an unexpected value: "
                    f"{was_applied!r}"
                )

        # Every stored pair was accepted. The first -1 ends chromosome replay.
        chromosome = np.asarray(accepted_pairs + [-1], dtype=int)
        completed = accepted == legal_moves_per_candidate

        # Evaluate from the official initial configuration. The UDP creates a
        # fresh simulator for this call because no custom initial state is passed.
        manual_final_positions = simulator.cube_position.copy()
        candidate_fitness = float(udp.fitness(chromosome)[0])
        replayed_positions = udp.final_cube_positions.copy()

        # Confirm that the chromosome reproduces the state generated above.
        if not np.array_equal(manual_final_positions, replayed_positions):
            raise RuntimeError(
                f"Candidate {candidate_index} did not replay to the same positions."
            )
        if proposals != accepted + rejected:
            raise RuntimeError(
                f"Candidate {candidate_index} proposal counts do not add up."
            )

        total_proposals += proposals
        total_accepted += accepted
        total_rejected += rejected
        candidate_statistics.append(
            {
                "candidate_index": candidate_index,
                "proposals": proposals,
                "accepted_movements": accepted,
                "rejected_proposals": rejected,
                "requested_legal_movements": legal_moves_per_candidate,
                "completed": completed,
                "fitness": candidate_fitness,
                "chromosome_length": int(len(chromosome)),
                "replay_positions_match": True,
            }
        )

        if candidate_fitness < best_fitness:
            best_fitness = candidate_fitness
            best_chromosome = chromosome.copy()
            best_final_positions = manual_final_positions.copy()
            best_details = {
                "source": "candidate",
                "candidate_index": candidate_index,
                "fitness": candidate_fitness,
                "chromosome": best_chromosome.tolist(),
                "accepted_movements": accepted,
                "proposals": proposals,
                "rejected_proposals": rejected,
                "completed": completed,
            }

        status = "complete" if completed else "proposal limit reached; partial"
        print(
            f"Candidate {candidate_index}/{candidate_count}: {status}; "
            f"proposals={proposals}, accepted={accepted}/"
            f"{legal_moves_per_candidate}, rejected={rejected}; "
            f"fitness={candidate_fitness:.12f}; "
            f"best_so_far={best_fitness:.12f}"
        )

    elapsed_seconds = perf_counter() - started_at

    # Replay the saved best one more time through ESA's official evaluator.
    verified_fitness = float(udp.fitness(best_chromosome)[0])
    verified_positions = udp.final_cube_positions.copy()
    if not np.isclose(verified_fitness, best_fitness, rtol=0.0, atol=1e-12):
        raise RuntimeError("Saved best chromosome returned a different fitness on replay.")
    if not np.array_equal(verified_positions, best_final_positions):
        raise RuntimeError("Saved best chromosome returned different positions on replay.")

    best_details["verified_fitness"] = verified_fitness
    best_details["replay_verified"] = True
    best_details["final_positions"] = verified_positions.tolist()

    results_dir.mkdir(parents=True, exist_ok=True)
    result_path = results_dir / f"random_search_ISS_seed_{seed}.json"
    results = {
        "algorithm": "Random Search with Legal Moves",
        "scenario": "ISS",
        "seed": seed,
        "parameters": {
            "candidate_count": candidate_count,
            "legal_moves_per_candidate": legal_moves_per_candidate,
            "max_proposals_per_candidate": max_proposals,
            "iss_max_commands": max_commands,
            "cube_count": num_cubes,
        },
        "baseline_fitness": baseline_fitness,
        "best": best_details,
        "summary": {
            "candidates_evaluated": len(candidate_statistics),
            "total_proposals": total_proposals,
            "total_accepted_movements": total_accepted,
            "total_rejected_proposals": total_rejected,
            "elapsed_seconds": elapsed_seconds,
        },
        "candidate_statistics": candidate_statistics,
    }

    result_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Best fitness: {best_fitness:.12f} ({best_details['source']})")
    print(f"Best chromosome replay verified: {verified_fitness:.12f}")
    print(f"Results saved to: {result_path}")
    return result_path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    results_dir = args.output_dir
    if not results_dir.is_absolute():
        results_dir = PROJECT_DIR / results_dir
    results_dir = results_dir.resolve()

    # ESA loads problems and data using paths relative to its challenge folder.
    previous_directory = Path.cwd()
    try:
        os.chdir(ESA_CHALLENGE_DIR)
        run_search(
            candidate_count=args.candidates,
            legal_moves_per_candidate=args.legal_moves,
            max_proposals=args.max_proposals,
            seed=args.seed,
            results_dir=results_dir,
        )
    finally:
        os.chdir(previous_directory)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
