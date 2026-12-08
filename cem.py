"""Cross-Entropy Method for ESA SpOC 3 Programmable Cubes, ISS scenario.

This is a separate project algorithm. It imports and uses the official ESA
simulator and UDP fitness function without changing the ESA checkout.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
from typing import Any

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent
ESA_CHALLENGE_DIR = PROJECT_DIR / "SpOC3-main" / "Challenge 3 Programmable Cubes"
if not ESA_CHALLENGE_DIR.is_dir():
    raise FileNotFoundError(f"Could not find the ESA challenge folder: {ESA_CHALLENGE_DIR}")

# The official UDP imports CubeMoveset from the challenge directory.
sys.path.insert(0, str(ESA_CHALLENGE_DIR))
from programmable_cubes_UDP import (  # noqa: E402
    ProgrammableCubes,
    programmable_cubes_UDP,
)


# These total budgets include the baseline and final verification evaluations.
FITNESS_BUDGET_BY_SEED = {
    52123: 138,
    12345: 187,
    2026: 146,
    77777: 172,
    99999: 187,
}
EXPERIMENT_SEEDS = tuple(FITNESS_BUDGET_BY_SEED)

# CEM settings from the reviewed implementation plan.
POPULATION_SIZE = 20
ELITE_FRACTION = 0.20
ELITE_COUNT = int(POPULATION_SIZE * ELITE_FRACTION)  # Four elites.
SMOOTHING_RATE = 0.25
EXPLORATION_FLOOR = 0.05
MAX_SEQUENCE_LENGTH = 25
MAX_PROPOSALS_PER_CANDIDATE = 500
MAX_PROPOSALS_PER_POSITION = 50
MOVE_IDS = tuple(range(6))
MOVE_COUNT = len(MOVE_IDS)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse either one reviewed seed or the complete five-seed experiment."""
    parser = argparse.ArgumentParser(
        description="Run the Cross-Entropy Method on ESA's ISS cube scenario."
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--seed",
        type=int,
        choices=EXPERIMENT_SEEDS,
        help="Run one reviewed seed (default when --all-seeds is omitted: 52123).",
    )
    selection.add_argument(
        "--all-seeds",
        action="store_true",
        help="Run all five reviewed seeds with their fixed fitness-call budgets.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_DIR / "results" / "cem_runs",
        help="Parent folder for a new timestamped CEM result folder.",
    )
    args = parser.parse_args(argv)
    if not args.all_seeds and args.seed is None:
        args.seed = 52123
    return args


def _new_run_directory(output_root: Path) -> Path:
    """Create a unique run folder so an earlier CEM result cannot be replaced."""
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    base = f"cem_ISS_{stamp}"
    run_dir = output_root / base
    suffix = 1
    while True:
        try:
            run_dir.mkdir()
            return run_dir
        except FileExistsError:
            run_dir = output_root / f"{base}_{suffix}"
            suffix += 1


def _chromosome(pairs: list[tuple[int, int]]) -> np.ndarray:
    """Convert accepted (cube ID, move ID) pairs to ESA's flat format."""
    flat = [value for pair in pairs for value in pair]
    return np.asarray(flat + [-1], dtype=int)


def _action_index(cube_id: int, move_id: int) -> int:
    """Map one of 148 x 6 cube/move choices to an index in [0, 887]."""
    return cube_id * MOVE_COUNT + move_id


def _decode_action(action_index: int) -> tuple[int, int]:
    """Recover cube ID and move ID from the CEM action index."""
    return divmod(action_index, MOVE_COUNT)


def _sample_index(
    probabilities: np.ndarray,
    rng: np.random.Generator,
    excluded: np.ndarray | None = None,
) -> int:
    """Sample from a probability row, optionally excluding rejected actions.

    Excluded actions are only masked for the current unchanged simulator state
    and sequence position. The remaining weights are renormalized, so a
    rejected movement is not repeated before the state changes.
    """
    weights = probabilities.copy()
    if excluded is not None:
        weights[excluded] = 0.0
    mass = float(weights.sum())
    if not np.isfinite(mass) or mass <= 0.0:
        raise RuntimeError("No probability mass remains for an action sample.")
    weights /= mass
    return int(rng.choice(len(weights), p=weights))


def _generate_candidate(
    initial_positions: np.ndarray,
    cube_count: int,
    length_probabilities: np.ndarray,
    action_probabilities: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Generate one legal candidate from a fresh copy of the original ISS.

    Rejected proposals are not appended to the chromosome and do not change
    simulator state. A rejected action is masked only at the current position.
    The sequence is truncated when either proposal cap prevents another try.
    """
    requested_length = int(rng.choice(MAX_SEQUENCE_LENGTH, p=length_probabilities)) + 1
    simulator = ProgrammableCubes(initial_positions.copy())
    pairs: list[tuple[int, int]] = []
    proposals = 0
    rejected = 0
    proposals_by_position = [0] * requested_length
    truncation_reason: str | None = None

    while len(pairs) < requested_length:
        position = len(pairs)
        if proposals >= MAX_PROPOSALS_PER_CANDIDATE:
            truncation_reason = "candidate_proposal_limit"
            break
        if proposals_by_position[position] >= MAX_PROPOSALS_PER_POSITION:
            truncation_reason = "position_proposal_limit"
            break

        # At one sequence position, repeated failures leave the simulator
        # unchanged. Mask each failed action until one succeeds or the cap hits.
        rejected_actions = np.zeros(cube_count * MOVE_COUNT, dtype=bool)
        while True:
            if proposals >= MAX_PROPOSALS_PER_CANDIDATE:
                truncation_reason = "candidate_proposal_limit"
                break
            if proposals_by_position[position] >= MAX_PROPOSALS_PER_POSITION:
                truncation_reason = "position_proposal_limit"
                break

            action = _sample_index(
                action_probabilities[position], rng, rejected_actions
            )
            cube_id, move_id = _decode_action(action)
            # Count immediately before the simulator call: every call is one
            # proposal, whether ESA accepts or rejects it.
            proposals += 1
            proposals_by_position[position] += 1
            accepted = simulator.apply_single_update_step(cube_id, move_id)
            if accepted == 1:
                pairs.append((cube_id, move_id))
                break
            if accepted == 0:
                rejected += 1
                rejected_actions[action] = True
                continue
            raise RuntimeError(
                "ESA apply_single_update_step returned an unexpected value: "
                f"{accepted!r}"
            )

        if truncation_reason is not None:
            break

    completed = len(pairs) == requested_length
    if completed:
        truncation_reason = None
    if proposals != len(pairs) + rejected:
        raise RuntimeError("Candidate proposal counts do not add up.")
    if proposals > MAX_PROPOSALS_PER_CANDIDATE:
        raise RuntimeError("Candidate exceeded its total proposal limit.")
    if any(count > MAX_PROPOSALS_PER_POSITION for count in proposals_by_position):
        raise RuntimeError("Candidate exceeded its per-position proposal limit.")

    return {
        "requested_length": requested_length,
        "pairs": pairs,
        "chromosome": _chromosome(pairs),
        "simulator": simulator,
        "proposals": proposals,
        "rejected_proposals": rejected,
        "accepted_movements": len(pairs),
        "proposals_by_position": proposals_by_position,
        "completed": completed,
        "truncation_reason": truncation_reason,
    }


def _apply_exploration_floor(
    probabilities: np.ndarray, uniform_probabilities: np.ndarray
) -> np.ndarray:
    """Mix a distribution with uniform mass so every choice stays possible."""
    floored = (
        (1.0 - EXPLORATION_FLOOR) * probabilities
        + EXPLORATION_FLOOR * uniform_probabilities
    )
    floored /= floored.sum()
    return floored


def _update_model(
    length_probabilities: np.ndarray,
    action_probabilities: np.ndarray,
    elites: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, list[int], list[int]]:
    """Update length and position-conditional action distributions from elites."""
    length_frequency = np.zeros(MAX_SEQUENCE_LENGTH, dtype=float)
    for elite in elites:
        length_frequency[int(elite["requested_length"]) - 1] += 1.0
    length_frequency /= len(elites)
    blended_lengths = (
        (1.0 - SMOOTHING_RATE) * length_probabilities
        + SMOOTHING_RATE * length_frequency
    )
    uniform_lengths = np.full(
        MAX_SEQUENCE_LENGTH, 1.0 / MAX_SEQUENCE_LENGTH, dtype=float
    )
    updated_lengths = _apply_exploration_floor(blended_lengths, uniform_lengths)

    updated_actions = action_probabilities.copy()
    uniform_actions = np.full(
        cube_action_count(action_probabilities),
        1.0 / cube_action_count(action_probabilities),
        dtype=float,
    )
    conditional_sample_counts: list[int] = []
    for position in range(MAX_SEQUENCE_LENGTH):
        # This is a conditional estimate: only elites whose sequence reaches
        # this position contribute. Truncated candidates never enter `elites`.
        reaching_elites = [
            elite for elite in elites if len(elite["pairs"]) > position
        ]
        conditional_sample_counts.append(len(reaching_elites))
        if not reaching_elites:
            continue

        frequencies = np.zeros(updated_actions.shape[1], dtype=float)
        for elite in reaching_elites:
            cube_id, move_id = elite["pairs"][position]
            frequencies[_action_index(cube_id, move_id)] += 1.0
        frequencies /= len(reaching_elites)
        blended = (
            (1.0 - SMOOTHING_RATE) * action_probabilities[position]
            + SMOOTHING_RATE * frequencies
        )
        updated_actions[position] = _apply_exploration_floor(
            blended, uniform_actions
        )

    return (
        updated_lengths,
        updated_actions,
        [int(value) for value in np.flatnonzero(length_frequency)],
        conditional_sample_counts,
    )


def cube_action_count(action_probabilities: np.ndarray) -> int:
    """Return the action dimension (888 for the ISS scenario)."""
    return int(action_probabilities.shape[1])


def _entropy(probabilities: np.ndarray) -> float:
    """Calculate Shannon entropy, omitting zero-probability entries."""
    positive = probabilities[probabilities > 0.0]
    return float(-np.sum(positive * np.log(positive)))


def _replay_pairs(
    initial_positions: np.ndarray, pairs: list[tuple[int, int]]
) -> tuple[ProgrammableCubes, list[int]]:
    """Independently execute a legal chromosome prefix using a new simulator."""
    simulator = ProgrammableCubes(initial_positions.copy())
    accepted_flags: list[int] = []
    for index, (cube_id, move_id) in enumerate(pairs):
        accepted = simulator.apply_single_update_step(cube_id, move_id, step=index)
        accepted_flags.append(int(accepted))
        if accepted != 1:
            raise RuntimeError(
                f"Saved movement {index} was rejected during independent replay."
            )
    return simulator, accepted_flags


def _result_path(run_dir: Path, seed: int) -> Path:
    """Return a seed-specific file path that is required not to exist."""
    path = run_dir / f"cem_ISS_seed_{seed}.json"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite an existing result: {path}")
    return path


def run_cem_seed(seed: int, run_dir: Path) -> Path:
    """Run CEM for one seed using its exact reviewed fitness-call budget."""
    if seed not in FITNESS_BUDGET_BY_SEED:
        raise ValueError(f"Seed {seed} is not in the reviewed experiment.")

    started_at = perf_counter()
    udp = programmable_cubes_UDP("ISS")
    cube_count = int(udp.setup["num_cubes"])
    max_commands = int(udp.setup["max_cmds"])
    if cube_count != 148 or MOVE_COUNT != 6:
        raise RuntimeError(
            "The reviewed CEM action model expects 148 cubes and six moves; "
            f"found {cube_count} cubes and {MOVE_COUNT} moves."
        )
    action_count = cube_count * MOVE_COUNT
    if action_count != 888:
        raise RuntimeError(f"Expected 888 cube/move actions, found {action_count}.")
    if MAX_SEQUENCE_LENGTH > max_commands:
        raise RuntimeError("CEM maximum sequence length exceeds ESA's command limit.")

    initial_file = Path(udp.setup["path"]) / "Initial_Config.npy"
    initial_positions = np.load(initial_file)
    initial_checksum = hashlib.sha256(initial_file.read_bytes()).hexdigest()
    rng = np.random.default_rng(seed)
    budget = FITNESS_BUDGET_BY_SEED[seed]
    candidate_evaluation_budget = budget - 2
    if candidate_evaluation_budget <= 0:
        raise RuntimeError("Budget must leave room for baseline and verification.")

    # Count every official fitness call, including baseline and final verify.
    fitness_calls = 0

    def evaluate(chromosome: np.ndarray) -> float:
        nonlocal fitness_calls
        fitness_calls += 1
        result = udp.fitness(chromosome)
        if not isinstance(result, (list, tuple, np.ndarray)) or len(result) != 1:
            raise RuntimeError(
                "Official ESA udp.fitness() returned an unexpected format: "
                f"{type(result).__name__}"
            )
        # ESA returns [-score]; this objective is minimized, so more negative
        # is better and all comparisons below use the smaller value.
        return float(result[0])

    # The no-movement chromosome is the official baseline and safe initial best.
    baseline_chromosome = np.asarray([-1], dtype=int)
    baseline_fitness = evaluate(baseline_chromosome)
    best_chromosome = baseline_chromosome.copy()
    best_fitness = baseline_fitness
    best_positions = initial_positions.copy()
    best_source = "no_move_baseline"
    best_candidate_index: int | None = None
    best_requested_length: int | None = None
    best_generation: int | None = None
    best_candidate_proposals = 0

    # Independent initial CEM distributions: lengths 1..25 and 888 actions
    # at every sequence position.
    length_probabilities = np.full(
        MAX_SEQUENCE_LENGTH, 1.0 / MAX_SEQUENCE_LENGTH, dtype=float
    )
    action_probabilities = np.full(
        (MAX_SEQUENCE_LENGTH, action_count), 1.0 / action_count, dtype=float
    )

    candidate_statistics: list[dict[str, Any]] = []
    generation_statistics: list[dict[str, Any]] = []
    total_proposals = 0
    total_accepted = 0
    total_rejected = 0
    completed_candidates = 0
    truncated_candidates = 0
    model_updates = 0
    skipped_model_updates = 0
    candidates_evaluated = 0

    print(
        f"CEM ISS seed={seed}: total fitness budget={budget} "
        f"(baseline=1, candidates={candidate_evaluation_budget}, verify=1)"
    )
    print(
        f"Settings: population={POPULATION_SIZE}, elites={ELITE_COUNT}, "
        f"max_length={MAX_SEQUENCE_LENGTH}, proposal_caps="
        f"{MAX_PROPOSALS_PER_CANDIDATE}/{MAX_PROPOSALS_PER_POSITION}"
    )

    generation_index = 0
    while candidates_evaluated < candidate_evaluation_budget:
        generation_index += 1
        remaining = candidate_evaluation_budget - candidates_evaluated
        batch_size = min(POPULATION_SIZE, remaining)
        batch_records: list[dict[str, Any]] = []

        for within_batch in range(1, batch_size + 1):
            candidate_index = candidates_evaluated + 1
            candidate = _generate_candidate(
                initial_positions=initial_positions,
                cube_count=cube_count,
                length_probabilities=length_probabilities,
                action_probabilities=action_probabilities,
                rng=rng,
            )

            # Each candidate's independently generated state must match a
            # replay from udp.fitness(), which starts from original ISS data.
            manual_positions = candidate["simulator"].cube_position.copy()
            candidate_fitness = evaluate(candidate["chromosome"])
            udp_positions = udp.final_cube_positions.copy()
            replay_positions_match = bool(
                np.array_equal(manual_positions, udp_positions)
            )
            if not replay_positions_match:
                raise RuntimeError(
                    f"Candidate {candidate_index} disagrees with udp.fitness replay."
                )

            candidates_evaluated += 1
            total_proposals += int(candidate["proposals"])
            total_accepted += int(candidate["accepted_movements"])
            total_rejected += int(candidate["rejected_proposals"])
            if candidate["completed"]:
                completed_candidates += 1
            else:
                truncated_candidates += 1

            record: dict[str, Any] = {
                "candidate_index": candidate_index,
                "generation": generation_index,
                "position_in_generation": within_batch,
                "requested_length": int(candidate["requested_length"]),
                "actual_accepted_movements": int(candidate["accepted_movements"]),
                "proposals": int(candidate["proposals"]),
                "rejected_proposals": int(candidate["rejected_proposals"]),
                "proposals_by_position": candidate["proposals_by_position"],
                "completed": bool(candidate["completed"]),
                "truncation_reason": candidate["truncation_reason"],
                "fitness": candidate_fitness,
                "manual_replay_positions_match_udp": replay_positions_match,
                "chromosome": candidate["chromosome"].tolist(),
            }
            candidate_statistics.append(record)
            batch_records.append({**candidate, **record})

            if candidate_fitness < best_fitness:
                best_fitness = candidate_fitness
                best_chromosome = candidate["chromosome"].copy()
                best_positions = manual_positions.copy()
                best_source = "candidate"
                best_candidate_index = candidate_index
                best_requested_length = int(candidate["requested_length"])
                best_generation = generation_index
                best_candidate_proposals = int(candidate["proposals"])

            print(
                f"  candidate {candidate_index}/{candidate_evaluation_budget}: "
                f"generation={generation_index}, "
                f"requested/accepted={candidate['requested_length']}/"
                f"{candidate['accepted_movements']}, "
                f"proposals={candidate['proposals']}, "
                f"rejected={candidate['rejected_proposals']}, "
                f"complete={candidate['completed']}, "
                f"fitness={candidate_fitness:.12f}, "
                f"best={best_fitness:.12f}"
            )

        # Only a complete population may update the model. A partial final
        # batch is evaluated for the fixed budget but never changes CEM.
        is_full_generation = batch_size == POPULATION_SIZE
        complete_records = [record for record in batch_records if record["completed"]]
        elite_indices: list[int] = []
        conditional_counts: list[int] = [0] * MAX_SEQUENCE_LENGTH
        update_skipped_reason: str | None = None
        if not is_full_generation:
            update_skipped_reason = "final_partial_generation"
            skipped_model_updates += 1
        elif len(complete_records) < ELITE_COUNT:
            update_skipped_reason = "fewer_than_four_complete_candidates"
            skipped_model_updates += 1
        else:
            # Truncated candidates are evaluated and may be global best, but
            # cannot enter the elite model update because their short lengths
            # could be artifacts of a proposal cap rather than sampled STOP.
            ranked = sorted(
                complete_records,
                key=lambda record: (float(record["fitness"]), int(record["candidate_index"])),
            )
            elites = ranked[:ELITE_COUNT]
            elite_indices = [int(elite["candidate_index"]) for elite in elites]
            (
                length_probabilities,
                action_probabilities,
                _,
                conditional_counts,
            ) = _update_model(
                length_probabilities,
                action_probabilities,
                elites,
            )
            model_updates += 1

        fitnesses = [float(record["fitness"]) for record in batch_records]
        generation_statistics.append(
            {
                "generation": generation_index,
                "population_size_evaluated": batch_size,
                "complete_candidate_count": len(complete_records),
                "truncated_candidate_count": batch_size - len(complete_records),
                "elite_count": len(elite_indices),
                "elite_candidate_indices": elite_indices,
                "model_update_applied": bool(elite_indices),
                "model_update_skipped_reason": update_skipped_reason,
                "conditional_elite_counts_by_position": conditional_counts,
                "best_fitness": min(fitnesses),
                "average_fitness": float(np.mean(fitnesses)),
                "length_distribution_entropy_after_batch": _entropy(length_probabilities),
                "mean_action_row_entropy_after_batch": float(
                    np.mean([_entropy(row) for row in action_probabilities])
                ),
            }
        )

    # The fixed budget reserves exactly one call for official final verification.
    if fitness_calls != budget - 1:
        raise RuntimeError(
            f"Before final verification expected {budget - 1} calls, "
            f"observed {fitness_calls}."
        )
    verified_fitness = evaluate(best_chromosome)
    verified_positions = udp.final_cube_positions.copy()
    fitness_matches = bool(
        np.isclose(verified_fitness, best_fitness, rtol=0.0, atol=1e-12)
    )
    positions_match_udp = bool(np.array_equal(verified_positions, best_positions))

    # Separately replay each stored action through a new official simulator.
    best_pairs = [
        (int(best_chromosome[index]), int(best_chromosome[index + 1]))
        for index in range(0, len(best_chromosome) - 1, 2)
    ]
    manual_replay, replay_acceptance = _replay_pairs(initial_positions, best_pairs)
    manual_positions = manual_replay.cube_position.copy()
    positions_match_manual = bool(np.array_equal(manual_positions, verified_positions))
    all_replay_moves_accepted = all(flag == 1 for flag in replay_acceptance)
    if not fitness_matches or not positions_match_udp or not positions_match_manual:
        raise RuntimeError(
            "Best candidate verification failed: "
            f"fitness_matches={fitness_matches}, "
            f"positions_match_udp={positions_match_udp}, "
            f"positions_match_manual={positions_match_manual}."
        )
    if not all_replay_moves_accepted:
        raise RuntimeError("A best-chromosome movement was rejected on manual replay.")
    if fitness_calls != budget:
        raise RuntimeError(
            f"Expected exactly {budget} fitness calls including verification, "
            f"observed {fitness_calls}."
        )

    elapsed_seconds = perf_counter() - started_at
    accepted_rate = (
        total_accepted / total_proposals if total_proposals else 0.0
    )
    result = {
        "algorithm": "Cross-Entropy Method with legal movement sampling",
        "scenario": "ISS",
        "seed": seed,
        "configuration": {
            "initial_configuration_file": str(initial_file),
            "initial_configuration_sha256": initial_checksum,
            "cube_count": cube_count,
            "move_ids": list(MOVE_IDS),
            "action_count": action_count,
            "action_index_encoding": "action_index = cube_id * 6 + move_id",
            "chromosome_format": "[cube_id, move_id, ..., -1]",
            "official_max_commands": max_commands,
        },
        "parameters": {
            "population_size": POPULATION_SIZE,
            "elite_fraction": ELITE_FRACTION,
            "elite_count": ELITE_COUNT,
            "minimum_complete_candidates_for_update": ELITE_COUNT,
            "smoothing_rate": SMOOTHING_RATE,
            "exploration_floor": EXPLORATION_FLOOR,
            "maximum_sequence_length": MAX_SEQUENCE_LENGTH,
            "length_support": list(range(1, MAX_SEQUENCE_LENGTH + 1)),
            "length_model": "separate categorical distribution over lengths 1..25",
            "action_model": "one categorical distribution over 888 actions per position",
            "action_updates": "conditional on elite candidates reaching that position",
            "truncated_candidates_in_model_update": False,
            "maximum_proposals_per_candidate": MAX_PROPOSALS_PER_CANDIDATE,
            "maximum_proposals_per_position": MAX_PROPOSALS_PER_POSITION,
            "rejected_action_handling": (
                "temporarily masked at current unchanged state and position; "
                "mask cleared after an accepted move"
            ),
            "fitness_call_budget_including_baseline_and_verification": budget,
            "candidate_fitness_evaluation_budget": candidate_evaluation_budget,
            "generation_update_rule": (
                "update after full batches of 20 only; evaluate final partial batch "
                "without updating"
            ),
            "random_generator": "numpy.random.default_rng(seed)",
        },
        "initial_fitness": baseline_fitness,
        "best": {
            "fitness": best_fitness,
            "source": best_source,
            "candidate_index": best_candidate_index,
            "generation": best_generation,
            "requested_length": best_requested_length,
            "accepted_movements": len(best_pairs),
            "candidate_proposals": best_candidate_proposals,
            "chromosome": best_chromosome.tolist(),
            "final_positions": verified_positions.tolist(),
            "verified_fitness": verified_fitness,
            "fitness_matches_udp_fitness": fitness_matches,
            "positions_match_candidate_simulation": positions_match_udp,
            "positions_match_independent_manual_replay": positions_match_manual,
            "all_replay_movements_accepted": all_replay_moves_accepted,
            "replay_accepted_movements": int(sum(replay_acceptance)),
        },
        "summary": {
            "fitness_evaluations": fitness_calls,
            "fitness_evaluation_budget": budget,
            "baseline_fitness_calls": 1,
            "candidate_fitness_evaluations": candidates_evaluated,
            "final_verification_fitness_calls": 1,
            "fitness_budget_exactly_used": fitness_calls == budget,
            "generations": len(generation_statistics),
            "model_updates_applied": model_updates,
            "model_updates_skipped": skipped_model_updates,
            "completed_candidates": completed_candidates,
            "truncated_candidates": truncated_candidates,
            "total_movement_proposals": total_proposals,
            "total_accepted_movements": total_accepted,
            "total_rejected_proposals": total_rejected,
            "acceptance_rate": accepted_rate,
            "maximum_candidate_proposals_observed": max(
                (int(record["proposals"]) for record in candidate_statistics),
                default=0,
            ),
            "maximum_proposals_at_any_position_observed": max(
                (
                    max(record["proposals_by_position"], default=0)
                    for record in candidate_statistics
                ),
                default=0,
            ),
            "best_solution_replay_verified": True,
            "elapsed_seconds": elapsed_seconds,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
        },
        "generation_statistics": generation_statistics,
        "candidate_statistics": candidate_statistics,
    }

    result_path = _result_path(run_dir, seed)
    with result_path.open("x", encoding="utf-8") as output_file:
        json.dump(result, output_file, indent=2)
        output_file.write("\n")

    print(
        f"Seed {seed} complete: best={best_fitness:.12f}, "
        f"fitness_calls={fitness_calls}/{budget}, "
        f"replay_verified={result['best']['positions_match_independent_manual_replay']}"
    )
    print(
        f"Proposals={total_proposals}, accepted={total_accepted}, "
        f"rejected={total_rejected}, acceptance_rate={accepted_rate:.4f}; "
        f"completed/truncated={completed_candidates}/{truncated_candidates}"
    )
    print(f"Results saved to: {result_path}")
    return result_path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_root = args.output_root
    if not output_root.is_absolute():
        output_root = PROJECT_DIR / output_root
    output_root = output_root.resolve()
    run_dir = _new_run_directory(output_root)

    seeds = EXPERIMENT_SEEDS if args.all_seeds else (args.seed,)
    previous_directory = Path.cwd()
    try:
        # The official UDP resolves problems/ISS.json and data/ISS relative to
        # the ESA challenge directory, so execute its setup there as ESA does.
        os.chdir(ESA_CHALLENGE_DIR)
        print(f"CEM result folder: {run_dir}")
        for seed in seeds:
            run_cem_seed(int(seed), run_dir)
    finally:
        os.chdir(previous_directory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
