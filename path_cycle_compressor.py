"""Remove exact repeated simulator states from a saved legal command path.

The operation is semantics-preserving: a segment is removed only when the
official simulator has returned to the identical full cube-position array.
The shortened result is then replayed from Initial and checked with udp.fitness.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parent
ESA_DIR = ROOT / "SpOC3-main" / "Challenge 3 Programmable Cubes"
sys.path.insert(0, str(ESA_DIR))

import occupied_target_chain_planner as replay_tools  # noqa: E402
from programmable_cubes_UDP import (  # noqa: E402
    ProgrammableCubes,
    programmable_cubes_UDP,
)


def _candidate(document: dict[str, Any]) -> dict[str, Any]:
    return document.get(
        "best_verified_official_result", document.get("best", document)
    )


def _state_key(positions: np.ndarray) -> bytes:
    pos64 = np.asarray(positions, dtype=np.int64)
    pos16 = pos64.astype(np.int16)
    if not np.array_equal(pos16.astype(np.int64), pos64):
        raise ValueError("Position coordinate exceeds exact int16 state-key range.")
    return pos16.tobytes()


def _count_typed_targets(
    positions: np.ndarray,
    cube_types: np.ndarray,
    targets: np.ndarray,
    target_types: np.ndarray,
) -> int:
    target_sets = replay_tools.make_target_sets(
        targets,
        target_types,
        int(max(cube_types.max(), target_types.max())) + 1,
    )
    return sum(
        tuple(map(int, position)) in target_sets[int(cube_type)]
        for position, cube_type in zip(positions, cube_types)
    )


def compress(problem: str, source_path: Path, output_root: Path) -> dict[str, Any]:
    project_cwd = Path.cwd()
    source_path = source_path.expanduser()
    if not source_path.is_absolute():
        source_path = project_cwd / source_path
    source_path = source_path.resolve()
    document = json.loads(source_path.read_text(encoding="utf-8"))
    if str(document.get("scenario", problem)).lower() != problem.lower():
        raise ValueError("Source scenario does not match --problem.")
    saved = _candidate(document)

    os.chdir(ESA_DIR)
    udp = programmable_cubes_UDP(problem)
    data_dir = Path(udp.setup["path"])
    initial = np.asarray(np.load(data_dir / "Initial_Config.npy"), dtype=np.int64)
    cube_types = np.asarray(
        np.load(data_dir / "Initial_Cube_Types.npy"), dtype=np.int64
    )
    targets = np.asarray(np.load(data_dir / "Target_Config.npy"), dtype=np.int64)
    target_types = np.asarray(
        np.load(data_dir / "Target_Cube_Types.npy"), dtype=np.int64
    )
    command_limit = int(udp.setup["max_cmds"])
    moves = replay_tools.parse_chromosome(saved["chromosome"], command_limit)
    sim = ProgrammableCubes(initial.copy())

    reduced_moves: list[tuple[int, int]] = []
    state_keys = [_state_key(sim.cube_position)]
    seen = {state_keys[0]: 0}
    repeated_states = 0
    removed_commands = 0

    for cube_id, move_id in moves:
        accepted = sim.apply_single_update_step(int(cube_id), int(move_id))
        if accepted != 1:
            raise ValueError(
                f"Source command {len(reduced_moves) + removed_commands + 1} "
                f"was rejected by the official simulator: {(cube_id, move_id)}"
            )
        key = _state_key(sim.cube_position)
        previous_index = seen.get(key)
        if previous_index is None:
            reduced_moves.append((int(cube_id), int(move_id)))
            state_keys.append(key)
            seen[key] = len(reduced_moves)
            continue

        # The current state exactly equals the state after previous_index moves.
        # Delete the intervening reduced path and the current command together.
        removed = len(reduced_moves) - previous_index + 1
        if removed <= 0:
            raise AssertionError("Cycle erasure produced a non-positive deletion.")
        removed_commands += removed
        repeated_states += 1
        reduced_moves = reduced_moves[:previous_index]
        state_keys = state_keys[: previous_index + 1]
        seen = {state: index for index, state in enumerate(state_keys)}

    if moves and accepted != 1:
        raise AssertionError("Unexpected simulator state after source replay.")

    source_positions = np.asarray(saved["final_positions"], dtype=np.int64)
    streaming_positions = np.asarray(sim.cube_position, dtype=np.int64)
    if not np.array_equal(streaming_positions, source_positions):
        raise ValueError("Source replay did not match the saved final positions.")

    source_count = _count_typed_targets(
        source_positions, cube_types, targets, target_types
    )
    new_count = source_count
    new_fitness: float | None = None
    result_path: str | None = None
    verification = "NOT_NEEDED"

    if len(reduced_moves) < len(moves):
        replay_sim, accepted_count = replay_tools.replay(initial, reduced_moves)
        replay_positions = np.asarray(replay_sim.cube_position, dtype=np.int64)
        if accepted_count != len(reduced_moves) or not np.array_equal(
            replay_positions, source_positions
        ):
            raise ValueError("Compressed sequence failed independent replay.")
        raw_fitness = udp.fitness(replay_tools.make_chromosome(reduced_moves))
        new_fitness = float(np.asarray(raw_fitness).reshape(-1)[0])
        udp_positions = np.asarray(udp.final_cube_positions, dtype=np.int64)
        if not np.array_equal(udp_positions, replay_positions):
            raise ValueError("UDP positions do not match compressed replay.")
        new_count = _count_typed_targets(
            replay_positions, cube_types, targets, target_types
        )
        if new_count != source_count or len(reduced_moves) > command_limit:
            raise ValueError("Compressed sequence changed placements or exceeds limit.")
        verification = "PASS"

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        out_dir = output_root
        if not out_dir.is_absolute():
            out_dir = project_cwd / out_dir
        out_dir = (out_dir / problem).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        result_file = out_dir / f"{problem.lower()}_cycle_compressed_{stamp}.json"
        original_fit = saved.get(
            "fitness", saved.get("official_fitness", document.get("official_fitness"))
        )
        payload = {
            "algorithm": "exact repeated-state cycle erasure",
            "scenario": problem,
            "source_result": str(source_path),
            "source_commands": len(moves),
            "commands_removed": removed_commands,
            "repeated_full_states_erased": repeated_states,
            "commands": len(reduced_moves),
            "official_command_limit": command_limit,
            "correct_cubes": new_count,
            "incorrect_cubes": len(cube_types) - new_count,
            "all_positions_and_types_match_target": new_count == len(cube_types),
            "source_fitness": original_fit,
            "fitness": new_fitness,
            "fitness_verified_with_udp": True,
            "replay_status": verification,
            "verification_method": "official Initial replay plus udp.fitness",
            "chromosome": replay_tools.make_chromosome(reduced_moves).tolist(),
            "final_positions": replay_positions.tolist(),
        }
        with result_file.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))
        result_path = str(result_file)

    summary = {
        "algorithm": "exact repeated-state cycle erasure",
        "scenario": problem,
        "source_result": str(source_path),
        "source_replay_accepted": len(moves),
        "source_commands": len(moves),
        "source_exact_typed_placements": source_count,
        "repeated_full_states_erased": repeated_states,
        "commands_removed": removed_commands,
        "candidate_commands": len(reduced_moves),
        "candidate_exact_typed_placements": new_count,
        "candidate_fitness": new_fitness,
        "candidate_replay_status": verification,
        "candidate_result": result_path,
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out_dir = output_root
    if not out_dir.is_absolute():
        out_dir = project_cwd / out_dir
    out_dir = (out_dir / problem).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f"{problem.lower()}_cycle_summary_{stamp}.json"
    with summary_path.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False)
    summary["summary_file"] = str(summary_path)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Safely erase exact repeated simulator states from a result path."
    )
    parser.add_argument("--problem", choices=("ISS", "JWST", "Enterprise"), required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument(
        "--output-root", type=Path, default=ROOT / "results" / "path_cycle_compressor"
    )
    args = parser.parse_args()
    report = compress(args.problem, args.result, args.output_root)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
