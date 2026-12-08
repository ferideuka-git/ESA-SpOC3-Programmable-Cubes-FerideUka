"""Independently replay a saved ESA cube result and verify typed Targets."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parent
ESA_DIR = ROOT / "SpOC3-main" / "Challenge 3 Programmable Cubes"
sys.path.insert(0, str(ESA_DIR))

import occupied_target_chain_planner as replay_tools  # noqa: E402
from programmable_cubes_UDP import programmable_cubes_UDP  # noqa: E402


def _candidate(document: dict[str, Any]) -> dict[str, Any]:
    return document.get(
        "best_verified_official_result", document.get("best", document)
    )


def _typed_target_count(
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


def verify(problem: str, result_path: Path) -> dict[str, Any]:
    project_cwd = Path.cwd()
    result_path = result_path.expanduser()
    if not result_path.is_absolute():
        result_path = project_cwd / result_path
    result_path = result_path.resolve()
    document = json.loads(result_path.read_text(encoding="utf-8"))
    if str(document.get("scenario", problem)).lower() != problem.lower():
        raise ValueError("Result scenario does not match --problem.")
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
    replay_sim, accepted_count = replay_tools.replay(initial, moves)
    replay_positions = np.asarray(replay_sim.cube_position, dtype=np.int64)
    saved_positions = np.asarray(saved["final_positions"], dtype=np.int64)

    udp_raw = udp.fitness(replay_tools.make_chromosome(moves))
    official_fitness = float(np.asarray(udp_raw).reshape(-1)[0])
    udp_positions = np.asarray(udp.final_cube_positions, dtype=np.int64)
    typed_count = _typed_target_count(
        replay_positions, cube_types, targets, target_types
    )
    saved_count = saved.get(
        "correct_cubes",
        saved.get(
            "correct_positions",
            document.get("progress", {}).get("ending_exact_placements"),
        ),
    )
    saved_fitness = saved.get(
        "fitness", saved.get("official_fitness", document.get("official_fitness"))
    )
    command_count = len(moves)
    positions_match = bool(
        np.array_equal(replay_positions, saved_positions)
        and np.array_equal(replay_positions, udp_positions)
    )
    count_match = saved_count is not None and int(saved_count) == typed_count
    fitness_match = saved_fitness is not None and math.isclose(
        float(saved_fitness), official_fitness, rel_tol=1e-12, abs_tol=1e-12
    )
    target_sets = replay_tools.make_target_sets(
        targets,
        target_types,
        int(max(cube_types.max(), target_types.max())) + 1,
    )
    all_exact = (
        typed_count == len(cube_types)
        and len(targets) == len(cube_types)
        and len({tuple(map(int, p)) for p in replay_positions}) == len(cube_types)
        and all(
            tuple(map(int, p)) in target_sets[int(t)]
            for p, t in zip(replay_positions, cube_types)
        )
    )
    command_limit_ok = command_count <= command_limit
    commands_ok = accepted_count == command_count
    passed = all(
        (commands_ok, positions_match, count_match, fitness_match, command_limit_ok)
    )
    return {
        "scenario": problem,
        "result_file": str(result_path),
        "cube_count": len(cube_types),
        "typed_target_count": typed_count,
        "misplaced": len(cube_types) - typed_count,
        "commands": command_count,
        "command_limit": command_limit,
        "all_commands_accepted": commands_ok,
        "saved_and_udp_positions_match_replay": positions_match,
        "saved_count_matches": count_match,
        "saved_fitness": saved_fitness,
        "official_udp_fitness": official_fitness,
        "fitness_matches": fitness_match,
        "all_positions_and_types_match_target": all_exact,
        "verification_status": "PASS" if passed else "FAIL",
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Replay a result from official Initial and verify it with ESA UDP."
    )
    parser.add_argument("--problem", choices=("ISS", "JWST", "Enterprise"), required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.problem, args.result)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["verification_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
