"""Find and safely remove exact repeated-state loops from a saved ESA path.

The scan replays every source command through the official simulator. A loop is
removable only when the complete cube-position array repeats exactly; the
candidate is then independently replayed and compared with the original end
state before any result is saved.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
ESA_DIR = ROOT / "SpOC3-main" / "Challenge 3 Programmable Cubes"
sys.path.insert(0, str(ESA_DIR))

import occupied_target_chain_planner as replay_tools  # noqa: E402
from programmable_cubes_UDP import ProgrammableCubes, programmable_cubes_UDP  # noqa: E402
from search_deadline import SearchDeadline  # noqa: E402


def _candidate(doc: dict[str, Any]) -> dict[str, Any]:
    result = doc.get("best_verified_official_result", doc.get("best", doc))
    if not isinstance(result, dict) or "chromosome" not in result:
        raise ValueError("Result JSON has no chromosome.")
    return result


def _weighted_disjoint_cycles(cycles: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Choose non-overlapping [start-step, end-step) loops maximizing savings."""
    cycles = sorted(set(cycles), key=lambda interval: (interval[1], interval[0]))
    ends = [end for _, end in cycles]
    best = [0] * (len(cycles) + 1)
    take = [False] * len(cycles)
    predecessors: list[int] = []
    for i, (start, end) in enumerate(cycles):
        predecessor_count = bisect_right(ends, start, hi=i)
        predecessors.append(predecessor_count)
        with_cycle = end - start + best[predecessor_count]
        without_cycle = best[i]
        if with_cycle > without_cycle:
            best[i + 1] = with_cycle
            take[i] = True
        else:
            best[i + 1] = without_cycle

    chosen: list[tuple[int, int]] = []
    i = len(cycles)
    while i > 0:
        start, end = cycles[i - 1]
        if end - start + best[predecessors[i - 1]] > best[i - 1]:
            chosen.append((start, end))
            i = predecessors[i - 1]
        else:
            i -= 1
    chosen.reverse()
    return chosen


def compress(problem: str, result_path: Path, output_root: Path,
             time_limit_seconds: float) -> dict[str, Any]:
    started = perf_counter()
    deadline = SearchDeadline(time_limit_seconds)
    source_path = result_path.resolve()
    doc = json.loads(source_path.read_text(encoding="utf-8"))
    source = _candidate(doc)
    old_cwd = Path.cwd()
    try:
        import os

        os.chdir(ESA_DIR)
        udp = programmable_cubes_UDP(problem)
        data_path = Path(udp.setup["path"])
        initial = np.asarray(np.load(data_path / "Initial_Config.npy"), dtype=np.int64)
        cube_types = np.asarray(np.load(data_path / "Initial_Cube_Types.npy"), dtype=np.int64)
        targets = np.asarray(np.load(data_path / "Target_Config.npy"), dtype=np.int64)
        target_types = np.asarray(np.load(data_path / "Target_Cube_Types.npy"), dtype=np.int64)
        command_limit = int(udp.setup["max_cmds"])
        moves = replay_tools.parse_chromosome(source["chromosome"], command_limit)
        source_positions = np.asarray(source["final_positions"], dtype=np.int64)
        target_sets = replay_tools.make_target_sets(
            targets, target_types, int(max(cube_types.max(), target_types.max())) + 1
        )
        source_matches = replay_tools.exact_matches(source_positions, cube_types, target_sets)

        sim = ProgrammableCubes(initial.copy())
        first_seen: dict[bytes, tuple[int, np.ndarray]] = {
            sim.cube_position.tobytes(): (0, sim.cube_position.copy())
        }
        cycles: list[tuple[int, int]] = []
        accepted = 0
        source_replay_complete = True
        for move_index, (cube_id, move_id) in enumerate(moves):
            if move_index % 128 == 0 and deadline.expired:
                source_replay_complete = False
                break
            if sim.apply_single_update_step(cube_id, move_id, step=move_index) != 1:
                raise ValueError(f"Official replay rejected command {move_index}.")
            accepted += 1
            positions = np.asarray(sim.cube_position, dtype=np.int64)
            key = positions.tobytes()
            prior = first_seen.get(key)
            if prior is None:
                first_seen[key] = (move_index + 1, positions.copy())
            elif np.array_equal(prior[1], positions):
                cycles.append((prior[0], move_index + 1))
        if source_replay_complete and (accepted != len(moves) or not np.array_equal(sim.cube_position, source_positions)):
            raise ValueError("Source path did not replay to its saved final positions.")

        chosen = _weighted_disjoint_cycles(cycles) if source_replay_complete else []
        removed_steps = {i for start, end in chosen for i in range(start, end)}
        candidate_moves = [move for i, move in enumerate(moves) if i not in removed_steps]
        verified = False
        candidate_path: str | None = None
        fitness: float | None = None
        final_positions = source_positions
        candidate_replay_complete = False
        if removed_steps and deadline.remaining_seconds >= max(15.0, len(candidate_moves) / 1000.0 + 10.0):
            if len(candidate_moves) > command_limit:
                raise AssertionError("Candidate exceeds official command limit.")
            replay = ProgrammableCubes(initial.copy())
            candidate_accepted = 0
            candidate_replay_complete = True
            for step, (cube_id, move_id) in enumerate(candidate_moves):
                if step % 128 == 0 and deadline.expired:
                    candidate_replay_complete = False
                    break
                if replay.apply_single_update_step(cube_id, move_id, step=step) != 1:
                    raise ValueError(f"Candidate replay rejected command {step}.")
                candidate_accepted += 1
            final_positions = np.asarray(replay.cube_position, dtype=np.int64)
        if removed_steps and candidate_replay_complete:
            if candidate_accepted != len(candidate_moves):
                raise ValueError("Candidate replay did not accept every command.")
            if not np.array_equal(final_positions, source_positions):
                raise ValueError("Cycle deletion changed the original final configuration.")
            if replay_tools.exact_matches(final_positions, cube_types, target_sets) != source_matches:
                raise ValueError("Cycle deletion changed exact target placements.")
            raw_fitness = udp.fitness(replay_tools.make_chromosome(candidate_moves))
            fitness = float(np.asarray(raw_fitness).reshape(-1)[0])
            if not np.array_equal(np.asarray(udp.final_cube_positions, dtype=np.int64), final_positions):
                raise ValueError("UDP final positions differ from independent replay.")
            verified = True

            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
            out_dir = output_root if output_root.is_absolute() else old_cwd / output_root
            out_dir = (out_dir / problem).resolve()
            out_dir.mkdir(parents=True, exist_ok=True)
            candidate_file = out_dir / f"{problem.lower()}_cycle_compressed_{stamp}.json"
            payload = {
                "algorithm": "exact repeated-configuration cycle deletion",
                "scenario": problem,
                "source_result": str(source_path),
                "correct_cubes": source_matches,
                "incorrect_cubes": len(cube_types) - source_matches,
                "all_positions_and_types_match_target": source_matches == len(cube_types),
                "source_commands": len(moves),
                "commands_removed": len(removed_steps),
                "commands": len(candidate_moves),
                "official_command_limit": command_limit,
                "fitness": fitness,
                "chromosome": replay_tools.make_chromosome(candidate_moves).tolist(),
                "final_positions": final_positions.tolist(),
                "replay_status": "PASS; same final configuration",
                "independent_replay": True,
                "accepted_commands": candidate_accepted,
                "udp_positions_match": True,
                "fitness_matches_udp": True,
                "removed_cycles_steps": [list(interval) for interval in chosen],
            }
            with candidate_file.open("x", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))
            candidate_path = str(candidate_file)

        elapsed = perf_counter() - started
        summary = {
            "algorithm": "exact repeated-configuration cycle deletion",
            "scenario": problem,
            "source_result": str(source_path),
            "starting_exact_typed_placements": source_matches,
            "final_exact_typed_placements": source_matches,
            "source_commands": len(moves),
            "candidate_commands": len(candidate_moves) if verified else len(moves),
            "proposed_candidate_commands": len(candidate_moves) if chosen else len(moves),
            "verified_commands_removed": len(removed_steps) if verified else 0,
            "command_limit": command_limit,
            "all_source_commands_accepted": source_replay_complete and accepted == len(moves),
            "source_replay_complete": source_replay_complete,
            "source_commands_replayed": accepted,
            "repeated_state_cycles_found": len(cycles),
            "disjoint_cycles_selected": [list(interval) for interval in chosen],
            "candidate_replay_status": "PASS" if verified else (
                "TIME_LIMIT" if deadline.expired or (removed_steps and not candidate_replay_complete)
                else "NO_CYCLES_FOUND"
            ),
            "candidate_result": candidate_path,
            "elapsed_seconds": deadline.wall_elapsed_seconds,
            "monotonic_elapsed_seconds": deadline.monotonic_elapsed_seconds,
        }
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        out_dir = output_root if output_root.is_absolute() else old_cwd / output_root
        out_dir = (out_dir / problem).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_path = out_dir / f"{problem.lower()}_cycle_scan_{stamp}.json"
        with summary_path.open("x", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2, ensure_ascii=False)
        summary["summary_file"] = str(summary_path)
        return summary
    finally:
        os.chdir(old_cwd)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", choices=("JWST", "Enterprise"), required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "results" / "extreme_optimization_campaign_20261207" / "cycle_shortcuts",
    )
    parser.add_argument("--time-limit-seconds", type=float, default=300.0)
    args = parser.parse_args(argv)
    if args.time_limit_seconds <= 0:
        parser.error("time limit must be positive")
    print(json.dumps(compress(args.problem, args.result, args.output_root,
                              args.time_limit_seconds), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
