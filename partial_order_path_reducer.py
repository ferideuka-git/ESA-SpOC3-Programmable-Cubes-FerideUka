"""Cancel inverse cube moves across intervening actions when ESA replay proves equivalence.

For a source segment ``A, middle..., inverse(A)``, this reducer tries the
``middle...`` actions alone.  It deletes the inverse pair only when both
sequences are accepted by the official simulator and end in the same complete
position, neighbor, and surroundings state.  The full rewritten chromosome is
then independently replayed and checked with the official UDP fitness.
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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ESA_DIR))

import occupied_target_chain_planner as replay_tools  # noqa: E402
from programmable_cubes_UDP import ProgrammableCubes, programmable_cubes_UDP  # noqa: E402
from search_deadline import SearchDeadline  # noqa: E402


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def _same_simulator_state(a: ProgrammableCubes, b: ProgrammableCubes) -> bool:
    if not np.array_equal(a.cube_position, b.cube_position):
        return False
    for name in ("cube_neighbours", "cube_surroundings"):
        left, right = getattr(a, name), getattr(b, name)
        if len(left) != len(right):
            return False
        for x, y in zip(left, right):
            if set(map(int, np.asarray(x).tolist())) != set(map(int, np.asarray(y).tolist())):
                return False
    return True


def _candidate_by_start(moves: list[tuple[int, int]], max_span: int,
                        deadline: SearchDeadline) -> dict[int, int]:
    """Find consecutive per-cube inverse actions with only other-cube actions between."""
    events: dict[int, list[tuple[int, int]]] = {}
    for index, (cube, move) in enumerate(moves):
        if index % 128 == 0 and deadline.expired:
            raise TimeoutError("deadline during candidate ranking")
        events.setdefault(cube, []).append((index, move))
    candidates: dict[int, int] = {}
    checked = 0
    for cube_events in events.values():
        for (start, move), (end, next_move) in zip(cube_events, cube_events[1:]):
            checked += 1
            if checked % 128 == 0 and deadline.expired:
                raise TimeoutError("deadline during candidate ranking")
            span = end - start + 1
            if next_move == (move ^ 1) and 3 <= span <= max_span:
                # Every command between these two events belongs to another cube.
                candidates[start] = end
    return candidates


def _apply(sim: ProgrammableCubes, actions: list[tuple[int, int]], deadline: SearchDeadline,
           step_offset: int = 0) -> tuple[bool, int]:
    accepted = 0
    for offset, (cube, move) in enumerate(actions):
        if deadline.expired:
            return False, accepted
        if int(sim.apply_single_update_step(cube, move, step=step_offset + offset)) != 1:
            return False, accepted
        accepted += 1
    return True, accepted


def reduce_path(problem: str, source_path: Path, output_root: Path, *,
                max_span: int = 16, max_passes: int = 4,
                max_candidates_per_pass: int = 2500, min_savings: int = 8,
                time_limit_seconds: float = 120.0) -> dict[str, Any]:
    deadline = SearchDeadline(time_limit_seconds)
    project_cwd = Path.cwd()
    source_path = source_path.expanduser()
    if not source_path.is_absolute():
        source_path = project_cwd / source_path
    source_path = source_path.resolve()
    output_root = output_root.expanduser()
    if not output_root.is_absolute():
        output_root = project_cwd / output_root
    output_root = output_root.resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    partial_path = output_root / problem / f"{problem.lower()}_partial_order_partial_{stamp}.json"

    doc = json.loads(source_path.read_text(encoding="utf-8"))
    source = doc.get("best_verified_official_result", doc.get("best", doc))
    if str(source.get("scenario", problem)).lower() != problem.lower():
        raise ValueError("Source result scenario does not match the requested problem")
    moves = replay_tools.parse_chromosome(source["chromosome"], 1_000_000)
    source_positions = np.asarray(source["final_positions"], dtype=np.int64)

    old_cwd = Path.cwd()
    try:
        os.chdir(ESA_DIR)
        udp = programmable_cubes_UDP(problem)
        data = Path(udp.setup["path"])
        initial = np.asarray(np.load(data / "Initial_Config.npy"), dtype=np.int64)
        cube_types = np.asarray(np.load(data / "Initial_Cube_Types.npy"), dtype=np.int64)
        targets = np.asarray(np.load(data / "Target_Config.npy"), dtype=np.int64)
        target_types = np.asarray(np.load(data / "Target_Cube_Types.npy"), dtype=np.int64)
        command_limit = int(udp.setup["max_cmds"])
        target_sets = replay_tools.make_target_sets(
            targets, target_types, int(max(cube_types.max(), target_types.max())) + 1)
        starting_count = int(replay_tools.exact_matches(source_positions, cube_types, target_sets))

        current_moves = list(moves)
        accepted_rewrites: list[dict[str, Any]] = []
        pass_summaries: list[dict[str, Any]] = []
        total_candidates = 0
        stopped_reason = "no_partial_order_cancellations"

        for pass_index in range(max_passes):
            if deadline.expired:
                stopped_reason = "time_limit_before_pass"
                break
            try:
                candidates = _candidate_by_start(current_moves, max_span, deadline)
            except TimeoutError:
                partial = {"algorithm": "exact partial-order inverse cancellation",
                           "scenario": problem, "source_result": str(source_path),
                           "status": "TIME_LIMIT_DURING_CANDIDATE_RANKING",
                           "starting_commands": len(moves),
                           "verified_rewrites_so_far": accepted_rewrites,
                           "pass_summaries": pass_summaries,
                           "elapsed_seconds": deadline.wall_elapsed_seconds,
                           "monotonic_elapsed_seconds": deadline.monotonic_elapsed_seconds,
                           "time_limit_seconds": time_limit_seconds}
                _atomic_json(partial_path, partial)
                print(json.dumps({**partial, "partial_file": str(partial_path)}, indent=2), flush=True)
                return partial
            sim = ProgrammableCubes(initial.copy())
            output_moves: list[tuple[int, int]] = []
            index = 0
            accepted_this_pass = 0
            tested_this_pass = 0
            rejected_alt = 0
            pass_timed_out = False

            while index < len(current_moves):
                if index % 64 == 0 and deadline.expired:
                    pass_timed_out = True
                    stopped_reason = "time_limit_during_source_replay"
                    break
                end = candidates.get(index)
                if (end is not None and tested_this_pass < max_candidates_per_pass
                        and not deadline.expired):
                    tested_this_pass += 1
                    total_candidates += 1
                    middle = current_moves[index + 1:end]
                    start_positions = np.asarray(sim.cube_position, dtype=np.int64).copy()
                    original = ProgrammableCubes(start_positions.copy())
                    alternative = ProgrammableCubes(start_positions.copy())
                    old_ok, old_accepted = _apply(
                        original, current_moves[index:end + 1], deadline, index)
                    alt_ok, alt_accepted = _apply(alternative, middle, deadline, index + 1)
                    if deadline.expired:
                        pass_timed_out = True
                        stopped_reason = "time_limit_during_window_check"
                        break
                    if not old_ok or old_accepted != end - index + 1:
                        raise ValueError(f"Source segment failed at command {index}; source prefix changed")
                    equivalent = alt_ok and _same_simulator_state(original, alternative)
                    if equivalent:
                        main_ok, main_accepted = _apply(sim, middle, deadline, index + 1)
                        if not main_ok or main_accepted != len(middle):
                            raise RuntimeError("Verified alternative failed during streaming replay")
                        output_moves.extend(middle)
                        saving = end - index + 1 - len(middle)
                        accepted_this_pass += saving
                        accepted_rewrites.append({"pass": pass_index + 1,
                                                  "start": index, "end_exclusive": end + 1,
                                                  "cube": current_moves[index][0],
                                                  "removed_pair": [list(current_moves[index]),
                                                                   list(current_moves[end])],
                                                  "intervening_actions": [list(x) for x in middle],
                                                  "commands_saved": saving})
                        index = end + 1
                        if len(accepted_rewrites) % 4 == 0:
                            print(f"{problem}: exact partial-order cancellations="
                                  f"{len(accepted_rewrites)}, commands saved="
                                  f"{sum(x['commands_saved'] for x in accepted_rewrites)}", flush=True)
                        continue
                    rejected_alt += 1

                cube, move = current_moves[index]
                if int(sim.apply_single_update_step(cube, move, step=index)) != 1:
                    raise ValueError(f"Official replay rejected command {index}")
                output_moves.append((cube, move))
                index += 1

            pass_summaries.append({"pass": pass_index + 1,
                                   "source_commands": len(current_moves),
                                   "commands_after_pass": len(output_moves),
                                   "commands_saved": accepted_this_pass,
                                   "candidate_windows": len(candidates),
                                   "candidate_windows_tested": tested_this_pass,
                                   "non_equivalent_or_illegal_windows": rejected_alt,
                                   "source_commands_replayed": index,
                                   "timed_out": pass_timed_out})
            if pass_timed_out:
                partial = {"algorithm": "exact partial-order inverse cancellation",
                           "scenario": problem, "source_result": str(source_path),
                           "status": stopped_reason, "starting_commands": len(moves),
                           "source_commands_replayed": index,
                           "verified_rewrites_so_far": accepted_rewrites,
                           "pass_summaries": pass_summaries,
                           "elapsed_seconds": deadline.wall_elapsed_seconds,
                           "monotonic_elapsed_seconds": deadline.monotonic_elapsed_seconds,
                           "time_limit_seconds": time_limit_seconds}
                _atomic_json(partial_path, partial)
                print(json.dumps({**partial, "partial_file": str(partial_path)}, indent=2), flush=True)
                return partial
            if not np.array_equal(np.asarray(sim.cube_position), source_positions):
                raise ValueError("Pass output does not reproduce the source endpoint")
            if accepted_this_pass == 0:
                stopped_reason = "no_cancellations_in_pass"
                break
            current_moves = output_moves
            stopped_reason = "pass_limit_or_no_more_candidates"

        saved = len(moves) - len(current_moves)
        verification = "NOT_RUN_BELOW_MINIMUM_SAVINGS"
        candidate_path: str | None = None
        final_fitness: float | None = None
        final_count = starting_count
        if saved >= min_savings:
            reserve = max(25.0, len(current_moves) / 1000.0 + 10.0)
            if deadline.remaining_seconds < reserve:
                verification = "INSUFFICIENT_TIME_FOR_INDEPENDENT_REPLAY"
            elif len(current_moves) > command_limit:
                raise AssertionError("Rewritten chromosome exceeds the official command limit")
            else:
                replay = ProgrammableCubes(initial.copy())
                replay_ok = True
                for step, (cube, move) in enumerate(current_moves):
                    if step % 64 == 0 and deadline.expired:
                        replay_ok = False
                        verification = "TIME_LIMIT_DURING_INDEPENDENT_REPLAY"
                        break
                    if int(replay.apply_single_update_step(cube, move, step=step)) != 1:
                        raise ValueError(f"Independent replay rejected command {step}")
                if replay_ok:
                    final_positions = np.asarray(replay.cube_position, dtype=np.int64)
                    if not np.array_equal(final_positions, source_positions):
                        raise ValueError("Independent replay endpoint differs from source endpoint")
                    final_count = int(replay_tools.exact_matches(final_positions, cube_types, target_sets))
                    raw = udp.fitness(replay_tools.make_chromosome(current_moves))
                    final_fitness = float(np.asarray(raw).reshape(-1)[0])
                    if not np.array_equal(final_positions,
                                          np.asarray(udp.final_cube_positions, dtype=np.int64)):
                        raise ValueError("UDP final positions differ from independent replay")
                    if deadline.expired:
                        verification = "TIME_LIMIT_DURING_UDP_FITNESS"
                    else:
                        verification = "PASS"
                        result_dir = output_root / problem
                        result_dir.mkdir(parents=True, exist_ok=True)
                        result_file = result_dir / f"{problem.lower()}_partial_order_shortened_{stamp}.json"
                        payload = {"algorithm": "exact partial-order inverse cancellation",
                                   "scenario": problem, "source_result": str(source_path),
                                   "correct_cubes": final_count,
                                   "incorrect_cubes": len(cube_types) - final_count,
                                   "all_positions_and_types_match_target": final_count == len(cube_types),
                                   "commands": len(current_moves), "source_commands": len(moves),
                                   "commands_removed": saved, "official_command_limit": command_limit,
                                   "fitness": final_fitness,
                                   "chromosome": replay_tools.make_chromosome(current_moves).tolist(),
                                   "final_positions": final_positions.tolist(),
                                   "replay_status": "PASS", "independent_replay": True,
                                   "accepted_commands": len(current_moves),
                                   "saved_positions_match": True, "udp_positions_match": True,
                                   "fitness_matches_udp": True,
                                   "verified_cancellations": accepted_rewrites}
                        with result_file.open("x", encoding="utf-8") as stream:
                            json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))
                        candidate_path = str(result_file)

        summary = {"algorithm": "exact partial-order inverse cancellation",
                   "scenario": problem, "source_result": str(source_path),
                   "starting_exact_typed_placements": starting_count,
                   "final_exact_typed_placements": final_count,
                   "placement_gain": final_count - starting_count if verification == "PASS" else 0,
                   "source_commands": len(moves), "candidate_commands": len(current_moves),
                   "commands_saved": saved if verification == "PASS" else 0,
                   "minimum_savings_required": min_savings,
                   "max_span": max_span, "max_passes": max_passes,
                   "cancellation_count": len(accepted_rewrites),
                   "candidate_windows_tested": total_candidates,
                   "cancellations": accepted_rewrites, "passes": pass_summaries,
                   "verification": verification, "candidate_result": candidate_path,
                   "stop_reason": stopped_reason,
                   "elapsed_seconds": deadline.wall_elapsed_seconds,
                   "monotonic_elapsed_seconds": deadline.monotonic_elapsed_seconds,
                   "time_limit_seconds": time_limit_seconds}
        summary_path = output_root / problem / f"{problem.lower()}_partial_order_summary_{stamp}.json"
        _atomic_json(summary_path, summary)
        summary["summary_file"] = str(summary_path)
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        return summary
    finally:
        os.chdir(old_cwd)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", required=True, choices=("JWST", "Enterprise", "ISS"))
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--max-span", type=int, default=16)
    parser.add_argument("--max-passes", type=int, default=4)
    parser.add_argument("--max-candidates-per-pass", type=int, default=2500)
    parser.add_argument("--min-savings", type=int, default=8)
    parser.add_argument("--time-limit-seconds", type=float, default=120.0)
    args = parser.parse_args(argv)
    if min(args.max_span, args.max_passes, args.max_candidates_per_pass,
           args.min_savings, args.time_limit_seconds) <= 0:
        parser.error("all numeric limits must be positive")
    reduce_path(args.problem, args.result, args.output_root,
                max_span=args.max_span, max_passes=args.max_passes,
                max_candidates_per_pass=args.max_candidates_per_pass,
                min_savings=args.min_savings,
                time_limit_seconds=args.time_limit_seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
