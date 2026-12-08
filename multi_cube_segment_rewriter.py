"""Bounded exact-endpoint rewrites for short mixed-cube path segments.

Candidate windows contain 2-3 cube IDs. A depth-first search is restricted to
those cubes and seeks the exact full-state boundary assignment with fewer
commands. Every edge is applied through the official ESA simulator. Disjoint
replacements are combined only after a complete Initial-to-final replay.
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

ROOT = Path(__file__).resolve().parent
ESA_DIR = ROOT / "SpOC3-main" / "Challenge 3 Programmable Cubes"
sys.path.insert(0, str(ESA_DIR))

import occupied_target_chain_planner as replay_tools  # noqa: E402
import two_scaffold_route_search as route_tools  # noqa: E402
from programmable_cubes_UDP import ProgrammableCubes, programmable_cubes_UDP  # noqa: E402
from numba.typed import List  # noqa: E402
from search_deadline import SearchDeadline  # noqa: E402


def _clone(sim: ProgrammableCubes, deadline: SearchDeadline) -> ProgrammableCubes:
    clone = object.__new__(ProgrammableCubes)
    clone.cube_position = sim.cube_position.copy()
    clone.cube_neighbours = List()
    for i, items in enumerate(sim.cube_neighbours):
        if i % 128 == 0 and deadline.expired:
            raise TimeoutError
        clone.cube_neighbours.append(np.asarray(items).copy())
    clone.cube_surroundings = List()
    for i, items in enumerate(sim.cube_surroundings):
        if i % 128 == 0 and deadline.expired:
            raise TimeoutError
        clone.cube_surroundings.append(np.asarray(items).copy())
    clone.moveset = sim.moveset
    return clone


def _group_key(sim: ProgrammableCubes, cubes: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(int(v) for cube in cubes for v in sim.cube_position[cube])


def _lower_bound(sim: ProgrammableCubes, cubes: tuple[int, ...],
                 goals: tuple[tuple[int, int, int], ...]) -> int:
    # An ESA action moves only one cube and changes its Manhattan position by
    # at most two, so this is a safe lower bound for the selected group.
    total = 0
    for cube, goal in zip(cubes, goals):
        distance = int(np.abs(sim.cube_position[cube] - np.asarray(goal)).sum())
        total += (distance + 1) // 2
    return total


def _find_shorter_group_route(
    start: np.ndarray,
    cubes: tuple[int, ...],
    goals: tuple[tuple[int, int, int], ...],
    old_length: int,
    node_limit: int,
    deadline: SearchDeadline,
) -> tuple[list[tuple[int, int]] | None, dict[str, Any]]:
    stats: dict[str, Any] = {"expanded": 0, "legal": 0, "rejected": 0,
                             "unique_group_states": 0, "status": "exhausted"}
    if deadline.expired:
        stats["status"] = "time_limit"
        return None, stats
    try:
        root = ProgrammableCubes(start.copy())
    except Exception:
        raise
    path: list[tuple[int, int]] = []
    seen_union: set[tuple[int, ...]] = set()
    timed_out = False

    def visit(sim: ProgrammableCubes, depth: int, bound: int,
              best_depth: dict[tuple[int, ...], int]) -> list[tuple[int, int]] | None:
        nonlocal timed_out
        if deadline.expired or stats["expanded"] >= node_limit:
            timed_out = True
            return None
        if all(tuple(map(int, sim.cube_position[c])) == g
               for c, g in zip(cubes, goals)):
            return path.copy()
        if depth >= bound or depth + _lower_bound(sim, cubes, goals) > bound:
            return None
        key = _group_key(sim, cubes)
        old_depth = best_depth.get(key)
        if old_depth is not None and old_depth <= depth:
            return None
        best_depth[key] = depth
        seen_union.add(key)
        stats["expanded"] += 1
        for cube in cubes:
            for move in range(6):
                if deadline.expired:
                    timed_out = True
                    return None
                if path and path[-1][0] == cube and path[-1][1] == (move ^ 1):
                    continue
                predicted_legal, _reason = route_tools._reason(sim, cube, move)
                if not predicted_legal:
                    stats["rejected"] += 1
                    continue
                try:
                    child = _clone(sim, deadline)
                except TimeoutError:
                    timed_out = True
                    return None
                status = int(child.apply_single_update_step(cube, move))
                if status != 1:
                    raise RuntimeError(
                        "ESA precondition predicate predicted legal but the official "
                        "simulator rejected the transition"
                    )
                stats["legal"] += 1
                child_path_key = _group_key(child, cubes)
                if child_path_key == key:
                    continue
                path.append((cube, move))
                answer = visit(child, depth + 1, bound, best_depth)
                if answer is not None:
                    return answer
                path.pop()
                if timed_out or stats["expanded"] >= node_limit:
                    return None
        return None

    start_lb = _lower_bound(root, cubes, goals)
    for bound in range(start_lb, old_length):
        if deadline.expired or stats["expanded"] >= node_limit:
            timed_out = True
            break
        answer = visit(root, 0, bound, {})
        if answer is not None:
            stats["status"] = "shorter_group_route_found"
            stats["unique_group_states"] = len(seen_union)
            return answer, stats
        if timed_out:
            break
    stats["unique_group_states"] = len(seen_union)
    if deadline.expired:
        stats["status"] = "time_limit"
    elif stats["expanded"] >= node_limit:
        stats["status"] = "node_limit"
    return None, stats


def _windows(moves: list[tuple[int, int]], min_len: int, max_len: int,
             max_group: int, limit: int, deadline: SearchDeadline,
             initial: np.ndarray) -> tuple[list[dict[str, Any]], bool]:
    """Replay once; retain high-slack mixed-cube windows and their exact starts."""
    sim = ProgrammableCubes(initial.copy())
    history: dict[int, np.ndarray] = {0: sim.cube_position.copy()}
    best: list[dict[str, Any]] = []
    timed_out = False
    for index, (cube, move) in enumerate(moves):
        if index % 64 == 0 and deadline.expired:
            timed_out = True
            break
        if int(sim.apply_single_update_step(cube, move, step=index)) != 1:
            raise ValueError(f"Source path rejected at command {index}.")
        end = index + 1
        history[end] = sim.cube_position.copy()
        for length in range(min_len, min(max_len, end) + 1):
            start = end - length
            segment = moves[start:end]
            group = tuple(sorted({c for c, _ in segment}))
            if len(group) < 2 or len(group) > max_group:
                continue
            start_pos = history[start]
            end_pos = sim.cube_position
            goals = tuple(tuple(map(int, end_pos[c])) for c in group)
            lb = sum((int(np.abs(start_pos[c] - np.asarray(g)).sum()) + 1) // 2
                     for c, g in zip(group, goals))
            slack = length - lb
            if slack < 1:
                continue
            # The candidate key favors greater possible savings, then smaller
            # groups and shorter windows for tractable exact search.
            row = {"start": start, "end": end, "old_length": length,
                   "cubes": group, "goals": goals, "lower_bound": lb,
                   "theoretical_savings": slack,
                   "start_positions": start_pos.copy(),
                   "original_segment": segment}
            best.append(row)
            best.sort(key=lambda x: (-x["theoretical_savings"],
                                     len(x["cubes"]), x["old_length"], x["start"]))
            if len(best) > limit:
                best.pop()
        # Keep only states needed for future windows.
        history.pop(end - max_len - 1, None)
    return best, timed_out


def rewrite(problem: str, source_path: Path, output_root: Path,
            min_window: int, max_window: int, max_group: int,
            max_windows: int, nodes_per_window: int, total_nodes: int,
            time_limit: float) -> dict[str, Any]:
    deadline = SearchDeadline(time_limit)
    project_cwd = Path.cwd()
    source_path = source_path.expanduser()
    if not source_path.is_absolute():
        source_path = project_cwd / source_path
    source_path = source_path.resolve()
    document = json.loads(source_path.read_text(encoding="utf-8"))
    source = document.get("best_verified_official_result", document.get("best", document))
    if str(source.get("scenario", problem)).lower() != problem.lower():
        raise ValueError("Source result scenario mismatch")
    source_moves = replay_tools.parse_chromosome(source["chromosome"], 1000000)
    source_positions = np.asarray(source["final_positions"], dtype=np.int64)
    os.chdir(ESA_DIR)
    udp = programmable_cubes_UDP(problem)
    data_dir = Path(udp.setup["path"])
    initial = np.asarray(np.load(data_dir / "Initial_Config.npy"), dtype=np.int64)
    cube_types = np.asarray(np.load(data_dir / "Initial_Cube_Types.npy"), dtype=np.int64)
    targets = np.asarray(np.load(data_dir / "Target_Config.npy"), dtype=np.int64)
    target_types = np.asarray(np.load(data_dir / "Target_Cube_Types.npy"), dtype=np.int64)
    command_limit = int(udp.setup["max_cmds"])
    target_sets = replay_tools.make_target_sets(
        targets, target_types, int(max(cube_types.max(), target_types.max())) + 1)
    start_count = replay_tools.exact_matches(source_positions, cube_types, target_sets)

    candidates, setup_timeout = _windows(source_moves, min_window, max_window,
                                         max_group, max_windows, deadline, initial)
    # _windows replays the complete path, so validate its exact saved endpoint.
    source_replay = ProgrammableCubes(initial.copy())
    replay_ok = True
    # Independent endpoint check has its own deadline and is not skipped.
    for step, (cube, move) in enumerate(source_moves):
        if step % 128 == 0 and deadline.expired:
            replay_ok = False
            break
        if int(source_replay.apply_single_update_step(cube, move, step=step)) != 1:
            raise ValueError(f"Source path rejected at command {step}.")
    if replay_ok and not np.array_equal(source_replay.cube_position, source_positions):
        raise ValueError("Source path does not match its saved final positions.")

    tested: list[dict[str, Any]] = []
    replacements: list[dict[str, Any]] = []
    expanded = legal = rejected = 0
    verification_reserve = max(25.0, len(source_moves) / 1000.0 + 10.0)
    verification_guard = 5.0
    timed_out = setup_timeout or not replay_ok
    reserve_stop = False
    if replay_ok and not timed_out:
        for row in candidates:
            if (deadline.expired or expanded >= total_nodes
                    or deadline.remaining_seconds <= verification_reserve + verification_guard):
                timed_out = deadline.expired
                reserve_stop = not deadline.expired
                break
            if any(not (row["end"] <= r["start"] or row["start"] >= r["end"])
                   for r in replacements):
                continue
            route_deadline = deadline.child(min(
                0.75, max(0.0, deadline.remaining_seconds
                          - verification_reserve - verification_guard)))
            route, stats = _find_shorter_group_route(
                row["start_positions"], row["cubes"], row["goals"],
                row["old_length"], min(nodes_per_window, total_nodes-expanded),
                route_deadline)
            expanded += int(stats["expanded"])
            legal += int(stats["legal"])
            rejected += int(stats["rejected"])
            test = {k: v for k, v in row.items()
                    if k not in {"start_positions", "original_segment"}}
            test["route"] = [[c, m] for c, m in route] if route is not None else None
            test["expanded"] = stats["expanded"]
            test["legal"] = stats["legal"]
            test["rejected"] = stats["rejected"]
            test["search_status"] = stats["status"]
            tested.append(test)
            if route is not None and len(route) < row["old_length"]:
                replacements.append({"start": row["start"], "end": row["end"],
                                    "route": route,
                                    "old_length": row["old_length"]})
                print(f"{problem} group window [{row['start']},{row['end']}) "
                      f"{row['old_length']}->{len(route)}; expansions={expanded}",
                      flush=True)
            if deadline.expired:
                timed_out = True
                break

    rewritten = list(source_moves)
    for item in sorted(replacements, key=lambda x: x["start"], reverse=True):
        rewritten[item["start"]:item["end"]] = item["route"]
    saved = len(source_moves) - len(rewritten)
    verification = ("TIME_LIMIT_DURING_SOURCE_REPLAY" if not replay_ok
                    else "NO_SHORTER_GROUP_ROUTE")
    result_path = None
    final_fitness = None
    final_count = start_count
    candidate_positions = source_positions
    if saved > 0 and not deadline.expired and deadline.remaining_seconds >= verification_reserve:
        if len(rewritten) > command_limit:
            raise AssertionError("Candidate exceeds official command limit")
        final_sim = ProgrammableCubes(initial.copy())
        accepted = 0
        for step, (cube, move) in enumerate(rewritten):
            if step % 128 == 0 and deadline.expired:
                timed_out = True
                break
            if int(final_sim.apply_single_update_step(cube, move, step=step)) != 1:
                raise ValueError(f"Rewritten candidate rejected at command {step}.")
            accepted += 1
        if not deadline.expired and accepted == len(rewritten):
            candidate_positions = np.asarray(final_sim.cube_position, dtype=np.int64)
            if not np.array_equal(candidate_positions, source_positions):
                raise ValueError("Window replacement did not preserve exact final positions")
            final_count = replay_tools.exact_matches(candidate_positions, cube_types, target_sets)
            raw = udp.fitness(replay_tools.make_chromosome(rewritten))
            final_fitness = float(np.asarray(raw).reshape(-1)[0])
            udp_positions = np.asarray(udp.final_cube_positions, dtype=np.int64)
            if not np.array_equal(candidate_positions, udp_positions):
                raise ValueError("UDP positions do not match independent replay")
            if deadline.expired:
                verification = "TIME_LIMIT_DURING_FITNESS"
            else:
                verification = "PASS"
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
                out_dir = output_root.expanduser()
                if not out_dir.is_absolute():
                    out_dir = project_cwd / out_dir
                out_dir = (out_dir / problem).resolve()
                out_dir.mkdir(parents=True, exist_ok=True)
                result_path = out_dir / f"{problem.lower()}_group_shortened_{stamp}.json"
                payload = {
                    "algorithm": "exact mixed-cube segment rewriting",
                    "scenario": problem, "correct_cubes": final_count,
                    "incorrect_cubes": len(cube_types)-final_count,
                    "all_positions_and_types_match_target": final_count == len(cube_types),
                    "commands": len(rewritten), "source_commands": len(source_moves),
                    "commands_removed": saved, "official_command_limit": command_limit,
                    "fitness": final_fitness,
                    "chromosome": replay_tools.make_chromosome(rewritten).tolist(),
                    "final_positions": candidate_positions.tolist(),
                    "replay_status": "PASS", "independent_replay": True,
                    "accepted_commands": accepted, "saved_positions_match": True,
                    "udp_positions_match": True, "fitness_matches_udp": True,
                    "rewritten_segments": [
                        {"start": r["start"], "end": r["end"],
                         "old_length": r["old_length"], "new_length": len(r["route"]),
                         "route": [list(m) for m in r["route"]]}
                        for r in replacements],
                }
                with result_path.open("x", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    elif saved > 0:
        verification = "TIME_LIMIT_BEFORE_FINAL_REPLAY"

    out_root = output_root.expanduser()
    if not out_root.is_absolute():
        out_root = project_cwd / out_root
    out_dir = (out_root / problem).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    summary_path = out_dir / f"{problem.lower()}_group_rewrite_summary_{stamp}.json"
    summary = {
        "algorithm": "exact mixed-cube segment rewriting",
        "scenario": problem, "source_result": str(source_path),
        "starting_exact_typed_placements": start_count,
        "final_exact_typed_placements": final_count,
        "exact_placement_gain": final_count-start_count,
        "source_commands": len(source_moves),
        "candidate_commands": len(rewritten) if verification == "PASS" else len(source_moves),
        "commands_saved": saved if verification == "PASS" else 0,
        "candidate_windows": len(candidates), "windows_tested": len(tested),
        "tested_windows": tested, "expanded_states": expanded,
        "legal_transitions": legal, "rejected_transitions": rejected,
        "independent_replay_and_udp_fitness": verification,
        "candidate_result": str(result_path) if result_path else None,
        "deadline_seconds": time_limit,
        "elapsed_seconds": deadline.wall_elapsed_seconds,
        "monotonic_elapsed_seconds": deadline.monotonic_elapsed_seconds,
        "time_limit_exhausted": timed_out or deadline.expired,
        "search_stopped_for_verification_reserve": reserve_stop,
        "verification_reserve_seconds": verification_reserve,
        "verification_guard_seconds": verification_guard,
        "parameters": {"min_window": min_window, "max_window": max_window,
                       "max_group": max_group, "max_windows": max_windows,
                       "nodes_per_window": nodes_per_window,
                       "total_nodes": total_nodes},
    }
    with summary_path.open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    summary["summary_file"] = str(summary_path)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", required=True, choices=("JWST", "Enterprise", "ISS"))
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--min-window", type=int, default=4)
    parser.add_argument("--max-window", type=int, default=8)
    parser.add_argument("--max-group", type=int, default=3)
    parser.add_argument("--max-windows", type=int, default=100)
    parser.add_argument("--nodes-per-window", type=int, default=1000)
    parser.add_argument("--total-nodes", type=int, default=30000)
    parser.add_argument("--time-limit-seconds", type=float, default=120.0)
    a = parser.parse_args(argv)
    if a.time_limit_seconds <= 0 or a.min_window < 2 or a.max_window < a.min_window:
        parser.error("invalid window or time limits")
    rewrite(a.problem, a.result, a.output_root, a.min_window, a.max_window,
            a.max_group, a.max_windows, a.nodes_per_window, a.total_nodes,
            a.time_limit_seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
