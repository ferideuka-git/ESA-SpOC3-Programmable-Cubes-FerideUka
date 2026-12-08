"""Try restoring helpers after saved focus-to-target macros.

The script consumes only saved macros from a prior bounded experiment. It
replays each prefix from the verified warm start, then tries permutations of
the macros' moved helper cubes, routing each to any empty same-type Target.
Only a strictly higher exact typed-placement count is promoted.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import itertools
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
ESA_DIR = ROOT / "SpOC3-main" / "Challenge 3 Programmable Cubes"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ESA_DIR))

import occupied_target_chain_planner as replay_tools  # noqa: E402
import scaffold_mobility_search as scaffold  # noqa: E402
import two_scaffold_route_search as routes  # noqa: E402
from programmable_cubes_UDP import ProgrammableCubes, programmable_cubes_UDP  # noqa: E402
from search_deadline import SearchDeadline  # noqa: E402


def _exact_count(sim: ProgrammableCubes, cube_types: np.ndarray,
                 target_sets: list[set[tuple[int, int, int]]]) -> int:
    return int(replay_tools.exact_matches(np.asarray(sim.cube_position), cube_types, target_sets))


def _empty_goals(sim: ProgrammableCubes, cube: int, cube_types: np.ndarray,
                 targets: np.ndarray, target_types: np.ndarray) -> set[tuple[int, int, int]]:
    occupied = {tuple(map(int, p)) for p in sim.cube_position}
    typ = int(cube_types[cube])
    return {tuple(map(int, p)) for p, t in zip(targets, target_types)
            if int(t) == typ and tuple(map(int, p)) not in occupied}


def _save_candidate(
    source_moves: list[tuple[int, int]], macro: list[tuple[int, int]],
    source_positions: np.ndarray, expected_positions: np.ndarray,
    expected_count: int, cube_types: np.ndarray, target_sets: list[set[tuple[int,int,int]]],
    initial: np.ndarray, udp: Any, command_limit: int, deadline: SearchDeadline,
    output_dir: Path, focus: int, helper_order: list[int],
) -> tuple[dict[str, Any] | None, str]:
    full = source_moves + macro
    if len(full) > command_limit:
        return None, "command_limit"
    sim = ProgrammableCubes(initial.copy())
    for i, (cube, move) in enumerate(full):
        if i % 128 == 0 and deadline.expired:
            return None, "time_limit_during_replay"
        if int(sim.apply_single_update_step(cube, move, step=i)) != 1:
            return None, f"replay_rejected_at_{i}"
    final = np.asarray(sim.cube_position, dtype=np.int64)
    if not np.array_equal(final, expected_positions):
        return None, "macro_state_mismatch"
    count = _exact_count(sim, cube_types, target_sets)
    if count != expected_count or count <= _exact_count_from_positions(source_positions, cube_types, target_sets):
        return None, "no_strict_net_gain"
    fitness_raw = udp.fitness(replay_tools.make_chromosome(full))
    fitness = float(np.asarray(fitness_raw).reshape(-1)[0])
    if not np.array_equal(final, np.asarray(udp.final_cube_positions, dtype=np.int64)):
        return None, "udp_position_mismatch"
    if deadline.expired:
        return None, "time_limit_during_fitness"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    result_path = output_dir / f"enterprise_helper_restored_{stamp}.json"
    payload = {
        "algorithm": "helper restoration after a focus target macro",
        "scenario": "Enterprise", "correct_cubes": count,
        "incorrect_cubes": len(cube_types) - count,
        "all_positions_and_types_match_target": count == len(cube_types),
        "commands": len(full), "official_command_limit": command_limit,
        "fitness": fitness,
        "chromosome": replay_tools.make_chromosome(full).tolist(),
        "final_positions": final.tolist(), "replay_status": "PASS",
        "independent_replay": True, "accepted_commands": len(full),
        "saved_positions_match": True, "udp_positions_match": True,
        "fitness_matches_udp": True,
        "focus_cube": focus, "helper_restoration_order": helper_order,
        "appended_macro": [list(x) for x in macro],
    }
    with result_path.open("x", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    return {"path": str(result_path), "placements": count,
            "commands": len(full), "fitness": fitness}, "PASS"


def _exact_count_from_positions(positions: np.ndarray, cube_types: np.ndarray,
                                target_sets: list[set[tuple[int,int,int]]]) -> int:
    return int(replay_tools.exact_matches(positions, cube_types, target_sets))


def run(source_path: Path, route_summary: Path, output_root: Path,
        time_limit: float, route_seconds: float, route_nodes: int,
        route_depth: int) -> dict[str, Any]:
    deadline = SearchDeadline(time_limit)
    root = Path.cwd()
    if not source_path.is_absolute():
        source_path = root / source_path
    if not route_summary.is_absolute():
        route_summary = root / route_summary
    if not output_root.is_absolute():
        output_root = root / output_root
    source_path, route_summary, output_root = (source_path.resolve(), route_summary.resolve(), output_root.resolve())
    source_doc = json.loads(source_path.read_text(encoding="utf-8"))
    source = source_doc.get("best_verified_official_result", source_doc.get("best", source_doc))
    route_doc = json.loads(route_summary.read_text(encoding="utf-8"))
    scenario = str(source.get("scenario", source_doc.get("scenario", "")))
    if scenario != "Enterprise":
        raise ValueError("This restoration experiment is restricted to Enterprise")
    if Path(str(route_doc.get("start_result", ""))).resolve() != source_path:
        raise ValueError("Saved focus-route macros were not generated from this exact warm start")
    os.chdir(ESA_DIR)
    udp = programmable_cubes_UDP(scenario)
    data = Path(udp.setup["path"])
    initial = np.asarray(np.load(data / "Initial_Config.npy"), dtype=np.int64)
    cube_types = np.asarray(np.load(data / "Initial_Cube_Types.npy"), dtype=np.int64)
    targets = np.asarray(np.load(data / "Target_Config.npy"), dtype=np.int64)
    target_types = np.asarray(np.load(data / "Target_Cube_Types.npy"), dtype=np.int64)
    command_limit = int(udp.setup["max_cmds"])
    source_moves = replay_tools.parse_chromosome(source["chromosome"], command_limit)
    source_positions = np.asarray(source["final_positions"], dtype=np.int64)
    sim = ProgrammableCubes(initial.copy())
    for i, (cube, move) in enumerate(source_moves):
        if i % 128 == 0 and deadline.expired:
            break
        if int(sim.apply_single_update_step(cube, move, step=i)) != 1:
            raise ValueError(f"Warm-start replay rejected command {i}")
    if deadline.expired:
        raise TimeoutError("deadline during warm-start replay")
    if not np.array_equal(sim.cube_position, source_positions):
        raise ValueError("Warm-start replay does not match saved positions")
    target_sets = replay_tools.make_target_sets(
        targets, target_types, int(max(cube_types.max(), target_types.max())) + 1)
    baseline = _exact_count_from_positions(source_positions, cube_types, target_sets)
    command_limit = int(udp.setup["max_cmds"])
    verification_reserve = 18.0
    output_dir = output_root / "Enterprise"
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [r for r in route_doc.get("tests", [])
            if r.get("focus_route") and r.get("net_gain") == 0]
    records: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    for row in rows:
        if deadline.expired or deadline.remaining_seconds <= verification_reserve:
            break
        prefix = [tuple(map(int, a)) for a in row["prefix"]]
        focus = int(row["focus"])
        helper_path = [tuple(map(int, a)) for a in row["helper_path"]]
        focus_route = [tuple(map(int, a)) for a in row["focus_route"]]
        macro = prefix + helper_path + focus_route
        state = scaffold._clone_simulator(sim, deadline)
        if state is None:
            break
        valid = True
        for cube, move in macro:
            if not routes._reason(state, cube, move)[0] or int(state.apply_single_update_step(cube, move)) != 1:
                valid = False
                break
        if not valid:
            records.append({"focus": focus, "macro": [list(x) for x in macro],
                            "status": "saved_macro_failed_replay_from_baseline"})
            continue
        focus_at_target = tuple(map(int, state.cube_position[focus])) in target_sets[int(cube_types[focus])]
        if not focus_at_target:
            records.append({"focus": focus, "status": "focus_not_on_compatible_target_after_macro"})
            continue
        helpers = sorted({cube for cube, _ in prefix + helper_path if cube != focus})
        wrong_helpers = [h for h in helpers
                         if tuple(map(int, state.cube_position[h])) not in target_sets[int(cube_types[h])]]
        row_record = {"focus": focus, "macro": [list(x) for x in macro],
                      "focus_at_compatible_target": focus_at_target,
                      "helper_ids": helpers, "misplaced_helpers_after_macro": wrong_helpers,
                      "placements_after_focus_route": _exact_count(state, cube_types, target_sets),
                      "orders_tested": 0, "routes_found": 0, "best_count": baseline}
        if not wrong_helpers:
            row_record["status"] = "no_wrong_helper_to_restore"
            records.append(row_record)
            continue
        for order in itertools.permutations(wrong_helpers):
            if deadline.expired or deadline.remaining_seconds <= verification_reserve:
                break
            trial = scaffold._clone_simulator(state, deadline)
            if trial is None:
                break
            restore_actions: list[tuple[int,int]] = []
            order_ok = True
            for helper in order:
                if tuple(map(int, trial.cube_position[helper])) in target_sets[int(cube_types[helper])]:
                    continue
                goals = _empty_goals(trial, helper, cube_types, targets, target_types)
                if not goals:
                    order_ok = False
                    break
                child_deadline = deadline.child(min(route_seconds,
                                                    max(0.0, deadline.remaining_seconds - verification_reserve)))
                route, route_stats = routes._depth_first_cube_route(
                    trial, helper, goals, child_deadline, route_nodes, route_depth)
                record = {"helper": helper, "route": [list(x) for x in route] if route else None,
                          "route_stats": route_stats}
                row_record.setdefault("helper_route_trials", []).append(record)
                if route is None:
                    order_ok = False
                    break
                row_record["routes_found"] += 1
                for cube, move in route:
                    if int(trial.apply_single_update_step(cube, move)) != 1:
                        raise RuntimeError("Official simulator rejected a restoration route")
                    restore_actions.append((cube, move))
                if tuple(map(int, trial.cube_position[focus])) not in target_sets[int(cube_types[focus])]:
                    order_ok = False
                    break
                row_record["best_count"] = max(row_record["best_count"],
                                                _exact_count(trial, cube_types, target_sets))
            row_record["orders_tested"] += 1
            if not order_ok:
                continue
            count = _exact_count(trial, cube_types, target_sets)
            if count <= baseline:
                continue
            verified, status = _save_candidate(
                source_moves, macro + restore_actions, source_positions,
                np.asarray(trial.cube_position, dtype=np.int64), count,
                cube_types, target_sets, initial, udp, command_limit, deadline,
                output_dir, focus, list(order))
            row_record["independent_verification"] = status
            if verified is not None:
                row_record["verified_placements"] = verified["placements"]
                row_record["verified_result"] = verified["path"]
                if best is None or verified["placements"] > best["placements"]:
                    best = verified
        row_record["status"] = "gain_verified" if row_record.get("verified_result") else "no_net_gain_or_restore_route"
        records.append(row_record)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    summary_path = output_dir / f"enterprise_helper_restore_summary_{stamp}.json"
    summary = {"algorithm": "helper restoration after a focus target macro",
               "scenario": scenario, "source_result": str(source_path),
               "route_proposals": str(route_summary), "baseline_placements": baseline,
               "best_verified_placements": best["placements"] if best else baseline,
               "verified_net_gain": best["placements"]-baseline if best else 0,
               "best_verified_result": best["path"] if best else None,
               "best_verified_commands": best["commands"] if best else len(source_moves),
               "focus_macros_tested": records, "elapsed_seconds": deadline.wall_elapsed_seconds,
               "monotonic_elapsed_seconds": deadline.monotonic_elapsed_seconds,
               "deadline_expired": deadline.expired,
               "parameters": {"time_limit_seconds": time_limit,
                              "route_seconds": route_seconds,
                              "route_nodes": route_nodes,
                              "route_depth": route_depth}}
    with summary_path.open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    summary["summary_file"] = str(summary_path)
    print(json.dumps({k: summary[k] for k in ("baseline_placements", "best_verified_placements",
                                             "verified_net_gain", "best_verified_result",
                                             "best_verified_commands", "elapsed_seconds",
                                             "deadline_expired", "summary_file")}, indent=2))
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--route-summary", required=True, type=Path)
    p.add_argument("--output-root", required=True, type=Path)
    p.add_argument("--time-limit-seconds", type=float, default=60.0)
    p.add_argument("--route-seconds", type=float, default=0.4)
    p.add_argument("--route-nodes", type=int, default=1000)
    p.add_argument("--route-depth", type=int, default=12)
    a = p.parse_args()
    run(a.source, a.route_summary, a.output_root, a.time_limit_seconds,
        a.route_seconds, a.route_nodes, a.route_depth)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
