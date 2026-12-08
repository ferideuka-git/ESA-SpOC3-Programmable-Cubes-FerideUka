"""Bounded third-helper continuation from retained Enterprise pair states.

This is a targeted continuation of a saved two-scaffold experiment, not a
fresh broad sweep. It tries one additional legal helper action around focus
cubes whose target-directed route search already had legal first moves, then
checks the complete focus route and the net typed-target count.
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

ROOT = Path(__file__).resolve().parent
ESA_DIR = ROOT / "SpOC3-main" / "Challenge 3 Programmable Cubes"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ESA_DIR))

import occupied_target_chain_planner as replay_tools  # noqa: E402
import scaffold_mobility_search as scaffold  # noqa: E402
import two_scaffold_route_search as routes  # noqa: E402
from programmable_cubes_UDP import ProgrammableCubes, programmable_cubes_UDP  # noqa: E402
from search_deadline import SearchDeadline  # noqa: E402


def _positions_hash(sim: ProgrammableCubes) -> bytes:
    return np.asarray(sim.cube_position, dtype=np.int16).tobytes()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def _matches(sim: ProgrammableCubes, cube_types: np.ndarray,
             target_sets: list[set[tuple[int, int, int]]]) -> int:
    return int(replay_tools.exact_matches(np.asarray(sim.cube_position), cube_types, target_sets))


def _goals(sim: ProgrammableCubes, focus: int, cube_types: np.ndarray,
           targets: np.ndarray, target_types: np.ndarray) -> set[tuple[int, int, int]]:
    occupied = {tuple(map(int, p)) for p in sim.cube_position}
    target_type = int(cube_types[focus])
    goal_list = [tuple(map(int, p)) for p, t in zip(targets, target_types)
                 if int(t) == target_type and tuple(map(int, p)) not in occupied]
    goal_list.sort(key=lambda p: (sum(abs(int(x)-y) for x, y in zip(sim.cube_position[focus], p)), p))
    return set(goal_list)


def _helper_pool(sim: ProgrammableCubes, focus: int,
                 goals: set[tuple[int, int, int]], cap: int) -> list[int]:
    current = tuple(map(int, sim.cube_position[focus]))
    nearest_goals = sorted(goals, key=lambda p: (sum(abs(a-b) for a,b in zip(current,p)), p))[:4]
    anchors = [current, *nearest_goals]
    ids = set(map(int, np.asarray(sim.cube_neighbours[focus]).tolist()))
    ids.update(map(int, np.asarray(sim.cube_surroundings[focus]).tolist()))
    ranked = []
    for cube, pos in enumerate(sim.cube_position):
        if cube == focus:
            continue
        distance = min(sum(abs(int(a)-b) for a,b in zip(pos, anchor)) for anchor in anchors)
        if distance <= 4 or cube in ids:
            ranked.append((distance, cube))
    ranked.sort()
    return [cube for _, cube in ranked[:cap]]


def _legal_focus_moves(sim: ProgrammableCubes, focus: int) -> set[int]:
    return {move for move in range(6) if routes._reason(sim, focus, move)[0]}


def _independent_verify(source_moves: list[tuple[int, int]], macro: list[tuple[int, int]],
                        expected_count: int, expected_final: np.ndarray,
                        command_limit: int, udp: Any, initial: np.ndarray,
                        cube_types: np.ndarray,
                        target_sets: list[set[tuple[int, int, int]]],
                        deadline: SearchDeadline) -> tuple[dict[str, Any] | None, str]:
    full = source_moves + macro
    if len(full) > command_limit:
        return None, "official_command_limit_exceeded"
    sim = ProgrammableCubes(initial.copy())
    for step, (cube, move) in enumerate(full):
        if step % 128 == 0 and deadline.expired:
            return None, "deadline_during_independent_replay"
        if int(sim.apply_single_update_step(cube, move, step=step)) != 1:
            return None, f"official_replay_rejected_{step}"
    final = np.asarray(sim.cube_position, dtype=np.int64)
    if not np.array_equal(final, expected_final):
        return None, "macro_simulator_state_mismatch"
    count = int(replay_tools.exact_matches(final, cube_types, target_sets))
    if count != expected_count:
        return None, "typed_target_count_mismatch"
    fitness_raw = udp.fitness(replay_tools.make_chromosome(full))
    fitness = float(np.asarray(fitness_raw).reshape(-1)[0])
    if not np.array_equal(final, np.asarray(udp.final_cube_positions, dtype=np.int64)):
        return None, "udp_positions_mismatch"
    if deadline.expired:
        return None, "deadline_during_udp_fitness"
    return {"moves": full, "positions": final, "placements": count,
            "fitness": fitness}, "PASS"


def run(start_result: Path, pair_summary: Path, output_root: Path,
        time_limit: float, helper_cap: int, beam_width: int,
        route_nodes: int, route_depth: int,
        focus_filter: set[int] | None = None) -> dict[str, Any]:
    deadline = SearchDeadline(time_limit)
    project_cwd = Path.cwd()
    if not start_result.is_absolute():
        start_result = project_cwd / start_result
    if not pair_summary.is_absolute():
        pair_summary = project_cwd / pair_summary
    if not output_root.is_absolute():
        output_root = project_cwd / output_root
    start_result = start_result.resolve()
    pair_summary = pair_summary.resolve()
    output_root = output_root.resolve()
    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    experiment_dir = output_root / "Enterprise" / f"three_helper_{run_stamp}"
    checkpoint_dir = experiment_dir / "checkpoints"
    checkpoint_paths: list[str] = []
    source_doc = json.loads(start_result.read_text(encoding="utf-8"))
    source = source_doc.get("best_verified_official_result", source_doc.get("best", source_doc))
    scenario = str(source.get("scenario", source_doc.get("scenario", "")))
    if not scenario:
        raise ValueError("Could not determine scenario from start result")
    if scenario != "Enterprise":
        raise ValueError("This bounded continuation is scoped to Enterprise")
    pair_doc = json.loads(pair_summary.read_text(encoding="utf-8"))
    if Path(str(pair_doc.get("source_result", ""))).resolve() != start_result:
        raise ValueError("Pair-state diagnostics were not generated from this exact starting result")
    os.chdir(ESA_DIR)
    udp = programmable_cubes_UDP(scenario)
    data = Path(udp.setup["path"])
    initial = np.asarray(np.load(data / "Initial_Config.npy"), dtype=np.int64)
    cube_types = np.asarray(np.load(data / "Initial_Cube_Types.npy"), dtype=np.int64)
    targets = np.asarray(np.load(data / "Target_Config.npy"), dtype=np.int64)
    target_types = np.asarray(np.load(data / "Target_Cube_Types.npy"), dtype=np.int64)
    command_limit = int(udp.setup["max_cmds"])
    source_moves = replay_tools.parse_chromosome(source["chromosome"], command_limit)
    base = ProgrammableCubes(initial.copy())
    for step, (cube, move) in enumerate(source_moves):
        if step % 128 == 0 and deadline.expired:
            break
        if int(base.apply_single_update_step(cube, move, step=step)) != 1:
            raise ValueError(f"Starting result rejected at command {step}")
    if deadline.expired:
        partial = {"algorithm": "third-helper target unlock continuation",
                   "scenario": scenario, "start_result": str(start_result),
                   "pair_diagnostic": str(pair_summary),
                   "status": "TIME_LIMIT_DURING_WARM_START_REPLAY",
                   "warm_start_commands": len(source_moves),
                   "warm_start_commands_replayed": step,
                   "elapsed_seconds": deadline.wall_elapsed_seconds,
                   "monotonic_elapsed_seconds": deadline.monotonic_elapsed_seconds,
                   "time_limit_seconds": time_limit}
        _atomic_json(experiment_dir / "partial_summary.json", partial)
        print(json.dumps(partial, indent=2), flush=True)
        return partial
    if not np.array_equal(base.cube_position, np.asarray(source["final_positions"], dtype=np.int64)):
        raise ValueError("Starting result does not match official replay")
    type_count = int(max(cube_types.max(), target_types.max())) + 1
    target_sets = replay_tools.make_target_sets(targets, target_types, type_count)
    baseline = _matches(base, cube_types, target_sets)
    pair_rows = pair_doc["search"]["route_tests"]
    focus_rows = []
    seen_pair_focus: set[tuple[Any, ...]] = set()
    for row in pair_rows:
        prefix = tuple(tuple(map(int, action)) for action in row["prefix"])
        focus = int(row["focus_cube"])
        key = (prefix, focus)
        if key not in seen_pair_focus:
            seen_pair_focus.add(key)
            focus_rows.append({"prefix": prefix, "focus": focus})
    if focus_filter:
        focus_rows = [row for row in focus_rows if row["focus"] in focus_filter]

    stats: dict[str, Any] = {
        "starting_placements": baseline, "pair_focus_cases": len(focus_rows),
        "helper_proposals": 0, "legal_helper_moves": 0,
        "rejected_helper_moves": 0, "unique_helper_states": 0,
        "helper_states_with_temporary_placement_loss": 0,
        "helper_states_without_placement_loss": 0,
        "route_attempts": 0, "routes_found": 0, "verified_gains": 0,
    }
    tests: list[dict[str, Any]] = []
    best_candidate: dict[str, Any] | None = None
    verification_reserve = max(20.0, len(source_moves) / 1000.0 + 8.0)

    for case in focus_rows:
        if deadline.expired or deadline.remaining_seconds <= verification_reserve + 3:
            break
        prefix = list(case["prefix"])
        pair_sim = scaffold._clone_simulator(base, deadline)
        if pair_sim is None:
            break
        pair_ok = True
        for cube, move in prefix:
            if not routes._reason(pair_sim, cube, move)[0] or int(pair_sim.apply_single_update_step(cube, move)) != 1:
                pair_ok = False
                break
        if not pair_ok:
            tests.append({"prefix": prefix, "focus": case["focus"], "status": "saved_pair_no_longer_replays"})
            continue
        focus = int(case["focus"])
        goals = _goals(pair_sim, focus, cube_types, targets, target_types)
        if not goals:
            tests.append({"prefix": prefix, "focus": focus, "status": "no_empty_same_type_target"})
            continue
        helpers = _helper_pool(pair_sim, focus, goals, helper_cap)
        root_legal = _legal_focus_moves(pair_sim, focus)
        beam: list[dict[str, Any]] = [{"sim": pair_sim, "path": [],
                                      "score": 0, "depth": 0}]
        visited = {_positions_hash(pair_sim)}
        case_record = {"prefix": [list(x) for x in prefix], "focus": focus,
                       "goal_count": len(goals), "nearest_goals": [list(g) for g in sorted(
                           goals, key=lambda p: (sum(abs(a-b) for a,b in zip(pair_sim.cube_position[focus],p)),p))[:4]],
                       "helper_pool_size": len(helpers), "root_legal_focus_moves": sorted(root_legal),
                       "depths": []}

        for depth in range(1, 4):
            if deadline.expired or deadline.remaining_seconds <= verification_reserve + 3:
                break
            children: list[dict[str, Any]] = []
            for parent in beam:
                parent_sim = parent["sim"]
                parent_path = parent["path"]
                # Recompute the dependency neighborhood at each depth. A
                # helper move can expose new nearby cubes and empty targets;
                # freezing the initial shortlist would miss that closure.
                parent_goals = _goals(parent_sim, focus, cube_types, targets, target_types)
                parent_helpers = set(_helper_pool(parent_sim, focus, parent_goals, helper_cap))
                parent_helpers.update(helpers)
                for helper in sorted(parent_helpers):
                    for move in range(6):
                        if deadline.expired or deadline.remaining_seconds <= verification_reserve + 3:
                            break
                        if parent_path and parent_path[-1] == (helper, move ^ 1):
                            continue
                        stats["helper_proposals"] += 1
                        allowed, reason = routes._reason(parent_sim, helper, move)
                        if not allowed:
                            stats["rejected_helper_moves"] += 1
                            continue
                        trial = scaffold._clone_simulator(parent_sim, deadline)
                        if trial is None:
                            break
                        if int(trial.apply_single_update_step(helper, move)) != 1:
                            raise RuntimeError("precondition prediction disagreed with official simulator")
                        stats["legal_helper_moves"] += 1
                        state_key = _positions_hash(trial)
                        if state_key in visited:
                            continue
                        visited.add(state_key)
                        stats["unique_helper_states"] += 1
                        legal_now = _legal_focus_moves(trial, focus)
                        newly_legal = len(legal_now - root_legal)
                        placement_now = _matches(trial, cube_types, target_sets)
                        placement_delta = placement_now - baseline
                        if placement_delta < 0:
                            stats["helper_states_with_temporary_placement_loss"] += 1
                        else:
                            stats["helper_states_without_placement_loss"] += 1
                        oldp = np.asarray(parent_sim.cube_position[helper], dtype=np.int64)
                        newp = np.asarray(trial.cube_position[helper], dtype=np.int64)
                        anchors = [tuple(map(int, trial.cube_position[focus])), *sorted(parent_goals)[:4]]
                        dist_change = min(sum(abs(int(a)-b) for a,b in zip(oldp, anchor)) for anchor in anchors) - min(
                            sum(abs(int(a)-b) for a,b in zip(newp, anchor)) for anchor in anchors)
                        score = 20 * newly_legal + 8 * placement_delta + dist_change
                        children.append({"sim": trial, "path": parent_path + [(helper, move)],
                                         "score": score, "depth": depth,
                                         "newly_legal_focus_moves": newly_legal,
                                         "placement_delta": placement_delta})
                        if placement_delta > 0:
                            macro = prefix + children[-1]["path"]
                            candidate_state = np.asarray(trial.cube_position, dtype=np.int64)
                            verified, status = _independent_verify(
                                source_moves, macro, placement_now, candidate_state,
                                command_limit, udp, initial, cube_types, target_sets, deadline)
                            tests.append({"prefix": [list(x) for x in prefix], "focus": focus,
                                          "third_helper": [helper, move], "route": [],
                                          "placement_delta": placement_delta,
                                          "verification": status})
                            if verified is not None:
                                stats["verified_gains"] += 1
                                cand = {"macro": macro, "positions": verified["positions"],
                                        "placements": verified["placements"], "fitness": verified["fitness"],
                                        "prefix": prefix, "focus": focus}
                                if best_candidate is None or cand["placements"] > best_candidate["placements"]:
                                    best_candidate = cand

            # Try goal-directed continuation from the most promising diverse
            # helper configurations before extending the closure another step.
            children.sort(key=lambda x: (-x["score"], -x.get("newly_legal_focus_moves", 0),
                                         -x.get("placement_delta", 0), len(x["path"])))
            next_beam: list[dict[str, Any]] = []
            beam_hashes: set[bytes] = set()
            for child in children:
                h = _positions_hash(child["sim"])
                if h in beam_hashes:
                    continue
                beam_hashes.add(h)
                next_beam.append(child)
                if len(next_beam) >= beam_width:
                    break
            case_record["depths"].append({"depth": depth, "generated": len(children),
                                           "retained": len(next_beam),
                                           "best_score": next_beam[0]["score"] if next_beam else None})
            checkpoint_path = checkpoint_dir / f"case_{focus}_{len(prefix)}_depth_{depth}.json"
            checkpoint_payload = {
                "scenario": scenario, "source_result": str(start_result),
                "pair_diagnostic": str(pair_summary), "focus_cube": focus,
                "pair_prefix": [list(x) for x in prefix], "depth": depth,
                "frontier": [{"positions": child["sim"].cube_position.tolist(),
                              "path_from_pair": [list(x) for x in child["path"]],
                              "score": child["score"],
                              "exact_placements": _matches(child["sim"], cube_types, target_sets)}
                             for child in next_beam],
                "visited_state_hashes_sha256": [hashlib.sha256(x).hexdigest()
                                                for x in sorted(visited)],
                "unique_visited_states": len(visited),
                "search_statistics": stats,
                "elapsed_seconds": deadline.wall_elapsed_seconds,
                "time_limit_seconds": time_limit,
            }
            _atomic_json(checkpoint_path, checkpoint_payload)
            checkpoint_paths.append(str(checkpoint_path))
            _atomic_json(experiment_dir / "partial_summary.json", {
                "algorithm": "third-helper target unlock continuation",
                "scenario": scenario, "start_result": str(start_result),
                "baseline_placements": baseline, "statistics": stats,
                "completed_focus_cases": tests, "active_case": case_record,
                "checkpoint_paths": checkpoint_paths,
                "elapsed_seconds": deadline.wall_elapsed_seconds,
                "time_limit_seconds": time_limit,
            })
            print(f"Enterprise focus={focus} helper_depth={depth} "
                  f"frontier={len(next_beam)} unique_group_states={len(visited)-1} "
                  f"helper_proposals={stats['helper_proposals']} "
                  f"verified_gain={stats['verified_gains']} "
                  f"checkpoint={checkpoint_path}", flush=True)

            for child in next_beam[:min(beam_width, 8)]:
                if deadline.expired or deadline.remaining_seconds <= verification_reserve + 3:
                    break
                child_goals = _goals(child["sim"], focus, cube_types, targets, target_types)
                if not child_goals:
                    continue
                route_deadline = deadline.child(min(0.20, max(0.0, deadline.remaining_seconds
                                                               - verification_reserve - 3)))
                route, route_stats = routes._depth_first_cube_route(
                    child["sim"], focus, child_goals, route_deadline,
                    route_nodes, route_depth)
                stats["route_attempts"] += 1
                if route is None:
                    continue
                stats["routes_found"] += 1
                result_sim = scaffold._clone_simulator(child["sim"], deadline)
                if result_sim is None:
                    break
                route_legal = True
                for cube, move in route:
                    if int(result_sim.apply_single_update_step(cube, move)) != 1:
                        route_legal = False
                        break
                if not route_legal:
                    raise RuntimeError("focus route failed official replay from its parent state")
                placement_now = _matches(result_sim, cube_types, target_sets)
                macro = prefix + child["path"] + route
                route_record = {"prefix": [list(x) for x in prefix], "focus": focus,
                                "helper_path": [list(x) for x in child["path"]],
                                "focus_route": [list(x) for x in route],
                                "placements_after_group": placement_now,
                                "net_gain": placement_now - baseline,
                                "route_stats": route_stats}
                tests.append(route_record)
                if placement_now <= baseline:
                    continue
                verified, status = _independent_verify(
                    source_moves, macro, placement_now,
                    np.asarray(result_sim.cube_position, dtype=np.int64), command_limit,
                    udp, initial, cube_types, target_sets, deadline)
                route_record["independent_verification"] = status
                if verified is not None:
                    stats["verified_gains"] += 1
                    cand = {"macro": macro, "positions": verified["positions"],
                            "placements": verified["placements"], "fitness": verified["fitness"],
                            "prefix": prefix, "focus": focus}
                    if best_candidate is None or cand["placements"] > best_candidate["placements"]:
                        best_candidate = cand
            beam = next_beam
            if not beam:
                break
        case_record["unique_helper_states"] = len(visited) - 1
        tests.append(case_record)

    result_path = None
    if best_candidate is not None:
        experiment_dir.mkdir(parents=True, exist_ok=True)
        result_path = experiment_dir / f"enterprise_three_helper_{run_stamp}.json"
        full_moves = source_moves + best_candidate["macro"]
        payload = {
            "algorithm": "third-helper target unlock continuation",
            "scenario": scenario,
            "source_result": str(start_result),
            "correct_cubes": best_candidate["placements"],
            "incorrect_cubes": len(cube_types)-best_candidate["placements"],
            "all_positions_and_types_match_target": best_candidate["placements"] == len(cube_types),
            "commands": len(full_moves), "official_command_limit": command_limit,
            "fitness": best_candidate["fitness"],
            "chromosome": replay_tools.make_chromosome(full_moves).tolist(),
            "final_positions": best_candidate["positions"].tolist(),
            "replay_status": "PASS", "independent_replay": True,
            "accepted_commands": len(full_moves), "udp_positions_match": True,
            "fitness_matches_udp": True,
            "macro": [list(x) for x in best_candidate["macro"]],
            "focus_cube": best_candidate["focus"],
            "pair_prefix": [list(x) for x in best_candidate["prefix"]],
        }
        with result_path.open("x", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))

    experiment_dir.mkdir(parents=True, exist_ok=True)
    summary_path = experiment_dir / f"enterprise_three_helper_summary_{run_stamp}.json"
    summary = {"algorithm": "third-helper target unlock continuation",
               "scenario": scenario, "start_result": str(start_result),
               "pair_diagnostic": str(pair_summary), "baseline_placements": baseline,
               "best_verified_placements": best_candidate["placements"] if best_candidate else baseline,
               "verified_net_gain": best_candidate["placements"]-baseline if best_candidate else 0,
               "best_verified_commands": len(source_moves)+len(best_candidate["macro"]) if best_candidate else len(source_moves),
               "best_verified_result": str(result_path) if result_path else None,
               "statistics": stats, "tests": tests,
               "checkpoint_paths": checkpoint_paths,
               "time_limit_seconds": time_limit,
               "elapsed_seconds": deadline.wall_elapsed_seconds,
               "monotonic_elapsed_seconds": deadline.monotonic_elapsed_seconds,
               "deadline_expired": deadline.expired,
               "verification_reserve_seconds": verification_reserve,
               "parameters": {"helper_cap": helper_cap, "beam_width": beam_width,
                              "route_nodes": route_nodes, "route_depth": route_depth,
                              "focus_filter": sorted(focus_filter) if focus_filter else None}}
    with summary_path.open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    summary["summary_file"] = str(summary_path)
    print(json.dumps({k: summary[k] for k in ("baseline_placements", "best_verified_placements",
                                             "verified_net_gain", "best_verified_commands",
                                             "best_verified_result", "statistics",
                                             "elapsed_seconds", "deadline_expired", "summary_file")},
                     indent=2, ensure_ascii=False))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-result", required=True, type=Path)
    parser.add_argument("--pair-summary", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--time-limit-seconds", type=float, default=90.0)
    parser.add_argument("--helper-cap", type=int, default=48)
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--route-nodes", type=int, default=300)
    parser.add_argument("--route-depth", type=int, default=24)
    parser.add_argument("--focus-ids", type=str, default="",
                        help="Optional comma-separated focus cube IDs, e.g. 1239,1365")
    a = parser.parse_args()
    focus_filter = {int(x) for x in a.focus_ids.split(",") if x.strip()} or None
    run(a.start_result, a.pair_summary, a.output_root, a.time_limit_seconds,
        a.helper_cap, a.beam_width, a.route_nodes, a.route_depth, focus_filter)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
