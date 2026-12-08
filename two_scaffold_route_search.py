"""Bounded two-scaffold then target-route search built on official transitions.

This tests a deeper continuation than scaffold_mobility_search: two coordinated
legal scaffold moves are applied before a focus cube routes to any empty
same-type Target. Intermediate scaffold states may lose a placement, but the
pair is only considered for this one-focus completion when its placement count
is at least the source count (otherwise one focus cube cannot yield a net gain).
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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ESA_DIR))

import scaffold_mobility_search as scaffold  # noqa: E402
import articulation_rewire_planner as replay_tools  # noqa: E402
from programmable_cubes_UDP import (  # noqa: E402
    ProgrammableCubes,
    check_connectivity_of_cubes,
    check_if_move_is_valid,
    programmable_cubes_UDP,
    scan_surrounding,
)
from search_deadline import SearchDeadline  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", choices=("JWST", "Enterprise"), required=True)
    parser.add_argument("--start-result", type=Path, required=True)
    parser.add_argument("--time-limit-seconds", type=float, default=150.0,
                        help="Hard end-to-end wall-clock budget, including warm-start replay.")
    parser.add_argument("--root-cube-offset", type=int, default=0)
    parser.add_argument("--root-proposal-limit", type=int, default=720)
    parser.add_argument("--first-scaffold-limit", type=int, default=4)
    parser.add_argument("--second-proposals-per-root", type=int, default=360)
    parser.add_argument("--pair-state-limit", type=int, default=5)
    parser.add_argument("--focus-cube-limit", type=int, default=6)
    parser.add_argument("--route-node-limit", type=int, default=300)
    parser.add_argument("--route-depth-limit", type=int, default=40)
    parser.add_argument("--route-time-limit-seconds", type=float, default=8.0)
    parser.add_argument("--route-engine", choices=("dfs", "bfs"), default="dfs")
    parser.add_argument(
        "--output-root", type=Path,
        default=ROOT / "results" / "extreme_optimization_campaign_20261207" / "two_scaffold_route",
    )
    args = parser.parse_args(argv)
    if args.time_limit_seconds <= 0 or args.route_time_limit_seconds <= 0:
        parser.error("time limits must be positive")
    if args.root_cube_offset < 0 or min(
        args.root_proposal_limit, args.first_scaffold_limit, args.second_proposals_per_root, args.pair_state_limit,
        args.focus_cube_limit, args.route_node_limit, args.route_depth_limit,
    ) < 1:
        parser.error("search limits must be positive")
    return args


def _save_partial_timeout(args: argparse.Namespace, source: Path, total: int,
                          replayed: int, deadline: SearchDeadline,
                          reason: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output_root = args.output_root.expanduser()
    if not output_root.is_absolute():
        output_root = ROOT / output_root
    out_dir = output_root.resolve() / args.problem / f"two_scaffold_timeout_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)
    summary_path = out_dir / f"{args.problem.lower()}_two_scaffold_route_summary.json"
    summary_path.write_text(json.dumps({
        "algorithm": "two-scaffold coordinated target-route search",
        "scenario": args.problem,
        "source_result": str(source),
        "parameters": {"time_limit_seconds": args.time_limit_seconds,
                       "deadline_scope": "end_to_end_dual_clock"},
        "search": {
            "stop_reason": reason,
            "source_replay_complete": replayed == total,
            "source_commands_total": total,
            "source_commands_replayed": replayed,
            "hard_wall_elapsed_seconds": deadline.wall_elapsed_seconds,
            "monotonic_elapsed_seconds": deadline.monotonic_elapsed_seconds,
            "counters": {}, "route_tests": [],
        },
        "best_verified_candidate": None,
    }, indent=2), encoding="utf-8")
    print(f"{args.problem}: stopped={reason}, summary={summary_path}", flush=True)
    return summary_path


def _reason(sim: ProgrammableCubes, cube_id: int, move_id: int) -> tuple[bool, str]:
    """Return legality and the exact first failed official precondition."""
    if not bool(check_connectivity_of_cubes(sim.cube_neighbours, cube_id)):
        return False, "connectivity"
    axis, direction = move_id // 2, move_id % 2
    surrounding = sim.cube_position[sim.cube_surroundings[cube_id]]
    occupancy = scan_surrounding(
        sim.cube_position[cube_id], sim.moveset.diffs_to_surrounding[axis], surrounding
    )
    legal, _pattern = check_if_move_is_valid(
        direction, occupancy, sim.moveset.move_pattern_mapping,
        sim.moveset.move_patterns_occupied, sim.moveset.move_patterns_empty,
    )
    return (True, "legal") if bool(legal) else (False, "pivot_geometry")


def _position_hash(positions: np.ndarray) -> bytes:
    return np.asarray(positions, dtype=np.int16).tobytes()


def _semantic_state_equal(a: ProgrammableCubes, b: ProgrammableCubes) -> bool:
    """Compare positions and cache memberships; list order is not semantic."""
    if not np.array_equal(a.cube_position, b.cube_position):
        return False
    for name in ("cube_neighbours", "cube_surroundings"):
        left, right = getattr(a, name), getattr(b, name)
        if len(left) != len(right):
            return False
        if any(sorted(map(int, np.asarray(x).tolist())) != sorted(map(int, np.asarray(y).tolist()))
               for x, y in zip(left, right)):
            return False
    return True


def _local_parent_snapshot(sim: ProgrammableCubes, cube_id: int) -> dict[str, Any]:
    """Capture just the state fields update_ensemble can change for this cube."""
    old_neighbors = set(map(int, np.asarray(sim.cube_neighbours[cube_id]).tolist()))
    old_surroundings = set(map(int, np.asarray(sim.cube_surroundings[cube_id]).tolist()))
    affected_before = old_neighbors | old_surroundings | {cube_id}
    caches = {
        i: (
            tuple(map(int, np.asarray(sim.cube_neighbours[i]).tolist())),
            tuple(map(int, np.asarray(sim.cube_surroundings[i]).tolist())),
        )
        for i in affected_before
    }
    return {
        "positions": sim.cube_position.copy(),
        "affected_before": affected_before,
        "caches": caches,
    }


def _undo_with_local_verification(
    sim: ProgrammableCubes, cube_id: int, move_id: int,
    snapshot: dict[str, Any], stats: dict[str, Any],
) -> None:
    """Undo a focus move and verify precisely the cache entries it can touch."""
    new_neighbors = set(map(int, np.asarray(sim.cube_neighbours[cube_id]).tolist()))
    new_surroundings = set(map(int, np.asarray(sim.cube_surroundings[cube_id]).tolist()))
    affected = snapshot["affected_before"] | new_neighbors | new_surroundings | {cube_id}
    expected: dict[int, tuple[set[int], set[int]]] = {}
    for i in affected:
        if i in snapshot["caches"]:
            old_n, old_s = snapshot["caches"][i]
            expected[i] = (set(old_n), set(old_s))
        else:
            # This cube entered the moving cube's neighborhood. Before the
            # forward transition, its only new relation was to cube_id.
            child_n = set(map(int, np.asarray(sim.cube_neighbours[i]).tolist()))
            child_s = set(map(int, np.asarray(sim.cube_surroundings[i]).tolist()))
            child_n.discard(cube_id)
            child_s.discard(cube_id)
            expected[i] = (child_n, child_s)
    inverse_status = int(sim.apply_single_update_step(cube_id, move_id ^ 1))
    stats["inverse_checks"] += 1
    restored = inverse_status == 1 and np.array_equal(sim.cube_position, snapshot["positions"])
    if restored:
        for i, (want_n, want_s) in expected.items():
            got_n = set(map(int, np.asarray(sim.cube_neighbours[i]).tolist()))
            got_s = set(map(int, np.asarray(sim.cube_surroundings[i]).tolist()))
            if got_n != want_n or got_s != want_s:
                restored = False
                break
    if not restored:
        sim.reset(snapshot["positions"].copy())
        stats["inverse_resets"] += 1
        if not np.array_equal(sim.cube_position, snapshot["positions"]):
            raise RuntimeError("Official reset failed to restore focus positions")
        for i, (want_n, want_s) in expected.items():
            if (set(map(int, np.asarray(sim.cube_neighbours[i]).tolist())) != want_n
                    or set(map(int, np.asarray(sim.cube_surroundings[i]).tolist())) != want_s):
                raise RuntimeError("Official reset failed local neighbor/surrounding verification")


def _depth_first_cube_route(
    sim: ProgrammableCubes,
    cube_id: int,
    goals: set[tuple[int, int, int]],
    deadline: SearchDeadline,
    node_limit: int,
    depth_limit: int,
) -> tuple[list[tuple[int, int]] | None, dict[str, Any]]:
    """Iterative-deepening DFS; mutates one simulator and undoes each edge.

    Every forward and inverse edge is still checked through the official
    simulator. If an inverse fails to restore the semantic state, reset() is
    used to reconstruct that node before search continues.
    """
    stats: dict[str, Any] = {
        "expanded": 0, "legal_transitions": 0, "rejected_transitions": 0,
        "unique_positions": 0, "inverse_checks": 0, "inverse_resets": 0,
        "stop_reason": "frontier_exhausted_or_budget",
    }
    if not goals:
        stats["stop_reason"] = "no_empty_compatible_target"
        return None, stats
    if tuple(map(int, sim.cube_position[cube_id])) in goals:
        stats["stop_reason"] = "already_at_goal"
        return [], stats
    path: list[tuple[int, int]] = []
    seen_all: set[tuple[int, int, int]] = set()
    stop = False

    def distance(position: np.ndarray) -> int:
        return min(int(np.abs(position - np.asarray(goal, dtype=np.int64)).sum()) for goal in goals)

    def visit(depth: int, depth_bound: int, best_depth: dict[tuple[int,int,int], int]) -> bool:
        nonlocal stop
        if deadline.expired or int(stats["expanded"]) >= node_limit:
            stop = True
            return False
        position = tuple(map(int, sim.cube_position[cube_id]))
        if position in goals:
            return True
        if depth >= depth_bound:
            return False
        previous = best_depth.get(position)
        if previous is not None and previous <= depth:
            return False
        best_depth[position] = depth
        seen_all.add(position)
        stats["expanded"] += 1
        parent_snapshot = _local_parent_snapshot(sim, cube_id)
        options: list[tuple[int, int, tuple[int,int,int]]] = []
        for move in range(6):
            if deadline.expired:
                stop = True
                break
            legal, _reason_text = _reason(sim, cube_id, move)
            if not legal:
                stats["rejected_transitions"] += 1
                continue
            status = int(sim.apply_single_update_step(cube_id, move))
            if status != 1:
                raise RuntimeError("Precondition check predicted legal move but simulator rejected it")
            stats["legal_transitions"] += 1
            next_position = tuple(map(int, sim.cube_position[cube_id]))
            options.append((-1 if next_position in goals else distance(sim.cube_position), move, next_position))
            _undo_with_local_verification(sim, cube_id, move, parent_snapshot, stats)
            if stop:
                break
        options.sort(key=lambda item: (item[0], item[1]))
        for _dist, move, expected_position in options:
            if stop or deadline.expired or int(stats["expanded"]) >= node_limit:
                stop = True
                break
            legal, _reason_text = _reason(sim, cube_id, move)
            branch_snapshot = _local_parent_snapshot(sim, cube_id)
            if not legal or int(sim.apply_single_update_step(cube_id, move)) != 1:
                raise RuntimeError("A recorded official child action failed during DFS continuation")
            stats["legal_transitions"] += 1
            if tuple(map(int, sim.cube_position[cube_id])) != expected_position:
                raise RuntimeError("DFS child position differs from its sampled transition")
            path.append((cube_id, move))
            found = visit(depth + 1, depth_bound, best_depth)
            if found:
                _undo_with_local_verification(sim, cube_id, move, branch_snapshot, stats)
                return True
            path.pop()
            _undo_with_local_verification(sim, cube_id, move, branch_snapshot, stats)
        return False

    for bound in range(1, depth_limit + 1):
        best_depth: dict[tuple[int,int,int], int] = {}
        if visit(0, bound, best_depth):
            stats["unique_positions"] = len(seen_all)
            stats["stop_reason"] = "target_route_found"
            return path.copy(), stats
        if stop:
            break
    stats["unique_positions"] = len(seen_all)
    if deadline.expired:
        stats["stop_reason"] = "time_limit"
    elif int(stats["expanded"]) >= node_limit:
        stats["stop_reason"] = "node_limit"
    return None, stats


def run(args: argparse.Namespace) -> Path:
    wall_start = perf_counter()
    campaign_deadline = SearchDeadline(args.time_limit_seconds)
    output_root = args.output_root.expanduser()
    if not output_root.is_absolute():
        output_root = Path.cwd() / output_root
    output_root = output_root.resolve()
    source = args.start_result.expanduser()
    if not source.is_absolute():
        source = Path.cwd() / source
    source = source.resolve()
    document = json.loads(source.read_text(encoding="utf-8"))
    if str(document.get("scenario", "")).lower() != args.problem.lower():
        raise ValueError("Start result scenario does not match --problem")
    saved = scaffold._candidate(document)

    os.chdir(ESA_DIR)
    udp = programmable_cubes_UDP(args.problem)
    data_dir = Path(udp.setup["path"])
    initial = np.asarray(np.load(data_dir / "Initial_Config.npy"), dtype=np.int64)
    cube_types = np.asarray(np.load(data_dir / "Initial_Cube_Types.npy"), dtype=np.int64)
    targets = np.asarray(np.load(data_dir / "Target_Config.npy"), dtype=np.int64)
    target_types = np.asarray(np.load(data_dir / "Target_Cube_Types.npy"), dtype=np.int64)
    command_limit = int(udp.setup["max_cmds"])
    source_moves = replay_tools._moves_from_chromosome(saved["chromosome"], command_limit)
    base = ProgrammableCubes(initial.copy())
    for step, (cube, move) in enumerate(source_moves):
        if step % 128 == 0 and campaign_deadline.expired:
            return _save_partial_timeout(args, source, len(source_moves), step,
                                         campaign_deadline, "deadline_during_warm_start_replay")
        if base.apply_single_update_step(cube, move, step=step) != 1:
            raise ValueError(f"Warm-start replay rejected command {step}")
    if campaign_deadline.expired:
        return _save_partial_timeout(args, source, len(source_moves), len(source_moves),
                                     campaign_deadline, "deadline_after_warm_start_replay")
    start = base.cube_position.copy()
    if not np.array_equal(start, np.asarray(saved["final_positions"], dtype=np.int64)):
        raise ValueError("Warm-start state differs from saved result")
    type_count = int(max(cube_types.max(), target_types.max())) + 1
    target_sets = replay_tools._target_sets(targets, target_types, type_count)
    base_graph = scaffold._face_graph_metrics(start)
    baseline_matches = replay_tools._matches(start, cube_types, target_sets)
    baseline_fitness = float(saved.get("fitness", 0.0))

    wrong = [i for i, pos in enumerate(start)
             if tuple(map(int, pos)) not in target_sets[int(cube_types[i])]]
    occupied = {tuple(map(int, pos)): i for i, pos in enumerate(start)}
    empty_targets = {tuple(map(int, pos)) for pos in targets} - set(occupied)
    target_neighbor_ids: set[int] = set()
    for target_index, (x, y, z) in enumerate(empty_targets):
        if target_index % 128 == 0 and campaign_deadline.expired:
            return _save_partial_timeout(args, source, len(source_moves), len(source_moves),
                                         campaign_deadline, "deadline_during_target_preprocessing")
        for p in ((x+1,y,z),(x-1,y,z),(x,y+1,z),(x,y-1,z),(x,y,z+1),(x,y,z-1)):
            if p in occupied:
                target_neighbor_ids.add(occupied[p])
    articulation_ids = replay_tools._articulation_ids(start)
    active_ids = sorted(set(wrong) | articulation_ids | target_neighbor_ids)
    offset = args.root_cube_offset % max(1, len(active_ids))
    cube_order = active_ids[offset:] + active_ids[:offset]
    deadline = campaign_deadline
    counters: dict[str, int] = {
        "root_action_proposals": 0, "root_legal_actions": 0,
        "second_action_proposals": 0, "second_legal_actions": 0,
        "second_rejected_connectivity": 0, "second_rejected_pivot_geometry": 0,
        "distinct_pair_states": 0, "pairs_meeting_nonloss_filter": 0,
        "focus_actions_tested": 0, "focus_legal_moves": 0,
        "focus_target_progress_moves": 0, "routes_tested": 0,
        "route_expanded": 0, "route_legal_transitions": 0,
        "route_rejected_transitions": 0, "routes_found": 0,
        "candidates_replay_verified": 0,
    }

    # Gather first scaffold moves from the complete verified source state.
    first_rows: list[dict[str, Any]] = []
    seen_first: set[bytes] = set()
    for cube in cube_order:
        for move in range(6):
            if counters["root_action_proposals"] >= args.root_proposal_limit or deadline.expired:
                break
            counters["root_action_proposals"] += 1
            legal, reason = _reason(base, cube, move)
            trial = scaffold._clone_simulator(base, deadline)
            if trial is None:
                break
            status = int(trial.apply_single_update_step(cube, move))
            if status != int(legal):
                raise RuntimeError("Official precondition prediction disagreed on first scaffold")
            if not legal:
                continue
            state = trial.cube_position.copy()
            key = _position_hash(state)
            if key in seen_first:
                continue
            seen_first.add(key)
            matches = replay_tools._matches(state, cube_types, target_sets)
            components, articulations, cycle_rank = scaffold._face_graph_metrics(state)
            first_rows.append({
                "action": [cube, move], "positions": state,
                "placements": matches, "articulation_count": articulations,
                "articulation_delta": articulations - len(articulation_ids),
                "cycle_rank": cycle_rank,
                "cycle_rank_delta": cycle_rank - base_graph[2],
                "components": components,
            })
            counters["root_legal_actions"] += 1
        if counters["root_action_proposals"] >= args.root_proposal_limit or deadline.expired:
            break
    first_rows.sort(key=lambda r: (
        -int(r["placements"]), int(r["articulation_delta"]),
        -int(r["cycle_rank_delta"]), r["action"],
    ))
    first_rows = first_rows[:args.first_scaffold_limit]

    # Explore second scaffold actions and retain a diverse set of full pair states.
    pair_by_hash: dict[bytes, dict[str, Any]] = {}
    pair_tests: list[dict[str, Any]] = []
    for first in first_rows:
        if deadline.expired:
            break
        first_cube, first_move = first["action"]
        parent = scaffold._clone_simulator(base, deadline)
        if parent is None:
            break
        if parent.apply_single_update_step(first_cube, first_move) != 1:
            raise RuntimeError("First scaffold failed replay")
        second_proposals = 0
        for helper_cube in cube_order:
            for helper_move in range(6):
                if second_proposals >= args.second_proposals_per_root or deadline.expired:
                    break
                second_proposals += 1
                counters["second_action_proposals"] += 1
                legal, reason = _reason(parent, helper_cube, helper_move)
                row: dict[str, Any] = {
                    "first_action": [first_cube, first_move],
                    "second_action": [helper_cube, helper_move],
                    "legal": legal, "rejection_reason": None if legal else reason,
                }
                trial = scaffold._clone_simulator(parent, deadline)
                if trial is None:
                    break
                status = int(trial.apply_single_update_step(helper_cube, helper_move))
                if status != int(legal):
                    raise RuntimeError("Official precondition prediction disagreed on second scaffold")
                if not legal:
                    if reason == "connectivity":
                        counters["second_rejected_connectivity"] += 1
                    else:
                        counters["second_rejected_pivot_geometry"] += 1
                    pair_tests.append(row)
                    continue
                counters["second_legal_actions"] += 1
                state = trial.cube_position.copy()
                key = _position_hash(state)
                row["state_hash_prefix"] = hashlib_sha(key)
                row["placements_after_pair"] = replay_tools._matches(state, cube_types, target_sets)
                if row["placements_after_pair"] >= baseline_matches:
                    counters["pairs_meeting_nonloss_filter"] += 1
                    components, articulations, cycle_rank = scaffold._face_graph_metrics(state)
                    row.update({
                        "components": components,
                        "articulation_count": articulations,
                        "cycle_rank": cycle_rank,
                        "net_placement_delta_after_pair": row["placements_after_pair"] - baseline_matches,
                    })
                    if key not in pair_by_hash:
                        pair_by_hash[key] = {
                            "first_action": [first_cube, first_move],
                            "second_action": [helper_cube, helper_move],
                            "positions": state,
                            "placements": row["placements_after_pair"],
                            "articulation_count": articulations,
                            "articulation_delta": articulations - len(articulation_ids),
                            "cycle_rank": cycle_rank,
                            "cycle_rank_delta": cycle_rank - base_graph[2],
                            "components": components,
                            "state_hash_prefix": row["state_hash_prefix"],
                        }
                pair_tests.append(row)
            if second_proposals >= args.second_proposals_per_root or deadline.expired:
                break

    pair_states = list(pair_by_hash.values())
    counters["distinct_pair_states"] = len(pair_states)
    pair_states.sort(key=lambda r: (
        -int(r["placements"]), int(r["articulation_delta"]),
        -int(r["cycle_rank_delta"]), r["first_action"], r["second_action"],
    ))
    pair_states = pair_states[:args.pair_state_limit]

    route_records: list[dict[str, Any]] = []
    best_candidate: dict[str, Any] | None = None
    for pair in pair_states:
        if deadline.expired:
            break
        prefix = [tuple(pair["first_action"]), tuple(pair["second_action"])]
        pair_sim = ProgrammableCubes(start.copy())
        for c, m in prefix:
            if pair_sim.apply_single_update_step(c, m) != 1:
                raise RuntimeError("Saved pair failed official revalidation")
        if not np.array_equal(pair_sim.cube_position, pair["positions"]):
            raise RuntimeError("Pair path and state disagree")
        occupied_after = {tuple(map(int, p)) for p in pair_sim.cube_position}
        focus_candidates: list[tuple[tuple[int, int, int, int], int, set[tuple[int,int,int]], int]] = []
        for cube in wrong:
            if deadline.expired:
                break
            if tuple(map(int, pair_sim.cube_position[cube])) in target_sets[int(cube_types[cube])]:
                continue
            goals = set(target_sets[int(cube_types[cube])]) - occupied_after
            if not goals:
                continue
            min_dist = min(int(np.abs(pair_sim.cube_position[cube] - np.asarray(g)).sum()) for g in goals)
            progress_moves = 0
            legal_moves = 0
            for move in range(6):
                if deadline.expired:
                    break
                counters["focus_actions_tested"] += 1
                legal, _ = _reason(pair_sim, cube, move)
                if not legal:
                    continue
                legal_moves += 1
                probe = scaffold._clone_simulator(pair_sim, deadline)
                if probe is None:
                    break
                if probe.apply_single_update_step(cube, move) != 1:
                    raise RuntimeError("Official precondition prediction disagreed on focus action")
                dest = tuple(map(int, probe.cube_position[cube]))
                after_dist = min(int(np.abs(probe.cube_position[cube] - np.asarray(g)).sum()) for g in goals)
                if after_dist < min_dist or dest in goals:
                    progress_moves += 1
            counters["focus_legal_moves"] += legal_moves
            counters["focus_target_progress_moves"] += progress_moves
            if legal_moves:
                # Prefer cubes with an immediately useful move, then shorter
                # geometric distance, then fewer empty targets (more constrained).
                focus_candidates.append(((0 if progress_moves else 1, min_dist, len(goals), cube), cube, goals, progress_moves))
            if deadline.expired:
                break
        focus_candidates.sort(key=lambda item: item[0])
        for score, focus_cube, goals, progress_moves in focus_candidates[:args.focus_cube_limit]:
            if deadline.expired:
                break
            row: dict[str, Any] = {
                "prefix": [[c,m] for c,m in prefix],
                "focus_cube": focus_cube,
                "empty_compatible_target_count": len(goals),
                "focus_has_immediate_target_progress_move": bool(progress_moves),
                "placements_after_pair": pair["placements"],
                "pair_structural_delta": {
                    "articulations": pair["articulation_delta"],
                    "cycle_rank": pair["cycle_rank_delta"],
                },
            }
            slack = command_limit - len(source_moves) - len(prefix)
            if slack <= 0:
                row["stop_reason"] = "no_command_budget_for_focus_route"
                route_records.append(row)
                continue
            counters["routes_tested"] += 1
            route_start = perf_counter()
            route_deadline = deadline.child(args.route_time_limit_seconds)
            route_search = (_depth_first_cube_route if args.route_engine == "dfs"
                            else scaffold._shortest_cube_route_to_any_target)
            route, route_stats = route_search(
                pair_sim, focus_cube, goals, route_deadline,
                args.route_node_limit, min(args.route_depth_limit, slack),
            )
            if not np.array_equal(pair_sim.cube_position, pair["positions"]):
                raise RuntimeError("Route search did not restore its complete input positions")
            row["route_elapsed_seconds"] = perf_counter() - route_start
            row["route_stats"] = route_stats
            counters["route_expanded"] += int(route_stats["expanded"])
            counters["route_legal_transitions"] += int(route_stats["legal_transitions"])
            counters["route_rejected_transitions"] += int(route_stats["rejected_transitions"])
            if route is None:
                row["stop_reason"] = route_stats["stop_reason"]
                route_records.append(row)
                continue
            counters["routes_found"] += 1
            combined = source_moves + prefix + route
            row["route_moves"] = [[c,m] for c,m in route]
            row["command_count"] = len(combined)
            verification_reserve = max(15.0, len(combined) / 1000.0 + 10.0)
            if deadline.remaining_seconds < verification_reserve:
                row["stop_reason"] = "insufficient_deadline_for_independent_replay"
                route_records.append(row)
                continue
            full_replay = ProgrammableCubes(initial.copy())
            replay_complete = True
            for step, (c,m) in enumerate(combined):
                if step % 128 == 0 and deadline.expired:
                    replay_complete = False
                    break
                if full_replay.apply_single_update_step(c,m,step=step) != 1:
                    raise RuntimeError(f"Full Initial replay rejected command {step}")
            if not replay_complete:
                row["stop_reason"] = "parent_deadline_expired_during_independent_replay"
                route_records.append(row)
                continue
            final_positions = full_replay.cube_position.copy()
            final_matches = replay_tools._matches(final_positions,cube_types,target_sets)
            row["final_correct_cubes"] = final_matches
            if final_matches <= baseline_matches:
                row["stop_reason"] = "route_without_strict_net_gain"
                route_records.append(row)
                continue
            if deadline.remaining_seconds < verification_reserve:
                row["stop_reason"] = "insufficient_deadline_for_official_fitness_verification"
                route_records.append(row)
                continue
            fitness = float(udp.fitness(replay_tools._chromosome(combined))[0])
            if deadline.expired:
                row["stop_reason"] = "deadline_expired_during_official_fitness_verification"
                route_records.append(row)
                continue
            if not np.array_equal(np.asarray(udp.final_cube_positions,dtype=np.int64),final_positions):
                raise RuntimeError("UDP final positions disagree with verified pair-route")
            counters["candidates_replay_verified"] += 1
            row["fitness"] = fitness
            row["stop_reason"] = "verified_net_placement_gain"
            candidate = {
                "algorithm":"two-scaffold coordinated target-route search",
                "scenario":args.problem,
                "source_result":str(source),
                "correct_cubes":final_matches,
                "incorrect_cubes":len(cube_types)-final_matches,
                "commands":len(combined),
                "official_command_limit":command_limit,
                "fitness":fitness,
                "all_positions_and_types_match_target":final_matches==len(cube_types),
                "macro_moves":[[c,m] for c,m in prefix+route],
                "chromosome":replay_tools._chromosome(combined).tolist(),
                "final_positions":final_positions.tolist(),
                "replay_status":"PASS",
                "verification":{"all_commands_accepted_by_official_simulator":True,
                    "independent_replay_from_Initial_pass":True,
                    "udp_positions_match_replay":True,"official_fitness":fitness,
                    "typed_target_matches":final_matches},
            }
            if (best_candidate is None or final_matches>best_candidate["correct_cubes"]
                    or (final_matches==best_candidate["correct_cubes"] and len(combined)<best_candidate["commands"])):
                best_candidate=candidate
            route_records.append(row)

    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out_dir=output_root/args.problem/f"two_scaffold_route_{stamp}"
    out_dir.mkdir(parents=True,exist_ok=False)
    payload={
        "algorithm":"two-scaffold coordinated target-route search",
        "scenario":args.problem,"source_result":str(source),
        "hypothesis":"A second legal scaffold relocation can resolve an interacting pivot/connectivity dependency that survives one scaffold move, after which a focus cube may route to any empty same-type Target.",
        "baseline":{"correct_cubes":baseline_matches,"commands":len(source_moves),"fitness":baseline_fitness,"misplaced_cubes":len(wrong),"active_cube_count":len(active_ids)},
        "parameters":{"time_limit_seconds":args.time_limit_seconds,"deadline_scope":"end_to_end_dual_clock","root_cube_offset":args.root_cube_offset,"root_proposal_limit":args.root_proposal_limit,"first_scaffold_limit":args.first_scaffold_limit,"second_proposals_per_root":args.second_proposals_per_root,"pair_state_limit":args.pair_state_limit,"focus_cube_limit":args.focus_cube_limit,"route_node_limit":args.route_node_limit,"route_depth_limit":args.route_depth_limit,"route_time_limit_seconds":args.route_time_limit_seconds,"route_engine":args.route_engine},
        "search":{"counters":counters,"first_scaffold_states":[{k:v for k,v in row.items() if k!="positions"} for row in first_rows],"second_action_tests":pair_tests,"retained_pair_states":[{k:v for k,v in row.items() if k!="positions"} for row in pair_states],"route_tests":route_records,"elapsed_seconds":campaign_deadline.wall_elapsed_seconds,"monotonic_elapsed_seconds":campaign_deadline.monotonic_elapsed_seconds,"stop_reason":"verified_gain" if best_candidate else ("time_limit" if deadline.expired else "bounded_pair_route_search_exhausted")},
        "best_verified_candidate":best_candidate,
    }
    summary=out_dir/f"{args.problem.lower()}_two_scaffold_route_summary.json"
    summary.write_text(json.dumps(payload,indent=2),encoding="utf-8")
    if best_candidate:
        (out_dir/f"{args.problem.lower()}_two_scaffold_route_candidate.json").write_text(json.dumps(best_candidate,indent=2),encoding="utf-8")
    print(f"{args.problem}: start={baseline_matches}, gain={best_candidate['correct_cubes']-baseline_matches if best_candidate else 0}, pair_states={counters['distinct_pair_states']}, routes={counters['routes_tested']}, elapsed={perf_counter()-wall_start:.1f}s, summary={summary}",flush=True)
    return summary


def hashlib_sha(value: bytes) -> str:
    # Short trace-friendly hash; full cube positions remain the authoritative key.
    import hashlib
    return hashlib.sha256(value).hexdigest()[:16]


def main(argv: list[str] | None = None) -> int:
    run(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
