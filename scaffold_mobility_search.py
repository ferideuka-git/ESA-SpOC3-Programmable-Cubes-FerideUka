"""Search short scaffold-rewiring prefixes that unlock exact Target moves.

Unlike target-first local routing, this bounded search first looks for legal
moves that add redundant face contacts or reduce articulation points. It then
tests whether those exact simulator states make a previously blocked or
target-progressing move available. Candidate prefixes are never promoted from
heuristics alone; a strict placement gain is replayed from Initial and checked
with the official UDP before it is saved.
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np
from numba.typed import List as NumbaList

ROOT = Path(__file__).resolve().parent
ESA_DIR = ROOT / "SpOC3-main" / "Challenge 3 Programmable Cubes"
sys.path.insert(0, str(ESA_DIR))
sys.path.insert(0, str(ROOT))

import articulation_rewire_planner as replay_tools  # noqa: E402
from programmable_cubes_UDP import (  # noqa: E402
    ProgrammableCubes,
    check_connectivity_of_cubes,
    check_if_move_is_valid,
    programmable_cubes_UDP,
    scan_surrounding,
)
from search_deadline import SearchDeadline  # noqa: E402
import articulation_rewire_planner as graph_tools  # noqa: E402

PROBLEMS = ("JWST", "Enterprise")
DEFAULT_STARTS = {
    "JWST": ROOT / "results/exact_target_placement/JWST/macro_search/jwst_534_verified_direct_move_20261207T181943_909968Z.json",
    "Enterprise": ROOT / "results/exact_target_placement/Enterprise/macro_search/enterprise_1236_verified_20261207T154728_685599Z.json",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", choices=PROBLEMS, required=True)
    parser.add_argument("--start-result", type=Path, default=None)
    parser.add_argument("--time-limit-seconds", type=float, default=120.0,
                        help="Hard end-to-end wall-clock budget, including warm-start setup and search.")
    parser.add_argument("--max-root-proposals", type=int, default=5000)
    parser.add_argument("--root-cube-offset", type=int, default=0,
                        help="Start index in the sorted active-cube list; useful for disjoint bounded slices.")
    parser.add_argument("--top-scaffold-states", type=int, default=16)
    parser.add_argument("--focus-proposals-per-state", type=int, default=4000)
    parser.add_argument("--route-focus-limit", type=int, default=12)
    parser.add_argument("--route-node-limit", type=int, default=350)
    parser.add_argument("--route-depth-limit", type=int, default=24)
    parser.add_argument("--route-time-limit-seconds", type=float, default=15.0,
                        help="Per-focus route-search cap, also bounded by the global search deadline.")
    parser.add_argument("--output-root", type=Path,
                        default=ROOT / "results" / "extreme_optimization_campaign_20261207" / "scaffold_mobility")
    args = parser.parse_args(argv)
    if args.time_limit_seconds <= 0 or args.route_time_limit_seconds <= 0 or args.root_cube_offset < 0 or min(args.max_root_proposals,
            args.top_scaffold_states, args.focus_proposals_per_state,
            args.route_focus_limit, args.route_node_limit, args.route_depth_limit) < 1:
        parser.error("time and search limits must be positive")
    return args


def _candidate(document: dict[str, Any]) -> dict[str, Any]:
    best = document.get("best", document.get("best_verified_official_result"))
    if best is None and "chromosome" in document and "final_positions" in document:
        best = document
    if not isinstance(best, dict):
        raise ValueError("Source JSON has no recognized best-result record.")
    return best


def _face_graph_metrics(positions: np.ndarray) -> tuple[int, int, int]:
    """Return component count, articulation count and cycle rank of face graph."""
    occupancy = {tuple(map(int, p)): i for i, p in enumerate(positions)}
    n = len(positions)
    edges = 0
    adjacency: list[list[int]] = [[] for _ in range(n)]
    for i, point in enumerate(positions):
        x, y, z = map(int, point)
        for q in ((x + 1, y, z), (x, y + 1, z), (x, y, z + 1)):
            j = occupancy.get(q)
            if j is not None:
                adjacency[i].append(j)
                adjacency[j].append(i)
                edges += 1
    components = 0
    seen: set[int] = set()
    for root in range(n):
        if root in seen:
            continue
        components += 1
        stack = [root]
        seen.add(root)
        while stack:
            u = stack.pop()
            for v in adjacency[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
    articulation_count = len(graph_tools._articulation_ids(positions))
    cycle_rank = edges - n + components
    return components, articulation_count, cycle_rank


def _clone_simulator(
    sim: ProgrammableCubes, deadline: SearchDeadline | None = None
) -> ProgrammableCubes | None:
    clone = object.__new__(ProgrammableCubes)
    clone.cube_position = sim.cube_position.copy()
    clone.cube_neighbours = NumbaList()
    for index, values in enumerate(sim.cube_neighbours):
        if index % 128 == 0 and deadline is not None and deadline.expired:
            return None
        clone.cube_neighbours.append(np.asarray(values).copy())
    clone.cube_surroundings = NumbaList()
    for index, values in enumerate(sim.cube_surroundings):
        if index % 128 == 0 and deadline is not None and deadline.expired:
            return None
        clone.cube_surroundings.append(np.asarray(values).copy())
    clone.moveset = sim.moveset
    return clone


def _official_preconditions_allow(sim: ProgrammableCubes, cube_id: int, move_id: int) -> bool:
    """Evaluate the same two official preconditions before paying for a clone."""
    if not bool(check_connectivity_of_cubes(sim.cube_neighbours, cube_id)):
        return False
    axis, direction = move_id // 2, move_id % 2
    surroundings = sim.cube_position[sim.cube_surroundings[cube_id]]
    occupancy = scan_surrounding(
        sim.cube_position[cube_id], sim.moveset.diffs_to_surrounding[axis], surroundings
    )
    legal, _pattern = check_if_move_is_valid(
        direction, occupancy, sim.moveset.move_pattern_mapping,
        sim.moveset.move_patterns_occupied, sim.moveset.move_patterns_empty,
    )
    return bool(legal)


def _shortest_cube_route_to_any_target(
    start_sim: ProgrammableCubes,
    cube_id: int,
    goals: set[tuple[int, int, int]],
    deadline: SearchDeadline,
    node_limit: int,
    depth_limit: int,
) -> tuple[list[tuple[int, int]] | None, dict[str, int | str]]:
    """BFS one focus cube to any empty same-type target with all others fixed."""
    stats: dict[str, int | str] = {
        "expanded": 0, "legal_transitions": 0, "rejected_transitions": 0,
        "unique_positions": 1, "stop_reason": "frontier_exhausted_or_budget",
    }
    start = tuple(map(int, start_sim.cube_position[cube_id]))
    if start in goals:
        stats["stop_reason"] = "already_at_goal"
        return [], stats
    if not goals:
        stats["stop_reason"] = "no_empty_compatible_target"
        return None, stats
    states = [start]
    parents = [-1]
    parent_moves = [-1]
    depths = [0]
    seen = {start: 0}
    queue = deque([0])
    initial_clone = _clone_simulator(start_sim, deadline)
    if initial_clone is None:
        stats["stop_reason"] = "time_limit"
        return None, stats
    sim_nodes = {0: initial_clone}
    while queue and int(stats["expanded"]) < node_limit and not deadline.expired:
        node = queue.popleft()
        depth = depths[node]
        if depth >= depth_limit:
            continue
        parent_sim = sim_nodes.pop(node)
        stats["expanded"] = int(stats["expanded"]) + 1
        for move_id in range(6):
            if deadline.expired:
                break
            # Legality is state-dependent, so classify against the complete
            # current simulator state. Only legal edges need a full state copy.
            if not _official_preconditions_allow(parent_sim, cube_id, move_id):
                stats["rejected_transitions"] = int(stats["rejected_transitions"]) + 1
                continue
            trial = _clone_simulator(parent_sim, deadline)
            if trial is None:
                stats["stop_reason"] = "time_limit"
                return None, stats
            status = int(trial.apply_single_update_step(cube_id, move_id))
            if status != 1:
                raise RuntimeError("Official precondition classifier predicted a legal edge rejected by apply_single_update_step.")
            stats["legal_transitions"] = int(stats["legal_transitions"]) + 1
            next_position = tuple(map(int, trial.cube_position[cube_id]))
            if next_position in seen:
                continue
            new_index = len(states)
            seen[next_position] = new_index
            states.append(next_position)
            parents.append(node)
            parent_moves.append(move_id)
            depths.append(depth + 1)
            stats["unique_positions"] = len(states)
            if next_position in goals:
                route: list[tuple[int, int]] = []
                cursor = new_index
                while parents[cursor] != -1:
                    route.append((cube_id, parent_moves[cursor]))
                    cursor = parents[cursor]
                route.reverse()
                stats["stop_reason"] = "target_route_found"
                return route, stats
            sim_nodes[new_index] = trial
            queue.append(new_index)
    if deadline.expired:
        stats["stop_reason"] = "time_limit"
    elif int(stats["expanded"]) >= node_limit:
        stats["stop_reason"] = "node_limit"
    return None, stats


def _save_partial_timeout(
    args: argparse.Namespace,
    source_path: Path,
    command_total: int,
    commands_replayed: int,
    deadline: SearchDeadline,
    reason: str,
) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output_root = args.output_root.expanduser()
    if not output_root.is_absolute():
        output_root = ROOT / output_root
    out_dir = output_root.resolve() / args.problem / f"scaffold_mobility_timeout_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)
    summary_path = out_dir / f"{args.problem.lower()}_scaffold_mobility_summary.json"
    summary_path.write_text(json.dumps({
        "algorithm": "articulation-aware scaffold mobility search",
        "scenario": args.problem,
        "source_result": str(source_path),
        "parameters": {"time_limit_seconds": args.time_limit_seconds},
        "search": {
            "stop_reason": reason,
            "source_replay_complete": commands_replayed == command_total,
            "source_commands_total": command_total,
            "source_commands_replayed": commands_replayed,
            "hard_wall_elapsed_seconds": deadline.wall_elapsed_seconds,
            "monotonic_elapsed_seconds": deadline.monotonic_elapsed_seconds,
        },
        "best_verified_candidate": None,
    }, indent=2), encoding="utf-8")
    print(f"{args.problem}: stopped={reason}, summary={summary_path}", flush=True)
    return summary_path


def run(args: argparse.Namespace) -> Path:
    overall_start = perf_counter()
    campaign_deadline = SearchDeadline(args.time_limit_seconds)
    cwd = Path.cwd()
    output_root = args.output_root.expanduser()
    if not output_root.is_absolute():
        output_root = cwd / output_root
    output_root = output_root.resolve()
    source_path = (args.start_result or DEFAULT_STARTS[args.problem]).expanduser()
    if not source_path.is_absolute():
        source_path = cwd / source_path
    source_path = source_path.resolve()
    source_doc = json.loads(source_path.read_text(encoding="utf-8"))
    if str(source_doc.get("scenario", "")).lower() != args.problem.lower():
        raise ValueError("Starting result scenario does not match --problem.")
    saved = _candidate(source_doc)

    os.chdir(ESA_DIR)
    udp = programmable_cubes_UDP(args.problem)
    data_dir = Path(udp.setup["path"])
    initial = np.asarray(np.load(data_dir / "Initial_Config.npy"), dtype=np.int64)
    cube_types = np.asarray(np.load(data_dir / "Initial_Cube_Types.npy"), dtype=np.int64)
    targets = np.asarray(np.load(data_dir / "Target_Config.npy"), dtype=np.int64)
    target_types = np.asarray(np.load(data_dir / "Target_Cube_Types.npy"), dtype=np.int64)
    command_limit = int(udp.setup["max_cmds"])
    moves = replay_tools._moves_from_chromosome(saved["chromosome"], command_limit)
    base = ProgrammableCubes(initial.copy())
    for step, (cube_id, move_id) in enumerate(moves):
        if step % 128 == 0 and campaign_deadline.expired:
            return _save_partial_timeout(
                args, source_path, len(moves), step, campaign_deadline,
                "deadline_during_warm_start_replay",
            )
        if base.apply_single_update_step(cube_id, move_id, step=step) != 1:
            raise ValueError(f"Warm-start replay rejected command {step}.")
    if campaign_deadline.expired:
        return _save_partial_timeout(
            args, source_path, len(moves), len(moves), campaign_deadline,
            "deadline_after_warm_start_replay",
        )
    start = base.cube_position.copy()
    if not np.array_equal(start, np.asarray(saved["final_positions"], dtype=np.int64)):
        raise ValueError("Warm-start replay does not match saved positions.")
    type_count = int(max(cube_types.max(), target_types.max())) + 1
    target_sets = replay_tools._target_sets(targets, target_types, type_count)
    baseline_matches = replay_tools._matches(start, cube_types, target_sets)
    # The saved warm start is already independently verified. Re-running
    # udp.fitness here would spend a second full replay before the search.
    baseline_fitness = float(saved.get("fitness", 0.0))
    base_components, base_articulations, base_cycle_rank = _face_graph_metrics(start)
    if base_components != 1:
        raise ValueError("The verified warm start is not face-connected.")
    wrong = [i for i, point in enumerate(start)
             if tuple(map(int, point)) not in target_sets[int(cube_types[i])]]
    wrong_set = set(wrong)
    occupied = {tuple(map(int, p)): i for i, p in enumerate(start)}
    empty_targets = {tuple(map(int, p)) for p in targets} - set(occupied)
    target_neighbor_ids = set()
    for point in empty_targets:
        x, y, z = point
        for q in ((x + 1, y, z), (x - 1, y, z), (x, y + 1, z),
                  (x, y - 1, z), (x, y, z + 1), (x, y, z - 1)):
            cube_id = occupied.get(q)
            if cube_id is not None:
                target_neighbor_ids.add(cube_id)
    articulation_ids = graph_tools._articulation_ids(start)
    active_ids = sorted(wrong_set | articulation_ids | target_neighbor_ids)
    active_cube_offset = args.root_cube_offset % max(1, len(active_ids))
    root_cube_order = active_ids[active_cube_offset:] + active_ids[:active_cube_offset]
    search_started = perf_counter()
    search_deadline = campaign_deadline
    counters = {
        "root_proposals": 0, "root_legal": 0, "root_rejected_connectivity": 0,
        "root_rejected_pivot_geometry": 0, "root_inverse_checks": 0,
        "root_inverse_failures": 0, "distinct_scaffold_states": 0,
        "focused_second_step_proposals": 0, "newly_legal_focus_actions": 0,
        "target_progressing_second_moves": 0, "strict_two_move_gains": 0,
        "route_seeds_tested": 0, "route_search_expanded": 0,
        "route_search_legal_transitions": 0, "route_search_rejected_transitions": 0,
        "route_candidates_found": 0, "route_candidates_command_budget_rejected": 0,
        "route_candidates_replay_verified": 0,
    }
    root_status: dict[tuple[int, int], int] = {}
    scaffold_rows: list[dict[str, Any]] = []
    seen_scaffold = {start.astype(np.int16).tobytes()}

    root_cubes_tested: list[int] = []
    for cube_id in root_cube_order:
        if counters["root_proposals"] >= args.max_root_proposals or search_deadline.expired:
            break
        root_cubes_tested.append(cube_id)
        conn_ok = bool(check_connectivity_of_cubes(base.cube_neighbours, cube_id))
        for move_id in range(6):
            if counters["root_proposals"] >= args.max_root_proposals or search_deadline.expired:
                break
            counters["root_proposals"] += 1
            axis, direction = move_id // 2, move_id % 2
            surrounds = base.cube_position[base.cube_surroundings[cube_id]]
            occ = scan_surrounding(base.cube_position[cube_id], base.moveset.diffs_to_surrounding[axis], surrounds)
            geometric_ok, pattern = check_if_move_is_valid(
                direction, occ, base.moveset.move_pattern_mapping,
                base.moveset.move_patterns_occupied, base.moveset.move_patterns_empty,
            )
            expected_legal = conn_ok and geometric_ok
            status = int(base.apply_single_update_step(cube_id, move_id))
            if status != int(expected_legal):
                raise RuntimeError(f"Official legality disagrees with simulator-condition classification for {(cube_id, move_id)}.")
            root_status[(cube_id, move_id)] = status
            if status == 0:
                if not conn_ok:
                    counters["root_rejected_connectivity"] += 1
                else:
                    counters["root_rejected_pivot_geometry"] += 1
                continue
            counters["root_legal"] += 1
            moved_position = base.cube_position.copy()
            moved_matches = replay_tools._matches(moved_position, cube_types, target_sets)
            components, articulation_count, cycle_rank = _face_graph_metrics(moved_position)
            moved_key = moved_position.astype(np.int16).tobytes()
            inverse = int(base.apply_single_update_step(cube_id, move_id ^ 1))
            counters["root_inverse_checks"] += 1
            exact_inverse = inverse == 1 and np.array_equal(base.cube_position, start)
            if not exact_inverse:
                counters["root_inverse_failures"] += 1
                base.reset(start.copy())
            if moved_key in seen_scaffold:
                continue
            seen_scaffold.add(moved_key)
            counters["distinct_scaffold_states"] += 1
            scaffold_rows.append({
                "action": [cube_id, move_id],
                "cube_was_initially_correct": cube_id not in wrong_set,
                "cube_was_articulation": cube_id in articulation_ids,
                "face_graph_components": components,
                "articulation_count": articulation_count,
                "articulation_delta": articulation_count - base_articulations,
                "cycle_rank": cycle_rank,
                "cycle_rank_delta": cycle_rank - base_cycle_rank,
                "placements_after_first_move": moved_matches,
                "placement_delta_after_first_move": moved_matches - baseline_matches,
                "exact_inverse_restored": exact_inverse,
                "destination": tuple(map(int, moved_position[cube_id])),
                "pattern_id": int(pattern),
            })

    # This continuation contains one focus-cube route after the scaffold.
    # Therefore a scaffold that first loses one exact placement cannot yield a
    # net gain from just one completed focus route. Preserve-count options get
    # first access to route budget; articulation/cycle metrics break ties.
    scaffold_rows.sort(key=lambda row: (
        -row["placements_after_first_move"], row["articulation_delta"],
        -row["cycle_rank_delta"], row["action"],
    ))
    best_candidate: dict[str, Any] | None = None
    focused_records: list[dict[str, Any]] = []
    route_seeds: list[dict[str, Any]] = []
    for scaffold in scaffold_rows[:args.top_scaffold_states]:
        if search_deadline.expired:
            break
        cube_id, move_id = scaffold["action"]
        child = ProgrammableCubes(start.copy())
        if child.apply_single_update_step(cube_id, move_id) != 1:
            raise RuntimeError("A previously legal scaffold action failed when replayed from the root.")
        child_state = child.cube_position.copy()
        child_matches = replay_tools._matches(child_state, cube_types, target_sets)
        record = {"scaffold_action": scaffold, "newly_legal_actions": [], "target_progress_actions": []}
        for focus_cube in wrong:
            for focus_move in range(6):
                if search_deadline.expired or counters["focused_second_step_proposals"] >= args.focus_proposals_per_state * args.top_scaffold_states:
                    break
                counters["focused_second_step_proposals"] += 1
                baseline_status = root_status.get((focus_cube, focus_move), 0)
                trial_status = int(child.apply_single_update_step(focus_cube, focus_move))
                if trial_status == 1:
                    final_positions = child.cube_position.copy()
                    final_matches = replay_tools._matches(final_positions, cube_types, target_sets)
                    cube_type = int(cube_types[focus_cube])
                    destination = tuple(map(int, final_positions[focus_cube]))
                    before_distance = min(int(np.abs(start[focus_cube] - np.asarray(g)).sum())
                                          for g in target_sets[cube_type])
                    after_distance = min(int(np.abs(final_positions[focus_cube] - np.asarray(g)).sum())
                                         for g in target_sets[cube_type])
                    gain_over_start = final_matches - baseline_matches
                    if baseline_status == 0:
                        counters["newly_legal_focus_actions"] += 1
                        record["newly_legal_actions"].append({
                            "cube_id": focus_cube, "move": focus_move,
                            "destination": destination, "placements_after_two_moves": final_matches,
                            "distance_delta": after_distance - before_distance,
                        })
                    if after_distance < before_distance or destination in target_sets[cube_type]:
                        counters["target_progressing_second_moves"] += 1
                        progress_record = {
                            "cube_id": focus_cube, "move": focus_move,
                            "destination": destination, "distance_delta": after_distance - before_distance,
                            "placements_after_two_moves": final_matches,
                            "scaffold_action": [cube_id, move_id],
                        }
                        record["target_progress_actions"].append(progress_record)
                        route_seeds.append({
                            **progress_record,
                            "scaffold_rank": len(focused_records),
                            "placements_after_scaffold": replay_tools._matches(
                                child_state, cube_types, target_sets
                            ),
                            "positions_after_scaffold": child_state.copy(),
                        })
                    if gain_over_start > 0 and len(moves) + 2 <= command_limit:
                        counters["strict_two_move_gains"] += 1
                        combined = moves + [(cube_id, move_id), (focus_cube, focus_move)]
                        replay = ProgrammableCubes(initial.copy())
                        if search_deadline.remaining_seconds < max(5.0, len(moves) / 1500.0):
                            record["replay_skipped"] = "insufficient_parent_deadline_budget"
                            continue
                        replay_complete = True
                        for step, (c, m) in enumerate(combined):
                            if step % 128 == 0 and search_deadline.expired:
                                replay_complete = False
                                break
                            if replay.apply_single_update_step(c, m, step=step) != 1:
                                raise RuntimeError(f"Two-move candidate replay rejected command {step}.")
                        if not replay_complete:
                            record["replay_skipped"] = "parent_deadline_expired_during_replay"
                            continue
                        if not np.array_equal(replay.cube_position, final_positions):
                            raise RuntimeError("Independent replay and two-step state disagree.")
                        fitness = float(udp.fitness(replay_tools._chromosome(combined))[0])
                        if not np.array_equal(np.asarray(udp.final_cube_positions, dtype=np.int64), final_positions):
                            raise RuntimeError("UDP positions disagree with independent replay.")
                        candidate = {
                            "algorithm": "articulation-aware scaffold mobility search",
                            "scenario": args.problem,
                            "source_result": str(source_path),
                            "correct_cubes": final_matches,
                            "incorrect_cubes": len(cube_types) - final_matches,
                            "commands": len(combined),
                            "official_command_limit": command_limit,
                            "fitness": fitness,
                            "all_positions_and_types_match_target": final_matches == len(cube_types),
                            "macro_moves": [[cube_id, move_id], [focus_cube, focus_move]],
                            "chromosome": replay_tools._chromosome(combined).tolist(),
                            "final_positions": final_positions.tolist(),
                            "replay_status": "PASS",
                            "verification": {
                                "all_commands_accepted_by_official_simulator": True,
                                "independent_replay_from_Initial_pass": True,
                                "udp_positions_match_replay": True,
                                "official_fitness": fitness,
                            },
                        }
                        if best_candidate is None or candidate["correct_cubes"] > best_candidate["correct_cubes"]:
                            best_candidate = candidate
                    inverse_status = int(child.apply_single_update_step(focus_cube, focus_move ^ 1))
                    if inverse_status != 1 or not np.array_equal(child.cube_position, child_state):
                        child.reset(child_state.copy())
                if counters["focused_second_step_proposals"] >= args.focus_proposals_per_state * args.top_scaffold_states:
                    break
        focused_records.append(record)
        if search_deadline.expired:
            break

    # Use target-progressing second-step actions only to rank focus cubes. Since
    # the cube's local move graph is empirically reversible, run one route
    # search per (scaffold, focus cube) from the scaffold state itself instead
    # of wasting separate searches on each possible first focus move. The route
    # search can choose any legal first move and finds the shortest path within
    # the one-cube subgraph. Every edge is simulator-validated.
    route_seeds.sort(key=lambda row: (
        -int(row["placements_after_scaffold"]), int(row["distance_delta"]),
        int(row["scaffold_rank"]), int(row["cube_id"]), int(row["move"]),
    ))
    seen_route_seeds: set[tuple[int, int, int]] = set()
    route_records: list[dict[str, Any]] = []
    for seed in route_seeds:
        if counters["route_seeds_tested"] >= args.route_focus_limit or search_deadline.expired:
            break
        scaffold_cube, scaffold_move = seed["scaffold_action"]
        focus_cube, focus_move = int(seed["cube_id"]), int(seed["move"])
        seed_key = (scaffold_cube, scaffold_move, focus_cube)
        if seed_key in seen_route_seeds:
            continue
        seen_route_seeds.add(seed_key)
        prefix = [(scaffold_cube, scaffold_move)]
        prefix_sim = ProgrammableCubes(start.copy())
        valid_prefix = True
        for c, m in prefix:
            if prefix_sim.apply_single_update_step(c, m) != 1:
                valid_prefix = False
                break
        if not valid_prefix or not np.array_equal(prefix_sim.cube_position, seed["positions_after_scaffold"]):
            raise RuntimeError("A stored scaffold prefix failed official-state revalidation.")
        occupied_after_prefix = {tuple(map(int, p)) for p in prefix_sim.cube_position}
        empty_compatible_targets = set(target_sets[int(cube_types[focus_cube])]) - occupied_after_prefix
        row: dict[str, Any] = {
            "prefix": [[c, m] for c, m in prefix], "focus_cube": focus_cube,
            "promising_move_hint": [focus_cube, focus_move],
            "placements_after_prefix": int(seed["placements_after_scaffold"]),
            "distance_delta": int(seed["distance_delta"]),
            "empty_compatible_targets": len(empty_compatible_targets),
        }
        slack = command_limit - len(moves)
        if len(prefix) > slack:
            row["stop_reason"] = "prefix_exceeds_official_command_budget"
            counters["route_candidates_command_budget_rejected"] += 1
            route_records.append(row)
            continue
        remaining_route_budget = slack - len(prefix)
        if remaining_route_budget <= 0:
            row["stop_reason"] = "no_command_budget_left_for_target_route"
            counters["route_candidates_command_budget_rejected"] += 1
            route_records.append(row)
            continue
        counters["route_seeds_tested"] += 1
        route_started = perf_counter()
        route_deadline = search_deadline.child(args.route_time_limit_seconds)
        route, route_stats = _shortest_cube_route_to_any_target(
            prefix_sim, focus_cube, empty_compatible_targets, route_deadline,
            args.route_node_limit, min(args.route_depth_limit, remaining_route_budget),
        )
        row["effective_route_depth_limit"] = min(args.route_depth_limit, remaining_route_budget)
        row["route_elapsed_seconds"] = perf_counter() - route_started
        for stat_name in ("expanded", "legal_transitions", "rejected_transitions"):
            target_counter = {
                "expanded": "route_search_expanded",
                "legal_transitions": "route_search_legal_transitions",
                "rejected_transitions": "route_search_rejected_transitions",
            }[stat_name]
            counters[target_counter] += int(route_stats[stat_name])
        row["route_stats"] = route_stats
        if route is None:
            row["stop_reason"] = route_stats["stop_reason"]
            route_records.append(row)
            continue
        counters["route_candidates_found"] += 1
        combined = moves + prefix + route
        row["route_moves"] = [[c, m] for c, m in route]
        row["command_count"] = len(combined)
        if len(combined) > command_limit:
            row["stop_reason"] = "complete_route_exceeds_official_command_budget"
            counters["route_candidates_command_budget_rejected"] += 1
            route_records.append(row)
            continue

        if search_deadline.remaining_seconds < max(5.0, len(moves) / 1500.0):
            row["stop_reason"] = "insufficient_deadline_for_independent_replay"
            route_records.append(row)
            continue
        replay = ProgrammableCubes(initial.copy())
        replay_complete = True
        for step, (c, m) in enumerate(combined):
            if step % 128 == 0 and search_deadline.expired:
                replay_complete = False
                break
            if replay.apply_single_update_step(c, m, step=step) != 1:
                raise RuntimeError(f"Route candidate replay rejected command {step}.")
        if not replay_complete:
            row["stop_reason"] = "parent_deadline_expired_during_independent_replay"
            route_records.append(row)
            continue
        final_positions = replay.cube_position.copy()
        final_matches = replay_tools._matches(final_positions, cube_types, target_sets)
        route_replay = _clone_simulator(prefix_sim, search_deadline)
        if route_replay is None:
            route_records.append({**row, "stop_reason": "deadline_during_simulator_clone"})
            continue
        for step, (c, m) in enumerate(route):
            if step % 128 == 0 and search_deadline.expired:
                route_records.append({**row, "stop_reason": "deadline_during_continuation_replay"})
                route_replay = None
                break
            if route_replay.apply_single_update_step(c, m, step=step) != 1:
                raise RuntimeError(f"Route continuation rejected command {step} after the prefix.")
        if route_replay is None:
            continue
        if not np.array_equal(final_positions, route_replay.cube_position):
            raise RuntimeError("Initial replay and prefix-continuation replay disagree.")
        if final_matches <= baseline_matches:
            row["stop_reason"] = "route_found_without_strict_typed_placement_gain"
            row["final_correct_cubes"] = final_matches
            route_records.append(row)
            continue
        verification_reserve = max(15.0, len(combined) / 1000.0 + 10.0)
        if search_deadline.remaining_seconds < verification_reserve:
            row["stop_reason"] = "insufficient_deadline_for_official_fitness_verification"
            route_records.append(row)
            continue
        fitness = float(udp.fitness(replay_tools._chromosome(combined))[0])
        if search_deadline.expired:
            row["stop_reason"] = "deadline_expired_during_official_fitness_verification"
            route_records.append(row)
            continue
        if not np.array_equal(np.asarray(udp.final_cube_positions, dtype=np.int64), final_positions):
            raise RuntimeError("UDP positions disagree with independently replayed route candidate.")
        counters["route_candidates_replay_verified"] += 1
        row["final_correct_cubes"] = final_matches
        row["fitness"] = fitness
        row["stop_reason"] = "verified_net_placement_gain"
        candidate = {
            "algorithm": "articulation-aware scaffold mobility search with target-route continuation",
            "scenario": args.problem,
            "source_result": str(source_path),
            "correct_cubes": final_matches,
            "incorrect_cubes": len(cube_types) - final_matches,
            "commands": len(combined),
            "official_command_limit": command_limit,
            "fitness": fitness,
            "all_positions_and_types_match_target": final_matches == len(cube_types),
            "macro_moves": [[c, m] for c, m in prefix + route],
            "chromosome": replay_tools._chromosome(combined).tolist(),
            "final_positions": final_positions.tolist(),
            "replay_status": "PASS",
            "verification": {
                "all_commands_accepted_by_official_simulator": True,
                "independent_replay_from_Initial_pass": True,
                "udp_positions_match_replay": True,
                "official_fitness": fitness,
                "typed_target_matches": final_matches,
            },
        }
        if (best_candidate is None
                or candidate["correct_cubes"] > best_candidate["correct_cubes"]
                or (candidate["correct_cubes"] == best_candidate["correct_cubes"]
                    and candidate["commands"] < best_candidate["commands"])):
            best_candidate = candidate
        route_records.append(row)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out_dir = output_root / args.problem / f"scaffold_mobility_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)
    payload = {
        "algorithm": "articulation-aware scaffold mobility search",
        "scenario": args.problem,
        "source_result": str(source_path),
        "hypothesis": "Connectivity dominates rejected actions; legal moves that add face-contact cycles or reduce articulation points may unlock target-directed moves on the next step.",
        "baseline": {
            "correct_cubes": baseline_matches,
            "commands": len(moves),
            "fitness": baseline_fitness,
            "face_graph_components": base_components,
            "articulation_count": base_articulations,
            "cycle_rank": base_cycle_rank,
            "misplaced_cubes": len(wrong),
            "active_cubes": len(active_ids),
            "active_cubes_definition": "all misplaced cubes, current articulation cubes, and cubes face-adjacent to empty Target cells",
        },
        "parameters": {
            "time_limit_seconds": args.time_limit_seconds,
            "max_root_proposals": args.max_root_proposals,
            "root_cube_offset": args.root_cube_offset,
            "active_cube_count": len(active_ids),
            "root_cube_ids_tested": root_cubes_tested,
            "top_scaffold_states": args.top_scaffold_states,
            "focus_proposals_per_state": args.focus_proposals_per_state,
            "route_focus_limit": args.route_focus_limit,
            "route_node_limit": args.route_node_limit,
            "route_depth_limit": args.route_depth_limit,
            "route_time_limit_seconds": args.route_time_limit_seconds,
        },
        "search": {
            "counters": counters,
            "best_scaffold_states": scaffold_rows[:args.top_scaffold_states],
            "focused_second_step_tests": focused_records,
            "route_followups": route_records,
            "elapsed_seconds": campaign_deadline.wall_elapsed_seconds,
            "hard_wall_elapsed_seconds": campaign_deadline.wall_elapsed_seconds,
            "monotonic_elapsed_seconds": campaign_deadline.monotonic_elapsed_seconds,
            "search_elapsed_seconds": perf_counter() - search_started,
            "stop_reason": "verified_gain" if best_candidate else (
                "time_limit" if search_deadline.expired else "bounded_scaffold_and_focus_search_exhausted"
            ),
        },
        "best_verified_candidate": best_candidate,
    }
    summary_path = out_dir / f"{args.problem.lower()}_scaffold_mobility_summary.json"
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if best_candidate:
        (out_dir / f"{args.problem.lower()}_scaffold_mobility_candidate.json").write_text(
            json.dumps(best_candidate, indent=2), encoding="utf-8"
        )
    print(f"{args.problem}: start={baseline_matches}, "
          f"gain={best_candidate['correct_cubes']-baseline_matches if best_candidate else 0}, "
          f"root_legal={counters['root_legal']}, unique_scaffolds={counters['distinct_scaffold_states']}, "
          f"newly_legal={counters['newly_legal_focus_actions']}, "
          f"time={perf_counter()-overall_start:.1f}s, summary={summary_path}", flush=True)
    return summary_path


def main(argv: list[str] | None = None) -> int:
    run(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
