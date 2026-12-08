"""Bounded bidirectional planning for two cubes and an exact Target pair.

The search fixes every cube outside a selected same-type pair. It looks for a
legal bridge from the current pair positions to two currently empty adjacent
Target cells. Forward and reverse edges are checked with ESA's simulator; a
reverse edge is retained only if applying its forward inverse recreates the
exact full simulator state.
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
from itertools import permutations, product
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
sys.path.insert(0, str(ROOT))

import articulation_rewire_planner as replay_tools  # noqa: E402
from numba.typed import List as NumbaList  # noqa: E402
from programmable_cubes_UDP import (  # noqa: E402
    ProgrammableCubes,
    programmable_cubes_UDP,
)

PROBLEMS = ("ISS", "JWST", "Enterprise")
DEFAULT_STARTS = {
    # This shorter, independently replayed JWST result has room for further
    # placements under the ESA command limit. It does not replace 534/643.
    "JWST": ROOT / "results/exact_target_placement/JWST/macro_search/jwst_512_verified_20261207T152848_939889Z.json",
    "Enterprise": ROOT / "results/exact_target_placement/Enterprise/macro_search/enterprise_1236_verified_20261207T154728_685599Z.json",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", choices=PROBLEMS, required=True)
    parser.add_argument("--start-result", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--time-limit-seconds", type=float, default=90.0)
    parser.add_argument("--max-simulator-calls", type=int, default=10000,
                        help="Counts all legality probes, including inverse-edge checks.")
    parser.add_argument("--max-states-per-side", type=int, default=450)
    parser.add_argument("--max-depth-per-side", type=int, default=4)
    parser.add_argument("--max-assignments", type=int, default=4)
    parser.add_argument("--source-pool", type=int, default=8)
    parser.add_argument("--helper-ids", type=int, nargs="*", default=[],
                        help="Additional cubes that must return to their source positions at the group goal.")
    parser.add_argument("--helper-target-positions", type=int, nargs="*", default=[],
                        help="Optional flattened xyz goals for helpers, in helper-ID order; default is their source positions.")
    parser.add_argument("--output-root", type=Path,
                        default=ROOT / "results" / "target_pair_bridge_search")
    args = parser.parse_args(argv)
    if args.time_limit_seconds <= 0 or min(
        args.max_simulator_calls, args.max_states_per_side,
        args.max_depth_per_side, args.max_assignments, args.source_pool,
    ) < 1:
        parser.error("all time, call, state, depth, assignment and pool limits must be positive")
    return args


def _result_best(document: dict[str, Any]) -> dict[str, Any]:
    best = document.get("best", document.get("best_verified_official_result"))
    if best is None and "chromosome" in document and "final_positions" in document:
        best = document
    if not isinstance(best, dict):
        raise ValueError("Starting result has no recognized best-result record.")
    return best


def _state_key(sim: ProgrammableCubes, cube_ids: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(int(v) for cube_id in cube_ids for v in sim.cube_position[cube_id])


def _clone_simulator(sim: ProgrammableCubes) -> ProgrammableCubes:
    """Copy mutable official simulator state without rebuilding its geometry."""
    clone = object.__new__(ProgrammableCubes)
    clone.cube_position = sim.cube_position.copy()
    clone.cube_neighbours = NumbaList()
    for items in sim.cube_neighbours:
        clone.cube_neighbours.append(np.asarray(items).copy())
    clone.cube_surroundings = NumbaList()
    for items in sim.cube_surroundings:
        clone.cube_surroundings.append(np.asarray(items).copy())
    clone.moveset = sim.moveset
    return clone


def _target_pairs(
    positions: np.ndarray,
    cube_types: np.ndarray,
    targets: np.ndarray,
    target_types: np.ndarray,
    source_pool: int,
) -> list[dict[str, Any]]:
    """Rank empty adjacent same-type Target pairs with nearby misplaced cubes."""
    occupied = {tuple(map(int, point)) for point in positions}
    target_sets = {
        int(kind): {tuple(map(int, point)) for point in targets[target_types == kind]}
        for kind in np.unique(target_types)
    }
    candidates: dict[tuple[Any, ...], dict[str, Any]] = {}
    for kind in sorted(target_sets):
        missing_empty = {
            tuple(map(int, point)) for point in targets[target_types == kind]
            if tuple(map(int, point)) not in occupied
        }
        source_ids = [
            cube_id for cube_id, point in enumerate(positions)
            if int(cube_types[cube_id]) == kind
            and tuple(map(int, point)) not in target_sets[kind]
        ]
        if len(missing_empty) < 2 or len(source_ids) < 2:
            continue
        for first in sorted(missing_empty):
            for axis in range(3):
                second_list = list(first)
                second_list[axis] += 1
                second = tuple(second_list)
                if second not in missing_empty:
                    continue
                ranked_sources = sorted(
                    source_ids,
                    key=lambda cube_id: (
                        min(
                            int(np.abs(positions[cube_id] - np.asarray(first)).sum()),
                            int(np.abs(positions[cube_id] - np.asarray(second)).sum()),
                        ), cube_id,
                    ),
                )[:source_pool]
                assignments = []
                for offset, cube_a in enumerate(ranked_sources):
                    for cube_b in ranked_sources[offset + 1:]:
                        for assignment in ((cube_a, cube_b), (cube_b, cube_a)):
                            cost = int(
                                np.abs(positions[assignment[0]] - np.asarray(first)).sum()
                                + np.abs(positions[assignment[1]] - np.asarray(second)).sum()
                            )
                            assignments.append((cost, assignment))
                for cost, assignment in sorted(assignments)[:2]:
                    key = (kind, first, second, assignment)
                    candidates[key] = {
                        "score": cost, "cube_type": kind,
                        "targets": [first, second], "cube_ids": assignment,
                        "source_positions": [
                            tuple(map(int, positions[assignment[0]])),
                            tuple(map(int, positions[assignment[1]])),
                        ],
                    }
    return sorted(
        candidates.values(),
        key=lambda item: (item["score"], item["cube_type"], item["targets"], item["cube_ids"]),
    )


def _reconstruct(
    meeting: tuple[int, ...],
    forward_parent: dict[tuple[int, ...], tuple[tuple[int, ...], tuple[int, int]] | None],
    backward_next: dict[tuple[int, ...], tuple[tuple[int, ...], tuple[int, int]] | None],
    goal_keys: set[tuple[int, ...]],
) -> list[tuple[int, int]]:
    left: list[tuple[int, int]] = []
    cursor = meeting
    while forward_parent[cursor] is not None:
        previous, action = forward_parent[cursor]  # type: ignore[misc]
        left.append(action)
        cursor = previous
    left.reverse()

    right: list[tuple[int, int]] = []
    cursor = meeting
    while cursor not in goal_keys:
        next_record = backward_next.get(cursor)
        if next_record is None:
            raise RuntimeError("Backward parent chain does not reach the selected goal.")
        next_key, action = next_record
        right.append(action)
        cursor = next_key
    return left + right


def _bidirectional_pair_search(
    start_positions: np.ndarray,
    cube_types: np.ndarray,
    cube_ids: tuple[int, ...],
    goal_positions: tuple[tuple[int, int, int], ...],
    deadline: float,
    max_calls: int,
    max_states_per_side: int,
    max_depth_per_side: int,
) -> tuple[list[tuple[int, int]] | None, dict[str, int | str]]:
    """Meet-in-the-middle search; all other cube positions remain fixed."""
    stats: dict[str, int | str] = {
        "simulator_calls": 0, "expanded_forward": 0, "expanded_backward": 0,
        "unique_forward": 1, "unique_backward": 1, "legal_edges": 0,
        "rejected_probes": 0, "inverse_checks": 0, "duplicate_states": 0,
        "stop_reason": "exhausted_or_budget",
    }
    if len(cube_ids) != len(goal_positions) or len(cube_ids) < 2:
        raise ValueError("Group cube IDs and goals must have the same length of at least two.")
    start_sim = ProgrammableCubes(start_positions.copy())
    start_key = _state_key(start_sim, cube_ids)
    forward_sims = {start_key: start_sim}
    forward_parent: dict[tuple[int, ...], tuple[tuple[int, ...], tuple[int, int]] | None] = {start_key: None}
    backward_sims: dict[tuple[int, ...], ProgrammableCubes] = {}
    backward_next: dict[tuple[int, ...], tuple[tuple[int, ...], tuple[int, int]] | None] = {}
    forward_depth = {start_key: 0}
    forward_queue = deque([start_key])
    backward_depth: dict[tuple[int, ...], int] = {}
    backward_queue = deque()
    group_types = [int(cube_types[cube_id]) for cube_id in cube_ids]
    indices_by_type: dict[int, list[int]] = {}
    goals_by_type: dict[int, list[tuple[int, int, int]]] = {}
    for index, kind in enumerate(group_types):
        indices_by_type.setdefault(kind, []).append(index)
        goals_by_type.setdefault(kind, []).append(tuple(map(int, goal_positions[index])))
    type_options = [
        (kind, list(permutations(goals_by_type[kind])))
        for kind in sorted(goals_by_type)
    ]
    goal_keys: set[tuple[int, ...]] = set()
    for combination in product(*(options for _kind, options in type_options)):
        assigned_goals = list(goal_positions)
        for (kind, _options), assigned in zip(type_options, combination):
            for index, goal in zip(indices_by_type[kind], assigned):
                assigned_goals[index] = goal
        goal_full = start_positions.copy()
        for cube_id, goal in zip(cube_ids, assigned_goals):
            goal_full[cube_id] = np.asarray(goal, dtype=np.int64)
        if len({tuple(map(int, point)) for point in goal_full}) != len(goal_full):
            continue
        goal_sim = ProgrammableCubes(goal_full)
        goal_key = _state_key(goal_sim, cube_ids)
        if goal_key in goal_keys:
            continue
        goal_keys.add(goal_key)
        backward_sims[goal_key] = goal_sim
        backward_next[goal_key] = None
        backward_depth[goal_key] = 0
        backward_queue.append(goal_key)
    stats["unique_backward"] = len(backward_next)
    if not goal_keys:
        stats["stop_reason"] = "goal_configuration_collision"
        return None, stats
    if start_key in goal_keys:
        stats["stop_reason"] = "already_at_goal"
        return [], stats
    calls = 0
    meeting: tuple[int, ...] | None = None

    def stop() -> bool:
        return (calls >= max_calls or perf_counter() >= deadline
                or len(forward_parent) >= max_states_per_side
                or len(backward_next) >= max_states_per_side)

    while forward_queue and backward_queue and not stop():
        expand_forward = len(forward_queue) <= len(backward_queue)
        queue = forward_queue if expand_forward else backward_queue
        this_sims = forward_sims if expand_forward else backward_sims
        this_parent = forward_parent if expand_forward else backward_next
        this_depth = forward_depth if expand_forward else backward_depth
        other_parent = backward_next if expand_forward else forward_parent
        other_depth = backward_depth if expand_forward else forward_depth
        key = queue.popleft()
        parent_sim = this_sims.pop(key)
        depth = this_depth[key]
        if depth >= max_depth_per_side:
            continue
        if expand_forward:
            stats["expanded_forward"] = int(stats["expanded_forward"]) + 1
        else:
            stats["expanded_backward"] = int(stats["expanded_backward"]) + 1

        found_in_layer: tuple[int, ...] | None = None
        for cube_id in cube_ids:
            for move_id in range(6):
                if calls >= max_calls or perf_counter() >= deadline:
                    break
                calls += 1
                trial = _clone_simulator(parent_sim)
                status = int(trial.apply_single_update_step(cube_id, move_id))
                if status != 1:
                    stats["rejected_probes"] = int(stats["rejected_probes"]) + 1
                    continue
                if expand_forward:
                    child = trial
                    action = (cube_id, move_id)
                    child_key = _state_key(child, cube_ids)
                    if child_key in forward_parent:
                        stats["duplicate_states"] = int(stats["duplicate_states"]) + 1
                        continue
                    forward_parent[child_key] = (key, action)
                    forward_depth[child_key] = depth + 1
                    forward_sims[child_key] = child
                    forward_queue.append(child_key)
                    stats["legal_edges"] = int(stats["legal_edges"]) + 1
                    stats["unique_forward"] = len(forward_parent)
                    if child_key in other_parent:
                        found_in_layer = child_key
                        break
                else:
                    # trial is the proposed predecessor. Accept it only if the
                    # corresponding forward command returns the exact whole
                    # configuration to this reverse-search node.
                    forward_action = (cube_id, move_id ^ 1)
                    if calls >= max_calls or perf_counter() >= deadline:
                        break
                    calls += 1
                    stats["inverse_checks"] = int(stats["inverse_checks"]) + 1
                    check = _clone_simulator(trial)
                    inverse_status = int(check.apply_single_update_step(*forward_action))
                    if inverse_status != 1 or not np.array_equal(check.cube_position, parent_sim.cube_position):
                        if inverse_status == 0:
                            stats["rejected_probes"] = int(stats["rejected_probes"]) + 1
                        continue
                    child_key = _state_key(trial, cube_ids)
                    if child_key in backward_next:
                        stats["duplicate_states"] = int(stats["duplicate_states"]) + 1
                        continue
                    backward_next[child_key] = (key, forward_action)
                    backward_depth[child_key] = depth + 1
                    backward_sims[child_key] = trial
                    backward_queue.append(child_key)
                    stats["legal_edges"] = int(stats["legal_edges"]) + 1
                    stats["unique_backward"] = len(backward_next)
                    if child_key in other_parent:
                        found_in_layer = child_key
                        break
            if found_in_layer is not None or calls >= max_calls or perf_counter() >= deadline:
                break
        if found_in_layer is not None:
            meeting = found_in_layer
            stats["stop_reason"] = "bridge_found"
            break

    stats["simulator_calls"] = calls
    if meeting is not None:
        route = _reconstruct(meeting, forward_parent, backward_next, goal_keys)
        return route, stats
    if calls >= max_calls:
        stats["stop_reason"] = "simulator_call_limit"
    elif perf_counter() >= deadline:
        stats["stop_reason"] = "time_limit"
    elif len(forward_parent) >= max_states_per_side or len(backward_next) >= max_states_per_side:
        stats["stop_reason"] = "state_limit"
    else:
        stats["stop_reason"] = "frontier_exhausted_or_depth_limit"
    return None, stats


def run(args: argparse.Namespace) -> Path:
    started = perf_counter()
    project_cwd = Path.cwd()
    output_root = args.output_root.expanduser()
    if not output_root.is_absolute():
        output_root = project_cwd / output_root
    output_root = output_root.resolve()
    source_path = args.start_result or DEFAULT_STARTS.get(args.problem)
    if source_path is None:
        raise ValueError("--start-result is required for scenarios without a configured default.")
    source_path = source_path.expanduser()
    if not source_path.is_absolute():
        source_path = project_cwd / source_path
    source_path = source_path.resolve()
    document = json.loads(source_path.read_text(encoding="utf-8"))
    if str(document.get("scenario", "")).lower() != args.problem.lower():
        raise ValueError("Starting result scenario does not match --problem.")
    best = _result_best(document)

    os.chdir(ESA_DIR)
    udp = programmable_cubes_UDP(args.problem)
    data_dir = Path(udp.setup["path"])
    initial = np.asarray(np.load(data_dir / "Initial_Config.npy"), dtype=np.int64)
    cube_types = np.asarray(np.load(data_dir / "Initial_Cube_Types.npy"), dtype=np.int64)
    targets = np.asarray(np.load(data_dir / "Target_Config.npy"), dtype=np.int64)
    target_types = np.asarray(np.load(data_dir / "Target_Cube_Types.npy"), dtype=np.int64)
    command_limit = int(udp.setup["max_cmds"])
    source_moves = replay_tools._moves_from_chromosome(best["chromosome"], command_limit)
    source_sim = ProgrammableCubes(initial.copy())
    for index, (cube_id, move_id) in enumerate(source_moves):
        if source_sim.apply_single_update_step(cube_id, move_id, step=index) != 1:
            raise ValueError(f"Starting result fails official replay at command {index}.")
    start_positions = source_sim.cube_position.copy()
    if not np.array_equal(start_positions, np.asarray(best["final_positions"], dtype=np.int64)):
        raise ValueError("Starting result replay does not match its saved final positions.")
    target_sets = replay_tools._target_sets(
        targets, target_types, int(max(cube_types.max(), target_types.max())) + 1
    )
    start_matches = replay_tools._matches(start_positions, cube_types, target_sets)
    start_fitness = float(udp.fitness(replay_tools._chromosome(source_moves))[0])
    if not np.array_equal(np.asarray(udp.final_cube_positions, dtype=np.int64), start_positions):
        raise ValueError("Official UDP replay disagrees with starting result.")

    ranked = _target_pairs(start_positions, cube_types, targets, target_types, args.source_pool)
    # Charge the configured limit to the actual search, not loading and
    # independently validating a potentially long warm-start chromosome.
    deadline = perf_counter() + args.time_limit_seconds
    tested: list[dict[str, Any]] = []
    promoted: dict[str, Any] | None = None
    calls_used = 0
    if len(set(args.helper_ids)) != len(args.helper_ids):
        raise ValueError("--helper-ids cannot contain duplicates.")
    if any(helper_id < 0 or helper_id >= len(start_positions) for helper_id in args.helper_ids):
        raise ValueError("A helper cube ID is outside the scenario's cube range.")
    if args.helper_target_positions and len(args.helper_target_positions) != 3 * len(args.helper_ids):
        raise ValueError("--helper-target-positions needs exactly three integers per helper ID.")
    if args.helper_target_positions:
        for offset, helper_id in enumerate(args.helper_ids):
            helper_goal = tuple(args.helper_target_positions[offset * 3:offset * 3 + 3])
            if helper_goal not in target_sets[int(cube_types[helper_id])]:
                raise ValueError(f"Helper {helper_id}'s requested endpoint {helper_goal} is not a Target of its type.")
    for pair in ranked[:args.max_assignments]:
        if perf_counter() >= deadline or calls_used >= args.max_simulator_calls:
            break
        if set(args.helper_ids) & set(pair["cube_ids"]):
            raise ValueError("A helper ID cannot also be one of the two focus cubes.")
        pair_record = {
            **pair,
            "targets": [list(point) for point in pair["targets"]],
            "source_positions": [list(point) for point in pair["source_positions"]],
            "cube_ids": list(pair["cube_ids"]),
            "helper_ids_returned_to_source": list(args.helper_ids),
        }
        group_ids = tuple(pair["cube_ids"]) + tuple(args.helper_ids)
        helper_goals = (
            tuple(tuple(args.helper_target_positions[i:i + 3])
                  for i in range(0, len(args.helper_target_positions), 3))
            if args.helper_target_positions else
            tuple(tuple(map(int, start_positions[helper_id])) for helper_id in args.helper_ids)
        )
        group_goals = tuple(pair["targets"]) + helper_goals
        route, stats = _bidirectional_pair_search(
            start_positions=start_positions,
            cube_types=cube_types,
            cube_ids=group_ids,
            goal_positions=group_goals,
            deadline=deadline,
            max_calls=args.max_simulator_calls - calls_used,
            max_states_per_side=args.max_states_per_side,
            max_depth_per_side=args.max_depth_per_side,
        )
        calls_used += int(stats["simulator_calls"])
        record: dict[str, Any] = {"group": pair_record, "search": stats, "route_found": route is not None}
        if route is not None:
            macro_sim = ProgrammableCubes(start_positions.copy())
            legal = True
            for step, (cube_id, move_id) in enumerate(route):
                if macro_sim.apply_single_update_step(cube_id, move_id, step=step) != 1:
                    legal = False
                    break
            actual_by_type: dict[int, set[tuple[int, int, int]]] = {}
            desired_by_type: dict[int, set[tuple[int, int, int]]] = {}
            for cube_id, goal in zip(group_ids, group_goals):
                kind = int(cube_types[cube_id])
                actual_by_type.setdefault(kind, set()).add(
                    tuple(map(int, macro_sim.cube_position[cube_id]))
                )
                desired_by_type.setdefault(kind, set()).add(tuple(map(int, goal)))
            exact_goals = actual_by_type == desired_by_type
            new_moves = source_moves + route
            full_replay = ProgrammableCubes(initial.copy())
            if legal and exact_goals and len(new_moves) <= command_limit:
                for step, (cube_id, move_id) in enumerate(new_moves):
                    if full_replay.apply_single_update_step(cube_id, move_id, step=step) != 1:
                        legal = False
                        break
            else:
                legal = False
            if legal and not np.array_equal(full_replay.cube_position, macro_sim.cube_position):
                legal = False
            if legal:
                final_positions = full_replay.cube_position.copy()
                final_matches = replay_tools._matches(final_positions, cube_types, target_sets)
                fitness = float(udp.fitness(replay_tools._chromosome(new_moves))[0])
                udp_positions = np.asarray(udp.final_cube_positions, dtype=np.int64)
                replay_match = np.array_equal(udp_positions, final_positions)
                gain = final_matches - start_matches
                record.update({
                    "moves_in_macro": len(route), "final_matches": final_matches,
                    "net_gain_from_start": gain, "commands": len(new_moves),
                    "fitness": fitness, "official_udp_positions_match": replay_match,
                    "independent_replay": "PASS" if replay_match else "FAIL",
                    "all_positions_and_types_match_target": final_matches == len(initial),
                })
                if not replay_match:
                    raise RuntimeError("UDP verification disagrees with independent replay.")
                if gain > 0:
                    promoted = {
                        "scenario": args.problem,
                        "cube_count": len(initial),
                        "source_result": str(source_path),
                        "source_matches": start_matches,
                        "target_pair": pair_record,
                        "macro_moves": [[i, m] for i, m in route],
                        "correct_cubes": final_matches,
                        "incorrect_cubes": len(initial) - final_matches,
                        "commands": len(new_moves),
                        "official_command_limit": command_limit,
                        "fitness": fitness,
                        "all_positions_and_types_match_target": final_matches == len(initial),
                        "chromosome": replay_tools._chromosome(new_moves).tolist(),
                        "final_positions": final_positions.tolist(),
                        "replay_status": "PASS",
                        "verification": {
                            "all_commands_accepted_by_official_simulator": True,
                            "independent_replay_from_Initial_pass": True,
                            "udp_positions_match_replay": True,
                            "official_fitness": fitness,
                            "exact_typed_target_count": final_matches,
                        },
                    }
                    tested.append(record)
                    break
            else:
                record.update({"independent_replay": "FAIL", "error": "macro replay, exact goals, command budget, or saved-state comparison failed"})
        tested.append(record)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out_dir = output_root / args.problem / f"target_pair_bridge_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)
    summary = {
        "algorithm": "target-pair bidirectional exact-state bridge",
        "scenario": args.problem,
        "seed": args.seed,
        "source_result": str(source_path),
        "hypothesis": "Two selected same-type cubes may require an interleaved legal route to two adjacent empty Target cells even when fixed-state one-cube route sweeps fail.",
        "baseline": {"correct_cubes": start_matches, "commands": len(source_moves), "fitness": start_fitness},
        "parameters": {
            "time_limit_seconds": args.time_limit_seconds,
            "max_simulator_calls": args.max_simulator_calls,
            "max_states_per_side": args.max_states_per_side,
            "max_depth_per_side": args.max_depth_per_side,
            "max_assignments": args.max_assignments,
            "source_pool": args.source_pool,
            "helper_ids": args.helper_ids,
            "helper_target_positions": args.helper_target_positions,
            "helper_goal_positions": [list(goal) for goal in helper_goals],
        },
        "search": {
            "ranked_empty_same_type_target_pairs": len(ranked),
            "tested_assignments": tested,
            "simulator_calls": calls_used,
            "elapsed_seconds": perf_counter() - started,
            "stop_reason": "verified_net_gain" if promoted else (
                "time_limit" if perf_counter() >= deadline else "bounded_assignments_exhausted_or_no_bridge"
            ),
        },
        "best_verified_candidate": promoted,
    }
    result_path = out_dir / f"{args.problem.lower()}_target_pair_summary.json"
    result_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if promoted:
        candidate_path = out_dir / f"{args.problem.lower()}_target_pair_candidate.json"
        candidate_path.write_text(json.dumps(promoted, indent=2), encoding="utf-8")
        print(f"{args.problem}: verified {start_matches}->{promoted['correct_cubes']} placements, "
              f"commands={promoted['commands']}, replay=PASS, candidate={candidate_path}", flush=True)
    else:
        print(f"{args.problem}: no net placement gain; start={start_matches}, "
              f"assignments={len(tested)}, simulator_calls={calls_used}, "
              f"elapsed={perf_counter()-started:.1f}s, summary={result_path}", flush=True)
    return result_path


def main(argv: list[str] | None = None) -> int:
    run(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
