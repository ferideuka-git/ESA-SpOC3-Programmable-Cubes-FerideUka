"""Best-first constraint search for exact target-component improvements.

Each phase searches for a legal macro that fills a selected missing target
cell and increases the global type-aware match count. Helper cubes may move
temporarily; every edge is validated by the original ESA simulator. The
search uses the full configuration as its state and evaluates only verified
paths with the official UDP before saving them.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import heapq
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
ESA_DIR = ROOT / "SpOC3-main" / "Challenge 3 Programmable Cubes"
PROBLEMS = ("ISS", "JWST", "Enterprise")
START_RESULTS = {
    "ISS": ROOT / "results/articulation_rewire_planner/articulation_rewire_ISS_seed_52123_20261123T220207_543372Z/iss_seed_52123_result.json",
    "JWST": ROOT / "results/articulation_rewire_planner/articulation_rewire_JWST_seed_52123_20261123T215656_123357Z/jwst_seed_52123_result.json",
    "Enterprise": ROOT / "results/articulation_rewire_planner/articulation_rewire_Enterprise_seed_52123_20261123T215735_047168Z/enterprise_seed_52123_result.json",
}
if not ESA_DIR.is_dir():
    raise FileNotFoundError(f"ESA challenge folder is missing: {ESA_DIR}")
sys.path.insert(0, str(ESA_DIR))
sys.path.insert(0, str(ROOT))
from programmable_cubes_UDP import ProgrammableCubes, programmable_cubes_UDP  # noqa: E402
from articulation_rewire_planner import (  # noqa: E402
    _chromosome,
    _matches,
    _missing_targets,
    _moves_from_chromosome,
    _replay,
    _target_sets,
    _typed_digest,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Best-first exact target-component planning with legal helper moves.")
    parser.add_argument("--problem", choices=PROBLEMS, required=True)
    parser.add_argument("--seed", type=int, default=52123)
    parser.add_argument("--start-result", type=Path, default=None)
    parser.add_argument("--max-proposals", type=int, default=6000)
    parser.add_argument("--proposals-per-phase", type=int, default=1000)
    parser.add_argument("--time-limit-seconds", type=float, default=45.0)
    parser.add_argument("--max-states", type=int, default=3000)
    parser.add_argument("--max-phase-depth", type=int, default=80)
    parser.add_argument("--max-phases", type=int, default=10)
    parser.add_argument("--focus-goal-limit", type=int, default=2)
    parser.add_argument("--source-cubes-per-goal", type=int, default=3)
    parser.add_argument("--active-radius", type=int, default=2)
    parser.add_argument("--max-active-cubes", type=int, default=40)
    parser.add_argument("--heuristic-weight", type=float, default=1.2)
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "component_constraint_planner")
    args = parser.parse_args(argv)
    if min(args.max_proposals, args.proposals_per_phase, args.max_states, args.max_phase_depth,
           args.max_phases, args.focus_goal_limit,
           args.source_cubes_per_goal, args.max_active_cubes) < 1:
        parser.error("search limits must be positive")
    if args.time_limit_seconds <= 0 or args.active_radius < 0 or args.heuristic_weight <= 0:
        parser.error("time and heuristic weight must be positive; active radius must be nonnegative")
    return args


def _correct_cells(positions: np.ndarray, cube_types: np.ndarray,
                   target_positions: np.ndarray, target_types: np.ndarray) -> set[tuple[tuple[int, int, int], int]]:
    occupied = {tuple(map(int, p)): int(cube_types[i]) for i, p in enumerate(positions)}
    return {(tuple(map(int, p)), int(t)) for p, t in zip(target_positions, target_types)
            if occupied.get(tuple(map(int, p))) == int(t)}


def _focus_distance(positions: np.ndarray, cube_types: np.ndarray,
                    focus: list[tuple[tuple[int, int, int], int]],
                    target_sets: list[set[tuple[int, int, int]]]) -> int:
    total = 0
    for goal, cube_type in focus:
        goal_arr = np.asarray(goal, dtype=np.int64)
        source_ids = [i for i, p in enumerate(positions)
                      if int(cube_types[i]) == cube_type
                      and tuple(map(int, p)) not in target_sets[cube_type]]
        if not source_ids:
            total += 100_000
        else:
            total += min(int(np.abs(positions[i] - goal_arr).sum()) for i in source_ids)
    return total


def _mobility_aware_focus(
    positions: np.ndarray,
    cube_types: np.ndarray,
    missing: list[tuple[tuple[int, int, int], int]],
    target_sets: list[set[tuple[int, int, int]]],
    sources_per_goal: int,
    focus_goal_limit: int,
    radius: int,
    active_limit: int,
) -> tuple[list[tuple[tuple[int, int, int], int]], list[int], list[int], dict[str, Any]]:
    """Select a goal using real current source mobility, not Manhattan alone.

    For each of the nearer missing goals, candidate misplaced cubes of the
    required type are screened through all six official ESA commands. A goal
    with a farther but legally mobile source can outrank one whose nearest
    sources are all immobile articulation cubes.
    """
    wrong_by_type: dict[int, list[int]] = {}
    for cube_id, point in enumerate(positions):
        cube_type = int(cube_types[cube_id])
        if tuple(map(int, point)) not in target_sets[cube_type]:
            wrong_by_type.setdefault(cube_type, []).append(cube_id)
    if not missing:
        return [], [], [], {"goals_screened": 0, "source_mobility_probes": 0}

    goal_rows = []
    for goal, goal_type in missing:
        source_ids = wrong_by_type.get(goal_type, [])
        if source_ids:
            ordered = sorted(source_ids, key=lambda i: (int(np.abs(positions[i] - np.asarray(goal)).sum()), i))
            goal_rows.append((int(np.abs(positions[ordered[0]] - np.asarray(goal)).sum()), goal, goal_type, ordered))
    goal_rows.sort(key=lambda row: (row[0], row[1], row[2]))
    goal_rows = goal_rows[: min(40, len(goal_rows))]
    candidate_ids: set[int] = set()
    for _distance, _goal, _goal_type, ordered in goal_rows:
        candidate_ids.update(ordered[: max(8, sources_per_goal * 4)])

    simulator = ProgrammableCubes(positions.copy())
    mobility: dict[int, list[tuple[int, tuple[int, int, int], int]]] = {}
    proposals = 0
    for cube_id in sorted(candidate_ids):
        cube_type = int(cube_types[cube_id])
        moves: list[tuple[int, tuple[int, int, int], int]] = []
        for move_id in range(6):
            proposals += 1
            status = simulator.apply_single_update_step(cube_id, move_id)
            if status == 0:
                continue
            if status != 1:
                raise RuntimeError(f"Unexpected simulator result {status!r} in mobility screening.")
            destination = tuple(map(int, simulator.cube_position[cube_id]))
            inverse = simulator.apply_single_update_step(cube_id, move_id ^ 1)
            if inverse != 1 or not np.array_equal(simulator.cube_position[cube_id], positions[cube_id]):
                simulator.reset(positions.copy())
            moves.append((move_id, destination, cube_type))
        mobility[cube_id] = moves

    goal_scores = []
    detail_rows = []
    for source_distance, goal, goal_type, ordered in goal_rows:
        goal_arr = np.asarray(goal, dtype=np.int64)
        per_source = []
        for cube_id in ordered[: max(8, sources_per_goal * 4)]:
            start_distance = int(np.abs(positions[cube_id] - goal_arr).sum())
            legal_moves = mobility.get(cube_id, [])
            improving = sum(int(np.abs(np.asarray(dest) - goal_arr).sum()) < start_distance
                            for _move, dest, _type in legal_moves)
            direct = sum(dest == goal for _move, dest, _type in legal_moves)
            per_source.append((direct, improving, len(legal_moves), -start_distance, -cube_id, cube_id))
        per_source.sort(reverse=True)
        best_source = per_source[0] if per_source else (0, 0, 0, -10**6, 0, -1)
        # Prefer goals with a directly achievable endpoint, then progress
        # moves, legal mobility, and finally a shorter remaining distance.
        goal_score = (best_source[0], best_source[1], best_source[2], -source_distance, goal, goal_type)
        goal_scores.append((goal_score, goal, goal_type, per_source))
        detail_rows.append({
            "target": list(goal), "cube_type": goal_type,
            "nearest_wrong_cube_distance": source_distance,
            "candidates": [{
                "cube_id": row[5], "distance": -row[3], "legal_moves": row[2],
                "improving_moves": row[1], "direct_goal_moves": row[0],
                "position": positions[row[5]].tolist(),
            } for row in per_source[: min(6, len(per_source))]],
        })
    goal_scores.sort(key=lambda row: row[0], reverse=True)
    if not goal_scores:
        return [], [], [], {"goals_screened": len(goal_rows), "source_mobility_probes": proposals,
                            "candidate_diagnostics": detail_rows}

    _score, seed_goal, seed_type, _seed_sources = goal_scores[0]
    # Grow an adjacent same-type target component from the chosen seed. This
    # gives the subproblem a coordinated endpoint, so a helper cube may move
    # through one target cell while another cube fills its neighbor.
    missing_same_type = {goal for goal, t in missing if t == seed_type}
    focus_goals = [seed_goal]
    frontier = [seed_goal]
    while frontier and len(focus_goals) < focus_goal_limit:
        current = frontier.pop(0)
        for axis in range(3):
            for step in (-1, 1):
                neighbor = list(current)
                neighbor[axis] += step
                neighbor_tuple = tuple(neighbor)
                if neighbor_tuple in missing_same_type and neighbor_tuple not in focus_goals:
                    focus_goals.append(neighbor_tuple)
                    frontier.append(neighbor_tuple)
                    if len(focus_goals) >= focus_goal_limit:
                        break
            if len(focus_goals) >= focus_goal_limit:
                break

    per_goal_sources = {goal: sources for _score, goal, _type, sources in goal_scores}
    source_ids = []
    for goal in focus_goals:
        ranked_sources = per_goal_sources.get(goal, [])
        for row in ranked_sources[:sources_per_goal]:
            if row[5] not in source_ids:
                source_ids.append(row[5])
    goal = seed_goal
    goal_type = seed_type
    corridors = []
    for focus_goal in focus_goals:
        ranked_sources = per_goal_sources.get(focus_goal, [])
        selected_sources = [row[5] for row in ranked_sources[:sources_per_goal]]
        for cube_id in selected_sources:
            source = positions[cube_id]
            goal_array = np.asarray(focus_goal, dtype=np.int64)
            corridors.append((np.minimum(source, goal_array) - radius,
                              np.maximum(source, goal_array) + radius))
    active = set(source_ids)
    near: list[tuple[int, int]] = []
    for cube_id, point in enumerate(positions):
        outside_distance = min(
            int(np.maximum(0, np.maximum(low - point, point - high)).sum())
            for low, high in corridors
        )
        if outside_distance <= max(1, radius):
            active.add(cube_id)
            near.append((outside_distance, cube_id))
    active_list = list(source_ids)
    for _distance, cube_id in sorted(near):
        if cube_id not in active_list:
            active_list.append(cube_id)
    active_list = active_list[:active_limit]
    diagnostics = {
        "goals_screened": len(goal_rows),
        "source_mobility_proposals": proposals,
        "selected_goals": [{"position": list(point), "cube_type": goal_type}
                            for point in focus_goals],
        "selected_source_cube_ids": source_ids,
        "candidate_diagnostics": detail_rows,
    }
    return [(point, goal_type) for point in focus_goals], source_ids, active_list, diagnostics


def _heuristic(matches: int, baseline_matches: int, positions: np.ndarray,
               cube_types: np.ndarray, focus: list[tuple[tuple[int, int, int], int]],
               target_sets: list[set[tuple[int, int, int]]]) -> float:
    occupancy = {tuple(map(int, p)): int(cube_types[i]) for i, p in enumerate(positions)}
    missing_focus = sum(occupancy.get(goal) != cube_type for goal, cube_type in focus)
    required_global_gain = max(0, baseline_matches + len(focus) - matches)
    distance = _focus_distance(positions, cube_types, focus, target_sets)
    # A pivot changes Manhattan distance by at most two, so half the distance
    # is a useful lower-bound-like guide. The weighted goal terms encourage
    # actual constraint completion while still allowing detours through states
    # with fewer current matches.
    return 20.0 * missing_focus + 8.0 * required_global_gain + 0.5 * distance


def _search_one_component(
    args: argparse.Namespace,
    start_positions: np.ndarray,
    cube_types: np.ndarray,
    focus: list[tuple[tuple[int, int, int], int]],
    active_ids: list[int],
    target_sets: list[set[tuple[int, int, int]]],
    target_positions: np.ndarray,
    target_types: np.ndarray,
    baseline_matches: int,
    max_commands_remaining: int,
    proposal_budget: int,
    time_deadline: float,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Search one exact subgoal with weighted best-first over complete states."""
    start_key = _typed_digest(start_positions, cube_types, len(target_sets))
    start_h = _heuristic(baseline_matches, baseline_matches, start_positions,
                         cube_types, focus, target_sets)
    root = {"positions": start_positions.copy(), "moves": (), "matches": baseline_matches,
            "heuristic": start_h, "digest": start_key}
    queue: list[tuple[float, float, int, int, dict[str, Any]]] = []
    tie = 0
    heapq.heappush(queue, (args.heuristic_weight * start_h, start_h, -baseline_matches, tie, root))
    best_g = {start_key: 0}
    expanded = proposals = accepted = rejected = duplicate = 0
    best_node = root
    found: dict[str, Any] | None = None

    while queue and expanded < args.max_states and proposals < proposal_budget and perf_counter() < time_deadline:
        _f, _h, _neg_matches, _tie, node = heapq.heappop(queue)
        current_g = len(node["moves"])
        if best_g.get(node["digest"], 10**9) < current_g:
            continue
        expanded += 1
        occupancy = {tuple(map(int, p)): int(cube_types[i]) for i, p in enumerate(node["positions"])}
        focus_satisfied = all(occupancy.get(goal) == cube_type for goal, cube_type in focus)
        if focus_satisfied and node["matches"] >= baseline_matches + len(focus):
            found = node
            break
        if current_g >= min(args.max_phase_depth, max_commands_remaining):
            continue

        simulator = ProgrammableCubes(node["positions"].copy())
        for cube_id in active_ids:
            if proposals >= proposal_budget or perf_counter() >= time_deadline:
                break
            for move_id in range(6):
                if proposals >= proposal_budget or perf_counter() >= time_deadline:
                    break
                proposals += 1
                before = node["positions"]
                status = simulator.apply_single_update_step(cube_id, move_id)
                if status == 0:
                    rejected += 1
                    continue
                if status != 1:
                    raise RuntimeError(f"Unexpected simulator result {status!r} during component search.")
                accepted += 1
                child_positions = simulator.cube_position.copy()
                child_key = _typed_digest(child_positions, cube_types, len(target_sets))
                child_g = current_g + 1
                prior_g = best_g.get(child_key)
                if prior_g is not None and prior_g <= child_g:
                    duplicate += 1
                elif child_g <= min(args.max_phase_depth, max_commands_remaining):
                    child_matches = _matches(child_positions, cube_types, target_sets)
                    child_h = _heuristic(child_matches, baseline_matches, child_positions,
                                         cube_types, focus, target_sets)
                    child_moves = node["moves"] + ((cube_id, move_id),)
                    child = {"positions": child_positions, "moves": child_moves,
                             "matches": child_matches, "heuristic": child_h,
                             "digest": child_key}
                    best_g[child_key] = child_g
                    tie += 1
                    priority = child_g + args.heuristic_weight * child_h
                    heapq.heappush(queue, (priority, child_h, -child_matches, tie, child))
                    if (child_matches, -child_h, -child_g) > (
                        best_node["matches"], -best_node["heuristic"], -len(best_node["moves"])
                    ):
                        best_node = child
                # Restore the exact state before trying another command. If the
                # ESA reverse command chooses another legal pivot pattern, reset.
                inverse = simulator.apply_single_update_step(cube_id, move_id ^ 1)
                if inverse != 1 or not np.array_equal(simulator.cube_position, before):
                    simulator.reset(before.copy())

    stats = {
        "states_expanded": expanded,
        "states_queued": len(best_g),
        "proposals": proposals,
        "accepted": accepted,
        "rejected": rejected,
        "duplicate_states": duplicate,
        "queue_remaining": len(queue),
        "best_matches_seen": best_node["matches"],
        "best_focus_distance": int(best_node["heuristic"] * 2),
        "solution_found": found is not None,
    }
    return found, stats


def _run(args: argparse.Namespace) -> Path:
    overall_start = perf_counter()
    os.chdir(ESA_DIR)
    rng = np.random.default_rng(args.seed)
    del rng  # the bounded best-first search itself is deterministic for a seed
    udp = programmable_cubes_UDP(args.problem)
    data_dir = Path(udp.setup["path"])
    initial = np.asarray(np.load(data_dir / "Initial_Config.npy"), dtype=np.int64)
    cube_types = np.asarray(np.load(data_dir / "Initial_Cube_Types.npy"), dtype=np.int64)
    targets = np.asarray(np.load(data_dir / "Target_Config.npy"), dtype=np.int64)
    target_types = np.asarray(np.load(data_dir / "Target_Cube_Types.npy"), dtype=np.int64)
    command_limit = int(udp.setup["max_cmds"])
    type_count = int(max(cube_types.max(), target_types.max())) + 1
    target_sets = _target_sets(targets, target_types, type_count)

    source_path = args.start_result or START_RESULTS[args.problem]
    if not source_path.is_absolute():
        source_path = ROOT / source_path
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if str(source.get("scenario", "")).lower() != args.problem.lower():
        raise ValueError("Warm-start scenario does not match the requested problem.")
    source_best = source.get("best", source.get("best_verified_official_result"))
    if not isinstance(source_best, dict):
        raise ValueError("Warm-start JSON has no recognized best-result object.")
    moves = _moves_from_chromosome(source_best["chromosome"], command_limit)
    positions = _replay(initial, moves)
    if not np.array_equal(positions, np.asarray(source_best["final_positions"], dtype=np.int64)):
        raise RuntimeError("Warm-start replay disagrees with saved positions.")
    baseline_positions = positions.copy()
    baseline_matches = _matches(positions, cube_types, target_sets)
    baseline_fitness = float(udp.fitness(_chromosome(moves))[0])
    if not np.array_equal(np.asarray(udp.final_cube_positions, dtype=np.int64), positions):
        raise RuntimeError("Official UDP baseline replay does not match the simulator replay.")

    proposals = accepted = rejected = states_expanded = 0
    failed_goals: set[tuple[tuple[int, int, int], int]] = set()
    phase_history: list[dict[str, Any]] = []
    deadline = perf_counter() + args.time_limit_seconds
    stop_reason = "phase_limit"

    for phase in range(args.max_phases):
        if proposals >= args.max_proposals or perf_counter() >= deadline or len(moves) >= command_limit:
            stop_reason = "budget_or_command_limit"
            break
        missing = _missing_targets(positions, cube_types, targets, target_types, target_sets)
        missing = [entry for entry in missing if entry not in failed_goals]
        if not missing:
            if _matches(positions, cube_types, target_sets) == len(initial):
                stop_reason = "complete_target_reached"
            else:
                stop_reason = "no_untried_missing_targets"
            break

        focus, source_ids, active_ids, mobility_diagnostics = _mobility_aware_focus(
            positions, cube_types, missing, target_sets,
            sources_per_goal=args.source_cubes_per_goal,
            focus_goal_limit=args.focus_goal_limit,
            radius=args.active_radius,
            active_limit=args.max_active_cubes,
        )
        if not focus or not active_ids:
            stop_reason = "no_eligible_target_component"
            break
        phase_baseline = _matches(positions, cube_types, target_sets)
        phase_remaining = min(args.proposals_per_phase, args.max_proposals - proposals)
        phase_path, phase_stats = _search_one_component(
            args, positions, cube_types, focus, active_ids, target_sets,
            targets, target_types, phase_baseline,
            command_limit - len(moves), phase_remaining, deadline,
        )
        proposals += phase_stats["proposals"]
        accepted += phase_stats["accepted"]
        rejected += phase_stats["rejected"]
        states_expanded += phase_stats["states_expanded"]
        record = {
            "phase": phase + 1,
            "focus_targets": [{"position": list(point), "cube_type": cube_type}
                              for point, cube_type in focus],
            "source_cube_ids": source_ids,
            "active_cube_ids": active_ids,
            "mobility_diagnostics": mobility_diagnostics,
            "starting_matches": phase_baseline,
            "statistics": phase_stats,
        }
        if phase_path is None:
            failed_goals.update(focus)
            record["status"] = "no_exact_improving_macro_found_within_phase_budget"
            phase_history.append(record)
            print(f"{args.problem} phase={phase+1} targets={[p for p, _ in focus]} no macro; "
                  f"expanded={phase_stats['states_expanded']} matches={phase_stats['best_matches_seen']}", flush=True)
            continue

        proposed_positions = np.asarray(phase_path["positions"], dtype=np.int64)
        proposed_moves = moves + list(phase_path["moves"])
        replayed = _replay(initial, proposed_moves)
        if not np.array_equal(replayed, proposed_positions):
            raise RuntimeError("Subgoal macro failed independent full replay; it was not committed.")
        proposed_matches = _matches(replayed, cube_types, target_sets)
        if proposed_matches < phase_baseline + len(focus):
            raise RuntimeError("Constraint search returned a macro that did not satisfy the whole target group.")
        moves = proposed_moves
        positions = replayed
        record["status"] = "macro_replay_pass_committed"
        record["commands_added"] = len(phase_path["moves"])
        record["ending_matches"] = proposed_matches
        phase_history.append(record)
        print(f"{args.problem} phase={phase+1} targets={[p for p, _ in focus]} "
              f"matches={proposed_matches}/{len(initial)} commands={len(moves)}", flush=True)
        if proposed_matches == len(initial):
            stop_reason = "complete_target_reached"
            break
    else:
        stop_reason = "phase_limit"

    final_positions = _replay(initial, moves)
    final_matches = _matches(final_positions, cube_types, target_sets)
    if not np.array_equal(final_positions, positions):
        raise RuntimeError("Final replay differs from committed planner state.")
    fitness = float(udp.fitness(_chromosome(moves))[0])
    if not np.array_equal(np.asarray(udp.final_cube_positions, dtype=np.int64), final_positions):
        raise RuntimeError("Official UDP final positions differ from final independent replay.")
    complete = final_matches == len(initial)

    output_root = args.output_root if args.output_root.is_absolute() else ROOT / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out_dir = output_root / f"component_constraint_{args.problem}_seed_{args.seed}_{stamp}"
    out_dir.mkdir()
    result = {
        "algorithm": "typed target-component constraint search with weighted best-first planning",
        "scenario": args.problem,
        "seed": args.seed,
        "cube_count": len(initial),
        "official_command_limit": command_limit,
        "baseline": {
            "source_result": str(source_path.resolve()),
            "correct_cubes": baseline_matches,
            "commands": len(_moves_from_chromosome(source_best["chromosome"], command_limit)),
            "fitness": baseline_fitness,
        },
        "parameters": {
            "max_proposals": args.max_proposals,
            "proposals_per_phase": args.proposals_per_phase,
            "time_limit_seconds": args.time_limit_seconds,
            "max_states_per_phase": args.max_states,
            "max_phase_depth": args.max_phase_depth,
            "max_phases": args.max_phases,
            "focus_goal_limit": args.focus_goal_limit,
            "source_cubes_per_goal": args.source_cubes_per_goal,
            "active_radius": args.active_radius,
            "max_active_cubes": args.max_active_cubes,
            "heuristic_weight": args.heuristic_weight,
            "phase_goal": "fill every adjacent selected target cell and gain that many global type-aware matches",
        },
        "search": {
            "stop_reason": stop_reason,
            "proposals": proposals,
            "accepted_proposals": accepted,
            "rejected_proposals": rejected,
            "states_expanded": states_expanded,
            "phases": phase_history,
            "elapsed_seconds": perf_counter() - overall_start,
        },
        "best_verified_official_result": {
            "correct_cubes": final_matches,
            "incorrect_cubes": len(initial) - final_matches,
            "match_percent": 100.0 * final_matches / len(initial),
            "all_positions_and_types_match_target": complete,
            "commands": len(moves),
            "fitness": fitness,
            "chromosome": _chromosome(moves).tolist(),
            "final_positions": final_positions.tolist(),
            "replay_status": "PASS",
        },
        "verification": {
            "all_commands_accepted_by_official_simulator": True,
            "independent_replay_from_initial_pass": True,
            "udp_positions_match_replay": True,
            "official_fitness": fitness,
            "command_limit_respected": len(moves) <= command_limit,
        },
    }
    result_file = out_dir / f"{args.problem.lower()}_seed_{args.seed}_result.json"
    result_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{args.problem}: {final_matches}/{len(initial)}, commands={len(moves)}, "
          f"fitness={fitness:.12f}, complete={complete}, replay=PASS, result={result_file}", flush=True)
    return out_dir


def main(argv: list[str] | None = None) -> int:
    _run(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
