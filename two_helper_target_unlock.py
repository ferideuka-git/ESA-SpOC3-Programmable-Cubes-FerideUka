"""Bounded two-helper target-unlock search using the official ESA simulator.

For a misplaced focus cube, try two distinct nearby helper cubes in sequence,
then route the focus to an empty same-type Target. If the focus route alone
does not yield a net placement gain, try routing both helpers to empty Targets
of their own types in both restoration orders. Only independently replayed
net gains are saved.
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

import single_cube_route_sweep as routes  # noqa: E402
import single_cube_helper_route_sweep as one_helper  # noqa: E402
from programmable_cubes_UDP import ProgrammableCubes, programmable_cubes_UDP  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bounded two-helper target-unlock search.")
    parser.add_argument("--problem", choices=("ISS", "JWST", "Enterprise"), required=True)
    parser.add_argument("--start-result", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=52123)
    parser.add_argument("--time-limit-seconds", type=float, default=60.0)
    parser.add_argument("--max-proposals", type=int, default=20000)
    parser.add_argument("--focus-candidates", type=int, default=8)
    parser.add_argument("--focus-offset", type=int, default=0)
    parser.add_argument("--helpers-per-focus", type=int, default=12)
    parser.add_argument("--helper-radius", type=float, default=5.0)
    parser.add_argument("--pair-offset", type=int, default=0,
                        help="Skip ranked ordered helper pairs to resume a bounded pass.")
    parser.add_argument("--max-helper-pairs", type=int, default=60)
    parser.add_argument("--max-route-nodes", type=int, default=160)
    parser.add_argument("--max-route-depth", type=int, default=80)
    parser.add_argument("--restore-route-nodes", type=int, default=100)
    parser.add_argument("--output-root", type=Path,
                        default=ROOT / "results" / "two_helper_target_unlock")
    args = parser.parse_args()
    limits = (args.time_limit_seconds > 0 and args.max_proposals > 0
              and args.focus_candidates > 0 and args.focus_offset >= 0
              and args.helpers_per_focus >= 2 and args.helper_radius > 0
              and args.pair_offset >= 0 and args.max_helper_pairs > 0
              and args.max_route_nodes > 0 and args.max_route_depth > 0
              and args.restore_route_nodes > 0)
    if not limits:
        parser.error("search limits must be positive; helper count must be at least two")
    return args


def _aggregate(stats: dict[str, Any], totals: dict[str, float | int]) -> None:
    totals["proposals"] += int(stats.get("proposals", 0))
    totals["accepted"] += int(stats.get("accepted", 0))
    totals["rejected"] += int(stats.get("rejected", 0))
    totals["route_nodes"] += int(stats.get("nodes", 0))
    totals["route_reposition_moves"] += int(stats.get("path_reposition_moves", 0))
    totals["reset_fallbacks"] += int(stats.get("reset_fallbacks", 0))
    totals["simulator_initialization_seconds"] += float(
        stats.get("simulator_initialization_seconds", 0.0))


def _run(args: argparse.Namespace) -> Path:
    os.chdir(ESA_DIR)
    udp = programmable_cubes_UDP(args.problem)
    data_dir = Path(udp.setup["path"])
    initial = np.asarray(np.load(data_dir / "Initial_Config.npy"), dtype=np.int64)
    cube_types = np.asarray(np.load(data_dir / "Initial_Cube_Types.npy"), dtype=np.int64)
    targets = np.asarray(np.load(data_dir / "Target_Config.npy"), dtype=np.int64)
    target_types = np.asarray(np.load(data_dir / "Target_Cube_Types.npy"), dtype=np.int64)
    command_limit = int(udp.setup["max_cmds"])
    type_count = int(max(cube_types.max(), target_types.max())) + 1
    target_sets = [{tuple(map(int, p)) for p in targets[target_types == t]}
                   for t in range(type_count)]

    source_path = args.start_result if args.start_result.is_absolute() else ROOT / args.start_result
    source = json.loads(source_path.read_text(encoding="utf-8"))
    source_best = source.get("best_verified_official_result", source.get("best"))
    if str(source.get("scenario", "")).lower() != args.problem.lower() or not isinstance(source_best, dict):
        raise ValueError("Start result is for the wrong scenario or has no best-result data.")
    start_moves = routes._moves_from_chromosome(source_best["chromosome"], command_limit)
    start_positions = routes._replay(initial, start_moves)
    if not np.array_equal(start_positions, np.asarray(source_best["final_positions"], dtype=np.int64)):
        raise RuntimeError("Warm-start replay does not match saved positions.")
    baseline_matches = routes._matches(start_positions, cube_types, target_sets)
    baseline_fitness = float(udp.fitness(routes._chromosome(start_moves))[0])
    if not np.array_equal(np.asarray(udp.final_cube_positions, dtype=np.int64), start_positions):
        raise RuntimeError("Warm-start state disagrees with official UDP evaluation.")

    search_start = perf_counter()
    deadline = search_start + args.time_limit_seconds
    totals: dict[str, float | int] = {
        "proposals": 0, "accepted": 0, "rejected": 0, "route_nodes": 0,
        "route_reposition_moves": 0, "reset_fallbacks": 0,
        "simulator_initialization_seconds": 0.0,
    }
    pair_sequences_tested = 0
    helper_pairs_generated = 0
    baseline_legal_helper_actions = 0
    macro: dict[str, Any] | None = None
    final_moves = list(start_moves)
    final_positions = start_positions.copy()
    final_matches = baseline_matches
    stop_reason = "candidate_limit"
    missing = routes._missing_targets(start_positions, cube_types, targets, target_types)
    ranked_focuses = one_helper._ranked_focuses(start_positions, cube_types, missing, target_sets)
    focuses = ranked_focuses[args.focus_offset:args.focus_offset + args.focus_candidates]
    helper_context = ProgrammableCubes(start_positions.copy())

    def try_restore_order(state: np.ndarray, first: int, second: int,
                          budget: int) -> tuple[list[tuple[int, int]], np.ndarray, dict[str, Any]]:
        additions: list[tuple[int, int]] = []
        current = state.copy()
        restore_record: list[dict[str, Any]] = []
        for helper_id in (first, second):
            if perf_counter() >= deadline or int(totals["proposals"]) >= args.max_proposals:
                break
            htype = int(cube_types[helper_id])
            if tuple(map(int, current[helper_id])) in target_sets[htype]:
                continue
            missing_now = routes._missing_targets(current, cube_types, targets, target_types)
            goals = missing_now.get(htype, set())
            if not goals:
                continue
            remaining = min(budget, args.max_proposals - int(totals["proposals"]))
            if remaining <= 0:
                break
            path, after, stats = routes._route_for_cube(
                current, helper_id, goals, args.restore_route_nodes,
                args.max_route_depth, remaining, deadline)
            _aggregate(stats, totals)
            restore_record.append({"cube_id": helper_id, "route_found": path is not None,
                                   "route_commands": len(path) if path is not None else 0})
            if path is None or after is None:
                continue
            additions.extend(path)
            current = after
        return additions, current, {"order": [first, second], "helpers": restore_record}

    for focus_id, focus_type, focus_goals in focuses:
        if perf_counter() >= deadline or int(totals["proposals"]) >= args.max_proposals:
            stop_reason = "time_limit" if perf_counter() >= deadline else "proposal_limit"
            break
        helpers = one_helper._nearby_helpers(
            start_positions, cube_types, focus_id, focus_goals, target_sets,
            helper_context, args.helpers_per_focus, args.helper_radius, 0)
        # First actions must be legal in the current state. Prechecking them
        # avoids spending the pair search on helpers that cannot move at all.
        # The second helper is still allowed to be blocked initially: the first
        # move may unlock it.
        legal_first_moves: dict[int, list[int]] = {}
        for helper_id in helpers:
            legal: list[int] = []
            for move_id in range(6):
                if perf_counter() >= deadline or int(totals["proposals"]) >= args.max_proposals:
                    break
                helper_context.reset(start_positions.copy())
                totals["proposals"] += 1
                status = helper_context.apply_single_update_step(helper_id, move_id)
                if status == 1:
                    totals["accepted"] += 1
                    legal.append(move_id)
                elif status == 0:
                    totals["rejected"] += 1
                else:
                    raise RuntimeError(f"Unexpected precheck status {status!r} for helper move.")
            if legal:
                legal_first_moves[helper_id] = legal
            baseline_legal_helper_actions += len(legal)
            if perf_counter() >= deadline or int(totals["proposals"]) >= args.max_proposals:
                break
        # Ordered pairs make move order part of the search; stable locality rank
        # makes offsets reproducible when resuming from this same start state.
        pairs = [(a, b) for a in legal_first_moves for b in helpers if a != b]
        pairs.sort(key=lambda pair: (helpers.index(pair[0]) + helpers.index(pair[1]),
                                     helpers.index(pair[0]), helpers.index(pair[1])))
        helper_pairs_generated += len(pairs)
        pairs = pairs[args.pair_offset:args.pair_offset + args.max_helper_pairs]

        for first_helper, second_helper in pairs:
            if perf_counter() >= deadline or int(totals["proposals"]) >= args.max_proposals:
                stop_reason = "time_limit" if perf_counter() >= deadline else "proposal_limit"
                break
            for first_move in legal_first_moves[first_helper]:
                if perf_counter() >= deadline or int(totals["proposals"]) >= args.max_proposals:
                    break
                helper_context.reset(start_positions.copy())
                totals["proposals"] += 1
                first_status = helper_context.apply_single_update_step(first_helper, first_move)
                if first_status == 0:
                    totals["rejected"] += 1
                    continue
                if first_status != 1:
                    raise RuntimeError(f"Unexpected first-helper status {first_status!r}.")
                totals["accepted"] += 1
                for second_move in range(6):
                    if perf_counter() >= deadline or int(totals["proposals"]) >= args.max_proposals:
                        break
                    totals["proposals"] += 1
                    second_status = helper_context.apply_single_update_step(second_helper, second_move)
                    if second_status == 0:
                        totals["rejected"] += 1
                        continue
                    if second_status != 1:
                        raise RuntimeError(f"Unexpected second-helper status {second_status!r}.")
                    totals["accepted"] += 1
                    helper_state = helper_context.cube_position.copy()
                    remaining = args.max_proposals - int(totals["proposals"])
                    if remaining <= 0 or perf_counter() >= deadline:
                        helper_context.reset(start_positions.copy())
                        break
                    focus_route, focus_state, stats = routes._route_for_cube(
                        helper_state, focus_id, focus_goals, args.max_route_nodes,
                        args.max_route_depth, min(remaining, 1800), deadline)
                    _aggregate(stats, totals)
                    pair_sequences_tested += 1
                    if focus_route is not None and focus_state is not None:
                        prefix = [(first_helper, first_move), (second_helper, second_move)] + focus_route
                        prefix_state = focus_state
                        candidate_options: list[tuple[list[tuple[int, int]], np.ndarray, dict[str, Any]]] = [
                            ([], prefix_state, {"order": [], "helpers": []})]
                        for restore_order in ((first_helper, second_helper),
                                              (second_helper, first_helper)):
                            extra, restored, record = try_restore_order(
                                prefix_state, restore_order[0], restore_order[1],
                                args.restore_route_nodes * 2)
                            if extra:
                                candidate_options.append((extra, restored, record))
                        for restore_moves, candidate_state, restore_details in candidate_options:
                            candidate_matches = routes._matches(candidate_state, cube_types, target_sets)
                            candidate_commands = start_moves + prefix + restore_moves
                            if candidate_matches <= baseline_matches or len(candidate_commands) > command_limit:
                                continue
                            replay = routes._replay(initial, candidate_commands)
                            if not np.array_equal(replay, candidate_state):
                                raise RuntimeError("Candidate did not match independent ESA replay.")
                            if routes._matches(replay, cube_types, target_sets) != candidate_matches:
                                raise RuntimeError("Replay placement count differs from candidate state.")
                            final_moves = candidate_commands
                            final_positions = replay
                            final_matches = candidate_matches
                            macro = {
                                "focus_cube_id": focus_id, "focus_type": focus_type,
                                "helpers": [{"cube_id": first_helper, "move_id": first_move},
                                            {"cube_id": second_helper, "move_id": second_move}],
                                "focus_route": [[cube, move] for cube, move in focus_route],
                                "restoration": restore_details,
                                "matches_before": baseline_matches,
                                "matches_after": candidate_matches,
                                "macro_commands": len(prefix) + len(restore_moves),
                                "replay_status": "PASS",
                            }
                            print(f"{args.problem} two_helper_macro focus={focus_id} "
                                  f"helpers={first_helper},{second_helper} matches="
                                  f"{candidate_matches}/{len(initial)} commands={len(prefix)+len(restore_moves)} "
                                  f"proposals={totals['proposals']}", flush=True)
                            stop_reason = "verified_net_improvement"
                            break
                        if macro is not None:
                            break
                    # Reinitialize for the next second-move alternative. Every
                    # candidate prefix is replayed from the verified start state.
                    helper_context.reset(start_positions.copy())
                    first_replay = helper_context.apply_single_update_step(first_helper, first_move)
                    if first_replay != 1:
                        raise RuntimeError("Could not restore accepted first-helper state.")
                if macro is not None:
                    break
            if macro is not None:
                break
        if macro is not None:
            break
        if stop_reason in ("time_limit", "proposal_limit"):
            break
    else:
        stop_reason = "no_verified_two_helper_macro_found"

    result_end = perf_counter()
    independent = routes._replay(initial, final_moves)
    if not np.array_equal(independent, final_positions):
        raise RuntimeError("Saved final state disagrees with independent replay.")
    final_fitness = float(udp.fitness(routes._chromosome(final_moves))[0])
    if not np.array_equal(np.asarray(udp.final_cube_positions, dtype=np.int64), independent):
        raise RuntimeError("UDP final positions disagree with independent replay.")
    if routes._matches(independent, cube_types, target_sets) != final_matches:
        raise RuntimeError("UDP replay has a different exact typed-placement count.")

    output_root = args.output_root if args.output_root.is_absolute() else ROOT / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out_dir = output_root / f"two_helper_target_unlock_{args.problem}_seed_{args.seed}_{stamp}"
    out_dir.mkdir()
    result = {
        "algorithm": "two sequential helper moves, focus route, and optional helper restoration",
        "scenario": args.problem, "seed": args.seed, "cube_count": len(initial),
        "official_command_limit": command_limit,
        "baseline": {"source_result": str(source_path.resolve()), "correct_cubes": baseline_matches,
                     "commands": len(start_moves), "fitness": baseline_fitness},
        "parameters": {"time_limit_seconds": args.time_limit_seconds,
                       "max_proposals": args.max_proposals,
                       "focus_candidates": args.focus_candidates,
                       "focus_offset": args.focus_offset,
                       "ranked_focus_count": len(ranked_focuses),
                       "helpers_per_focus": args.helpers_per_focus,
                       "helper_radius": args.helper_radius,
                       "pair_offset": args.pair_offset,
                       "max_helper_pairs": args.max_helper_pairs,
                       "helper_pairs_generated_per_focus": helper_pairs_generated,
                       "max_route_nodes": args.max_route_nodes,
                       "max_route_depth": args.max_route_depth,
                       "restore_route_nodes": args.restore_route_nodes},
        "search": {"stop_reason": stop_reason,
                   "proposals": int(totals["proposals"]), "accepted_proposals": int(totals["accepted"]),
                   "rejected_proposals": int(totals["rejected"]),
                   "ordered_pair_move_sequences_tested": pair_sequences_tested,
                   "baseline_legal_helper_actions": baseline_legal_helper_actions,
                   "route_nodes_expanded": int(totals["route_nodes"]),
                   "route_reposition_moves": int(totals["route_reposition_moves"]),
                   "reset_fallbacks": int(totals["reset_fallbacks"]),
                   "simulator_initialization_seconds": totals["simulator_initialization_seconds"],
                   "elapsed_seconds": result_end - search_start,
                   "deadline_overrun_seconds": max(0.0, result_end - deadline)},
        "verified_macro": macro,
        "best_verified_official_result": {
            "correct_cubes": final_matches, "incorrect_cubes": len(initial) - final_matches,
            "match_percent": 100.0 * final_matches / len(initial),
            "all_positions_and_types_match_target": final_matches == len(initial),
            "commands": len(final_moves), "fitness": final_fitness,
            "chromosome": routes._chromosome(final_moves).tolist(),
            "final_positions": independent.tolist(), "replay_status": "PASS"},
        "verification": {"all_commands_accepted": True, "full_replay_from_initial": "PASS",
                         "udp_positions_match_replay": True, "official_fitness": final_fitness,
                         "command_limit_respected": len(final_moves) <= command_limit},
    }
    result_path = out_dir / f"{args.problem.lower()}_seed_{args.seed}_result.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{args.problem}: {final_matches}/{len(initial)}, commands={len(final_moves)}, "
          f"fitness={final_fitness:.12f}, complete={final_matches == len(initial)}, "
          f"replay=PASS, result={result_path}", flush=True)
    return result_path


if __name__ == "__main__":
    _run(parse_args())
