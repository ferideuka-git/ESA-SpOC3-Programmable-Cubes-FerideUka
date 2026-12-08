"""Whole-configuration annealed legal-move search for ESA SpOC-3.

Unlike cube-to-target route planners, this search follows one complete legal
configuration trajectory. It samples cubes across the whole assembly and may
temporarily accept lower target scores. The official simulator validates every
forward proposal; a rejected legal proposal is undone with its official inverse
rotation and the parent positions are checked before continuing.
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
from time import perf_counter
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
ESA_DIR = ROOT / "SpOC3-main" / "Challenge 3 Programmable Cubes"
sys.path.insert(0, str(ESA_DIR))

import occupied_target_chain_planner as base  # noqa: E402
from programmable_cubes_UDP import programmable_cubes_UDP  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", choices=("JWST", "Enterprise"), required=True)
    parser.add_argument("--start-result", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--time-limit-seconds", type=float, default=60.0)
    parser.add_argument("--max-proposals", type=int, default=3000)
    parser.add_argument("--start-temperature", type=float, default=120.0)
    parser.add_argument("--end-temperature", type=float, default=12.0)
    parser.add_argument("--tabu-size", type=int, default=512)
    parser.add_argument("--output-root", type=Path,
                        default=ROOT / "results" / "global_annealed_configuration_search")
    args = parser.parse_args(argv)
    if args.time_limit_seconds <= 0 or args.max_proposals < 1 or args.tabu_size < 1:
        parser.error("time, proposal and tabu limits must be positive")
    if args.start_temperature <= 0 or args.end_temperature <= 0:
        parser.error("temperatures must be positive")
    return args


def _digest(positions: np.ndarray) -> str:
    return hashlib.blake2b(
        np.ascontiguousarray(positions, dtype=np.int64).view(np.uint8),
        digest_size=16).hexdigest()


def _cube_metrics(position: np.ndarray, cube_type: int,
                  targets_by_type: list[np.ndarray], target_type_at: dict[tuple[int, int, int], int]
                  ) -> tuple[int, int, int]:
    key = tuple(map(int, position))
    exact = int(key in target_type_at and target_type_at[key] == cube_type)
    wrong = int(key in target_type_at and target_type_at[key] != cube_type)
    goals = targets_by_type[cube_type]
    distance = int(np.abs(goals - position).sum(axis=1).min()) if len(goals) else 0
    return exact, wrong, distance


def _score(exact: int, wrong: int, distance: int) -> float:
    # Exact typed placements dominate; wrong-type target occupancy is next;
    # same-type Manhattan distance supplies a small direction signal.
    return 100.0 * exact - 12.0 * wrong - 0.2 * distance


def _result_record(problem: str, moves: list[tuple[int, int]], positions: np.ndarray,
                   matches: int, fitness: float, cube_count: int,
                   command_limit: int) -> dict[str, Any]:
    return {
        "algorithm": "Whole-configuration annealed legal-move search",
        "scenario": problem,
        "cube_count": cube_count,
        "official_command_limit": command_limit,
        "best_verified_official_result": {
            "correct_cubes": int(matches),
            "incorrect_cubes": int(cube_count - matches),
            "match_percent": 100.0 * matches / cube_count,
            "commands": len(moves),
            "fitness": float(fitness),
            "chromosome": base.make_chromosome(moves).tolist(),
            "final_positions": positions.tolist(),
            "replay_status": "PASS",
            "all_positions_and_types_match_target": bool(matches == cube_count),
        },
        "verification": {
            "independent_replay_from_initial": True,
            "all_commands_accepted": True,
            "replay_positions_match_saved_positions": True,
            "udp_positions_match_replay": True,
            "official_target_checker": bool(matches == cube_count),
        },
    }


def run(args: argparse.Namespace) -> Path:
    total_started = perf_counter()
    project_cwd = Path.cwd()
    args.start_result = args.start_result.expanduser()
    if not args.start_result.is_absolute():
        args.start_result = project_cwd / args.start_result
    source_path = args.start_result.resolve()
    source_doc = json.loads(source_path.read_text(encoding="utf-8"))
    if str(source_doc.get("scenario", "")).lower() != args.problem.lower():
        raise ValueError("Warm start belongs to a different scenario.")
    source_best = source_doc.get("best_verified_official_result", source_doc.get("best"))
    if not isinstance(source_best, dict):
        raise ValueError("Warm-start JSON has no supported best-result object.")

    import os
    os.chdir(ESA_DIR)
    udp = programmable_cubes_UDP(args.problem)
    data_dir = Path(udp.setup["path"])
    initial = np.asarray(np.load(data_dir / "Initial_Config.npy"), dtype=np.int64)
    cube_types = np.asarray(np.load(data_dir / "Initial_Cube_Types.npy"), dtype=np.int64)
    targets = np.asarray(np.load(data_dir / "Target_Config.npy"), dtype=np.int64)
    target_types = np.asarray(np.load(data_dir / "Target_Cube_Types.npy"), dtype=np.int64)
    command_limit = int(udp.setup["max_cmds"])
    targets_by_type = [targets[target_types == typ]
                       for typ in range(int(max(cube_types.max(), target_types.max())) + 1)]
    target_type_at = {tuple(map(int, point)): int(typ)
                      for point, typ in zip(targets, target_types)}

    best_moves = base.parse_chromosome(source_best["chromosome"], command_limit)
    sim, replay_count = base.replay(initial, best_moves)
    if (replay_count != len(best_moves)
            or not np.array_equal(sim.cube_position,
                                  np.asarray(source_best["final_positions"], dtype=np.int64))):
        raise ValueError("Warm start failed independent replay from Initial.")
    best_positions = sim.cube_position.copy()
    exact_by_cube = np.zeros(len(initial), dtype=np.int8)
    wrong_by_cube = np.zeros(len(initial), dtype=np.int8)
    distance_by_cube = np.zeros(len(initial), dtype=np.int64)
    for cube_id in range(len(initial)):
        exact_by_cube[cube_id], wrong_by_cube[cube_id], distance_by_cube[cube_id] = _cube_metrics(
            best_positions[cube_id], int(cube_types[cube_id]), targets_by_type, target_type_at)
    best_matches = int(exact_by_cube.sum())
    expected_start = source_best.get("correct_cubes", source_best.get("correct_positions"))
    if expected_start is None or best_matches != int(expected_start):
        raise ValueError("Warm-start placement count differs from official replay.")
    output_root = args.output_root if args.output_root.is_absolute() else ROOT / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = output_root / f"{args.problem}_seed_{args.seed}_{stamp}"
    run_dir.mkdir(exist_ok=False)

    current_moves = list(best_moves)
    warm_start_command_count = len(best_moves)
    current_exact = int(exact_by_cube.sum())
    current_wrong = int(wrong_by_cube.sum())
    current_distance = int(distance_by_cube.sum())
    current_score = _score(current_exact, current_wrong, current_distance)
    rng = random.Random(args.seed)
    tabu = deque([_digest(sim.cube_position)], maxlen=args.tabu_size)
    tabu_set = set(tabu)
    proposals = legal = rejected = rollback_moves = tabu_rejected = 0
    best_events: list[dict[str, Any]] = []
    search_started = perf_counter()
    deadline = search_started + args.time_limit_seconds

    misplaced = [i for i in range(len(initial)) if not exact_by_cube[i]]
    wrong_occupants = [i for i in range(len(initial)) if wrong_by_cube[i]]
    while proposals < args.max_proposals and perf_counter() < deadline:
        proposals += 1
        # Most proposals focus on misplaced cubes, while a substantial share
        # can move correct cubes or arbitrary members as global helpers.
        roll = rng.random()
        if roll < 0.50 and misplaced:
            actor = rng.choice(misplaced)
        elif roll < 0.72 and wrong_occupants:
            actor = rng.choice(wrong_occupants)
        else:
            actor = rng.randrange(len(initial))
        move_id = rng.randrange(6)  # Official ESA move IDs are 0..5.
        parent_digest = _digest(sim.cube_position)
        parent_score = current_score
        status = int(sim.apply_single_update_step(int(actor), int(move_id)))
        if status != 1:
            rejected += 1
            continue
        legal += 1
        candidate_digest = _digest(sim.cube_position)
        if candidate_digest in tabu_set:
            accept = False
            tabu_rejected += 1
        else:
            old_exact = int(exact_by_cube[actor])
            old_wrong = int(wrong_by_cube[actor])
            old_distance = int(distance_by_cube[actor])
            new_exact, new_wrong, new_distance = _cube_metrics(
                sim.cube_position[actor], int(cube_types[actor]), targets_by_type, target_type_at)
            candidate_exact = current_exact - old_exact + new_exact
            candidate_wrong = current_wrong - old_wrong + new_wrong
            candidate_distance = current_distance - old_distance + new_distance
            candidate_score = _score(candidate_exact, candidate_wrong, candidate_distance)
            progress = min(1.0, proposals / max(1, args.max_proposals))
            temperature = args.start_temperature * (
                args.end_temperature / args.start_temperature) ** progress
            delta = candidate_score - current_score
            accept = delta >= 0 or rng.random() < np.exp(delta / temperature)

        if accept:
            if len(current_moves) >= command_limit:
                accept = False
            else:
                current_moves.append((int(actor), int(move_id)))
                exact_by_cube[actor] = new_exact
                wrong_by_cube[actor] = new_wrong
                distance_by_cube[actor] = new_distance
                current_exact = int(exact_by_cube.sum())
                current_wrong = int(wrong_by_cube.sum())
                current_distance = int(distance_by_cube.sum())
                current_score = _score(current_exact, current_wrong, current_distance)
                if len(tabu) == tabu.maxlen:
                    expired = tabu[0]
                    tabu_set.discard(expired)
                tabu.append(candidate_digest)
                tabu_set.add(candidate_digest)
                misplaced = [i for i in range(len(initial)) if not exact_by_cube[i]]
                wrong_occupants = [i for i in range(len(initial)) if wrong_by_cube[i]]
                if current_exact > best_matches:
                    candidate_moves = list(current_moves)
                    replayed, count = base.replay(initial, candidate_moves)
                    if (count != len(candidate_moves)
                            or not np.array_equal(replayed.cube_position, sim.cube_position)):
                        raise RuntimeError("New best failed independent replay from Initial.")
                    fitness = float(udp.fitness(base.make_chromosome(candidate_moves))[0])
                    if not np.array_equal(udp.final_cube_positions, replayed.cube_position):
                        raise RuntimeError("UDP positions disagree with official replay.")
                    verified = base.exact_matches(replayed.cube_position, cube_types,
                                                  base.make_target_sets(
                                                      targets, target_types, len(targets_by_type)))
                    complete = base.complete_match(replayed.cube_position, cube_types,
                                                   targets, target_types)
                    if verified != current_exact:
                        raise RuntimeError("Target checker disagrees with incremental score.")
                    record = _result_record(args.problem, candidate_moves,
                                            replayed.cube_position, verified, fitness,
                                            len(initial), command_limit)
                    record.update({
                        "seed": args.seed,
                        "source_result": str(source_path),
                        "all_positions_and_types_match_target": bool(complete),
                    })
                    event_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
                    event_path = run_dir / f"verified_best_{verified}_{event_stamp}.json"
                    event_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
                    best_moves = candidate_moves
                    best_positions = replayed.cube_position.copy()
                    best_matches = verified
                    best_events.append({"proposals": proposals, "placements": verified,
                                        "commands": len(candidate_moves),
                                        "replay": "PASS", "result": str(event_path)})
                    print(f"{args.problem}: independently verified global gain "
                          f"{best_matches}/{len(initial)} at proposal {proposals}; "
                          f"commands={len(candidate_moves)}", flush=True)
                    # Continue exploration from the verified better state.
                    sim = replayed
                    current_moves = list(best_moves)
                    for cube_id in range(len(initial)):
                        exact_by_cube[cube_id], wrong_by_cube[cube_id], distance_by_cube[cube_id] = (
                            _cube_metrics(sim.cube_position[cube_id], int(cube_types[cube_id]),
                                          targets_by_type, target_type_at))
                    current_exact = int(exact_by_cube.sum())
                    current_wrong = int(wrong_by_cube.sum())
                    current_distance = int(distance_by_cube.sum())
                    current_score = _score(current_exact, current_wrong, current_distance)
                    tabu.clear(); tabu_set.clear()
                    reset_digest = _digest(sim.cube_position)
                    tabu.append(reset_digest); tabu_set.add(reset_digest)
                    misplaced = [i for i in range(len(initial)) if not exact_by_cube[i]]
                    wrong_occupants = [i for i in range(len(initial)) if wrong_by_cube[i]]
                    if complete:
                        break
                continue

        # A legal proposal that is not kept must be reversed immediately.
        undo = int(sim.apply_single_update_step(int(actor), int(move_id ^ 1)))
        rollback_moves += 1
        if undo != 1 or _digest(sim.cube_position) != parent_digest:
            raise RuntimeError(
                f"Official inverse move failed to restore the state: cube={actor}, move={move_id}.")
        if current_score != parent_score:
            raise RuntimeError("Annealing rollback changed the current score.")

    # Verify and save the final best once more, even if the run found no gain.
    final_sim, final_count = base.replay(initial, best_moves)
    if final_count != len(best_moves) or not np.array_equal(final_sim.cube_position, best_positions):
        raise RuntimeError("Final best failed independent replay from Initial.")
    fitness = float(udp.fitness(base.make_chromosome(best_moves))[0])
    if not np.array_equal(udp.final_cube_positions, best_positions):
        raise RuntimeError("Final UDP positions disagree with independent replay.")
    target_sets = base.make_target_sets(targets, target_types, len(targets_by_type))
    final_matches = base.exact_matches(best_positions, cube_types, target_sets)
    complete = base.complete_match(best_positions, cube_types, targets, target_types)
    if final_matches != best_matches:
        raise RuntimeError("Final exact typed-target count differs from verified best.")
    result = _result_record(args.problem, best_moves, best_positions, final_matches,
                            fitness, len(initial), command_limit)
    result.update({
        "seed": args.seed,
        "source_result": str(source_path),
        "parameters": {
            "time_limit_seconds": args.time_limit_seconds,
            "max_proposals": args.max_proposals,
            "start_temperature": args.start_temperature,
            "end_temperature": args.end_temperature,
            "tabu_size": args.tabu_size,
        },
        "search": {
            "proposals": proposals,
            "legal_forward_proposals": legal,
            "rejected_by_official_simulator": rejected,
            "legal_proposals_rolled_back": rollback_moves,
            "tabu_rejections": tabu_rejected,
            "best_commands_added_after_warm_start": max(
                0, len(best_moves) - warm_start_command_count),
            "best_events": best_events,
            "elapsed_seconds": perf_counter() - total_started,
            "search_elapsed_seconds": perf_counter() - search_started,
        },
        "all_positions_and_types_match_target": bool(complete),
        "verification": {
            "independent_replay_from_initial": True,
            "all_commands_accepted": True,
            "replay_positions_match_saved_positions": True,
            "udp_positions_match_replay": True,
            "fitness_matches_udp": True,
            "official_target_checker": bool(complete),
        },
    })
    final_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    result_path = run_dir / f"final_{final_matches}_{final_stamp}.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{args.problem}: final {final_matches}/{len(initial)}; "
          f"commands={len(best_moves)}/{command_limit}; proposals={proposals}; "
          f"legal={legal}; illegal={rejected}; rollback={rollback_moves}; "
          f"fitness={fitness:.12f}; replay=PASS; complete={complete}; "
          f"result={result_path}", flush=True)
    return result_path


def main(argv: list[str] | None = None) -> int:
    run(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
