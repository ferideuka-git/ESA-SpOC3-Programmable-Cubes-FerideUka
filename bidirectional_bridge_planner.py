"""Verified-prefix backward completion for ESA SpOC-3 cube scenarios.

The reverse phase starts at the official Target and searches for the exact
typed arrangement at the end of a previously replay-verified Initial prefix.
The forward prefix is already known; only the missing suffix has to be found.
If the reverse search reaches that arrangement, its legal path is inverted,
same-type cube IDs are remapped at the join, and the combined chromosome is
replayed from Initial before it can be reported as a solution.
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter, sleep
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
ESA_DIR = ROOT / "SpOC3-main" / "Challenge 3 Programmable Cubes"
PROBLEMS = ("ISS", "JWST", "Enterprise")
CURRENT_BEST = {
    "ISS": ROOT / "results" / "global_configuration_mcts"
    / "global_configuration_mcts_ISS_seed_52123_20261123T002750_532453Z" / "iss_seed_52123.json",
    "JWST": ROOT / "results" / "global_configuration_mcts"
    / "global_configuration_mcts_JWST_seed_52123_20261123T002905_103113Z" / "jwst_seed_52123.json",
    "Enterprise": ROOT / "results" / "global_configuration_mcts"
    / "global_configuration_mcts_Enterprise_seed_12345_20261123T003218_023490Z" / "enterprise_seed_12345.json",
}

if not ESA_DIR.is_dir():
    raise FileNotFoundError(f"ESA challenge directory is missing: {ESA_DIR}")
sys.path.insert(0, str(ESA_DIR))
sys.path.insert(0, str(ROOT))
from programmable_cubes_UDP import ProgrammableCubes, programmable_cubes_UDP  # noqa: E402
from parallel_goal_directed_planner import (  # noqa: E402
    BeamNode,
    ParallelGoalDirectedPlanner,
    _digest,
    _exact_metrics,
    _target_sets,
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically replace a JSON checkpoint, retrying transient Windows locks."""
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    last_error: PermissionError | None = None
    for attempt in range(50):
        try:
            temporary.replace(path)
            return
        except PermissionError as error:
            last_error = error
            if attempt < 49:
                sleep(0.1)
    if last_error is not None:
        raise last_error


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search for exact legal bridges between Initial and Target.")
    parser.add_argument("--problem", choices=PROBLEMS, required=True)
    parser.add_argument("--seed", type=int, default=52123)
    parser.add_argument("--start-result", type=Path,
                        help="Current independently verified best JSON; defaults to the historical per-scenario file.")
    parser.add_argument("--resume-checkpoint", type=Path,
                        help="Resume the reverse search from a validated reverse-state checkpoint.")
    parser.add_argument("--checkpoint-every", type=int, default=250,
                        help="Save reverse search state every N proposals (default: 250).")
    parser.add_argument("--reverse-proposals", type=int, default=5_000)
    parser.add_argument("--reverse-time-limit-seconds", type=float, default=90.0)
    parser.add_argument("--anchor-count", type=int, default=3)
    parser.add_argument("--connect-proposals", type=int, default=3_500)
    parser.add_argument("--connect-time-limit-seconds", type=float, default=60.0)
    parser.add_argument("--beam-width", type=int, default=4)
    parser.add_argument("--max-beam-width", type=int, default=8)
    parser.add_argument("--max-generations", type=int, default=20)
    parser.add_argument("--proposals-per-node", type=int, default=300)
    parser.add_argument("--focus-goals", type=int, default=5)
    parser.add_argument("--route-nodes", type=int, default=20)
    parser.add_argument("--route-depth", type=int, default=8)
    parser.add_argument("--macro-depth", type=int, default=3)
    parser.add_argument("--max-blockers", type=int, default=6)
    parser.add_argument("--max-macros-per-node", type=int, default=10)
    parser.add_argument("--stagnation-widen-after", type=int, default=2)
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "bidirectional_bridge_planner")
    args = parser.parse_args(argv)
    if min(args.reverse_proposals, args.checkpoint_every, args.anchor_count, args.connect_proposals,
           args.beam_width, args.max_beam_width, args.max_generations,
           args.proposals_per_node, args.focus_goals, args.route_nodes,
           args.route_depth, args.macro_depth, args.max_blockers,
           args.max_macros_per_node) < 1:
        parser.error("proposal, anchor, and search limits must be positive")
    if args.reverse_time_limit_seconds <= 0 or args.connect_time_limit_seconds <= 0:
        parser.error("time limits must be positive")
    if args.beam_width > args.max_beam_width or args.max_beam_width > 32:
        parser.error("beam width must be <= max beam width <= 32")
    if args.macro_depth > 4:
        parser.error("the reused ESA-backed connector supports macro-depth up to 4")
    return args


def _chromosome(moves: list[tuple[int, int]]) -> np.ndarray:
    return np.asarray([v for pair in moves for v in pair] + [-1], dtype=np.int64)


def _same_type_match(positions: np.ndarray, cube_types: np.ndarray,
                     targets_by_type: list[np.ndarray]) -> int:
    target_sets = [{tuple(map(int, p)) for p in points} for points in targets_by_type]
    return int(sum(tuple(map(int, positions[i])) in target_sets[int(cube_types[i])]
                   for i in range(len(positions))))


def _typed_key(positions: np.ndarray, types: np.ndarray, type_count: int) -> bytes:
    chunks: list[bytes] = []
    for t in range(type_count):
        points = np.asarray(positions[types == t], dtype=np.int64)
        order = np.lexsort((points[:, 2], points[:, 1], points[:, 0]))
        chunks.append(points[order].tobytes())
    return hashlib.blake2b(b"".join(chunks), digest_size=16).digest()


def _replay(initial: np.ndarray, moves: list[tuple[int, int]]) -> np.ndarray:
    sim = ProgrammableCubes(initial.copy())
    for step, (cube_id, move_id) in enumerate(moves):
        if sim.apply_single_update_step(cube_id, move_id, step=step) != 1:
            raise RuntimeError(f"Independent replay rejected command {step}: {(cube_id, move_id)}")
    return sim.cube_position.copy()


def _exact_target(positions: np.ndarray, cube_types: np.ndarray,
                  targets: np.ndarray, target_types: np.ndarray) -> int:
    by_type = [{tuple(map(int, p)) for p in targets[target_types == t]}
               for t in range(int(max(cube_types.max(), target_types.max())) + 1)]
    return int(sum(tuple(map(int, positions[i])) in by_type[int(cube_types[i])]
                   for i in range(len(positions))))


def _distance_to_goal(point: np.ndarray, cube_type: int,
                         goal_by_type: list[np.ndarray],
                         cache: dict[tuple[int, int, int, int], int]) -> int:
    key = (cube_type, int(point[0]), int(point[1]), int(point[2]))
    result = cache.get(key)
    if result is None:
        result = int(np.min(np.abs(goal_by_type[cube_type] - point).sum(axis=1)))
        cache[key] = result
    return result


def _record_anchor(anchors: list[dict[str, Any]], positions: np.ndarray,
                   moves: list[tuple[int, int]], match_count: int,
                   distance_sum: int, cube_types: np.ndarray,
                   type_count: int, anchor_limit: int,
                   command_limit: int) -> None:
    if len(moves) > command_limit:
        return
    key = _typed_key(positions, cube_types, type_count)
    for existing in anchors:
        if existing["key"] == key:
            if (match_count, -distance_sum, -len(moves)) > (
                existing["prefix_overlap"], -existing["distance_sum"], -existing["reverse_commands"]
            ):
                existing.update(positions=positions.copy(), reverse_moves=list(moves),
                                prefix_overlap=match_count, distance_sum=distance_sum,
                                reverse_commands=len(moves))
            return
    anchors.append({
        "key": key,
        "positions": positions.copy(),
        "reverse_moves": list(moves),
        "prefix_overlap": int(match_count),
        "distance_sum": int(distance_sum),
        "reverse_commands": len(moves),
    })
    anchors.sort(key=lambda a: (a["prefix_overlap"], -a["distance_sum"], -a["reverse_commands"]), reverse=True)
    del anchors[anchor_limit:]


def _reverse_anchor_search(args: argparse.Namespace, goal_positions: np.ndarray,
                           goal_types: np.ndarray, target: np.ndarray,
                           target_types: np.ndarray, command_limit: int,
                           checkpoint_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Use legal annealed reverse moves to reach the verified prefix endpoint."""
    rng = np.random.default_rng(args.seed)
    sim = ProgrammableCubes(target.copy())
    type_count = int(max(goal_types.max(), target_types.max())) + 1
    goal_by_type = [goal_positions[goal_types == t] for t in range(type_count)]
    goal_sets = [{tuple(map(int, p)) for p in points} for points in goal_by_type]
    distance_cache: dict[tuple[int, int, int, int], int] = {}
    positions = sim.cube_position
    is_match = np.asarray([
        tuple(map(int, positions[i])) in goal_sets[int(target_types[i])]
        for i in range(len(positions))
    ], dtype=bool)
    distances = np.asarray([
        _distance_to_goal(positions[i], int(target_types[i]), goal_by_type, distance_cache)
        for i in range(len(positions))
    ], dtype=np.int64)
    current_matches = int(is_match.sum())
    current_distance = int(distances.sum())
    base_matches, base_distance = current_matches, current_distance
    reference_distance = max(1, base_distance)
    path: list[tuple[int, int]] = []
    path_states = [sim.cube_position.tobytes()]
    state_index = {path_states[0]: 0}
    anchors: list[dict[str, Any]] = []
    _record_anchor(anchors, sim.cube_position.copy(), [], current_matches, current_distance,
                   target_types, type_count, args.anchor_count, command_limit)
    proposal_count = legal_count = rejected_count = accepted_walk_moves = undone_legal = 0
    loop_erased = restart_count = best_updates = 0
    best_matches, best_distance = current_matches, current_distance
    best_path: list[tuple[int, int]] = []
    best_positions = sim.cube_position.copy()
    stagnant = 0
    target_signature = hashlib.blake2b(
        np.ascontiguousarray(target, dtype=np.int64).view(np.uint8), digest_size=16).hexdigest()
    prefix_signature = hashlib.blake2b(
        np.ascontiguousarray(goal_positions, dtype=np.int64).view(np.uint8), digest_size=16).hexdigest()

    if args.resume_checkpoint is not None:
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if (checkpoint.get("scenario") != args.problem
                or checkpoint.get("target_signature") != target_signature
                or checkpoint.get("prefix_signature") != prefix_signature):
            raise ValueError("Checkpoint does not match this scenario Target and verified prefix.")
        path = [(int(c), int(m)) for c, m in checkpoint["current_reverse_moves"]]
        sim = ProgrammableCubes(target.copy())
        path_states = [sim.cube_position.tobytes()]
        for step, (cube_id, move_id) in enumerate(path):
            if sim.apply_single_update_step(cube_id, move_id, step=step) != 1:
                raise ValueError(f"Checkpoint reverse path fails replay at command {step}.")
            path_states.append(sim.cube_position.tobytes())
        if not np.array_equal(sim.cube_position,
                              np.asarray(checkpoint["current_positions"], dtype=np.int64)):
            raise ValueError("Checkpoint positions do not match its replayed path.")
        state_index = {key: index for index, key in enumerate(path_states)}
        positions = sim.cube_position
        is_match = np.asarray([
            tuple(map(int, positions[i])) in goal_sets[int(target_types[i])]
            for i in range(len(positions))
        ], dtype=bool)
        distances = np.asarray([
            _distance_to_goal(positions[i], int(target_types[i]), goal_by_type, distance_cache)
            for i in range(len(positions))
        ], dtype=np.int64)
        current_matches, current_distance = int(is_match.sum()), int(distances.sum())
        anchors = []
        for item in checkpoint.get("anchors", []):
            anchor_positions = np.asarray(item["positions"], dtype=np.int64)
            anchor_moves = [(int(c), int(m)) for c, m in item["reverse_moves"]]
            anchors.append({
                "key": _typed_key(anchor_positions, target_types, type_count),
                "positions": anchor_positions,
                "reverse_moves": anchor_moves,
                "prefix_overlap": int(item["prefix_overlap"]),
                "distance_sum": int(item["distance_sum"]),
                "reverse_commands": int(item["reverse_commands"]),
            })
        best_path = [(int(c), int(m)) for c, m in checkpoint["best_reverse_moves"]]
        best_positions = _replay(target, best_path)
        if not np.array_equal(best_positions,
                              np.asarray(checkpoint["best_positions"], dtype=np.int64)):
            raise ValueError("Checkpoint best anchor fails independent replay.")
        best_matches = int(checkpoint["best_matches"])
        best_distance = int(checkpoint["best_distance"])
        saved_stats = checkpoint.get("statistics", {})
        proposal_count = int(saved_stats.get("proposals", 0))
        legal_count = int(saved_stats.get("legal_by_ESA", 0))
        rejected_count = int(saved_stats.get("rejected_by_ESA", 0))
        accepted_walk_moves = int(saved_stats.get("accepted_walk_moves", 0))
        undone_legal = int(saved_stats.get("legal_proposals_not_committed", 0))
        loop_erased = int(saved_stats.get("loop_erasures", 0))
        restart_count = int(saved_stats.get("restarts", 0))
        best_updates = int(saved_stats.get("best_updates", 0))
        stagnant = int(checkpoint.get("stagnant", 0))
        rng.bit_generator.state = checkpoint["rng_state"]
        print(f"reverse {args.problem}: resumed {proposal_count} proposals, "
              f"current suffix={len(path)}, best overlap={best_matches}", flush=True)

    def save_checkpoint() -> None:
        payload = {
            "schema_version": 1,
            "scenario": args.problem,
            "target_signature": target_signature,
            "prefix_signature": prefix_signature,
            "current_reverse_moves": [list(m) for m in path],
            "current_positions": sim.cube_position.tolist(),
            "best_reverse_moves": [list(m) for m in best_path],
            "best_positions": best_positions.tolist(),
            "best_matches": int(best_matches),
            "best_distance": int(best_distance),
            "anchors": [{
                "positions": a["positions"].tolist(),
                "reverse_moves": [list(m) for m in a["reverse_moves"]],
                "prefix_overlap": int(a["prefix_overlap"]),
                "distance_sum": int(a["distance_sum"]),
                "reverse_commands": int(a["reverse_commands"]),
            } for a in anchors],
            "rng_state": rng.bit_generator.state,
            "stagnant": int(stagnant),
            "statistics": {
                "proposals": proposal_count,
                "legal_by_ESA": legal_count,
                "rejected_by_ESA": rejected_count,
                "accepted_walk_moves": accepted_walk_moves,
                "legal_proposals_not_committed": undone_legal,
                "loop_erasures": loop_erased,
                "restarts": restart_count,
                "best_updates": best_updates,
            },
        }
        _atomic_write_json(checkpoint_path, payload)

    if args.resume_checkpoint is not None and path:
        save_checkpoint()
    started = perf_counter()
    started = perf_counter()

    for proposal in range(args.reverse_proposals):
        if perf_counter() - started >= args.reverse_time_limit_seconds:
            break
        # Wrong cubes are preferred, but correctly placed cubes stay available as temporary blockers.
        weights = np.where(is_match, 0.08, 0.25 + 1.0 / (1.0 + distances.astype(np.float64)))
        weights /= float(weights.sum())
        cube_id = int(rng.choice(len(positions), p=weights))
        move_id = int(rng.integers(0, 6))
        proposal_count += 1
        old_point = sim.cube_position[cube_id].copy()
        old_match = bool(is_match[cube_id])
        old_distance = int(distances[cube_id])
        accepted = int(sim.apply_single_update_step(cube_id, move_id))
        if accepted != 1:
            rejected_count += 1
            stagnant += 1
        else:
            legal_count += 1
            new_point = sim.cube_position[cube_id].copy()
            cube_type = int(target_types[cube_id])
            new_match = tuple(map(int, new_point)) in goal_sets[cube_type]
            new_distance = _distance_to_goal(new_point, cube_type, goal_by_type, distance_cache)
            new_key = sim.cube_position.tobytes()
            if new_key in state_index:
                # Exact labelled-state loop erasure preserves a replayable suffix.
                keep = state_index[new_key]
                path = path[:keep]
                path_states = path_states[:keep + 1]
                state_index = {key: index for index, key in enumerate(path_states)}
                loop_erased += 1
                undone_legal += 1
                new_matches = current_matches + int(new_match) - int(old_match)
                new_distance_sum = current_distance + new_distance - old_distance
                current_matches, current_distance = new_matches, new_distance_sum
                is_match[cube_id] = new_match
                distances[cube_id] = new_distance
            else:
                delta = (int(new_match) - int(old_match)) + 0.05 * (old_distance - new_distance) / reference_distance
                temperature = 0.45 - 0.25 * (proposal / max(1, args.reverse_proposals))
                take = delta >= 0.0 or rng.random() < math.exp(max(-50.0, delta / max(0.12, temperature)))
                if take and len(path) < command_limit:
                    path.append((cube_id, move_id))
                    path_states.append(new_key)
                    state_index[new_key] = len(path_states) - 1
                    current_matches += int(new_match) - int(old_match)
                    current_distance += new_distance - old_distance
                    is_match[cube_id] = new_match
                    distances[cube_id] = new_distance
                    accepted_walk_moves += 1
                    stagnant = 0
                else:
                    if sim.apply_single_update_step(cube_id, move_id ^ 1) != 1:
                        raise RuntimeError("ESA rejected an inverse in the reverse anchor search.")
                    if not np.array_equal(sim.cube_position[cube_id], old_point):
                        raise RuntimeError("Reverse annealing inverse did not restore the moved cube.")
                    undone_legal += 1
                    stagnant += 1

        if (current_matches, -current_distance, -len(path)) > (best_matches, -best_distance, -len(best_path)):
            best_matches, best_distance = current_matches, current_distance
            best_path = path.copy()
            best_positions = sim.cube_position.copy()
            best_updates += 1
            _record_anchor(anchors, sim.cube_position.copy(), path.copy(), current_matches,
                           current_distance, target_types, type_count, args.anchor_count, command_limit)
            print(f"reverse {args.problem}: prefix overlap {best_matches}/{len(goal_positions)}, "
                  f"suffix={len(best_path)} commands, proposal={proposal_count}", flush=True)
            save_checkpoint()

        if stagnant >= max(800, min(2_000, args.reverse_proposals // 4)):
            sim.reset(target.copy())
            is_match = np.asarray([
                tuple(map(int, sim.cube_position[i])) in goal_sets[int(target_types[i])]
                for i in range(len(sim.cube_position))
            ], dtype=bool)
            distances = np.asarray([
                _distance_to_goal(sim.cube_position[i], int(target_types[i]), goal_by_type, distance_cache)
                for i in range(len(sim.cube_position))
            ], dtype=np.int64)
            current_matches = int(is_match.sum())
            current_distance = int(distances.sum())
            path = []
            path_states = [sim.cube_position.tobytes()]
            state_index = {path_states[0]: 0}
            restart_count += 1
            stagnant = 0

        if proposal_count % args.checkpoint_every == 0:
            save_checkpoint()

    # Keep the best path explicitly, even if it was evicted from the top-K anchor archive.
    if not any(a["key"] == _typed_key(sim.cube_position, target_types, type_count) for a in anchors):
        best_positions = _replay(target, best_path)
        _record_anchor(anchors, best_positions, best_path, best_matches, best_distance,
                       target_types, type_count, args.anchor_count, command_limit)
    anchors.sort(key=lambda a: (a["prefix_overlap"], -a["distance_sum"], -a["reverse_commands"]), reverse=True)
    save_checkpoint()
    stats = {
        "proposals": proposal_count,
        "legal_by_ESA": legal_count,
        "rejected_by_ESA": rejected_count,
        "legal_proposals_not_committed": undone_legal,
        "accepted_walk_moves_after_loop_erasure": accepted_walk_moves,
        "loop_erasures": loop_erased,
        "restarts": restart_count,
        "best_updates": best_updates,
        "prefix_overlap_at_target": base_matches,
        "best_overlap_with_prefix": best_matches,
        "best_reverse_command_count": len(best_path),
        "distance_cache_entries": len(distance_cache),
        "elapsed_seconds": perf_counter() - started,
        "proposal_accounting_balanced": proposal_count == legal_count + rejected_count,
    }
    return anchors, stats


def _make_connector_args(args: argparse.Namespace, seed_offset: int) -> argparse.Namespace:
    return argparse.Namespace(
        seed=args.seed + seed_offset,
        max_proposals=args.connect_proposals,
        time_limit_seconds=args.connect_time_limit_seconds,
        beam_width=args.beam_width,
        max_beam_width=args.max_beam_width,
        max_generations=args.max_generations,
        proposals_per_node=args.proposals_per_node,
        focus_goals=args.focus_goals,
        route_nodes=args.route_nodes,
        route_depth=args.route_depth,
        macro_depth=args.macro_depth,
        max_blockers=args.max_blockers,
        max_macros_per_node=args.max_macros_per_node,
        stagnation_widen_after=args.stagnation_widen_after,
    )


def _annealed_anchor_connect(
    args: argparse.Namespace,
    start_positions: np.ndarray,
    cube_types: np.ndarray,
    prefix_moves: list[tuple[int, int]],
    anchor_positions: np.ndarray,
    anchor_types: np.ndarray,
    command_budget: int,
    seed_offset: int,
    checkpoint_dir: Path,
) -> tuple[BeamNode, dict[str, Any]]:
    """Search the full legal configuration space toward one reverse anchor.

    This is the fallback when the route/macro connector cannot produce a child.
    It allows temporary losses and samples every cube ID, so progress is not
    limited to the first inaccessible focus route.
    """
    from collections import deque

    rng = np.random.default_rng(args.seed + 1009 + seed_offset)
    sim = ProgrammableCubes(start_positions.copy())
    type_count = int(max(cube_types.max(), anchor_types.max())) + 1
    targets_by_type = [anchor_positions[anchor_types == t] for t in range(type_count)]
    target_sets = [{tuple(map(int, p)) for p in points} for points in targets_by_type]
    target_type_at = {tuple(map(int, p)): int(t) for p, t in zip(anchor_positions, anchor_types)}
    exact_by_cube = np.zeros(len(start_positions), dtype=np.int8)
    wrong_by_cube = np.zeros(len(start_positions), dtype=np.int8)
    distance_by_cube = np.zeros(len(start_positions), dtype=np.int64)

    def cube_metrics(cube: int, position: np.ndarray) -> tuple[int, int, int]:
        key = tuple(map(int, position))
        cube_type = int(cube_types[cube])
        exact = int(key in target_sets[cube_type])
        wrong = int(key in target_type_at and target_type_at[key] != cube_type)
        goals = targets_by_type[cube_type]
        distance = int(np.min(np.abs(goals - position).sum(axis=1))) if len(goals) else 0
        return exact, wrong, distance

    for cube in range(len(start_positions)):
        exact_by_cube[cube], wrong_by_cube[cube], distance_by_cube[cube] = cube_metrics(
            cube, sim.cube_position[cube])

    def score(exact: int, wrong: int, distance: int) -> float:
        return 100.0 * exact - 12.0 * wrong - 0.2 * distance

    exact = int(exact_by_cube.sum())
    wrong = int(wrong_by_cube.sum())
    distance = int(distance_by_cube.sum())
    current_score = score(exact, wrong, distance)
    initial_exact = exact
    path: list[tuple[int, int]] = []
    best_path: list[tuple[int, int]] = []
    best_positions = sim.cube_position.copy()
    best_exact, best_wrong, best_distance = exact, wrong, distance
    seen = deque([hashlib.blake2b(best_positions.tobytes(), digest_size=16).digest()],
                 maxlen=512)
    seen_set = set(seen)
    path_states = [sim.cube_position.tobytes()]
    state_index = {path_states[0]: 0}
    proposals = legal = rejected = rolled_back = tabu_rejected = capacity_rejections = 0
    loop_erasures = 0
    backtracks = 0
    suffix_budget = max(0, command_budget - len(prefix_moves))
    complete = exact == len(start_positions)
    checkpoint_file = checkpoint_dir / f"anchor_connector_{seed_offset}_best.json"
    resume_file = checkpoint_dir / f"anchor_connector_{seed_offset}_checkpoint.json"

    def replay_connector(moves: list[tuple[int, int]]) -> np.ndarray:
        replay = ProgrammableCubes(start_positions.copy())
        for step, (cube, move) in enumerate(moves):
            if replay.apply_single_update_step(cube, move, step=step) != 1:
                raise ValueError(f"Saved connector path fails replay at move {step}.")
        return replay.cube_position.copy()

    def signature(positions: np.ndarray) -> str:
        return hashlib.blake2b(np.ascontiguousarray(positions, dtype=np.int64).view(np.uint8),
                               digest_size=16).hexdigest()

    def refresh_metrics(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int]:
        e = np.zeros(len(positions), dtype=np.int8)
        w = np.zeros(len(positions), dtype=np.int8)
        d = np.zeros(len(positions), dtype=np.int64)
        for cube, point in enumerate(positions):
            e[cube], w[cube], d[cube] = cube_metrics(cube, point)
        return e, w, d, int(e.sum()), int(w.sum()), int(d.sum())

    if resume_file.is_file():
        stale_temporary = resume_file.with_suffix(resume_file.suffix + ".tmp")
        candidates = [candidate for candidate in (resume_file, stale_temporary)
                      if candidate.is_file()]
        candidate_path = max(candidates, key=lambda candidate: candidate.stat().st_mtime_ns)
        saved = json.loads(candidate_path.read_text(encoding="utf-8"))
        if (saved.get("schema_version") != 1
                or saved.get("scenario") != args.problem
                or int(saved.get("anchor_index", -1)) != seed_offset
                or saved.get("start_signature") != signature(start_positions)
                or saved.get("anchor_signature") != signature(anchor_positions)):
            raise ValueError("Connector checkpoint does not match this scenario, start, or anchor.")
        path = [(int(c), int(m)) for c, m in saved.get("current_connector_moves", [])]
        replayed_current = replay_connector(path)
        if not np.array_equal(replayed_current,
                              np.asarray(saved["current_positions"], dtype=np.int64)):
            raise ValueError("Connector checkpoint current state disagrees with replay.")
        path_replay = ProgrammableCubes(start_positions.copy())
        path_states = [path_replay.cube_position.tobytes()]
        for step, (cube, move) in enumerate(path):
            if path_replay.apply_single_update_step(cube, move, step=step) != 1:
                raise ValueError(f"Connector checkpoint cycle index fails replay at move {step}.")
            path_states.append(path_replay.cube_position.tobytes())
        if not np.array_equal(path_replay.cube_position, replayed_current):
            raise ValueError("Connector checkpoint cycle index ends in a different state.")
        state_index = {key: index for index, key in enumerate(path_states)}
        sim = ProgrammableCubes(replayed_current.copy())
        exact_by_cube, wrong_by_cube, distance_by_cube, exact, wrong, distance = refresh_metrics(
            replayed_current)
        current_score = score(exact, wrong, distance)
        complete = exact == len(start_positions)
        best_path = [(int(c), int(m)) for c, m in saved.get("best_connector_moves", [])]
        replayed_best = replay_connector(best_path)
        best_positions = np.asarray(saved["best_positions"], dtype=np.int64)
        if not np.array_equal(replayed_best, best_positions):
            raise ValueError("Connector checkpoint best state disagrees with replay.")
        _, _, _, best_exact, best_wrong, best_distance = refresh_metrics(best_positions)
        if (best_exact != int(saved["best_anchor_overlap"])
                or best_wrong != int(saved["best_anchor_wrong_type_occupants"])):
            raise ValueError("Connector checkpoint best placement counts are inconsistent.")
        recent = [bytes.fromhex(item) for item in saved.get("recent_state_hashes", [])]
        if recent:
            seen = deque(recent[-seen.maxlen:], maxlen=seen.maxlen)
            seen_set = set(seen)
        rng.bit_generator.state = saved["rng_state"]
        prior = saved.get("statistics", {})
        proposals = int(prior.get("proposals", 0))
        legal = int(prior.get("legal_proposals", 0))
        rejected = int(prior.get("rejected_proposals", 0))
        rolled_back = int(prior.get("legal_proposals_rolled_back", 0))
        tabu_rejected = int(prior.get("tabu_rejections", 0))
        capacity_rejections = int(prior.get("capacity_rejections", 0))
        loop_erasures = int(prior.get("loop_erasures", 0))
        backtracks = int(prior.get("backtracks", 0))
        print(f"connector {args.problem} anchor={seed_offset}: resumed {proposals} proposals, "
              f"current overlap={exact}/{len(start_positions)}, best={best_exact}", flush=True)

    def save_checkpoint() -> None:
        payload = {
            "schema_version": 1,
            "scenario": args.problem,
            "seed": args.seed + 1009 + seed_offset,
            "anchor_index": seed_offset,
            "start_signature": signature(start_positions),
            "anchor_signature": signature(anchor_positions),
            "current_connector_moves": [list(m) for m in path],
            "current_positions": sim.cube_position.tolist(),
            "best_connector_moves": [list(m) for m in best_path],
            "best_positions": best_positions.tolist(),
            "best_anchor_overlap": best_exact,
            "best_anchor_wrong_type_occupants": best_wrong,
            "best_anchor_distance": best_distance,
            "recent_state_hashes": [key.hex() for key in seen],
            "rng_state": rng.bit_generator.state,
            "statistics": {
                "proposals": proposals,
                "legal_proposals": legal,
                "rejected_proposals": rejected,
                "legal_proposals_rolled_back": rolled_back,
                "tabu_rejections": tabu_rejected,
                "capacity_rejections": capacity_rejections,
                "loop_erasures": loop_erasures,
                "backtracks": backtracks,
            },
        }
        _atomic_write_json(resume_file, payload)

    if resume_file.is_file():
        # The checkpoint was validated and replayed above; refresh its wall-clock budget.
        save_checkpoint()
    started = perf_counter()
    deadline = started + args.connect_time_limit_seconds

    while (not complete and proposals < args.connect_proposals
           and perf_counter() < deadline and suffix_budget > 0):
        proposals += 1
        misplaced = np.flatnonzero(exact_by_cube == 0)
        wrong_targets = np.flatnonzero(wrong_by_cube != 0)
        roll = rng.random()
        if roll < 0.52 and len(misplaced):
            actor = int(rng.choice(misplaced))
        elif roll < 0.74 and len(wrong_targets):
            actor = int(rng.choice(wrong_targets))
        else:
            actor = int(rng.integers(0, len(start_positions)))
        move_id = int(rng.integers(0, 6))
        parent_hash = hashlib.blake2b(sim.cube_position.tobytes(), digest_size=16).digest()
        old_position = sim.cube_position[actor].copy()
        old_exact = int(exact_by_cube[actor])
        old_wrong = int(wrong_by_cube[actor])
        old_distance = int(distance_by_cube[actor])
        if sim.apply_single_update_step(actor, move_id) != 1:
            rejected += 1
            continue
        legal += 1
        child_hash = hashlib.blake2b(sim.cube_position.tobytes(), digest_size=16).digest()
        new_exact, new_wrong, new_distance = cube_metrics(actor, sim.cube_position[actor])
        candidate_exact = exact - old_exact + new_exact
        candidate_wrong = wrong - old_wrong + new_wrong
        candidate_distance = distance - old_distance + new_distance
        candidate_score = score(candidate_exact, candidate_wrong, candidate_distance)
        progress = proposals / max(1, args.connect_proposals)
        temperature = 100.0 * (12.0 / 100.0) ** progress
        delta = candidate_score - current_score
        if child_hash in state_index:
            # Erase a complete legal cycle. The endpoint equals an earlier state,
            # so the shortened path remains an exact replay of the current simulator.
            keep = state_index[child_hash]
            path = path[:keep]
            path_states = path_states[:keep + 1]
            state_index = {key: index for index, key in enumerate(path_states)}
            exact_by_cube, wrong_by_cube, distance_by_cube, exact, wrong, distance = refresh_metrics(
                sim.cube_position)
            current_score = score(exact, wrong, distance)
            loop_erasures += 1
            rolled_back += 1
            if proposals % args.checkpoint_every == 0:
                save_checkpoint()
            continue
        repeated = child_hash in seen_set
        take = (len(path) < suffix_budget and not repeated and (delta >= 0.0 or
                rng.random() < math.exp(max(-50.0, delta / temperature))))
        if take:
            path.append((actor, move_id))
            if len(seen) == seen.maxlen:
                seen_set.discard(seen[0])
            seen.append(child_hash)
            seen_set.add(child_hash)
            path_states.append(child_hash)
            state_index[child_hash] = len(path_states) - 1
            exact_by_cube[actor] = new_exact
            wrong_by_cube[actor] = new_wrong
            distance_by_cube[actor] = new_distance
            exact, wrong, distance = candidate_exact, candidate_wrong, candidate_distance
            current_score = candidate_score
            if exact > best_exact:
                best_exact, best_wrong, best_distance = exact, wrong, distance
                best_positions = sim.cube_position.copy()
                best_path = list(path)
                replayed = replay_connector(best_path)
                if not np.array_equal(replayed, best_positions):
                    raise RuntimeError("Anchor connector best failed suffix replay.")
                checkpoint = {
                    "algorithm": "Bidirectional bridge global annealed connector checkpoint",
                    "scenario": args.problem,
                    "seed": args.seed + 1009 + seed_offset,
                    "anchor_index": seed_offset,
                    "starting_overlap": initial_exact,
                    "best_anchor_overlap": best_exact,
                    "best_anchor_wrong_type_occupants": best_wrong,
                    "best_anchor_distance": best_distance,
                    "commands_from_initial": len(prefix_moves) + len(best_path),
                    "verified_prefix_moves": [list(m) for m in prefix_moves],
                    "connector_moves": [list(m) for m in best_path],
                    "final_positions": best_positions.tolist(),
                    "suffix_replay_from_verified_prefix_pass": True,
                    "complete_target_solution": False,
                    "proposals": proposals,
                    "legal_proposals": legal,
                    "rejected_proposals": rejected,
                }
                _atomic_write_json(checkpoint_file, checkpoint)
                save_checkpoint()
                print(f"connector {args.problem} anchor={seed_offset}: "
                      f"overlap={best_exact}/{len(start_positions)} proposals={proposals}", flush=True)
            complete = exact == len(start_positions)
        else:
            if sim.apply_single_update_step(actor, move_id ^ 1) != 1:
                raise RuntimeError("ESA rejected inverse move in anchor connector.")
            rolled_back += 1
            if hashlib.blake2b(sim.cube_position.tobytes(), digest_size=16).digest() != parent_hash:
                raise RuntimeError("Anchor connector rollback did not restore the parent state.")
            if repeated:
                tabu_rejected += 1
            if len(path) >= suffix_budget:
                capacity_rejections += 1

        if proposals % args.checkpoint_every == 0:
            save_checkpoint()

        if capacity_rejections >= 1_000 and len(path) >= suffix_budget:
            # A capped walk cannot append useful moves. Branch from a shorter
            # prefix of the best anchor-overlap path (or current path if no
            # overlap gain exists), leaving room for a different continuation.
            branch_base = best_path if best_path else path
            keep_fraction = float(rng.uniform(0.55, 0.75))
            path = list(branch_base[:max(0, int(len(branch_base) * keep_fraction))])
            sim = ProgrammableCubes(start_positions.copy())
            path_states = [sim.cube_position.tobytes()]
            state_index = {path_states[0]: 0}
            for step, (cube, move) in enumerate(path):
                if sim.apply_single_update_step(cube, move, step=step) != 1:
                    raise RuntimeError("Backtracked connector prefix failed official replay.")
                path_states.append(sim.cube_position.tobytes())
                state_index[path_states[-1]] = len(path_states) - 1
            exact_by_cube, wrong_by_cube, distance_by_cube, exact, wrong, distance = refresh_metrics(
                sim.cube_position)
            current_score = score(exact, wrong, distance)
            seen.clear()
            seen_set.clear()
            for key in path_states[-seen.maxlen:]:
                seen.append(key)
                seen_set.add(key)
            capacity_rejections = 0
            backtracks += 1
            save_checkpoint()
            print(f"connector {args.problem} anchor={seed_offset}: "
                  f"backtracked to {len(path)} moves; best overlap={best_exact}", flush=True)

    save_checkpoint()

    best_assignment_matches, best_cost, _ = _exact_metrics(
        best_positions, cube_types, targets_by_type,
        [{tuple(map(int, point)): i for i, point in enumerate(points)}
         for points in targets_by_type])
    node = BeamNode(
        positions=best_positions.copy(), moves=tuple(prefix_moves + best_path),
        matches=best_assignment_matches, assignment_cost=best_cost,
        reachable_goals=0, reachable_ids=(), digest=_digest(best_positions),
        parent_digest="", macro={"kind": "global_annealed_anchor_connector"},
    )
    return node, {
        "strategy": "global annealed legal-move connector",
        "proposals": proposals,
        "legal_proposals": legal,
        "rejected_proposals": rejected,
        "legal_proposals_rolled_back": rolled_back,
        "tabu_rejections": tabu_rejected,
        "capacity_rejections": capacity_rejections,
        "loop_erasures": loop_erasures,
        "backtracks": backtracks,
        "unique_recent_states": len(seen_set),
        "elapsed_seconds": perf_counter() - started,
        "best_overlap_with_anchor": best_assignment_matches,
        "anchor_reached": best_assignment_matches == len(start_positions),
        "checkpoint": str(checkpoint_file) if checkpoint_file.exists() else None,
    }


def _connect_forward(args: argparse.Namespace, start_positions: np.ndarray,
                     cube_types: np.ndarray, prefix_moves: list[tuple[int, int]],
                     anchor_positions: np.ndarray, anchor_types: np.ndarray, command_budget: int,
                     seed_offset: int, checkpoint_dir: Path) -> tuple[BeamNode, dict[str, Any]]:
    """Connect the verified prefix endpoint to a reverse-search anchor."""
    per_type = [anchor_positions[anchor_types == t]
                for t in range(int(max(cube_types.max(), anchor_types.max())) + 1)]
    indices = [{tuple(map(int, point)): i for i, point in enumerate(points)} for points in per_type]
    target_sets = _target_sets(anchor_positions, anchor_types, len(per_type))
    target_types_at = {tuple(map(int, p)): int(t) for p, t in zip(anchor_positions, anchor_types)}
    connector_args = _make_connector_args(args, seed_offset)
    started = perf_counter()
    planner = ParallelGoalDirectedPlanner(
        connector_args, start_positions.copy(), cube_types, per_type, indices,
        target_sets, target_types_at, started,
    )
    matches, cost, _ = _exact_metrics(start_positions, cube_types, per_type, indices)
    root = BeamNode(
        positions=start_positions.copy(), moves=tuple(prefix_moves), matches=matches, assignment_cost=cost,
        reachable_goals=0, reachable_ids=(), digest=_digest(start_positions),
        parent_digest="", macro={"kind": "verified_prefix_root"},
    )
    planner.seen.add(root.digest)
    beam = [root]
    best = root
    generation = 0
    stop_reason = "proposal_limit"

    while (planner.can_probe() and generation < connector_args.max_generations
           and best.matches < len(start_positions)):
        generation += 1
        candidates: dict[bytes, BeamNode] = {}
        for beam_index, parent in enumerate(beam):
            if not planner.can_probe():
                break
            remaining = max(1, len(beam) - beam_index)
            share = min(connector_args.proposals_per_node,
                        max(1, (connector_args.max_proposals - planner.stats["proposals"]) // remaining))
            planner.begin_node_expansion(share)
            try:
                expanded = planner.expand_node(parent, command_budget)
            finally:
                planner.end_node_expansion()
            for node in expanded:
                if node.digest not in candidates:
                    candidates[node.digest] = node
        if not candidates:
            stop_reason = "no_new_connector_candidates"
            break
        candidate_list = list(candidates.values())
        generation_best = max(candidate_list, key=lambda n: (n.matches, -n.assignment_cost, -len(n.moves)))
        if (generation_best.matches, -generation_best.assignment_cost, -len(generation_best.moves)) > (
            best.matches, -best.assignment_cost, -len(best.moves)
        ):
            best = generation_best
        for node in candidate_list:
            planner.seen.add(node.digest)
        beam = planner.choose_beam(candidate_list, connector_args.beam_width)
        if best.matches == len(start_positions):
            stop_reason = "anchor_reached"
            break
    else:
        if best.matches == len(start_positions):
            stop_reason = "anchor_reached"
        elif not planner.time_left():
            stop_reason = "time_limit"
        elif planner.stats["proposals"] >= connector_args.max_proposals:
            stop_reason = "proposal_limit"
        elif generation >= connector_args.max_generations:
            stop_reason = "generation_limit"

    connector_stats = {
        "stop_reason": stop_reason,
        "generations": generation,
        "proposals": planner.stats["proposals"],
        "legal_proposals": planner.stats["legal_proposals"],
        "rejected_proposals": planner.stats["rejected_proposals"],
        "unique_states_seen": len(planner.seen),
        "beam_nodes_expanded": planner.stats["beam_nodes_expanded"],
        "route_nodes_expanded": planner.stats["route_nodes_expanded"],
        "macro_actions_generated": planner.stats["macro_actions_generated"],
        "macro_actions_pruned": planner.stats["macro_actions_pruned"],
        "elapsed_seconds": perf_counter() - started,
        "best_overlap_with_anchor": best.matches,
        "anchor_reached": best.matches == len(start_positions),
    }
    if best.matches < len(start_positions):
        annealed, annealed_stats = _annealed_anchor_connect(
            args, start_positions, cube_types, prefix_moves, anchor_positions,
            anchor_types, command_budget, seed_offset, checkpoint_dir,
        )
        if (annealed.matches, -annealed.assignment_cost, -len(annealed.moves)) > (
            best.matches, -best.assignment_cost, -len(best.moves)
        ):
            best = annealed
        connector_stats["global_annealed_fallback"] = annealed_stats
        connector_stats["best_overlap_with_anchor"] = best.matches
        connector_stats["anchor_reached"] = best.matches == len(start_positions)
        if connector_stats["anchor_reached"]:
            connector_stats["stop_reason"] = "anchor_reached_by_global_annealed_fallback"
    return best, connector_stats


def _identity_map(anchor_positions: np.ndarray, anchor_types: np.ndarray,
                  connected_positions: np.ndarray, initial_types: np.ndarray) -> dict[int, int]:
    forward_by_typed_position = {
        (int(initial_types[i]), tuple(map(int, connected_positions[i]))): i
        for i in range(len(connected_positions))
    }
    mapping: dict[int, int] = {}
    for reverse_id, point in enumerate(anchor_positions):
        key = (int(anchor_types[reverse_id]), tuple(map(int, point)))
        if key not in forward_by_typed_position:
            raise RuntimeError("Connector reached the anchor score but not the exact typed arrangement.")
        mapping[reverse_id] = forward_by_typed_position[key]
    if len(set(mapping.values())) != len(mapping):
        raise RuntimeError("Typed anchor remapping is not one-to-one.")
    return mapping


def _full_match(positions: np.ndarray, initial_types: np.ndarray,
                targets: np.ndarray, target_types: np.ndarray) -> bool:
    return _exact_target(positions, initial_types, targets, target_types) == len(positions)


def _output_dir(root: Path, scenario: str, seed: int) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path = root / f"bidirectional_bridge_{scenario}_seed_{seed}_{stamp}"
    path.mkdir()
    return path


def _extract_moves(chromosome: list[int] | np.ndarray) -> list[tuple[int, int]]:
    values = np.asarray(chromosome, dtype=np.int64)
    stops = np.flatnonzero(values == -1)
    if len(stops) != 1 or int(stops[0]) != len(values) - 1 or int(stops[0]) % 2:
        raise ValueError("Verified prefix chromosome must be cube/move pairs followed by one -1.")
    return [(int(values[i]), int(values[i + 1])) for i in range(0, int(stops[0]), 2)]


def run(args: argparse.Namespace) -> Path:
    overall_start = perf_counter()
    if args.start_result is not None:
        args.start_result = args.start_result.expanduser()
        if not args.start_result.is_absolute():
            args.start_result = ROOT / args.start_result
        args.start_result = args.start_result.resolve()
    if args.resume_checkpoint is not None:
        args.resume_checkpoint = args.resume_checkpoint.expanduser().resolve()
    os.chdir(ESA_DIR)
    udp = programmable_cubes_UDP(args.problem)
    data = Path(udp.setup["path"])
    initial = np.asarray(np.load(data / "Initial_Config.npy"), dtype=np.int64)
    initial_types = np.asarray(np.load(data / "Initial_Cube_Types.npy"), dtype=np.int64)
    target = np.asarray(np.load(data / "Target_Config.npy"), dtype=np.int64)
    target_types = np.asarray(np.load(data / "Target_Cube_Types.npy"), dtype=np.int64)
    command_limit = int(udp.setup["max_cmds"])

    baseline_path = args.start_result if args.start_result is not None else CURRENT_BEST[args.problem]
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if str(baseline.get("scenario", args.problem)).lower() != args.problem.lower():
        raise ValueError("Warm-start JSON belongs to a different scenario.")
    baseline_best = baseline.get("best_verified_official_result", baseline.get("best"))
    if not isinstance(baseline_best, dict):
        raise ValueError("Warm-start JSON contains no supported best-result object.")
    baseline_exact = int(baseline_best.get("correct_positions", baseline_best.get("correct_cubes", 0)))
    baseline_fitness = float(baseline_best["fitness"])
    prefix_moves = _extract_moves(baseline_best["chromosome"])
    if len(prefix_moves) > command_limit:
        raise RuntimeError("Verified prefix exceeds the scenario command limit.")
    warm_positions = _replay(initial, prefix_moves)
    saved_warm_positions = np.asarray(baseline_best["final_positions"], dtype=np.int64)
    if not np.array_equal(warm_positions, saved_warm_positions):
        raise RuntimeError("Historical prefix replay differs from its saved final positions.")
    baseline_replayed_fitness = float(udp.fitness(_chromosome(prefix_moves))[0])
    if (not np.array_equal(np.asarray(udp.final_cube_positions, dtype=np.int64), warm_positions)
            or not np.isclose(baseline_replayed_fitness, baseline_fitness, rtol=0.0, atol=1e-12)):
        raise RuntimeError("Historical prefix fails independent official fitness verification.")
    prefix_overlap = _same_type_match(warm_positions, initial_types,
                                     [target[target_types == t] for t in range(int(max(initial_types.max(), target_types.max())) + 1)])
    if prefix_overlap != baseline_exact:
        raise RuntimeError("Historical prefix exact score differs from its source JSON.")

    if args.resume_checkpoint is None:
        out_dir = _output_dir(args.output_root if args.output_root.is_absolute()
                              else ROOT / args.output_root, args.problem, args.seed)
        checkpoint_path = out_dir / "reverse_checkpoint.json"
    else:
        checkpoint_path = args.resume_checkpoint
        out_dir = checkpoint_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Reverse checkpoint does not exist: {checkpoint_path}")

    anchors, reverse_stats = _reverse_anchor_search(
        args, warm_positions, initial_types, target, target_types, command_limit, checkpoint_path
    )
    reverse_validation: list[dict[str, Any]] = []
    for idx, anchor in enumerate(anchors):
        replay = _replay(target, anchor["reverse_moves"])
        if not np.array_equal(replay, anchor["positions"]):
            raise RuntimeError(f"Reverse anchor {idx} does not replay to its saved positions.")
        observed = _same_type_match(replay, target_types, [warm_positions[initial_types == t]
                                            for t in range(int(max(initial_types.max(), target_types.max())) + 1)])
        if observed != anchor["prefix_overlap"]:
            raise RuntimeError(f"Reverse anchor {idx} has an inconsistent warm-prefix overlap score.")
        reverse_validation.append({
            "anchor_index": idx,
            "reverse_replay_pass": True,
            "warm_prefix_overlap": observed,
            "reverse_commands": len(anchor["reverse_moves"]),
        })

    attempts: list[dict[str, Any]] = []
    full_solution: dict[str, Any] | None = None
    for idx, anchor in enumerate(anchors):
        suffix_length = len(anchor["reverse_moves"])
        connection_budget = command_limit - suffix_length
        if connection_budget < 0:
            attempts.append({"anchor_index": idx, "status": "reverse_suffix_exceeds_command_limit"})
            continue
        node, connect_stats = _connect_forward(
            args, warm_positions, initial_types, prefix_moves, anchor["positions"], target_types,
            connection_budget, idx, out_dir,
        )
        attempt = {
            "anchor_index": idx,
            "anchor_warm_prefix_overlap": anchor["prefix_overlap"],
            "reverse_suffix_commands": suffix_length,
            "connection_command_budget": connection_budget,
            "additional_connection_commands": len(node.moves) - len(prefix_moves),
            **connect_stats,
        }
        if not connect_stats["anchor_reached"]:
            attempt["status"] = "anchor_not_reached"
            attempts.append(attempt)
            continue

        mapping = _identity_map(anchor["positions"], target_types, node.positions, initial_types)
        suffix = [(mapping[cube_id], move_id ^ 1)
                  for cube_id, move_id in reversed(anchor["reverse_moves"])]
        complete_moves = list(node.moves) + suffix
        if len(complete_moves) > command_limit:
            attempt["status"] = "joined_path_exceeds_command_limit"
            attempt["joined_commands"] = len(complete_moves)
            attempts.append(attempt)
            continue

        final_positions = _replay(initial, complete_moves)
        if not _full_match(final_positions, initial_types, target, target_types):
            attempt["status"] = "joined_path_replay_not_full_target"
            attempts.append(attempt)
            continue
        fitness = float(udp.fitness(_chromosome(complete_moves))[0])
        if not np.array_equal(np.asarray(udp.final_cube_positions, dtype=np.int64), final_positions):
            raise RuntimeError("udp.fitness replay disagrees with the joined path replay.")
        full_solution = {
            "chromosome": _chromosome(complete_moves).tolist(),
            "moves": complete_moves,
            "positions": final_positions,
            "commands": len(complete_moves),
            "fitness": fitness,
        }
        attempt["status"] = "complete_verified_solution"
        attempt["joined_commands"] = len(complete_moves)
        attempts.append(attempt)
        break

    complete = full_solution is not None
    if complete:
        assert full_solution is not None
        report_best: dict[str, Any] = {
            "correct_cubes": len(initial),
            "incorrect_cubes": 0,
            "all_positions_and_types_match_target": True,
            "commands": full_solution["commands"],
            "fitness": full_solution["fitness"],
            "chromosome": full_solution["chromosome"],
            "final_positions": full_solution["positions"].tolist(),
        }
        replay_status = "PASS"
    else:
        report_best = {
            "correct_cubes": baseline_exact,
            "incorrect_cubes": len(initial) - baseline_exact,
            "all_positions_and_types_match_target": False,
            "commands": int(baseline_best.get("commands", len(baseline_best.get("chromosome", [])) // 2)),
            "fitness": baseline_fitness,
            "source_json": str(baseline_path.resolve()),
        }
        replay_status = "not_completed_by_bridge_search; historical best remains independently verified"

    output = {
        "algorithm": "Bidirectional dependency bridge: reverse annealed anchors + exact forward typed-state connection",
        "scenario": args.problem,
        "seed": args.seed,
        "cube_count": len(initial),
        "official_command_limit": command_limit,
        "complete_solution_found": complete,
        "all_positions_and_types_match_target": complete,
        "best_verified_official_result": report_best,
        "baseline_best_result_json": str(baseline_path.resolve()),
        "reverse_search": {
            "parameters": {
                "proposals": args.reverse_proposals,
                "time_limit_seconds": args.reverse_time_limit_seconds,
                "anchor_count": args.anchor_count,
                "objective": "reach the exact type-aware configuration at the end of the verified warm prefix",
                "temporary_correct_cube_relocation_allowed": True,
            },
            "statistics": reverse_stats,
            "anchors": [{
                "warm_prefix_overlap": int(a["prefix_overlap"]),
                "reverse_commands": int(a["reverse_commands"]),
                "distance_sum_to_warm_prefix": int(a["distance_sum"]),
                "positions": a["positions"].tolist(),
                "reverse_moves": [list(m) for m in a["reverse_moves"]],
            } for a in anchors],
            "independent_replay_validation": reverse_validation,
        },
        "forward_connection_attempts": attempts,
        "final_verification": {
            "status": replay_status,
            "full_solution_independent_replay_pass": bool(complete),
            "fitness_verified_by_official_udp": bool(complete),
            "command_limit_respected": bool(complete) if complete else None,
        },
        "total_runtime_seconds": perf_counter() - overall_start,
    }
    result_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    if complete and full_solution is not None:
        result_file = out_dir / f"{args.problem.lower()}_seed_{args.seed}_complete_{result_stamp}.json"
    else:
        result_file = out_dir / f"{args.problem.lower()}_seed_{args.seed}_bridge_search_{result_stamp}.json"
    result_file.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(
        f"{args.problem}: reverse anchors={len(anchors)}, "
        f"best warm-prefix overlap={max((a['prefix_overlap'] for a in anchors), default=0)}/{len(initial)}, "
        f"complete={complete}, official_best={report_best['correct_cubes']}/{len(initial)}, "
        f"replay={replay_status}, results={result_file}", flush=True,
    )
    return out_dir


def main(argv: list[str] | None = None) -> int:
    run(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
