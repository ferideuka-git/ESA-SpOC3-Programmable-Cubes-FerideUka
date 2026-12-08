"""Global typed-target vacancy-chain search for ESA Programmable Cubes.

This search treats the current assembly as one configuration. It first assigns
every cube to a distinct target of its type, then traces occupied-target
dependencies until an empty target is found. The resulting chain is scheduled
backwards from that vacancy. A diverse beam explores complete simulator states
and allows temporary placement losses; every transition is applied by the
official ESA simulator.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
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
sys.path.insert(0, str(ESA_DIR))

import advanced_optimizer as assignment  # noqa: E402
import occupied_target_chain_planner as base  # noqa: E402
from programmable_cubes_UDP import (  # noqa: E402
    ProgrammableCubes,
    programmable_cubes_UDP,
)


Cell = tuple[int, int, int]
Move = tuple[int, int]
State = tuple[np.ndarray, tuple[np.ndarray, ...], tuple[np.ndarray, ...], Any]


@dataclass
class Chain:
    # Goal cells are in executable order: empty end first, focus goal last.
    actors: tuple[int, ...]
    goals: tuple[Cell, ...]
    source_focus: int
    dependency_ids: tuple[int, ...]
    cyclic: bool = False


@dataclass
class Node:
    state: State
    moves: tuple[Move, ...]
    matches: int
    chain_prefix: int
    chain_hits: int
    chain_distance: int
    global_distance: int
    wrong_target_occupants: int
    digest: str


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search global typed-target vacancy chains with legal simulator states.")
    parser.add_argument("--problem", choices=("JWST", "Enterprise"), required=True)
    parser.add_argument("--start-result", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--time-limit-seconds", type=float, default=90.0)
    parser.add_argument("--max-proposals", type=int, default=1800)
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--max-chains", type=int, default=12)
    parser.add_argument("--max-actors-per-state", type=int, default=240)
    parser.add_argument("--neighbor-radius", type=int, default=3)
    parser.add_argument("--output-root", type=Path,
                        default=ROOT / "results" / "global_vacancy_chain_search")
    args = parser.parse_args(argv)
    if min(args.max_proposals, args.beam_width, args.depth, args.max_chains,
           args.max_actors_per_state, args.neighbor_radius) < 1:
        parser.error("search dimensions and budgets must be positive")
    if args.time_limit_seconds <= 0:
        parser.error("--time-limit-seconds must be positive")
    return args


def _digest(positions: np.ndarray) -> str:
    return hashlib.blake2b(
        np.ascontiguousarray(positions, dtype=np.int64).view(np.uint8),
        digest_size=16).hexdigest()


def _read_start(path: Path, problem: str, command_limit: int
                ) -> tuple[list[Move], dict[str, Any]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if str(document.get("scenario", "")).lower() != problem.lower():
        raise ValueError("Start result belongs to a different scenario.")
    best = document.get("best_verified_official_result", document.get("best"))
    if not isinstance(best, dict):
        raise ValueError("Start result has no supported verified-best object.")
    replay_status = best.get("replay_status")
    if replay_status is None and isinstance(document.get("verification"), dict):
        replay_status = ("PASS" if document["verification"].get(
            "independent_replay_from_initial") else None)
    if replay_status != "PASS":
        raise ValueError("Start result is not marked as independently replay-verified.")
    moves = base.parse_chromosome(best["chromosome"], command_limit)
    return moves, best


def _typed_assignment(positions: np.ndarray, cube_types: np.ndarray,
                      targets: np.ndarray, target_types: np.ndarray
                      ) -> tuple[np.ndarray, int, int]:
    type_count = int(max(cube_types.max(), target_types.max())) + 1
    targets_by_type = [targets[target_types == typ] for typ in range(type_count)]
    target_indices = [
        {tuple(map(int, point)): index for index, point in enumerate(group)}
        for group in targets_by_type
    ]
    matches, cost, goals = assignment._global_assignment(
        positions, cube_types, targets_by_type, target_indices)
    return np.asarray(goals, dtype=np.int64), int(matches), int(cost)


def _build_vacancy_chains(
    positions: np.ndarray, cube_types: np.ndarray, targets: np.ndarray,
    target_types: np.ndarray,
) -> tuple[list[Chain], list[dict[str, Any]], np.ndarray]:
    goals, _matches, _cost = _typed_assignment(
        positions, cube_types, targets, target_types)
    occupied = {tuple(map(int, point)): cube_id
                for cube_id, point in enumerate(positions)}
    target_type_at = {tuple(map(int, point)): int(typ)
                      for point, typ in zip(targets, target_types)}
    chains: dict[tuple[tuple[int, ...], tuple[Cell, ...]], Chain] = {}
    cycles: list[dict[str, Any]] = []
    for focus in range(len(positions)):
        focus_goal = tuple(map(int, goals[focus]))
        if (tuple(map(int, positions[focus])) in
                {tuple(map(int, point)) for point, typ in zip(targets, target_types)
                 if int(typ) == int(cube_types[focus])}):
            continue
        blocker = occupied.get(focus_goal)
        if blocker is None or int(cube_types[blocker]) == int(cube_types[focus]):
            continue
        members = [int(focus)]
        seen = {int(focus)}
        current = int(blocker)
        terminal_empty = False
        while current not in seen:
            seen.add(current)
            members.append(current)
            next_goal = tuple(map(int, goals[current]))
            next_occupant = occupied.get(next_goal)
            if next_occupant is None:
                terminal_empty = True
                break
            # A same-type occupant cannot be assigned this occupied target by
            # the Hungarian matching; assert the invariant instead of treating
            # an identity swap as a physical vacancy.
            if int(cube_types[next_occupant]) == int(cube_types[current]):
                break
            current = int(next_occupant)
        if current in seen and not terminal_empty and len(members) > 1:
            cycles.append({"focus": int(focus), "members": members,
                           "goal_cells": [list(map(int, goals[cube]))
                                          for cube in members]})
            continue
        if not terminal_empty:
            continue
        actors = tuple(reversed(members))
        goal_cells = tuple(tuple(map(int, goals[cube])) for cube in actors)
        key = (actors, goal_cells)
        chains.setdefault(key, Chain(
            actors=actors, goals=goal_cells, source_focus=int(focus),
            dependency_ids=tuple(members[1:])))
    ordered = sorted(chains.values(),
                     key=lambda item: (-len(item.actors),
                                       sum(int(np.abs(positions[cube] - np.asarray(goal)).sum())
                                           for cube, goal in zip(item.actors, item.goals)),
                                       item.source_focus))
    # Keep every chain in the run summary even when only a bounded subset is
    # searched in this segment.
    report = [{"focus": chain.source_focus,
               "actors_in_vacancy_order": list(chain.actors),
               "goal_cells_in_vacancy_order": [list(goal) for goal in chain.goals],
               "dependency_ids": list(chain.dependency_ids),
               "length": len(chain.actors)} for chain in ordered]
    report.extend({"cyclic_dependency": True, **cycle} for cycle in cycles)
    return ordered, report, goals


def _target_metrics(positions: np.ndarray, cube_types: np.ndarray,
                    target_sets: list[set[Cell]], target_type_at: dict[Cell, int]
                    ) -> tuple[int, int, int]:
    exact = sum(tuple(map(int, point)) in target_sets[int(cube_types[index])]
                for index, point in enumerate(positions))
    wrong = sum(
        1 for index, point in enumerate(positions)
        if (typ := target_type_at.get(tuple(map(int, point)))) is not None
        and typ != int(cube_types[index]))
    distance = 0
    for index, point in enumerate(positions):
        choices = target_sets[int(cube_types[index])]
        if choices:
            distance += min(sum(abs(int(point[axis]) - goal[axis])
                                for axis in range(3)) for goal in choices)
    return int(exact), int(wrong), int(distance)


def _chain_profile(positions: np.ndarray, cube_types: np.ndarray,
                   target_sets: list[set[Cell]], chain: Chain) -> tuple[int, int, int]:
    occupied = {tuple(map(int, point)): int(cube_types[index])
                for index, point in enumerate(positions)}
    prefix = 0
    for actor, goal in zip(chain.actors, chain.goals):
        if occupied.get(goal) != int(cube_types[actor]):
            break
        prefix += 1
    hits = sum(occupied.get(goal) == int(cube_types[actor])
               for actor, goal in zip(chain.actors, chain.goals))
    distance = sum(min(sum(abs(int(positions[cube, axis]) - goal[axis])
                           for axis in range(3))
                       for cube in np.flatnonzero(cube_types == int(cube_types[actor])))
                   for actor, goal in zip(chain.actors, chain.goals)
                   if occupied.get(goal) != int(cube_types[actor]))
    return int(prefix), int(hits), int(distance)


def _candidate_actors(state: State, chain: Chain, cube_types: np.ndarray,
                      target_type_at: dict[Cell, int], radius: int,
                      maximum: int, rng: np.random.Generator) -> list[int]:
    positions, _surroundings, neighbours, _moveset = state
    chain_ids = set(chain.actors)
    graph_distance = {cube: 0 for cube in chain_ids}
    queue = deque(chain.actors)
    while queue:
        cube = queue.popleft()
        if graph_distance[cube] >= radius:
            continue
        for raw_neighbor in neighbours[cube]:
            neighbor = int(raw_neighbor)
            if neighbor not in graph_distance:
                graph_distance[neighbor] = graph_distance[cube] + 1
                queue.append(neighbor)
    goal_cells = chain.goals
    score: dict[int, tuple[int, int, int, int]] = {}
    for cube in range(len(positions)):
        point = tuple(map(int, positions[cube]))
        goal_distance = min((sum(abs(point[axis] - goal[axis]) for axis in range(3))
                             for goal in goal_cells), default=10**6)
        conflict = int(point in target_type_at and
                       target_type_at[point] != int(cube_types[cube]))
        graph = graph_distance.get(cube, radius + 1)
        # Chain actors, structural neighbors, target-near actors, and actual
        # wrong-type target occupants all remain candidates. The rank is only
        # a compute budget; a seeded global sample supplements local candidates.
        if cube in chain_ids or graph <= radius or goal_distance <= radius + 1 or conflict:
            score[cube] = (0 if cube in chain_ids else 1 if graph <= radius else 2,
                           graph, goal_distance, -conflict)
    ranked = sorted(score, key=lambda cube: (score[cube], cube))
    # Reserve part of every state's action budget for cubes outside the local
    # vacancy-chain neighborhood. Otherwise an articulation or long-range
    # helper omitted by the local ranking can never enter the search frontier.
    chain_order = list(chain.actors)
    chain_set = set(chain_order)
    local_order = [cube for cube in ranked if cube not in chain_set]
    global_candidates = [cube for cube in range(len(positions))
                         if cube not in chain_set and cube not in score]
    global_slots = min(len(global_candidates), max(1, maximum // 2))
    local_slots = max(0, maximum - len(chain_order) - global_slots)
    selected = chain_order + local_order[:local_slots]
    if global_slots:
        sampled = list(map(int, rng.choice(
            global_candidates, size=global_slots, replace=False)))
        selected.extend(sampled)
    # Interleave global samples with non-chain local actors so they are reached
    # even when an anytime deadline interrupts a wide sibling expansion.
    fixed = chain_order
    rest = selected[len(fixed):]
    rng.shuffle(rest)
    return list(dict.fromkeys(fixed + rest))[:maximum]


def _select_frontier(nodes: list[Node], width: int,
                     rng: np.random.Generator) -> list[Node]:
    unique: dict[str, Node] = {}
    for node in nodes:
        old = unique.get(node.digest)
        if old is None or len(node.moves) < len(old.moves):
            unique[node.digest] = node
    candidates = list(unique.values())
    if len(candidates) <= width:
        return candidates
    rankings = [
        sorted(candidates, key=lambda n: (n.chain_prefix, n.matches,
                                           n.chain_hits, -n.chain_distance,
                                           -len(n.moves)), reverse=True),
        sorted(candidates, key=lambda n: (n.matches, n.chain_hits,
                                           n.chain_prefix, -n.global_distance,
                                           -len(n.moves)), reverse=True),
        sorted(candidates, key=lambda n: (n.chain_hits, -n.chain_distance,
                                           n.chain_prefix, n.matches), reverse=True),
        sorted(candidates, key=lambda n: (n.global_distance,
                                           -n.chain_hits, -n.matches)),
    ]
    selected: list[Node] = []
    seen: set[str] = set()
    lanes = max(1, width // len(rankings))
    for ranking in rankings:
        added = 0
        for node in ranking:
            if node.digest in seen:
                continue
            selected.append(node); seen.add(node.digest); added += 1
            if added >= lanes or len(selected) >= width:
                break
    if len(selected) < width:
        remaining = [node for node in candidates if node.digest not in seen]
        rng.shuffle(remaining)
        selected.extend(remaining[:width - len(selected)])
    return selected[:width]


def run(args: argparse.Namespace) -> Path:
    started = perf_counter()
    project_cwd = Path.cwd()
    os.chdir(ESA_DIR)
    udp = programmable_cubes_UDP(args.problem)
    data_dir = Path(udp.setup["path"])
    initial = np.asarray(np.load(data_dir / "Initial_Config.npy"), dtype=np.int64)
    cube_types = np.asarray(np.load(data_dir / "Initial_Cube_Types.npy"), dtype=np.int64)
    targets = np.asarray(np.load(data_dir / "Target_Config.npy"), dtype=np.int64)
    target_types = np.asarray(np.load(data_dir / "Target_Cube_Types.npy"), dtype=np.int64)
    command_limit = int(udp.setup["max_cmds"])
    type_count = int(max(cube_types.max(), target_types.max())) + 1
    target_sets = base.make_target_sets(targets, target_types, type_count)
    target_type_at = {tuple(map(int, point)): int(typ)
                      for point, typ in zip(targets, target_types)}

    source = args.start_result.expanduser()
    if not source.is_absolute():
        source = project_cwd / source
    source = source.resolve()
    source_doc = json.loads(source.read_text(encoding="utf-8"))
    if str(source_doc.get("scenario", "")).lower() != args.problem.lower():
        raise ValueError("Warm start belongs to a different scenario.")
    source_best = source_doc.get("best_verified_official_result", source_doc.get("best"))
    if not isinstance(source_best, dict):
        raise ValueError("Warm-start JSON has no supported best-result object.")
    moves = base.parse_chromosome(source_best["chromosome"], command_limit)
    root_sim, accepted_prefix = base.replay(initial, moves)
    root_state = base.snapshot(root_sim)
    if (accepted_prefix != len(moves)
            or not np.array_equal(root_state[0],
                                  np.asarray(source_best["final_positions"], dtype=np.int64))):
        raise ValueError("Warm start failed independent replay from Initial.")
    source_matches = base.exact_matches(root_state[0], cube_types, target_sets)
    saved_matches = source_best.get("correct_cubes", source_best.get("correct_positions"))
    if saved_matches is None or source_matches != int(saved_matches):
        raise ValueError("Warm-start exact typed placement count differs from replay.")

    rng = np.random.default_rng(args.seed)
    chains, chain_report, initial_assignment = _build_vacancy_chains(
        root_state[0], cube_types, targets, target_types)
    chains = chains[:args.max_chains]
    best_moves = list(moves)
    best_positions = root_state[0].copy()
    best_matches, best_wrong, best_distance = _target_metrics(
        best_positions, cube_types, target_sets, target_type_at)
    proposals = accepted = rejected = explored = undo_moves = 0
    unique_states: set[str] = {_digest(best_positions)}
    chain_attempts: list[dict[str, Any]] = []
    complete = best_matches == len(initial)
    # The requested budget is for search, not for loading ESA data, replaying
    # the warm-start chromosome, or building the global assignment/chains.
    # These setup operations can be substantial for Enterprise.
    search_started = perf_counter()
    search_deadline = search_started + args.time_limit_seconds

    for chain_index, chain in enumerate(chains):
        if complete or proposals >= args.max_proposals or perf_counter() >= search_deadline:
            break
        current_sim, _ = base.replay(initial, best_moves)
        root = base.snapshot(current_sim)
        root_matches, root_wrong, root_distance = _target_metrics(
            root[0], cube_types, target_sets, target_type_at)
        prefix, hits, chain_distance = _chain_profile(
            root[0], cube_types, target_sets, chain)
        root_node = Node(root, tuple(), root_matches, prefix, hits,
                         chain_distance, root_distance, root_wrong,
                         _digest(root[0]))
        beam = [root_node]
        chain_visited = {root_node.digest}
        expanded = 0
        chain_start_matches = root_matches
        for depth in range(args.depth):
            if proposals >= args.max_proposals or perf_counter() >= search_deadline or not beam:
                break
            children: list[Node] = []
            for parent in beam:
                if proposals >= args.max_proposals or perf_counter() >= search_deadline:
                    break
                # Restore once per parent, then use ESA's documented inverse
                # rotations to return to the parent after each legal sibling.
                # The former implementation reconstructed all simulator
                # neighborhood lists for every proposed action, which made
                # large-scenario search stop after only a handful of tests.
                branch = base.restore(parent.state)
                parent_positions = branch.cube_position.copy()
                parent_digest = _digest(parent_positions)
                actors = _candidate_actors(
                    parent.state, chain, cube_types, target_type_at,
                    args.neighbor_radius + min(depth // 3, 2),
                    args.max_actors_per_state, rng)
                for actor in actors:
                    if proposals >= args.max_proposals or perf_counter() >= search_deadline:
                        break
                    for move_id in range(6):
                        if proposals >= args.max_proposals or perf_counter() >= search_deadline:
                            break
                        if len(moves) + len(parent.moves) + 1 > command_limit:
                            continue
                        proposals += 1
                        status = int(branch.apply_single_update_step(int(actor), int(move_id)))
                        if status != 1:
                            rejected += 1
                            continue
                        accepted += 1
                        explored += 1
                        state = base.snapshot(branch)
                        digest = _digest(state[0])
                        if digest not in chain_visited:
                            chain_visited.add(digest)
                            unique_states.add(digest)
                            next_moves = parent.moves + ((int(actor), int(move_id)),)
                            matches, wrong, distance = _target_metrics(
                                state[0], cube_types, target_sets, target_type_at)
                            next_prefix, next_hits, next_chain_distance = _chain_profile(
                                state[0], cube_types, target_sets, chain)
                            node = Node(state, next_moves, matches, next_prefix,
                                        next_hits, next_chain_distance, distance,
                                        wrong, digest)
                            children.append(node)
                            if matches > best_matches:
                                full_moves = moves + list(next_moves)
                                replayed, replay_count = base.replay(initial, full_moves)
                                if (replay_count != len(full_moves)
                                        or not np.array_equal(replayed.cube_position, state[0])):
                                    raise RuntimeError("Candidate failed independent full replay.")
                                fitness = float(udp.fitness(base.make_chromosome(full_moves))[0])
                                if not np.array_equal(udp.final_cube_positions, replayed.cube_position):
                                    raise RuntimeError("UDP positions differ from official simulator replay.")
                                verified_matches = base.exact_matches(
                                    replayed.cube_position, cube_types, target_sets)
                                if verified_matches != matches:
                                    raise RuntimeError("Replayed exact typed-target count changed.")
                                best_moves = full_moves
                                best_positions = replayed.cube_position.copy()
                                best_matches, best_wrong, best_distance = _target_metrics(
                                    best_positions, cube_types, target_sets, target_type_at)
                                complete = base.complete_match(
                                    best_positions, cube_types, targets, target_types)
                                print(f"{args.problem}: verified global placement gain "
                                      f"{best_matches}/{len(initial)} at chain={chain_index + 1} "
                                      f"depth={depth + 1} proposals={proposals}", flush=True)
                        # Every ESA move has an opposite rotation in the same
                        # axis. Undo immediately and require exact restoration
                        # before testing a sibling action.
                        if not complete:
                            undo_status = int(branch.apply_single_update_step(
                                int(actor), int(move_id ^ 1)))
                            undo_moves += 1
                            if (undo_status != 1
                                    or _digest(branch.cube_position) != parent_digest
                                    or not np.array_equal(branch.cube_position, parent_positions)):
                                raise RuntimeError(
                                    f"Official inverse move failed to restore parent state: "
                                    f"cube={actor}, move={move_id}.")
                        if complete:
                            break
                if complete:
                    break
            if not children:
                break
            beam = _select_frontier(children, args.beam_width, rng)
            print(f"{args.problem}: vacancy chain {chain_index + 1}/"
                  f"{len(chains)} depth={depth + 1} chain={len(chain.actors)} "
                  f"beam={len(beam)} states={len(chain_visited)} best={best_matches}/"
                  f"{len(initial)} proposals={proposals}", flush=True)
            if complete:
                break
        chain_attempts.append({
            "chain_index": chain_index,
            "focus_cube": chain.source_focus,
            "actors_in_vacancy_order": list(chain.actors),
            "goal_cells_in_vacancy_order": [list(goal) for goal in chain.goals],
            "starting_matches": chain_start_matches,
            "best_matches_after_chain": best_matches,
            "depths_expanded": depth + 1 if expanded or chain_visited else 0,
            "unique_states": len(chain_visited),
            "temporary_loss_states_retained": True,
        })

    # Replay and evaluate the selected global best one final time before saving.
    final_sim, replay_commands = base.replay(initial, best_moves)
    if (replay_commands != len(best_moves)
            or not np.array_equal(final_sim.cube_position, best_positions)):
        raise RuntimeError("Final best failed independent replay from Initial.")
    fitness = float(udp.fitness(base.make_chromosome(best_moves))[0])
    if not np.array_equal(udp.final_cube_positions, best_positions):
        raise RuntimeError("Final UDP positions disagree with independent replay.")
    final_matches = base.exact_matches(best_positions, cube_types, target_sets)
    complete = base.complete_match(best_positions, cube_types, targets, target_types)
    if final_matches != best_matches:
        raise RuntimeError("Final official exact typed-target checker disagrees with best count.")

    output_root = args.output_root if args.output_root.is_absolute() else ROOT / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out_dir = output_root / f"{args.problem}_seed_{args.seed}_{stamp}"
    out_dir.mkdir(exist_ok=False)
    result = {
        "algorithm": "Global vacancy-chain complete-configuration beam search",
        "scenario": args.problem,
        "seed": args.seed,
        "source_result": str(source),
        "cube_count": int(len(initial)),
        "official_command_limit": command_limit,
        "parameters": {
            "time_limit_seconds": args.time_limit_seconds,
            "max_proposals": args.max_proposals,
            "beam_width": args.beam_width,
            "depth": args.depth,
            "max_chains": args.max_chains,
            "max_actors_per_state": args.max_actors_per_state,
            "neighbor_radius": args.neighbor_radius,
        },
        "global_vacancy_chains": chain_report,
        "chain_search_attempts": chain_attempts,
        "search": {
            "proposals": proposals,
            "accepted_simulator_moves": accepted,
            "rejected_simulator_moves": rejected,
            "legal_inverse_moves_for_backtracking": undo_moves,
            "unique_states": len(unique_states),
            "legal_states_explored": explored,
            "search_elapsed_seconds": perf_counter() - search_started,
            "elapsed_seconds": perf_counter() - started,
        },
        "best_verified_official_result": {
            "correct_cubes": int(final_matches),
            "incorrect_cubes": int(len(initial) - final_matches),
            "match_percent": 100.0 * final_matches / len(initial),
            "commands": len(best_moves),
            "fitness": fitness,
            "chromosome": base.make_chromosome(best_moves).tolist(),
            "final_positions": best_positions.tolist(),
            "replay_status": "PASS",
            "all_positions_and_types_match_target": bool(complete),
        },
        "verification": {
            "independent_replay_from_initial": True,
            "all_commands_accepted": True,
            "replay_positions_match_saved_positions": True,
            "udp_positions_match_replay": True,
            "fitness_matches_udp": True,
            "official_target_checker": bool(complete),
        },
        "complete": bool(complete),
    }
    result_path = out_dir / f"{args.problem.lower()}_{final_matches}_final.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{args.problem}: final {final_matches}/{len(initial)}; "
          f"commands={len(best_moves)}/{command_limit}; proposals={proposals} "
          f"accepted={accepted} rejected={rejected} backtrack_undos={undo_moves}; "
          f"fitness={fitness:.12f}; "
          f"replay=PASS; complete={complete}; result={result_path}", flush=True)
    return result_path


def main(argv: list[str] | None = None) -> int:
    run(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
