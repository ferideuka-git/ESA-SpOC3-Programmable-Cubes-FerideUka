"""Target-component search with simulator-tested connectivity rewiring.

This experimental planner starts from a replay-verified result and searches
coordinated legal moves inside corridors joining misplaced same-type cubes to
missing target cells.  It keeps states that temporarily lose target matches
when their target-distance potential improves.  Every proposed move is
checked by the original ESA simulator; final candidates are replayed from the
official Initial configuration and evaluated with the official UDP.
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
PROBLEMS = ("ISS", "JWST", "Enterprise")
DEFAULT_STARTS = {
    "ISS": ROOT / "results/global_configuration_mcts/global_configuration_mcts_ISS_seed_52123_20261123T002750_532453Z/iss_seed_52123.json",
    "JWST": ROOT / "results/global_configuration_mcts/global_configuration_mcts_JWST_seed_52123_20261123T002905_103113Z/jwst_seed_52123.json",
    "Enterprise": ROOT / "results/global_configuration_mcts/global_configuration_mcts_Enterprise_seed_12345_20261123T003218_023490Z/enterprise_seed_12345.json",
}
if not ESA_DIR.is_dir():
    raise FileNotFoundError(f"ESA challenge directory is missing: {ESA_DIR}")
sys.path.insert(0, str(ESA_DIR))
from programmable_cubes_UDP import ProgrammableCubes, programmable_cubes_UDP  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search target mismatch components with coordinated legal cube moves.")
    parser.add_argument("--problem", choices=PROBLEMS, required=True)
    parser.add_argument("--seed", type=int, default=52123)
    parser.add_argument("--start-result", type=Path, default=None)
    parser.add_argument("--max-proposals", type=int, default=12000)
    parser.add_argument("--time-limit-seconds", type=float, default=45.0)
    parser.add_argument("--beam-width", type=int, default=24)
    parser.add_argument("--max-depth", type=int, default=18)
    parser.add_argument("--focus-goals", type=int, default=4)
    parser.add_argument("--source-cubes-per-goal", type=int, default=4)
    parser.add_argument("--active-radius", type=int, default=2)
    parser.add_argument("--max-active-cubes", type=int, default=72)
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "articulation_rewire_planner")
    args = parser.parse_args(argv)
    if min(args.max_proposals, args.beam_width, args.max_depth, args.focus_goals,
           args.source_cubes_per_goal, args.max_active_cubes) < 1:
        parser.error("proposal, beam, depth, focus, source, and active-cube limits must be positive")
    if args.time_limit_seconds <= 0 or args.active_radius < 0:
        parser.error("time limit must be positive and active radius nonnegative")
    return args


def _moves_from_chromosome(values: Any, command_limit: int) -> list[tuple[int, int]]:
    arr = np.asarray(values, dtype=np.int64)
    stop = np.flatnonzero(arr == -1)
    if len(stop) != 1 or int(stop[0]) != len(arr) - 1 or int(stop[0]) % 2:
        raise ValueError("Expected cube/move pairs followed by one final -1.")
    moves = [(int(arr[i]), int(arr[i + 1])) for i in range(0, int(stop[0]), 2)]
    if len(moves) > command_limit:
        raise ValueError("Warm-start result exceeds the official command limit.")
    return moves


def _chromosome(moves: list[tuple[int, int]]) -> np.ndarray:
    return np.asarray([v for pair in moves for v in pair] + [-1], dtype=np.int64)


def _replay(initial: np.ndarray, moves: list[tuple[int, int]]) -> np.ndarray:
    sim = ProgrammableCubes(initial.copy())
    for step, (cube_id, move_id) in enumerate(moves):
        if sim.apply_single_update_step(cube_id, move_id, step=step) != 1:
            raise RuntimeError(f"Official replay rejected command {step}: {(cube_id, move_id)}")
    return sim.cube_position.copy()


def _target_sets(targets: np.ndarray, target_types: np.ndarray, type_count: int) -> list[set[tuple[int, int, int]]]:
    return [{tuple(map(int, p)) for p in targets[target_types == t]} for t in range(type_count)]


def _matches(positions: np.ndarray, cube_types: np.ndarray,
             target_sets: list[set[tuple[int, int, int]]]) -> int:
    return sum(tuple(map(int, positions[i])) in target_sets[int(cube_types[i])]
               for i in range(len(positions)))


def _typed_digest(positions: np.ndarray, cube_types: np.ndarray, type_count: int) -> bytes:
    """Hash a typed occupancy state, ignoring interchangeable IDs of one type."""
    parts = []
    for cube_type in range(type_count):
        pts = np.asarray(positions[cube_types == cube_type], dtype=np.int64)
        if len(pts):
            order = np.lexsort((pts[:, 2], pts[:, 1], pts[:, 0]))
            parts.append(pts[order].tobytes())
    return hashlib.blake2b(b"".join(parts), digest_size=16).digest()


def _articulation_ids(positions: np.ndarray) -> set[int]:
    """Return face-adjacency articulation cubes using iterative Tarjan DFS.

    An articulation cube is one whose removal disconnects the current
    face-connected ensemble. This is a topology guide only; the ESA simulator
    remains the authority for whether any actual move is legal.
    """
    occupancy = {tuple(map(int, point)): i for i, point in enumerate(positions)}
    adjacency: list[list[int]] = [[] for _ in range(len(positions))]
    for i, point in enumerate(positions):
        x, y, z = map(int, point)
        for neighbor in ((x + 1, y, z), (x - 1, y, z), (x, y + 1, z),
                         (x, y - 1, z), (x, y, z + 1), (x, y, z - 1)):
            other = occupancy.get(neighbor)
            if other is not None:
                adjacency[i].append(other)

    n = len(positions)
    discovery = [-1] * n
    low = [0] * n
    parent = [-1] * n
    child_count = [0] * n
    result: set[int] = set()
    clock = 0
    for root in range(n):
        if discovery[root] != -1:
            continue
        discovery[root] = low[root] = clock
        clock += 1
        stack: list[tuple[int, int]] = [(root, 0)]
        while stack:
            node, next_neighbor = stack[-1]
            if next_neighbor < len(adjacency[node]):
                neighbor = adjacency[node][next_neighbor]
                stack[-1] = (node, next_neighbor + 1)
                if discovery[neighbor] == -1:
                    parent[neighbor] = node
                    child_count[node] += 1
                    discovery[neighbor] = low[neighbor] = clock
                    clock += 1
                    stack.append((neighbor, 0))
                elif neighbor != parent[node]:
                    low[node] = min(low[node], discovery[neighbor])
            else:
                stack.pop()
                ancestor = parent[node]
                if ancestor == -1:
                    if child_count[node] > 1:
                        result.add(node)
                else:
                    low[ancestor] = min(low[ancestor], low[node])
                    if parent[ancestor] != -1 and low[node] >= discovery[ancestor]:
                        result.add(ancestor)
    return result


def _focus_topology_cost(positions: np.ndarray,
                         focus: list[tuple[tuple[int, int, int], int]],
                         source_ids: list[int]) -> int:
    """Count articulation cubes close to the selected missing target cells."""
    articulations = _articulation_ids(positions)
    relevant = set(source_ids)
    for goal, _goal_type in focus:
        goal_point = np.asarray(goal, dtype=np.int64)
        for cube_id, point in enumerate(positions):
            if int(np.abs(point - goal_point).sum()) <= 2:
                relevant.add(cube_id)
    return len(articulations.intersection(relevant))


def _source_action_potential(
    positions: np.ndarray,
    cube_types: np.ndarray,
    focus: list[tuple[tuple[int, int, int], int]],
    source_ids: list[int],
    target_sets: list[set[tuple[int, int, int]]],
) -> tuple[dict[str, int], int]:
    """Use the ESA simulator to test whether focused source cubes are released.

    This is a one-step lookahead over selected misplaced cubes. It rewards a
    state where a source can legally move closer to a missing goal or directly
    onto one. These probes are not added to the chromosome; they are counted
    separately from search proposals.
    """
    sim = ProgrammableCubes(positions.copy())
    moves_tested = legal_moves = improving_moves = focused_goal_moves = 0
    goals_by_type: dict[int, list[tuple[int, int, int]]] = {}
    for goal, goal_type in focus:
        goals_by_type.setdefault(goal_type, []).append(goal)
    for cube_id in source_ids:
        cube_type = int(cube_types[cube_id])
        goals = goals_by_type.get(cube_type, [])
        if not goals or tuple(map(int, positions[cube_id])) in target_sets[cube_type]:
            continue
        current_distance = min(
            int(np.abs(positions[cube_id] - np.asarray(goal, dtype=np.int64)).sum())
            for goal in goals
        )
        for move_id in range(6):
            moves_tested += 1
            before = sim.cube_position.copy()
            status = sim.apply_single_update_step(cube_id, move_id)
            if status == 0:
                continue
            if status != 1:
                raise RuntimeError(f"Unexpected ESA movement result {status!r} in source lookahead.")
            legal_moves += 1
            destination = tuple(map(int, sim.cube_position[cube_id]))
            next_distance = min(
                int(np.abs(np.asarray(destination) - np.asarray(goal, dtype=np.int64)).sum())
                for goal in goals
            )
            if next_distance < current_distance:
                improving_moves += 1
            if destination in goals:
                focused_goal_moves += 1
            inverse = sim.apply_single_update_step(cube_id, move_id ^ 1)
            if inverse != 1 or not np.array_equal(sim.cube_position, before):
                sim.reset(before)
    return {
        "legal_source_moves": legal_moves,
        "improving_source_moves": improving_moves,
        "focused_goal_moves": focused_goal_moves,
    }, moves_tested


def _missing_targets(positions: np.ndarray, cube_types: np.ndarray,
                     targets: np.ndarray, target_types: np.ndarray,
                     target_sets: list[set[tuple[int, int, int]]]) -> list[tuple[tuple[int, int, int], int]]:
    occupied = {tuple(map(int, p)): int(cube_types[i]) for i, p in enumerate(positions)}
    return [(tuple(map(int, p)), int(t)) for p, t in zip(targets, target_types)
            if occupied.get(tuple(map(int, p))) != int(t)]


def _choose_focus_and_active(
    positions: np.ndarray,
    cube_types: np.ndarray,
    missing: list[tuple[tuple[int, int, int], int]],
    target_sets: list[set[tuple[int, int, int]]],
    focus_limit: int,
    sources_per_goal: int,
    radius: int,
    active_limit: int,
) -> tuple[list[tuple[tuple[int, int, int], int]], list[int], list[int]]:
    """Choose missing goals and a spatially connected cube group around them."""
    wrong_by_type: dict[int, list[int]] = {}
    for i, point in enumerate(positions):
        t = int(cube_types[i])
        if tuple(map(int, point)) not in target_sets[t]:
            wrong_by_type.setdefault(t, []).append(i)

    scored = []
    for goal, goal_type in missing:
        sources = wrong_by_type.get(goal_type, [])
        if not sources:
            continue
        order = sorted(sources, key=lambda i: (int(np.abs(positions[i] - np.asarray(goal)).sum()), i))
        nearest = int(np.abs(positions[order[0]] - np.asarray(goal)).sum())
        scored.append((nearest, goal, goal_type, order[:sources_per_goal]))
    scored.sort(key=lambda row: (row[0], row[1], row[2]))
    focus = [(goal, goal_type) for _, goal, goal_type, _ in scored[:focus_limit]]
    source_ids = sorted({i for _, _, _, ids in scored[:focus_limit] for i in ids})
    if not focus:
        return [], [], []

    # Build a box corridor around each selected source-goal pair. Cubes in
    # the corridor may act as temporary supports or blockers in a macro.
    active: set[int] = set(source_ids)
    corridors: list[tuple[np.ndarray, np.ndarray]] = []
    for _, goal, _, ids in scored[:focus_limit]:
        g = np.asarray(goal, dtype=np.int64)
        for cube_id in ids:
            src = positions[cube_id]
            low = np.minimum(src, g) - radius
            high = np.maximum(src, g) + radius
            corridors.append((low, high))
    distance_key: dict[int, int] = {}
    for cube_id, point in enumerate(positions):
        best = 10**9
        for low, high in corridors:
            outside = np.maximum(0, np.maximum(low - point, point - high))
            best = min(best, int(outside.sum()))
        if best <= max(1, radius):
            active.add(cube_id)
            distance_key[cube_id] = best
    active_list = sorted(active, key=lambda i: (distance_key.get(i, 0), i))
    if len(active_list) > active_limit:
        fixed = list(source_ids)
        remaining = [i for i in active_list if i not in fixed]
        active_list = (fixed + remaining)[:active_limit]
    return focus, source_ids, active_list


def _focus_distance(positions: np.ndarray, cube_types: np.ndarray,
                    focus: list[tuple[tuple[int, int, int], int]],
                    target_sets: list[set[tuple[int, int, int]]]) -> int:
    """A cheap, duplicate-tolerant guide for the selected missing targets."""
    total = 0
    for goal, goal_type in focus:
        goal_arr = np.asarray(goal, dtype=np.int64)
        wrong = [i for i, p in enumerate(positions)
                 if int(cube_types[i]) == goal_type
                 and tuple(map(int, p)) not in target_sets[goal_type]]
        if not wrong:
            total += 10**5
        else:
            total += min(int(np.abs(positions[i] - goal_arr).sum()) for i in wrong)
    return total


def _run(args: argparse.Namespace) -> Path:
    overall_start = perf_counter()
    os.chdir(ESA_DIR)
    rng = np.random.default_rng(args.seed)
    udp = programmable_cubes_UDP(args.problem)
    data_dir = Path(udp.setup["path"])
    initial = np.asarray(np.load(data_dir / "Initial_Config.npy"), dtype=np.int64)
    cube_types = np.asarray(np.load(data_dir / "Initial_Cube_Types.npy"), dtype=np.int64)
    targets = np.asarray(np.load(data_dir / "Target_Config.npy"), dtype=np.int64)
    target_types = np.asarray(np.load(data_dir / "Target_Cube_Types.npy"), dtype=np.int64)
    command_limit = int(udp.setup["max_cmds"])
    type_count = int(max(cube_types.max(), target_types.max())) + 1
    target_sets = _target_sets(targets, target_types, type_count)

    source_path = args.start_result or DEFAULT_STARTS[args.problem]
    if not source_path.is_absolute():
        source_path = ROOT / source_path
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if str(source.get("scenario", "")).lower() != args.problem.lower():
        raise ValueError("Warm-start result belongs to a different scenario.")
    source_best = source.get("best", source.get("best_verified_official_result"))
    if not isinstance(source_best, dict):
        raise ValueError("Warm-start JSON does not contain a recognized best-result object.")
    prefix = _moves_from_chromosome(source_best["chromosome"], command_limit)
    root_positions = _replay(initial, prefix)
    saved_positions = np.asarray(source_best["final_positions"], dtype=np.int64)
    if not np.array_equal(root_positions, saved_positions):
        raise RuntimeError("Warm-start replay differs from its saved final configuration.")
    baseline_matches = _matches(root_positions, cube_types, target_sets)
    baseline_fitness = float(udp.fitness(_chromosome(prefix))[0])
    if not np.array_equal(np.asarray(udp.final_cube_positions, dtype=np.int64), root_positions):
        raise RuntimeError("UDP baseline replay disagrees with independent simulator replay.")

    missing = _missing_targets(root_positions, cube_types, targets, target_types, target_sets)
    focus, source_ids, active_ids = _choose_focus_and_active(
        root_positions, cube_types, missing, target_sets,
        args.focus_goals, args.source_cubes_per_goal,
        args.active_radius, args.max_active_cubes,
    )
    if not focus or not active_ids:
        raise RuntimeError("No misplaced target cells or active source cubes were found.")
    baseline_focus_distance = _focus_distance(root_positions, cube_types, focus, target_sets)

    # Each state holds a complete simulator configuration but only a suffix;
    # all non-active cubes remain fixed within one expansion branch.
    root_node = {
        "positions": root_positions.copy(), "suffix": (),
        "matches": baseline_matches, "focus_distance": baseline_focus_distance,
        "topology_cost": _focus_topology_cost(root_positions, focus, source_ids),
        "source_access": {"legal_source_moves": 0, "improving_source_moves": 0,
                          "focused_goal_moves": 0},
        "digest": _typed_digest(root_positions, cube_types, type_count),
        "last_cube": -1,
    }
    beam = [root_node]
    seen = {root_node["digest"]}
    best_node = root_node
    proposals = accepted = rejected = duplicate_states = 0
    beam_history: list[dict[str, Any]] = []
    stop_reason = "proposal_limit"
    search_start = perf_counter()
    lookahead_proposals = 0
    access_cache: dict[bytes, dict[str, int]] = {}
    root_access, tested = _source_action_potential(root_positions, cube_types, focus, source_ids, target_sets)
    root_node["source_access"] = root_access
    lookahead_proposals += tested
    access_cache[root_node["digest"]] = root_access

    for depth in range(1, args.max_depth + 1):
        if proposals >= args.max_proposals or perf_counter() - search_start >= args.time_limit_seconds:
            stop_reason = "budget_limit"
            break
        candidates: dict[bytes, dict[str, Any]] = {}
        for parent_index, parent in enumerate(beam):
            if proposals >= args.max_proposals or perf_counter() - search_start >= args.time_limit_seconds:
                break
            sim = ProgrammableCubes(parent["positions"].copy())
            for cube_id in active_ids:
                if proposals >= args.max_proposals or perf_counter() - search_start >= args.time_limit_seconds:
                    break
                for move_id in range(6):
                    if proposals >= args.max_proposals or perf_counter() - search_start >= args.time_limit_seconds:
                        break
                    if parent["suffix"] and parent["suffix"][-1] == (cube_id, move_id ^ 1):
                        continue
                    proposals += 1
                    status = sim.apply_single_update_step(cube_id, move_id)
                    if status != 1:
                        if status != 0:
                            raise RuntimeError(f"Unexpected simulator result {status!r}.")
                        rejected += 1
                        continue
                    accepted += 1
                    child_positions = sim.cube_position.copy()
                    digest = _typed_digest(child_positions, cube_types, type_count)
                    child_suffix = parent["suffix"] + ((cube_id, move_id),)
                    if digest in seen or digest in candidates:
                        duplicate_states += 1
                    else:
                        child_matches = _matches(child_positions, cube_types, target_sets)
                        child_focus = _focus_distance(child_positions, cube_types, focus, target_sets)
                        child = {
                            "positions": child_positions,
                            "suffix": child_suffix,
                            "matches": child_matches,
                            "focus_distance": child_focus,
                            "topology_cost": _focus_topology_cost(child_positions, focus, source_ids),
                            "source_access": {"legal_source_moves": 0,
                                              "improving_source_moves": 0,
                                              "focused_goal_moves": 0},
                            "digest": digest,
                            "last_cube": cube_id,
                        }
                        candidates[digest] = child
                        if (child_matches, -child["topology_cost"], -child_focus, -len(child_suffix)) > (
                            best_node["matches"], -best_node["topology_cost"],
                            -best_node["focus_distance"], -len(best_node["suffix"])
                        ):
                            best_node = child
                    # Invert immediately; if the local pattern ambiguity means
                    # the inverse did not restore exactly, rebuild parent state.
                    inverse = sim.apply_single_update_step(cube_id, move_id ^ 1)
                    if inverse != 1 or not np.array_equal(sim.cube_position, parent["positions"]):
                        sim.reset(parent["positions"].copy())

        if not candidates:
            stop_reason = "no_new_states"
            break
        candidate_list = list(candidates.values())
        candidate_list.sort(key=lambda n: (n["matches"], -n["topology_cost"],
                                           -n["focus_distance"], -len(n["suffix"])), reverse=True)
        # Spend lookahead only on a bounded shortlist. The probe uses the real
        # ESA simulator to measure whether a blocked source has gained legal
        # progress moves after the helper-cube sequence.
        lookahead_count = min(len(candidate_list), max(24, args.beam_width * 4))
        lookahead_nodes: list[dict[str, Any]] = []
        lookahead_digests: set[bytes] = set()
        match_bands_for_probe = sorted({node["matches"] for node in candidate_list}, reverse=True)
        for band_index, band in enumerate(match_bands_for_probe):
            band_nodes = [node for node in candidate_list if node["matches"] == band]
            # Measure source access in both the elite band and temporary-loss
            # bands, so lower-overlap blocker-removal states can earn beam slots.
            take = max(2, args.beam_width) if band_index == 0 else max(2, args.beam_width // 2)
            for node in band_nodes[:take]:
                if node["digest"] not in lookahead_digests and len(lookahead_nodes) < lookahead_count:
                    lookahead_nodes.append(node)
                    lookahead_digests.add(node["digest"])
            if len(lookahead_nodes) >= lookahead_count:
                break
        if len(lookahead_nodes) < lookahead_count:
            for node in candidate_list:
                if node["digest"] not in lookahead_digests:
                    lookahead_nodes.append(node)
                    lookahead_digests.add(node["digest"])
                if len(lookahead_nodes) >= lookahead_count:
                    break
        for node in lookahead_nodes:
            cached = access_cache.get(node["digest"])
            if cached is None:
                access, tested = _source_action_potential(
                    node["positions"], cube_types, focus, source_ids, target_sets
                )
                lookahead_proposals += tested
                access_cache[node["digest"]] = access
                node["source_access"] = access
            else:
                node["source_access"] = cached
            if (node["matches"], node["source_access"]["focused_goal_moves"],
                node["source_access"]["improving_source_moves"], -node["topology_cost"],
                -node["focus_distance"], -len(node["suffix"])) > (
                best_node["matches"], best_node["source_access"]["focused_goal_moves"],
                best_node["source_access"]["improving_source_moves"], -best_node["topology_cost"],
                -best_node["focus_distance"], -len(best_node["suffix"])
            ):
                best_node = node
        candidate_list.sort(key=lambda n: (
            n["matches"], n["source_access"]["focused_goal_moves"],
            n["source_access"]["improving_source_moves"], -n["topology_cost"],
            -n["focus_distance"], -len(n["suffix"])
        ), reverse=True)
        selected: list[dict[str, Any]] = []
        selected_digests: set[bytes] = set()
        # Retain the best states, then reserve slots for lower match bands and
        # randomized diverse states so temporary losses can survive the beam.
        elite_count = max(1, args.beam_width // 3)
        for node in candidate_list:
            if len(selected) >= elite_count:
                break
            selected.append(node)
            selected_digests.add(node["digest"])
        match_bands = sorted({n["matches"] for n in candidate_list if n["matches"] < best_node["matches"]}, reverse=True)
        for band in match_bands:
            if len(selected) >= args.beam_width:
                break
            band_nodes = [node for node in candidate_list if node["matches"] == band]
            band_nodes.sort(key=lambda n: (
                n["source_access"]["focused_goal_moves"],
                n["source_access"]["improving_source_moves"],
                -n["topology_cost"], -n["focus_distance"]
            ), reverse=True)
            for node in band_nodes[: max(1, args.beam_width // 3)]:
                if len(selected) >= args.beam_width:
                    break
                if node["digest"] not in selected_digests:
                    selected.append(node)
                    selected_digests.add(node["digest"])
        # Reserve additional slots for lower-match states that make the
        # selected sources more movable, even if they are not currently best.
        access_ranked = sorted(candidate_list, key=lambda n: (
            n["source_access"]["focused_goal_moves"],
            n["source_access"]["improving_source_moves"],
            -n["topology_cost"], n["matches"], -n["focus_distance"]
        ), reverse=True)
        access_slots = max(1, args.beam_width // 3)
        added_access = 0
        for node in access_ranked:
            if len(selected) >= args.beam_width or added_access >= access_slots:
                break
            if node["digest"] not in selected_digests:
                selected.append(node)
                selected_digests.add(node["digest"])
                added_access += 1
        remaining = [n for n in candidate_list if n["digest"] not in selected_digests]
        slots = args.beam_width - len(selected)
        if slots > 0 and remaining:
            pick = rng.choice(len(remaining), size=min(slots, len(remaining)), replace=False)
            for index in np.asarray(pick).tolist():
                selected.append(remaining[int(index)])
                selected_digests.add(remaining[int(index)]["digest"])
        beam = selected
        seen.update(candidates.keys())
        beam_history.append({
            "depth": depth,
            "states_generated": len(candidates),
            "beam_size": len(beam),
            "best_matches": best_node["matches"],
            "best_focus_articulations": best_node["topology_cost"],
            "best_legal_source_moves": best_node["source_access"]["legal_source_moves"],
            "best_improving_source_moves": best_node["source_access"]["improving_source_moves"],
            "best_focused_goal_moves": best_node["source_access"]["focused_goal_moves"],
            "best_focus_distance": best_node["focus_distance"],
            "proposals": proposals,
            "accepted": accepted,
            "rejected": rejected,
        })
        print(f"{args.problem} depth={depth} best={best_node['matches']}/{len(initial)} "
              f"focus_articulations={best_node['topology_cost']} "
              f"source_improving_moves={best_node['source_access']['improving_source_moves']} "
              f"focus_distance={best_node['focus_distance']} proposals={proposals}", flush=True)
        if best_node["matches"] == len(initial):
            stop_reason = "complete_target_reached_in_search"
            break
    else:
        stop_reason = "depth_limit"

    chosen = best_node if (
        best_node["matches"], best_node["source_access"]["focused_goal_moves"],
        best_node["source_access"]["improving_source_moves"], -best_node["topology_cost"],
        -best_node["focus_distance"]
    ) > (
        root_node["matches"], root_node["source_access"]["focused_goal_moves"],
        root_node["source_access"]["improving_source_moves"], -root_node["topology_cost"],
        -root_node["focus_distance"]
    ) else root_node
    combined_moves = prefix + list(chosen["suffix"])
    if len(combined_moves) > command_limit:
        raise RuntimeError("Chosen candidate exceeds the official command limit.")
    final_positions = _replay(initial, combined_moves)
    if not np.array_equal(final_positions, chosen["positions"]):
        raise RuntimeError("Independent final replay differs from the saved candidate state.")
    final_matches = _matches(final_positions, cube_types, target_sets)
    if final_matches != chosen["matches"]:
        raise RuntimeError("Final type-aware match count changed during replay.")
    final_fitness = float(udp.fitness(_chromosome(combined_moves))[0])
    if not np.array_equal(np.asarray(udp.final_cube_positions, dtype=np.int64), final_positions):
        raise RuntimeError("Official UDP final positions differ from independent replay.")
    complete = final_matches == len(initial)

    output_root = args.output_root if args.output_root.is_absolute() else ROOT / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out_dir = output_root / f"articulation_rewire_{args.problem}_seed_{args.seed}_{stamp}"
    out_dir.mkdir()
    output = {
        "algorithm": "target-component corridor beam with articulation-aware legal rewiring",
        "scenario": args.problem,
        "seed": args.seed,
        "cube_count": len(initial),
        "official_command_limit": command_limit,
        "baseline": {
            "source_result": str(source_path.resolve()),
            "correct_cubes": baseline_matches,
            "commands": len(prefix),
            "official_fitness_replay": baseline_fitness,
            "focus_articulation_count": root_node["topology_cost"],
        },
        "parameters": {
            "max_proposals": args.max_proposals,
            "time_limit_seconds": args.time_limit_seconds,
            "beam_width": args.beam_width,
            "max_depth": args.max_depth,
            "focus_goals": args.focus_goals,
            "source_cubes_per_goal": args.source_cubes_per_goal,
            "active_radius": args.active_radius,
            "max_active_cubes": args.max_active_cubes,
            "focus_targets": [{"position": list(p), "cube_type": t} for p, t in focus],
            "focus_source_cube_ids": source_ids,
            "active_cube_ids": active_ids,
        },
        "search": {
            "stop_reason": stop_reason,
            "proposals": proposals,
            "accepted_proposals": accepted,
            "rejected_proposals": rejected,
            "duplicate_states": duplicate_states,
            "unique_states_seen": len(seen),
            "lookahead_simulator_proposals": lookahead_proposals,
            "root_source_access": root_access,
            "beam_history": beam_history,
            "elapsed_seconds": perf_counter() - search_start,
        },
        "best_verified_official_result": {
            "correct_cubes": final_matches,
            "incorrect_cubes": len(initial) - final_matches,
            "match_percent": 100.0 * final_matches / len(initial),
            "focus_articulation_count": chosen["topology_cost"],
            "source_access": chosen["source_access"],
            "all_positions_and_types_match_target": complete,
            "commands": len(combined_moves),
            "fitness": final_fitness,
            "chromosome": _chromosome(combined_moves).tolist(),
            "final_positions": final_positions.tolist(),
            "replay_status": "PASS",
        },
        "verification": {
            "all_commands_accepted_by_official_simulator": True,
            "independent_replay_matches_saved_positions": True,
            "official_udp_positions_match_replay": True,
            "official_fitness": final_fitness,
            "command_limit_respected": len(combined_moves) <= command_limit,
        },
        "total_runtime_seconds": perf_counter() - overall_start,
    }
    result_file = out_dir / f"{args.problem.lower()}_seed_{args.seed}_result.json"
    result_file.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"{args.problem}: {final_matches}/{len(initial)}, commands={len(combined_moves)}, "
          f"fitness={final_fitness:.12f}, complete={complete}, replay=PASS, result={result_file}", flush=True)
    return out_dir


def main(argv: list[str] | None = None) -> int:
    _run(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
