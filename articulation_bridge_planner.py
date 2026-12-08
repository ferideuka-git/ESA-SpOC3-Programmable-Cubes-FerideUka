"""Global articulation-bridge search for ESA SpOC-3 Programmable Cubes.

The occupied-target planner is strongest when a target is blocked by a wrong
cube.  This module handles a different common deadlock: a misplaced cube is an
articulation of the cube-neighbour graph, so ESA rejects every attempt to move
it.  It searches legal helper moves near the cut until the graph remains
connected when the focus cube is removed, then routes that cube to an open
same-type target and attempts to restore the helpers.

All actual movement edges are accepted only by ESA's original simulator.
Frontiers are atomically written as checksummed gzip JSON and are validated by
replaying their complete paths before they are resumed.
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent
ESA_DIR = ROOT / "SpOC3-main" / "Challenge 3 Programmable Cubes"
sys.path.insert(0, str(ESA_DIR))

import occupied_target_chain_planner as base  # noqa: E402
from programmable_cubes_UDP import ProgrammableCubes, programmable_cubes_UDP  # noqa: E402


class TrackingBudget(base.Budget):
    """ESA proposal counter that retains concrete rejected actions for diagnosis."""

    def __init__(self, limit: int, deadline: float, rejection_events: list[dict[str, Any]],
                 proposals: int = 0, accepted: int = 0, rejected: int = 0,
                 prefiltered_connectivity: int = 0, prefiltered_geometry: int = 0):
        super().__init__(limit, deadline, proposals, accepted, rejected,
                         prefiltered_connectivity, prefiltered_geometry)
        self.rejection_events = rejection_events
        self.context = "search"

    def apply(self, sim: ProgrammableCubes, cube_id: int, move_id: int) -> int | None:
        before = np.asarray(sim.cube_position[cube_id], dtype=np.int64).tolist()
        status = super().apply(sim, cube_id, move_id)
        if status == 0 and len(self.rejection_events) < 2000:
            self.rejection_events.append({"context": self.context, "cube_id": int(cube_id),
                                          "move_id": int(move_id), "position_before": before})
        return status


@dataclass
class BridgeNode:
    state: tuple[np.ndarray, tuple[np.ndarray, ...], tuple[np.ndarray, ...], Any]
    relative_moves: tuple[tuple[int, int], ...]
    components: int
    bridge_gap: int
    near_boundary_pairs: int
    matches: int
    assignment_cost: int
    hash_value: str


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search coordinated legal moves that bypass articulation cubes.")
    parser.add_argument("--problem", choices=("JWST", "Enterprise"), required=True)
    parser.add_argument("--seed", type=int, default=52123)
    parser.add_argument("--start-result", type=Path, required=True,
                        help="A previously verified result JSON for this scenario.")
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--extend-proposals", type=int, default=0)
    parser.add_argument("--extend-time-seconds", type=float, default=0.0)
    parser.add_argument("--max-proposals", type=int, default=2500)
    parser.add_argument("--time-limit-seconds", type=float, default=90.0)
    parser.add_argument("--beam-width", type=int, default=12)
    parser.add_argument("--max-helper-depth", type=int, default=5)
    parser.add_argument("--max-proposals-per-focus", type=int, default=400,
                        help="Move to the next articulation target after this branch budget.")
    parser.add_argument("--max-focus-cubes", type=int, default=12)
    parser.add_argument("--helper-radius", type=int, default=5)
    parser.add_argument("--max-helper-cubes", type=int, default=36)
    parser.add_argument("--route-node-limit", type=int, default=400)
    parser.add_argument("--route-proposal-limit", type=int, default=100)
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "articulation_bridge_planner")
    args = parser.parse_args(argv)
    positive = (args.max_proposals, args.beam_width, args.max_helper_depth,
                args.max_proposals_per_focus,
                args.max_focus_cubes, args.max_helper_cubes,
                args.route_node_limit, args.route_proposal_limit)
    if min(positive) < 1 or args.time_limit_seconds <= 0 or args.helper_radius < 1:
        parser.error("search sizes and time must be positive")
    if args.extend_proposals < 0 or args.extend_time_seconds < 0:
        parser.error("budget extensions cannot be negative")
    if (args.extend_proposals or args.extend_time_seconds) and args.resume_checkpoint is None:
        parser.error("budget extensions require --resume-checkpoint")
    return args


def components_without(neighbours: tuple[np.ndarray, ...] | Any,
                       removed: int) -> tuple[list[list[int]], np.ndarray]:
    """Return connectivity components and labels after hypothetically removing one cube."""
    count = len(neighbours)
    labels = np.full(count, -1, dtype=np.int32)
    components: list[list[int]] = []
    for start in range(count):
        if start == removed or labels[start] != -1:
            continue
        label = len(components)
        labels[start] = label
        stack = [start]
        component: list[int] = []
        while stack:
            current = stack.pop()
            component.append(current)
            for raw_next in neighbours[current]:
                nxt = int(raw_next)
                if nxt != removed and labels[nxt] == -1:
                    labels[nxt] = label
                    stack.append(nxt)
        components.append(component)
    return components, labels


def bridge_profile(state: tuple[np.ndarray, tuple[np.ndarray, ...], tuple[np.ndarray, ...], Any],
                   focus: int) -> tuple[int, int, int]:
    """Measure how close the components around a focus cube are to bypassing it.

    Boundary distance uses only current neighbours of the focus.  A smaller
    Manhattan gap suggests that a local helper relocation may join two cut
    components.  This is a ranking signal only; ESA remains the legality oracle.
    """
    components, labels = components_without(state[2], focus)
    if len(components) <= 1:
        return 1, 0, 0
    boundary = [int(i) for i in state[2][focus] if labels[int(i)] >= 0]
    positions = state[0]
    gaps: list[int] = []
    near = 0
    for i, left in enumerate(boundary):
        for right in boundary[i + 1:]:
            if labels[left] == labels[right]:
                continue
            distance = int(np.abs(positions[left] - positions[right]).sum())
            gaps.append(distance)
            near += int(distance <= 3)
    return len(components), min(gaps, default=99), near


def assignments_for_state(positions: np.ndarray, cube_types: np.ndarray,
                          target_sets: list[set[tuple[int, int, int]]]
                          ) -> dict[int, tuple[int, int, int]]:
    """Assign each misplaced cube to a distinct same-type target at minimum L1 cost."""
    result: dict[int, tuple[int, int, int]] = {}
    for cube_type, goals_set in enumerate(target_sets):
        misplaced = [i for i, pos in enumerate(positions)
                     if int(cube_types[i]) == cube_type
                     and tuple(map(int, pos)) not in goals_set]
        fixed = {tuple(map(int, positions[i])) for i, t in enumerate(cube_types)
                 if int(t) == cube_type and tuple(map(int, positions[i])) in goals_set}
        goals = sorted(goals_set - fixed)
        if not misplaced or not goals:
            continue
        costs = np.abs(positions[misplaced, None, :] - np.asarray(goals)[None, :, :]).sum(axis=2)
        rows, cols = linear_sum_assignment(costs)
        for row, col in zip(rows, cols):
            result[misplaced[int(row)]] = goals[int(col)]
    return result


def diagnostics(positions: np.ndarray, cube_types: np.ndarray,
                target_sets: list[set[tuple[int, int, int]]], state: Any) -> list[dict[str, Any]]:
    """Detailed same-type target assignment and legal-move diagnostics for every mismatch."""
    assigned = assignments_for_state(positions, cube_types, target_sets)
    occupied = {tuple(map(int, pos)): i for i, pos in enumerate(positions)}
    rows: list[dict[str, Any]] = []
    for cube_id, pos in enumerate(positions):
        cube_type = int(cube_types[cube_id])
        current = tuple(map(int, pos))
        if current in target_sets[cube_type]:
            continue
        goal = assigned.get(cube_id)
        occupant = None if goal is None else occupied.get(goal)
        legal, connectivity_skips, geometry_skips = base.predicted_legal_moves(state, cube_id)
        component_count, gap, _near = bridge_profile(state, cube_id)
        rows.append({
            "cube_id": cube_id, "cube_type": cube_type, "current": list(current),
            "assigned_target": None if goal is None else list(goal),
            "assignment_manhattan": None if goal is None else int(np.abs(np.asarray(current) - goal).sum()),
            "target_occupant": occupant,
            "target_status": "unassigned" if goal is None else "empty" if occupant is None else
                "same_type_correct" if int(cube_types[occupant]) == cube_type else "wrong_type",
            "legal_moves": list(map(int, legal)),
            "connectivity_articulation": not base.connectivity_allows_removal(state[2], cube_id),
            "components_without_cube": component_count, "boundary_gap": gap,
            "connectivity_prefiltered_moves": int(connectivity_skips),
            "pivot_pattern_prefiltered_moves": int(geometry_skips),
        })
    return rows


def helper_candidates(state: Any, focus: int, radius: int, limit: int) -> list[int]:
    """Select nearby cubes that can alter the focus cut or its local geometry."""
    positions, _surroundings, neighbours, _moveset = state
    focus_pos = positions[focus]
    local = set(int(i) for i, pos in enumerate(positions)
                if i != focus and int(np.abs(pos - focus_pos).sum()) <= radius)
    for boundary in neighbours[focus]:
        boundary_id = int(boundary)
        local.add(boundary_id)
        local.update(int(i) for i in neighbours[boundary_id] if int(i) != focus)
    local.discard(focus)
    return sorted(local, key=lambda i: (int(np.abs(positions[i] - focus_pos).sum()), i))[:limit]


def score_node(state: Any, relative_moves: tuple[tuple[int, int], ...], focus: int,
               cube_types: np.ndarray, target_sets: list[set[tuple[int, int, int]]],
               assignment_cache: dict[str, int]) -> BridgeNode:
    key = base.state_hash(state[0])
    components, gap, near = bridge_profile(state, focus)
    matches = base.exact_matches(state[0], cube_types, target_sets)
    if key not in assignment_cache:
        assignment_cache[key] = base.global_assignment_cost(state[0], cube_types, target_sets)
    return BridgeNode(state, relative_moves, components, gap, near, matches,
                      assignment_cache[key], key)


def beam_select(nodes: list[BridgeNode], width: int, rng: np.random.Generator) -> list[BridgeNode]:
    """Keep several cut geometries and placement scores to avoid a single greedy path."""
    tie = {node.hash_value: float(rng.random()) for node in nodes}
    nodes.sort(key=lambda n: (int(n.components == 1), -n.components, -n.bridge_gap,
                              n.near_boundary_pairs, n.matches, -n.assignment_cost,
                              -len(n.relative_moves), tie[n.hash_value]), reverse=True)
    selected: list[BridgeNode] = []
    per_bucket: Counter[tuple[int, int, int]] = Counter()
    seen: set[str] = set()
    for node in nodes:
        if node.hash_value in seen:
            continue
        bucket = (node.components, node.bridge_gap, node.matches)
        if per_bucket[bucket] >= 3:
            continue
        selected.append(node)
        seen.add(node.hash_value)
        per_bucket[bucket] += 1
        if len(selected) >= width:
            break
    return selected


def serialize_node(node: BridgeNode, root_moves: list[tuple[int, int]], moveset_hash: str) -> dict[str, Any]:
    full_path = root_moves + list(node.relative_moves)
    return {
        "state": base.serialize_state(node.state, moveset_hash),
        "relative_moves": [list(move) for move in node.relative_moves],
        "full_path_from_initial": [list(move) for move in full_path],
        "depth": len(node.relative_moves), "components": node.components,
        "bridge_gap": node.bridge_gap, "near_boundary_pairs": node.near_boundary_pairs,
        "matches": node.matches, "assignment_cost": node.assignment_cost,
        "state_hash": node.hash_value,
    }


def read_bridge_checkpoint(path: Path) -> dict[str, Any]:
    """Read this module's checkpoint format and verify its canonical SHA-256 digest."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("format") != "articulation-bridge-frontier-v1":
        raise ValueError("Unsupported articulation-bridge checkpoint format.")
    digest = payload.get("payload_sha256")
    if not isinstance(digest, str) or digest != base._checkpoint_digest(payload):
        raise ValueError("Articulation-bridge checkpoint checksum is missing or invalid.")
    return payload


def validate_checkpoint(payload: dict[str, Any], initial: np.ndarray,
                        input_hashes: dict[str, str], moveset_hash: str,
                        cube_types: np.ndarray,
                        target_sets: list[set[tuple[int, int, int]]],
                        command_limit: int) -> tuple[Any, list[BridgeNode], set[str]]:
    if payload.get("input_sha256") != input_hashes or payload.get("moveset_sha256") != moveset_hash:
        raise ValueError("Checkpoint inputs or ESA moveset differ from this workspace.")
    root_moves = [(int(a), int(b)) for a, b in payload["root_moves"]]
    if len(root_moves) > command_limit:
        raise ValueError("Checkpoint root chromosome exceeds the command limit.")
    root_sim, _ = base.replay(initial, root_moves)
    root_state = base.snapshot(root_sim)
    base._compare_saved_state(root_state, payload["root_state"], "articulation root")
    visited_raw = payload.get("visited_state_hashes")
    if not isinstance(visited_raw, list) or not all(isinstance(x, str) and len(x) == 64 for x in visited_raw):
        raise ValueError("Checkpoint visited hashes are missing or malformed.")
    visited = set(visited_raw)
    if base.state_hash(root_state[0]) not in visited:
        raise ValueError("Checkpoint visited set does not include its root state.")
    assignment_cache: dict[str, int] = {}
    frontier: list[BridgeNode] = []
    for index, raw in enumerate(payload["frontier"]):
        relative = tuple((int(a), int(b)) for a, b in raw["relative_moves"])
        full = [(int(a), int(b)) for a, b in raw["full_path_from_initial"]]
        if full != root_moves + list(relative) or len(relative) != int(raw["depth"]):
            raise ValueError(f"Checkpoint path/depth mismatch at frontier node {index}.")
        sim, _ = base.replay_from_state(root_state, list(relative))
        state = base.snapshot(sim)
        base._compare_saved_state(state, raw["state"], f"articulation frontier node {index}")
        node = score_node(state, relative, int(payload["focus_cube"]), cube_types,
                          target_sets, assignment_cache)
        if (node.hash_value != raw["state_hash"] or node.components != int(raw["components"])
                or node.bridge_gap != int(raw["bridge_gap"])
                or node.matches != int(raw["matches"])
                or node.assignment_cost != int(raw["assignment_cost"])):
            raise ValueError(f"Checkpoint frontier score mismatch at node {index}.")
        if raw["state"].get("moveset_sha256") != moveset_hash:
            raise ValueError(f"Checkpoint frontier node {index} has an incorrect moveset fingerprint.")
        if node.hash_value not in visited:
            raise ValueError(f"Checkpoint frontier node {index} is missing from visited hashes.")
        frontier.append(node)
    return root_state, frontier, visited


def target_assignment_rows(misplacements: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in misplacements:
        grouped.setdefault(str(item["cube_type"]), []).append(item)
    return {key: rows for key, rows in sorted(grouped.items(), key=lambda pair: int(pair[0]))}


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
    input_hashes = base.scenario_input_hashes(data_dir, ESA_DIR)
    empty_sim = ProgrammableCubes(initial.copy())
    moveset_hash = base.moveset_fingerprint(empty_sim.moveset)

    resume = None
    if args.resume_checkpoint is not None:
        resume_path = args.resume_checkpoint.expanduser()
        if not resume_path.is_absolute():
            resume_path = project_cwd / resume_path
        resume = read_bridge_checkpoint(resume_path.resolve())
        if (resume.get("scenario") != args.problem or int(resume.get("seed", -1)) != args.seed
                or int(resume.get("official_command_limit", -1)) != command_limit):
            raise ValueError("Checkpoint scenario, seed, or ESA command limit does not match.")

    source_path = args.start_result.expanduser()
    if not source_path.is_absolute():
        source_path = project_cwd / source_path
    source_path = source_path.resolve()
    source_json = json.loads(source_path.read_text(encoding="utf-8"))
    source_best = source_json.get("best_verified_official_result", source_json.get("best", source_json))
    if str(source_json.get("scenario", "")).lower() != args.problem.lower():
        raise ValueError("Start result belongs to a different scenario.")
    if resume is not None:
        stored_source = Path(resume["source_result"]).resolve()
        if source_path != stored_source or base.hash_file(source_path) != resume.get("source_result_sha256"):
            raise ValueError("Start result changed since the checkpoint was written.")
    root_moves = base.parse_chromosome(source_best["chromosome"], command_limit)
    start_sim, _ = base.replay(initial, root_moves)
    if not np.array_equal(start_sim.cube_position, np.asarray(source_best["final_positions"], dtype=np.int64)):
        raise ValueError("Start result failed independent replay comparison.")
    start_matches = base.exact_matches(start_sim.cube_position, cube_types, target_sets)
    source_fitness = float(udp.fitness(base.make_chromosome(root_moves))[0])
    if not np.array_equal(udp.final_cube_positions, start_sim.cube_position):
        raise ValueError("Official UDP evaluation differs from the warm-start replay.")

    output_root = args.output_root if args.output_root.is_absolute() else project_cwd / args.output_root
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out_dir = output_root / f"articulation_bridge_{args.problem}_seed_{args.seed}_{stamp}"
    checkpoint_dir = out_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_sequence = 0
    result_sequence = 0
    fitness_calls = 1
    attempts: list[dict[str, Any]] = []
    rejection_events: list[dict[str, Any]] = []
    best_witness: dict[str, Any] = {}
    rng = np.random.default_rng(args.seed)
    assignment_cache: dict[str, int] = {}
    best_moves = list(root_moves)
    best_positions = start_sim.cube_position.copy()
    best_matches = start_matches
    best_fitness = source_fitness
    prior_proposals = prior_accepted = prior_rejected = 0
    prior_connectivity_skips = prior_geometry_skips = 0
    prior_elapsed = 0.0
    focus_queue: list[dict[str, Any]] = []
    focus_index = 0
    focus_start_proposals = 0
    active_focus: int | None = None
    active_root_moves = list(root_moves)
    active_root_state = base.snapshot(start_sim)
    frontier: list[BridgeNode] = []
    visited: set[str] = set()
    depth = 0

    if resume is not None:
        expected_parameters = {"beam_width": args.beam_width,
                               "max_helper_depth": args.max_helper_depth,
                               "max_proposals_per_focus": args.max_proposals_per_focus,
                               "max_focus_cubes": args.max_focus_cubes,
                               "helper_radius": args.helper_radius,
                               "max_helper_cubes": args.max_helper_cubes,
                               "route_node_limit": args.route_node_limit,
                               "route_proposal_limit": args.route_proposal_limit}
        saved_parameters = resume.get("parameters", {})
        # Allow old v1 checkpoints that predate the per-focus work cap, while
        # still requiring every parameter they did record to match.
        if any(key not in expected_parameters or expected_parameters[key] != value
               for key, value in saved_parameters.items()):
            raise ValueError("Resume parameters differ from the saved articulation frontier.")
        saved_best = resume["global_best"]
        best_moves = [(int(a), int(b)) for a, b in saved_best["moves"]]
        best_sim, _ = base.replay(initial, best_moves)
        best_positions = best_sim.cube_position.copy()
        best_matches = base.exact_matches(best_positions, cube_types, target_sets)
        if (best_matches != int(saved_best["matches"])
                or not np.array_equal(best_positions, np.asarray(saved_best["positions"], dtype=np.int64))):
            raise ValueError("Checkpoint global best differs from independent replay.")
        official_best_fit = float(udp.fitness(base.make_chromosome(best_moves))[0])
        fitness_calls += 1
        if not np.array_equal(udp.final_cube_positions, best_positions):
            raise ValueError("Checkpoint global-best state differs from official UDP evaluation.")
        if not np.isclose(official_best_fit, float(saved_best["fitness"]), rtol=0.0, atol=1e-12):
            raise ValueError("Checkpoint global-best official fitness differs.")
        best_fitness = official_best_fit
        active_root_moves = [(int(a), int(b)) for a, b in resume["root_moves"]]
        active_focus = int(resume["focus_cube"])
        active_goal = tuple(map(int, resume["assigned_goal"]))
        active_root_state, frontier, visited = validate_checkpoint(
            resume, initial, input_hashes, moveset_hash, cube_types, target_sets, command_limit)
        depth = int(resume["depth"])
        focus_queue = list(resume["focus_queue"])
        focus_index = int(resume["focus_index"])
        attempts = list(resume.get("attempts", []))
        rejection_events = list(resume.get("rejection_events", []))
        best_witness = dict(resume.get("best_witness", {}))
        prior = resume["budget"]
        prior_proposals = int(prior["proposals"])
        prior_accepted = int(prior["accepted"])
        prior_rejected = int(prior["rejected"])
        prior_connectivity_skips = int(prior.get("connectivity_skips", 0))
        prior_geometry_skips = int(prior.get("geometry_skips", 0))
        prior_elapsed = float(resume.get("cumulative_elapsed_seconds", 0.0))
        focus_start_proposals = int(resume.get("focus_start_proposals", prior_proposals))
        rng.bit_generator.state = resume["rng_state"]
        print(f"{args.problem}: validated articulation frontier at depth {depth}; "
              f"focus={active_focus}, nodes={len(frontier)}, visited={len(visited)}", flush=True)
    else:
        audit_state = base.snapshot(start_sim)
        audit_rows = diagnostics(start_sim.cube_position, cube_types, target_sets, audit_state)
        focus_queue = build_focus_queue(audit_rows, audit_state, args.max_focus_cubes)

    overall_limit = (args.max_proposals if resume is None else
                     prior_proposals + int(resume["budget"]["remaining_proposals"]) + args.extend_proposals)
    remaining_seconds = (args.time_limit_seconds if resume is None else
                         float(resume["budget"]["remaining_time_seconds"]) + args.extend_time_seconds)
    budget = TrackingBudget(overall_limit, perf_counter() + remaining_seconds,
                            rejection_events, prior_proposals, prior_accepted,
                            prior_rejected, prior_connectivity_skips,
                            prior_geometry_skips)
    tried_focus: set[int] = {int(row["cube_id"]) for row in attempts}

    def save_frontier(reason: str) -> Path:
        nonlocal checkpoint_sequence
        if active_focus is None:
            raise RuntimeError("Cannot save an articulation checkpoint without an active focus cube.")
        checkpoint_sequence += 1
        payload = {
            "format": "articulation-bridge-frontier-v1",
            "algorithm": "global articulation bypass with helper beam and target rerouting",
            "scenario": args.problem, "seed": args.seed,
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_result": str(source_path), "source_result_sha256": base.hash_file(source_path),
            "input_sha256": input_hashes, "moveset_sha256": moveset_hash,
            "official_command_limit": command_limit,
            "parameters": {"beam_width": args.beam_width,
                           "max_helper_depth": args.max_helper_depth,
                           "max_proposals_per_focus": args.max_proposals_per_focus,
                           "max_focus_cubes": args.max_focus_cubes,
                           "helper_radius": args.helper_radius,
                           "max_helper_cubes": args.max_helper_cubes,
                           "route_node_limit": args.route_node_limit,
                           "route_proposal_limit": args.route_proposal_limit},
            "reason": reason, "depth": depth,
            "root_moves": [list(move) for move in active_root_moves],
            "root_state": base.serialize_state(active_root_state, moveset_hash),
            "focus_cube": active_focus, "assigned_goal": list(active_goal),
            "focus_queue": focus_queue, "focus_index": focus_index,
            "focus_start_proposals": focus_start_proposals,
            "frontier": [serialize_node(node, active_root_moves, moveset_hash) for node in frontier],
            "visited_state_hashes": sorted(visited), "rng_state": rng.bit_generator.state,
            "budget": {"proposal_limit": overall_limit, "proposals": budget.proposals,
                       "accepted": budget.accepted, "rejected": budget.rejected,
                       "connectivity_skips": budget.prefiltered_connectivity,
                       "geometry_skips": budget.prefiltered_geometry,
                       "remaining_proposals": max(0, overall_limit - budget.proposals),
                       "remaining_time_seconds": max(0.0, budget.deadline - perf_counter())},
            "global_best": {"moves": [list(move) for move in best_moves],
                            "positions": best_positions.tolist(), "matches": best_matches,
                            "fitness": best_fitness},
            "fitness_calls": fitness_calls, "attempts": attempts,
            "rejection_events": rejection_events, "best_witness": best_witness,
            "cumulative_elapsed_seconds": prior_elapsed + perf_counter() - started,
        }
        path = checkpoint_dir / f"frontier_{checkpoint_sequence:05d}_depth_{depth:03d}.json.gz"
        base.write_frontier_checkpoint(path, payload)
        print(f"{args.problem}: saved articulation checkpoint depth={depth} "
              f"nodes={len(frontier)} proposals={budget.proposals}/{overall_limit} path={path}", flush=True)
        return path

    def verify_candidate(candidate: list[tuple[int, int]], expected: np.ndarray) -> tuple[int, float, np.ndarray]:
        nonlocal fitness_calls
        if len(candidate) > command_limit:
            raise ValueError("Candidate exceeds official command limit.")
        replayed, _ = base.replay(initial, candidate)
        if not np.array_equal(replayed.cube_position, expected):
            raise RuntimeError("Independent replay differs from the search state.")
        score = base.exact_matches(replayed.cube_position, cube_types, target_sets)
        fit = float(udp.fitness(base.make_chromosome(candidate))[0])
        fitness_calls += 1
        if not np.array_equal(udp.final_cube_positions, replayed.cube_position):
            raise RuntimeError("Official UDP state differs from independent replay.")
        return score, fit, replayed.cube_position.copy()

    def attempt_route(node: BridgeNode, helper_prefix: list[tuple[int, int]]) -> bool:
        nonlocal best_moves, best_positions, best_matches, best_fitness, best_witness
        occupied = {tuple(map(int, pos)) for pos in node.state[0]}
        cube_type = int(cube_types[int(active_focus)])
        open_goals = target_sets[cube_type] - occupied
        if not open_goals:
            return False
        budget.context = "focus_route"
        route, route_state, _expanded = base.route_one_cube(
            node.state, int(active_focus), open_goals, budget,
            args.route_node_limit, args.route_proposal_limit)
        if route is None or route_state is None:
            return False
        final_sim = base.restore(route_state)
        suffix = list(helper_prefix) + [(int(active_focus), int(move)) for move in route]
        # Undo in reverse order where ESA allows it. Helpers may remain displaced
        # if a later route makes an inverse pivot illegal; that is still a valid state.
        restore_moves: list[tuple[int, int]] = []
        budget.context = "helper_restore"
        for cube_id, move_id in reversed(helper_prefix):
            inverse = (cube_id, move_id ^ 1)
            if budget.apply(final_sim, *inverse) != 1:
                break
            restore_moves.append(inverse)
        suffix.extend(restore_moves)
        candidate = active_root_moves + suffix
        score = base.exact_matches(final_sim.cube_position, cube_types, target_sets)
        if score <= best_matches:
            return False
        verified_score, fitness, positions = verify_candidate(candidate, final_sim.cube_position)
        if verified_score != score:
            raise RuntimeError("Candidate score changed during independent replay.")
        best_moves = candidate
        best_positions = positions
        best_matches = verified_score
        best_fitness = fitness
        best_witness = {"focus_cube": int(active_focus),
                        "assigned_target": list(active_goal),
                        "helper_moves": [list(move) for move in helper_prefix],
                        "route_moves": [[int(active_focus), int(move)] for move in route],
                        "restore_moves": [list(move) for move in restore_moves]}
        attempts.append({"cube_id": int(active_focus), "assigned_goal": list(active_goal),
                         "status": "verified_improvement", "matches_after": best_matches,
                         **best_witness})
        print(f"{args.problem}: articulation bypass improved to {best_matches}/{len(initial)}; "
              f"focus={active_focus}, helper_moves={len(helper_prefix)}, route={len(route)}, "
              f"commands={len(best_moves)}, proposals={budget.proposals}", flush=True)
        save_best_result("verified_articulation_bypass")
        return True

    def save_best_result(reason: str) -> Path:
        nonlocal result_sequence
        result_sequence += 1
        all_match = base.complete_match(best_positions, cube_types, targets, target_types)
        payload = {"algorithm": "articulation bridge helper search with official same-type target assignment",
                   "scenario": args.problem, "seed": args.seed,
                   "cube_count": len(initial), "official_command_limit": command_limit,
                   "source_result": str(source_path), "source_correct_cubes": start_matches,
                   "parameters": {"max_proposals": args.max_proposals,
                                  "time_limit_seconds": args.time_limit_seconds,
                                  "beam_width": args.beam_width,
                                  "max_helper_depth": args.max_helper_depth,
                                  "max_proposals_per_focus": args.max_proposals_per_focus,
                                  "max_focus_cubes": args.max_focus_cubes,
                                  "helper_radius": args.helper_radius,
                                  "max_helper_cubes": args.max_helper_cubes,
                                  "route_node_limit": args.route_node_limit,
                                  "route_proposal_limit": args.route_proposal_limit},
                   "search": {"stop_reason": reason, "proposals": budget.proposals,
                              "accepted_proposals": budget.accepted,
                              "rejected_proposals": budget.rejected,
                              "connectivity_prefiltered_moves": budget.prefiltered_connectivity,
                              "pivot_pattern_prefiltered_moves": budget.prefiltered_geometry,
                              "fitness_calls": fitness_calls,
                              "elapsed_seconds": prior_elapsed + perf_counter() - started,
                              "attempts": attempts,
                              "proposal_rejections": rejection_events,
                              "best_macro_witness": best_witness},
                   "remaining_misplacements_by_assignment": target_assignment_rows(
                       diagnostics(best_positions, cube_types, target_sets, base.snapshot(base.replay(initial, best_moves)[0]))),
                   "best_verified_official_result": {
                       "correct_cubes": best_matches, "incorrect_cubes": len(initial) - best_matches,
                       "match_percent": 100.0 * best_matches / len(initial),
                       "all_positions_and_types_match_target": all_match,
                       "commands": len(best_moves), "fitness": best_fitness,
                       "chromosome": base.make_chromosome(best_moves).tolist(),
                       "final_positions": best_positions.tolist(),
                       "replay_status": "PASS", "udp_position_match": True},
                   "complete": all_match}
        stamp = datetime.now(timezone.utc).strftime("%H%M%S_%fZ")
        path = out_dir / f"{args.problem.lower()}_{best_matches}_verified_{result_sequence:03d}_{stamp}.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved verified result: {path}", flush=True)
        return path

    # On resume, checkpoint root and frontier have already been validated.
    if resume is None:
        active_focus = None
        frontier = []
        visited = set()
    stop_reason = "focus_queue_exhausted"
    while budget.available():
        if (active_focus is not None and
                budget.proposals - focus_start_proposals >= args.max_proposals_per_focus):
            attempts.append({"cube_id": int(active_focus), "assigned_goal": list(active_goal),
                             "status": "focus_budget_exhausted_without_improvement",
                             "depth_reached": depth,
                             "focus_proposals": budget.proposals - focus_start_proposals})
            tried_focus.add(int(active_focus))
            active_focus = None
            frontier = []
            visited = set()
            continue
        if active_focus is None or not frontier:
            if active_focus is not None:
                attempts.append({"cube_id": int(active_focus), "assigned_goal": list(active_goal),
                                 "status": "no_verified_improvement", "depth_reached": depth,
                                 "proposals_at_end": budget.proposals})
                tried_focus.add(int(active_focus))
            if focus_index >= len(focus_queue):
                break
            focus_row = focus_queue[focus_index]
            focus_index += 1
            focus_id = int(focus_row["cube_id"])
            if focus_id in tried_focus:
                continue
            active_focus = focus_id
            active_goal = tuple(map(int, focus_row["assigned_target"]))
            focus_start_proposals = budget.proposals
            active_root_moves = list(best_moves)
            active_root_sim, _ = base.replay(initial, active_root_moves)
            active_root_state = base.snapshot(active_root_sim)
            profile = bridge_profile(active_root_state, active_focus)
            assignment_cache = {}
            root_node = score_node(active_root_state, tuple(), active_focus,
                                   cube_types, target_sets, assignment_cache)
            frontier = [root_node]
            visited = {root_node.hash_value}
            depth = 0
            save_frontier("focus_started")
        if depth >= args.max_helper_depth:
            frontier = []
            continue
        prior_frontier = frontier
        next_nodes: list[BridgeNode] = []
        layer_visited_before = set(visited)
        interrupted_layer = False
        focus_budget_exhausted = False
        improved = False
        for node in prior_frontier:
            if not budget.available():
                interrupted_layer = True
                break
            for helper_id in helper_candidates(node.state, int(active_focus),
                                               args.helper_radius, args.max_helper_cubes):
                if helper_id == active_focus or not base.connectivity_allows_removal(node.state[2], helper_id):
                    continue
                possible, conn_skips, geo_skips = base.predicted_legal_moves(node.state, helper_id)
                budget.prefiltered_connectivity += int(conn_skips)
                budget.prefiltered_geometry += int(geo_skips)
                for move_id in possible:
                    if budget.proposals - focus_start_proposals >= args.max_proposals_per_focus:
                        focus_budget_exhausted = True
                        break
                    if not budget.available():
                        interrupted_layer = True
                        break
                    branch = base.restore(node.state)
                    budget.context = "helper_move"
                    status = budget.apply(branch, helper_id, int(move_id))
                    if status != 1:
                        continue
                    child_state = base.snapshot(branch)
                    child_hash = base.state_hash(child_state[0])
                    if child_hash in visited:
                        continue
                    visited.add(child_hash)
                    child_path = node.relative_moves + ((helper_id, int(move_id)),)
                    child = score_node(child_state, child_path, int(active_focus),
                                       cube_types, target_sets, assignment_cache)
                    next_nodes.append(child)
                    if child.components == 1:
                        if attempt_route(child, list(child_path)):
                            improved = True
                            break
                if interrupted_layer or improved or focus_budget_exhausted:
                    break
            if interrupted_layer or improved or focus_budget_exhausted:
                break
        if improved:
            # A verified improvement changes target assignments; rebuild focus
            # priorities from the new global best rather than following stale tasks.
            new_state = base.snapshot(base.replay(initial, best_moves)[0])
            focus_queue = build_focus_queue(
                diagnostics(new_state[0], cube_types, target_sets, new_state),
                new_state, args.max_focus_cubes)
            focus_index = 0
            tried_focus.clear()
            # The state has changed, so previously exhausted foci may now have
            # different articulation cuts. Rebase a clean root and checkpoint it
            # immediately, even if the wall-clock budget expires on this move.
            if focus_queue:
                focus_row = focus_queue[focus_index]
                focus_index += 1
                active_focus = int(focus_row["cube_id"])
                active_goal = tuple(map(int, focus_row["assigned_target"]))
                active_root_moves = list(best_moves)
                active_root_sim, _ = base.replay(initial, active_root_moves)
                active_root_state = base.snapshot(active_root_sim)
                assignment_cache = {}
                root_node = score_node(active_root_state, tuple(), active_focus,
                                       cube_types, target_sets, assignment_cache)
                frontier = [root_node]
                visited = {root_node.hash_value}
                depth = 0
                focus_start_proposals = budget.proposals
                save_frontier("verified_best_rebased_frontier")
            else:
                active_focus = None
                frontier = []
                visited = set()
                depth = 0
            continue
        if focus_budget_exhausted:
            visited = layer_visited_before
            frontier = prior_frontier
            if not budget.available():
                stop_reason = "proposal_or_time_limit"
                save_frontier("focus_cap_reached_at_budget_boundary")
                break
            attempts.append({"cube_id": int(active_focus), "assigned_goal": list(active_goal),
                             "status": "focus_budget_exhausted_without_improvement",
                             "depth_reached": depth,
                             "focus_proposals": budget.proposals - focus_start_proposals})
            tried_focus.add(int(active_focus))
            active_focus = None
            frontier = []
            visited = set()
            continue
        if interrupted_layer:
            # Roll back the partially generated layer in the checkpoint. The last
            # complete depth remains lossless; at most this in-flight layer repeats.
            visited = layer_visited_before
            frontier = prior_frontier
            stop_reason = "proposal_or_time_limit"
            save_frontier("budget_stopped_during_layer")
            break
        if not next_nodes:
            frontier = []
            depth += 1
            continue
        depth += 1
        frontier = beam_select(next_nodes, args.beam_width, rng)
        save_frontier("completed_depth")
        if not budget.available():
            stop_reason = "proposal_or_time_limit"
            break
    if not budget.available() and stop_reason == "focus_queue_exhausted":
        stop_reason = "proposal_or_time_limit"
    if active_focus is not None and frontier:
        save_frontier("run_stopped_with_resumable_frontier")
    # Final independent replay and official fitness verification.
    final_sim, _ = base.replay(initial, best_moves)
    if not np.array_equal(final_sim.cube_position, best_positions):
        raise RuntimeError("Final result does not replay to its saved positions.")
    final_fitness = float(udp.fitness(base.make_chromosome(best_moves))[0])
    fitness_calls += 1
    if not np.array_equal(udp.final_cube_positions, final_sim.cube_position):
        raise RuntimeError("Final official fitness positions differ from independent replay.")
    best_fitness = final_fitness
    final_path = save_best_result(stop_reason)
    print(f"{args.problem}: {best_matches}/{len(initial)}; commands={len(best_moves)}/{command_limit}; "
          f"proposals={budget.proposals}; accepted={budget.accepted}; rejected={budget.rejected}; "
          f"fitness={final_fitness:.12f}; replay=PASS; "
          f"complete={base.complete_match(final_sim.cube_position,cube_types,targets,target_types)}", flush=True)
    return final_path


def build_focus_queue(rows: list[dict[str, Any]], state: Any, limit: int) -> list[dict[str, Any]]:
    """Prioritize misplaced articulation cubes with an empty assigned target and short bridge gap."""
    occupied = {tuple(map(int, p)) for p in state[0]}
    ranked: list[tuple[tuple[int, int, int, int], dict[str, Any]]] = []
    for row in rows:
        if not row["connectivity_articulation"] or row["assigned_target"] is None:
            continue
        if row["target_status"] not in ("empty", "wrong_type"):
            continue
        goal = tuple(map(int, row["assigned_target"]))
        if goal not in occupied or row["target_status"] == "wrong_type":
            distance = int(row["assignment_manhattan"] or 0)
            rank = (int(row["components_without_cube"]), int(row["boundary_gap"]), distance,
                    int(row["cube_id"]))
            ranked.append((rank, row))
    ranked.sort(key=lambda pair: pair[0])
    # Prefer empty assigned targets: this planner's macro does not displace a
    # wrong-type occupant.  Those remain for the occupied-target chain planner.
    empty = [row for _rank, row in ranked if row["target_status"] == "empty"]
    return [{"cube_id": int(row["cube_id"]), "assigned_target": row["assigned_target"]}
            for row in empty[:limit]]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = run(args)
    print(f"Saved {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
