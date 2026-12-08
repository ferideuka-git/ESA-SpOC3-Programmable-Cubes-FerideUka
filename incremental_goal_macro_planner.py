"""Incremental, anytime goal-macro search for ESA Programmable Cubes.

Each frontier item is either a physical simulator state or a partially consumed
action list for that exact state. One helper/goal action is attempted at a time;
new states are ranked and returned to the frontier immediately. The planner
reuses the dependency-closure planner's ESA-derived pivot analysis, but does
not wait for a complete wide beam layer before continuing a useful chain.
"""

from __future__ import annotations

import argparse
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

ROOT = Path(__file__).resolve().parent
ESA_DIR = ROOT / "SpOC3-main" / "Challenge 3 Programmable Cubes"
sys.path.insert(0, str(ESA_DIR))

import dependency_closure_group_planner as planner  # noqa: E402
import occupied_target_chain_planner as base  # noqa: E402
from programmable_cubes_UDP import (  # noqa: E402
    ProgrammableCubes,
    programmable_cubes_UDP,
)


Cell = planner.Cell
Move = planner.Move
State = planner.State
Action = tuple[int, int, str]


@dataclass
class SearchTask:
    """A state plus an optional resumable cursor through ranked actions."""

    state: State
    relative_moves: tuple[Move, ...]
    focus_cube: int
    group_ids: tuple[int, ...] = ()
    goal_actor_ids: tuple[int, ...] = ()
    required_destinations: tuple[tuple[int, Cell], ...] = ()
    connectivity_bridge_cells: tuple[Cell, ...] = ()
    vacate_actor_ids: tuple[int, ...] = ()
    closure_rounds: int = 0
    closure_state_hash: str = ""
    pending_actions: tuple[Action, ...] = ()
    next_action: int = 0
    helper_depth: int = 0
    matches: int = 0
    legal_goal_moves: int = 0
    condition_cost: float = 0.0
    state_hash: str = ""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Incremental, target-directed legal macro search for ESA cubes.")
    parser.add_argument("--problem", choices=("JWST", "Enterprise"), required=True)
    parser.add_argument("--start-result", type=Path, required=True)
    parser.add_argument("--focus-cube", type=int, required=True)
    parser.add_argument("--dependency-cubes", type=int, nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=52123)
    parser.add_argument("--max-proposals", type=int, default=500)
    parser.add_argument("--time-limit-seconds", type=float, default=20.0)
    parser.add_argument("--beam-width", type=int, default=4)
    parser.add_argument("--max-beam-width", type=int, default=16)
    parser.add_argument("--max-helper-depth", type=int, default=6)
    parser.add_argument("--max-closure-rounds", type=int, default=4)
    parser.add_argument("--actions-per-focus", type=int, default=12,
                        help="maximum resumable cursor tasks retained per beam state")
    parser.add_argument("--checkpoint-every-proposals", type=int, default=10)
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--output-root", type=Path,
                        default=ROOT / "results" / "incremental_goal_macro_planner")
    args = parser.parse_args(argv)
    if min(args.max_proposals, args.beam_width, args.max_beam_width,
           args.max_helper_depth, args.max_closure_rounds,
           args.actions_per_focus, args.checkpoint_every_proposals) < 1:
        parser.error("proposal, beam, depth, closure, action and checkpoint limits must be positive")
    if args.max_beam_width < args.beam_width or args.time_limit_seconds <= 0:
        parser.error("max beam width must be at least beam width and time must be positive")
    if len(set(args.dependency_cubes)) != len(args.dependency_cubes):
        parser.error("dependency cube IDs must be unique")
    if args.focus_cube in args.dependency_cubes:
        parser.error("focus cube must not be repeated in --dependency-cubes")
    return args


def _task_key(task: SearchTask) -> str:
    return f"{task.state_hash}|focus={task.focus_cube}"


def _task_priority(task: SearchTask) -> tuple[int, int, float, int, int, int]:
    # Exact placements and immediately executable goal moves dominate. Pending
    # continuations rank just below a newly produced state so useful chains get
    # a turn before the remaining sibling actions are exhausted.
    has_pending = task.next_action < len(task.pending_actions)
    return (task.matches, task.legal_goal_moves, -task.condition_cost,
            -task.helper_depth, -len(task.relative_moves), int(not has_pending))


def _sort_frontier(frontier: list[SearchTask], beam_width: int,
                   max_pending: int | None = None) -> list[SearchTask]:
    if not frontier:
        return []
    # Never discard a partially expanded action cursor. The adaptive beam cap
    # applies to ready physical states; cursors are small and resumable.
    pending = [task for task in frontier
               if task.next_action < len(task.pending_actions)]
    ready = [task for task in frontier
             if task.next_action >= len(task.pending_actions)]
    pending.sort(key=_task_priority, reverse=True)
    ready.sort(key=_task_priority, reverse=True)
    if max_pending is not None:
        pending = pending[:max_pending]
    return pending + ready[:beam_width]


def _goal_actions(state: State, actor_ids: tuple[int, ...], goals: dict[int, Cell],
                  cube_types: np.ndarray, target_sets: list[set[Cell]],
                  occupied: dict[Cell, int], articulations: Any,
                  pattern_cache: dict[Any, Any]) -> list[tuple[float, int, int]]:
    actions: list[tuple[float, int, int]] = []
    for actor in actor_ids:
        goal = goals.get(actor)
        if goal is None or planner._cell(state[0][actor]) in target_sets[int(cube_types[actor])]:
            continue
        legal, _cut_skips, _pivot_skips = planner._predicted_legal_moves_with_articulations(
            state, actor, articulations)
        legal_set = set(legal)
        for alt in planner.pattern_alternatives(
                state, actor, goal, occupied, pattern_cache):
            if alt.goal_progress and alt.currently_selected and alt.command in legal_set:
                distance = sum(abs(alt.destination[i] - goal[i]) for i in range(3))
                actions.append((float(distance), actor, int(alt.command)))
    actions.sort(key=lambda item: (item[0], item[1], item[2]))
    return actions


def _focus_relevant_group(state: State, focus_cube: int, goal: Cell | None,
                          group_ids: tuple[int, ...], bridge_cells: tuple[Cell, ...],
                          cube_types: np.ndarray,
                          target_sets: list[set[Cell]],
                          displacements: tuple[Cell, ...]
                          ) -> tuple[set[int], dict[str, Any], tuple[Cell, ...]]:
    """Extract every current cube tied to the focus's exact live conditions.

    The set contains direct pivot-cell occupants/sources, nearby cubes that
    can approach a source position, and connectivity neighbors around frozen
    blockers. It is rebuilt from this simulator state after every move, so a
    previously irrelevant cube enters as soon as its dependency becomes live.
    """
    positions, _surroundings, neighbours, _moveset = state
    occupied = planner._occupied_map(positions)
    group = set(map(int, group_ids))
    articulation_ids = planner._topology_info(state)[0]
    alternatives = planner.pattern_alternatives(
        state, focus_cube, goal, occupied, {})
    progress = [alt for alt in alternatives if alt.goal_progress]
    if progress:
        alternatives = progress
    legal_now = planner._predicted_legal_moves_with_articulations(
        state, focus_cube, articulation_ids)[0]
    selected_blocked_progress = any(
        alt.goal_progress and alt.currently_selected and alt.command not in legal_now
        for alt in alternatives)
    connectivity_only = bool(
        focus_cube in articulation_ids and len(neighbours[focus_cube]) > 1
        and selected_blocked_progress and not legal_now)

    # When the selected ESA pivot pattern is already satisfied but the cube
    # cannot move only because removing it would disconnect its neighbors,
    # pivot requirements are irrelevant. Restrict this branch to empty bridge
    # cells that can connect components of the focus-deleted neighbor graph.
    active_bridge_cells = tuple(planner._cell(cell) for cell in bridge_cells)
    if connectivity_only and active_bridge_cells:
        direct = {int(value) for value in neighbours[focus_cube]}
        component_of: dict[int, int] = {}
        component_id = 0
        for start in sorted(direct):
            if start in component_of:
                continue
            stack = [start]
            component_of[start] = component_id
            while stack:
                current = stack.pop()
                for raw_neighbor in neighbours[current]:
                    neighbor = int(raw_neighbor)
                    if neighbor == focus_cube or neighbor in component_of:
                        continue
                    component_of[neighbor] = component_id
                    stack.append(neighbor)
            component_id += 1

        by_cell = {planner._cell(position): cube_id
                   for cube_id, position in enumerate(positions)}
        unit_offsets = ((1, 0, 0), (-1, 0, 0), (0, 1, 0),
                        (0, -1, 0), (0, 0, 1), (0, 0, -1))
        scored_cells: list[tuple[int, Cell]] = []
        for cell in active_bridge_cells:
            if cell in occupied:
                continue
            adjacent_components = {
                component_of[cube_id]
                for offset in unit_offsets
                if (cube_id := by_cell.get(tuple(cell[i] + offset[i]
                                                  for i in range(3)))) is not None
                and cube_id != focus_cube and cube_id in component_of
            }
            if adjacent_components:
                scored_cells.append((len(adjacent_components), cell))
        if scored_cells:
            max_connections = max(score for score, _cell in scored_cells)
            direct_bridge_cells = tuple(sorted(
                cell for score, cell in scored_cells if score == max_connections
                and score >= 2))
            if direct_bridge_cells:
                active_bridge_cells = direct_bridge_cells
            else:
                # If no single cell joins two components, retain only the
                # nearest bridge frontier cells. The next state recomputes
                # components and can expose the next cell of a longer chain.
                active_bridge_cells = tuple(sorted(
                    cell for score, cell in scored_cells
                    if score == max_connections))

    requirements: dict[Cell, bool] = {}
    if connectivity_only:
        requirements.update({cell: True for cell in active_bridge_cells})
    else:
        for alt in alternatives:
            for cell in alt.occupied_cells:
                requirements[cell] = True
            for cell in alt.empty_cells:
                requirements[cell] = False
            for clause in alt.precedence_breaks:
                if any((cell in occupied) == desired
                       for cell, desired in clause.literals):
                    continue
                for cell, desired in clause.literals:
                    requirements.setdefault(cell, desired)
        if goal is not None and planner._cell(positions[focus_cube]) not in target_sets[
                int(cube_types[focus_cube])]:
            requirements[goal] = False
        for cell in active_bridge_cells:
            requirements[cell] = True

    direct_sources: set[int] = set()
    blockers: set[int] = set()
    source_positions: set[Cell] = set()
    for cell, should_be_occupied in requirements.items():
        if should_be_occupied:
            if cell not in occupied:
                for displacement in displacements:
                    source_positions.add(tuple(cell[i] - displacement[i]
                                               for i in range(3)))
                direct_sources.update(planner._source_cubes_for_cell(
                    positions, cell, displacements, position_index=occupied))
        else:
            blocker = occupied.get(cell)
            if blocker is not None and blocker != focus_cube:
                blockers.add(int(blocker))

    candidates = (direct_sources | blockers) & group
    # Frozen pivot/target blockers must often be unlocked by a neighboring
    # cube. Add their complete local articulation neighborhood, not a numeric
    # cube-ID shortlist.
    frozen_roots = blockers | ({focus_cube} if focus_cube in articulation_ids else set())
    for root in frozen_roots:
        visited = {int(root)}
        level = {int(root)}
        for _distance in range(3):
            next_level: set[int] = set()
            for current in level:
                for raw_neighbor in neighbours[current]:
                    neighbor = int(raw_neighbor)
                    if neighbor in visited:
                        continue
                    visited.add(neighbor)
                    if neighbor in group:
                        candidates.add(neighbor)
                        next_level.add(neighbor)
            level = next_level
            if not level:
                break

    # Include all group cubes within four cells of a legal source position for
    # an unmet occupied requirement. This retains multi-step approach routes
    # while excluding distant helpers unrelated to this focus's live clauses.
    if source_positions and group and not connectivity_only:
        group_array = np.asarray(sorted(group), dtype=np.int64)
        group_positions = np.asarray(positions[group_array], dtype=np.int64)
        sources = np.asarray(sorted(source_positions), dtype=np.int64)
        for start in range(0, len(sources), 128):
            part = sources[start:start + 128]
            distances = np.abs(part[:, None, :] - group_positions[None, :, :]).sum(axis=2)
            candidates.update(int(value) for value in group_array[
                np.any(distances <= 4, axis=0)])

    candidates.intersection_update(group)
    if focus_cube in group:
        candidates.add(int(focus_cube))
    return candidates, {
        "live_condition_cells": len(requirements),
        "direct_sources": len(direct_sources),
        "direct_blockers": len(blockers),
        "candidate_helpers": len(candidates),
        "connectivity_only": connectivity_only,
        "bridge_cells_considered": len(bridge_cells),
        "active_bridge_cells": len(active_bridge_cells),
        "selected_blocked_progress": selected_blocked_progress,
    }, active_bridge_cells


def _measure_task(task: SearchTask, actor_ids: tuple[int, ...],
                  goals: dict[int, Cell], cube_types: np.ndarray,
                  target_sets: list[set[Cell]], core_ids: tuple[int, ...]
                  ) -> SearchTask:
    occupied = planner._occupied_map(task.state[0])
    patterns: dict[Any, Any] = {}
    articulations = planner._topology_info(task.state)[0]
    goal_moves = _goal_actions(task.state, actor_ids, goals, cube_types,
                               target_sets, occupied, articulations, patterns)
    condition_cost, _intents = planner._and_or_precondition_cost(
        task.state, actor_ids, goals, cube_types, target_sets, core_ids,
        occupied, patterns)
    task.matches = planner._placed_count(task.state[0], cube_types, target_sets)
    task.legal_goal_moves = len(goal_moves)
    task.condition_cost = float(condition_cost)
    task.state_hash = base.state_hash(task.state[0])
    return task


def _build_actions(task: SearchTask, core_ids: tuple[int, ...],
                   cube_types: np.ndarray, target_sets: list[set[Cell]],
                   goals: dict[int, Cell], displacements: tuple[Cell, ...],
                   rng: np.random.Generator, deadline: float,
                   max_closure_rounds: int
                   ) -> tuple[SearchTask, dict[str, Any]]:
    """Analyze one focus cube's exact current conditions and make a short batch.

    Pivot/precedence AND/OR conditions and connectivity helpers come from the
    ESA-derived dependency closure. Direct goal moves are queued first; helper
    candidates are generated only for this focus actor and still pass the
    official simulator when consumed.
    """
    state_hash = base.state_hash(task.state[0])
    if task.closure_state_hash == state_hash and task.group_ids:
        group = set(task.group_ids)
        closure = {
            "goal_actor_ids": list(task.goal_actor_ids),
            "required_destinations": task.required_destinations,
            "round_limit": task.closure_rounds,
            "connectivity_bridge_cells": list(task.connectivity_bridge_cells),
            "vacate_actor_ids": list(task.vacate_actor_ids),
            "timed_out": False,
        }
    else:
        group, closure = planner.build_dependency_closure(
            task.state, (task.focus_cube,), cube_types, target_sets, goals,
            displacements, max_expansions=max(1, min(task.closure_rounds + 1,
                                                       max_closure_rounds)),
            known_group_ids=task.group_ids,
            persistent_goal_ids=task.goal_actor_ids,
            persistent_destinations=task.required_destinations,
            include_pattern_details=False, deadline=deadline)
        if closure.get("timed_out"):
            return task, closure
        task.group_ids = tuple(sorted(group))
        task.goal_actor_ids = tuple(map(int, closure["goal_actor_ids"]))
        task.required_destinations = planner._destination_pairs(
            closure["required_destinations"])
        task.connectivity_bridge_cells = tuple(
            planner._cell(cell) for cell in closure["connectivity_bridge_cells"])
        task.vacate_actor_ids = tuple(map(int, closure["vacate_actor_ids"]))
        task.closure_rounds = int(closure["round_limit"])
        task.closure_state_hash = state_hash

    actors = tuple(dict.fromkeys((task.focus_cube,) + tuple(
        int(value) for value in closure["goal_actor_ids"])))
    occupied = planner._occupied_map(task.state[0])
    articulations = planner._topology_info(task.state)[0]
    patterns: dict[Any, Any] = {}
    actions: list[Action] = []
    action_keys: set[tuple[int, int]] = set()
    # A currently legal target-directed move is an immediate macro completion.
    for _distance, actor, move_id in _goal_actions(
            task.state, actors, goals, cube_types, target_sets,
            occupied, articulations, patterns):
        actions.append((actor, move_id, "goal"))
        action_keys.add((actor, move_id))

    # Focused helper search avoids ranking every unrelated group actor before
    # any branch can be continued. The full dynamic closure remains eligible;
    # only the goal actor whose unmet simulator conditions are being repaired
    # drives this batch.
    if actions:
        candidate_group: set[int] = set()
        active_bridge_cells = tuple(map(planner._cell,
                                        closure["connectivity_bridge_cells"]))
        candidate_info: dict[str, Any] = {
            "live_condition_cells": 0, "direct_sources": 0,
            "direct_blockers": 0, "candidate_helpers": 0,
            "connectivity_only": False, "bridge_cells_considered": 0,
            "active_bridge_cells": 0, "selected_blocked_progress": False,
        }
    else:
        candidate_group, candidate_info, active_bridge_cells = _focus_relevant_group(
            task.state, task.focus_cube, goals.get(task.focus_cube),
            task.group_ids, tuple(map(planner._cell,
                                      closure["connectivity_bridge_cells"])),
            cube_types, target_sets, displacements)
    ranked: list[tuple[float, int, int]] = []
    # A legal goal-directed move is the strongest available continuation.
    # Queue it now and defer helper analysis until its resulting state; this
    # prevents expensive broad helper generation from delaying target progress.
    if not actions and perf_counter() < deadline:
        ranked = planner._and_or_helper_actions(
            task.state, candidate_group, (task.focus_cube,), cube_types, target_sets,
            goals, displacements, active_bridge_cells, rng,
            priority_ids=(task.focus_cube,),
            vacate_actor_ids=closure["vacate_actor_ids"],
            max_approach_distance=(2 if candidate_info["connectivity_only"] else 4),
            occupied_map=occupied,
            pattern_cache=patterns, articulation_ids=articulations,
            deadline=deadline)
        for _score, cube_id, move_id in ranked:
            action_key = (int(cube_id), int(move_id))
            if action_key not in action_keys:
                actions.append((action_key[0], action_key[1], "helper"))
                action_keys.add(action_key)
    task = _measure_task(task, actors, goals, cube_types, target_sets,
                         core_ids)
    return task, {**closure, **candidate_info,
                  "actions": tuple(actions),
                  "action_candidates": len(ranked), "actors": actors}


def _serialize_task(task: SearchTask, moveset_hash: str) -> dict[str, Any]:
    return {
        "state": base.serialize_state(task.state, moveset_hash),
        "relative_moves": [list(move) for move in task.relative_moves],
        "focus_cube": task.focus_cube,
        "group_ids": list(task.group_ids),
        "goal_actor_ids": list(task.goal_actor_ids),
        "required_destinations": [[cube, list(cell)]
                                   for cube, cell in task.required_destinations],
        "connectivity_bridge_cells": [list(cell)
                                      for cell in task.connectivity_bridge_cells],
        "vacate_actor_ids": list(task.vacate_actor_ids),
        "closure_rounds": task.closure_rounds,
        "closure_state_hash": task.closure_state_hash,
        "pending_actions": [list(action) for action in task.pending_actions],
        "next_action": task.next_action, "helper_depth": task.helper_depth,
        "matches": task.matches, "legal_goal_moves": task.legal_goal_moves,
        "condition_cost": task.condition_cost, "state_hash": task.state_hash,
    }


def _read_checkpoint(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    digest = payload.get("payload_sha256")
    if (payload.get("format") != "incremental-goal-macro-v1"
            or not isinstance(digest, str)
            or digest != base._checkpoint_digest(payload)):
        raise ValueError("Incremental macro checkpoint format or checksum is invalid.")
    return payload


def _restore_tasks(payload: dict[str, Any], initial: np.ndarray,
                   start_moves: list[Move], moveset_hash: str,
                   cube_types: np.ndarray, target_sets: list[set[Cell]],
                   goals: dict[int, Cell], command_limit: int
                   ) -> tuple[list[SearchTask], dict[str, int], set[str]]:
    tasks: list[SearchTask] = []
    best_lengths = {str(key): int(value)
                    for key, value in payload.get("visited", {}).items()}
    failed = set(map(str, payload.get("failed_dependencies", [])))
    for index, raw in enumerate(payload.get("frontier", [])):
        relative = [(int(a), int(b)) for a, b in raw["relative_moves"]]
        full_moves = start_moves + relative
        if len(full_moves) > command_limit:
            raise ValueError("Checkpoint task exceeds the ESA command limit.")
        sim, accepted = base.replay(initial, full_moves)
        if accepted != len(full_moves):
            raise ValueError("Checkpoint task replay rejected a saved movement.")
        state = base.snapshot(sim)
        base._compare_saved_state(state, raw["state"], f"macro task {index}")
        if base.state_hash(state[0]) != raw["state_hash"]:
            raise ValueError("Checkpoint task state hash differs from replay.")
        actions = tuple((int(a), int(m), str(kind))
                        for a, m, kind in raw.get("pending_actions", []))
        if any(a < 0 or a >= len(initial) or not 0 <= m < 6
               or kind not in ("helper", "goal") for a, m, kind in actions):
            raise ValueError("Checkpoint contains an invalid pending action.")
        cursor = int(raw.get("next_action", 0))
        if not 0 <= cursor <= len(actions):
            raise ValueError("Checkpoint action cursor is outside its action list.")
        # Pending candidates are advisory only. Recheck them against the exact
        # replayed state; every consumed transition is checked again by ESA.
        articulations = planner._topology_info(state)[0]
        legal_by_cube: dict[int, set[int]] = {}
        valid_actions: list[Action] = []
        valid_indices: list[int] = []
        for action_index, (actor, move_id, kind) in enumerate(actions):
            legal_by_cube.setdefault(actor, set(
                planner._predicted_legal_moves_with_articulations(
                    state, actor, articulations)[0]))
            if move_id in legal_by_cube[actor]:
                valid_actions.append((actor, move_id, kind))
                valid_indices.append(action_index)
        tasks.append(SearchTask(
            state=state, relative_moves=tuple(relative),
            focus_cube=int(raw["focus_cube"]),
            group_ids=tuple(map(int, raw.get("group_ids", []))),
            goal_actor_ids=tuple(map(int, raw.get("goal_actor_ids", []))),
            required_destinations=planner._destination_pairs(
                raw.get("required_destinations", [])),
            connectivity_bridge_cells=tuple(
                planner._cell(cell)
                for cell in raw.get("connectivity_bridge_cells", [])),
            vacate_actor_ids=tuple(map(int, raw.get("vacate_actor_ids", []))),
            closure_rounds=int(raw.get("closure_rounds", 0)),
            closure_state_hash=str(raw.get("closure_state_hash", "")),
            pending_actions=tuple(valid_actions),
            next_action=sum(1 for source_index in valid_indices
                            if source_index < cursor),
            helper_depth=int(raw.get("helper_depth", 0)),
            matches=int(raw.get("matches", 0)),
            legal_goal_moves=int(raw.get("legal_goal_moves", 0)),
            condition_cost=float(raw.get("condition_cost", 0.0)),
            state_hash=base.state_hash(state[0])))
    if not tasks:
        raise ValueError("Incremental macro checkpoint has no frontier tasks.")
    return tasks, best_lengths, failed


def run(args: argparse.Namespace) -> tuple[Path, Path]:
    run_started = perf_counter()
    project_cwd = Path.cwd()
    os.chdir(ESA_DIR)
    udp = programmable_cubes_UDP(args.problem)
    data_dir = Path(udp.setup["path"])
    initial = np.asarray(np.load(data_dir / "Initial_Config.npy"), dtype=np.int64)
    cube_types = np.asarray(np.load(data_dir / "Initial_Cube_Types.npy"), dtype=np.int64)
    targets = np.asarray(np.load(data_dir / "Target_Config.npy"), dtype=np.int64)
    target_types = np.asarray(np.load(data_dir / "Target_Cube_Types.npy"), dtype=np.int64)
    command_limit = int(udp.setup["max_cmds"])
    target_sets = base.make_target_sets(
        targets, target_types, int(max(cube_types.max(), target_types.max())) + 1)
    input_hashes = base.scenario_input_hashes(data_dir, ESA_DIR)
    root_sim = ProgrammableCubes(initial.copy())
    moveset_hash = base.moveset_fingerprint(root_sim.moveset)

    source_path = args.start_result.expanduser()
    if not source_path.is_absolute():
        source_path = project_cwd / source_path
    source_path = source_path.resolve()
    source_doc = json.loads(source_path.read_text(encoding="utf-8"))
    if str(source_doc.get("scenario", "")).lower() != args.problem.lower():
        raise ValueError("Warm-start result belongs to a different scenario.")
    source_best = source_doc.get(
        "best_verified_official_result", source_doc.get("best", source_doc))
    if source_best.get("replay_status") != "PASS":
        raise ValueError("Warm start must already have independent replay status PASS.")
    start_moves = base.parse_chromosome(source_best["chromosome"], command_limit)
    start_sim, start_accepted = base.replay(initial, start_moves)
    if (start_accepted != len(start_moves)
            or not np.array_equal(start_sim.cube_position,
                                  np.asarray(source_best["final_positions"], dtype=np.int64))):
        raise ValueError("Warm start failed independent replay from Initial.")
    source_matches = planner._placed_count(start_sim.cube_position, cube_types, target_sets)
    if source_matches != int(source_best["correct_cubes"]):
        raise ValueError("Warm-start exact-placement count disagrees with replay.")
    root_state = base.snapshot(start_sim)
    root_goals = planner._get_goals(root_state[0], cube_types, target_sets)
    displacements = planner._all_move_displacements(root_state[3])
    core_ids = tuple(dict.fromkeys([args.focus_cube] + args.dependency_cubes))
    if any(cube < 0 or cube >= len(initial) for cube in core_ids):
        raise ValueError("Focus/dependency cube ID is outside the scenario.")

    source_hash = base.hash_file(source_path)
    rng = np.random.default_rng(args.seed)
    output_root = args.output_root if args.output_root.is_absolute() else project_cwd / args.output_root
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out_dir = output_root / f"incremental_{args.problem}_seed_{args.seed}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_dir = out_dir / "checkpoints"
    checkpoint_dir.mkdir()

    deadline = run_started + args.time_limit_seconds
    budget = planner.ProposalBudget(args.max_proposals, deadline)
    best_moves = list(start_moves)
    best_positions = root_state[0].copy()
    best_fitness = float(source_best["fitness"])
    fitness_calls = 0
    best_matches = source_matches
    best_replay_status = "PASS"
    visited: dict[str, int] = {}
    failed_dependencies: set[str] = set()
    frontier: list[SearchTask] = []
    relative_depth_max = 0
    max_beam = args.beam_width
    no_placement_since = 0
    proposals_at_last_improvement = 0
    width_history = [{"proposal": 0, "beam_width": max_beam,
                      "reason": "initial"}]
    unlock_events = 0
    focus_expansions = 0
    helper_candidates_considered = 0
    helper_actions_ranked = 0
    checkpoints: list[str] = []
    checkpoint_index = 0

    def enqueue(task: SearchTask, allow_existing: bool = False) -> bool:
        nonlocal frontier
        task.state_hash = base.state_hash(task.state[0])
        key = _task_key(task)
        old_length = visited.get(key)
        if not allow_existing and old_length is not None and old_length <= len(task.relative_moves):
            return False
        visited[key] = len(task.relative_moves)
        frontier.append(task)
        frontier = _sort_frontier(frontier, max_beam,
                                  max_pending=max_beam * args.actions_per_focus)
        return True

    def save_checkpoint(reason: str) -> Path:
        nonlocal checkpoint_index
        checkpoint_index += 1
        payload = {
            "format": "incremental-goal-macro-v1",
            "scenario": args.problem, "seed": args.seed,
            "source_result": str(source_path), "source_result_sha256": source_hash,
            "input_sha256": input_hashes, "moveset_sha256": moveset_hash,
            "official_command_limit": command_limit,
            "start_moves": [list(move) for move in start_moves],
            "root_state": base.serialize_state(root_state, moveset_hash),
            "root_goals": {str(cube): list(cell) for cube, cell in root_goals.items()},
            "core_ids": list(core_ids),
            "frontier": [_serialize_task(task, moveset_hash) for task in frontier],
            "visited": visited, "failed_dependencies": sorted(failed_dependencies),
            "rng_state": rng.bit_generator.state,
            "budget": {"proposals": budget.proposals, "accepted": budget.accepted,
                       "rejected": budget.rejected, "states_explored": budget.states_explored,
                       "limit": budget.limit,
                       "remaining_time_seconds": max(0.0, deadline - perf_counter())},
            "best_verified": {"moves": [list(move) for move in best_moves],
                              "positions": best_positions.tolist(),
                              "matches": best_matches, "fitness": best_fitness},
            "adaptive_beam": {"current": max_beam, "history": width_history},
            "max_relative_depth": relative_depth_max,
            "unlock_events": unlock_events,
            "progress_counters": {
                "focus_expansions": focus_expansions,
                "helper_candidates_considered": helper_candidates_considered,
                "helper_actions_ranked": helper_actions_ranked,
            },
            "checkpoint_reason": reason,
        }
        path = checkpoint_dir / (
            f"frontier_{checkpoint_index:05d}_p{budget.proposals:08d}_"
            f"d{relative_depth_max:04d}.json.gz")
        base.write_frontier_checkpoint(path, payload)
        checkpoints.append(str(path))
        print(f"{args.problem}: checkpoint proposals={budget.proposals} "
              f"frontier={len(frontier)} max_move_depth={relative_depth_max} "
              f"path={path}", flush=True)
        return path

    def verify_candidate(candidate: SearchTask) -> tuple[bool, bool]:
        nonlocal best_moves, best_positions, best_matches, best_fitness
        nonlocal best_replay_status, fitness_calls, proposals_at_last_improvement
        nonlocal no_placement_since, max_beam
        if candidate.matches <= best_matches:
            return False, False
        full_moves = start_moves + list(candidate.relative_moves)
        if len(full_moves) > command_limit:
            raise RuntimeError("An improved candidate exceeds ESA's command limit.")
        replayed, accepted = base.replay(initial, full_moves)
        if (accepted != len(full_moves)
                or not np.array_equal(replayed.cube_position, candidate.state[0])):
            raise RuntimeError("Incremental macro failed independent replay from Initial.")
        os.chdir(ESA_DIR)
        try:
            fit = float(udp.fitness(base.make_chromosome(full_moves))[0])
        finally:
            os.chdir(project_cwd)
        fitness_calls += 1
        if not np.array_equal(udp.final_cube_positions, replayed.cube_position):
            raise RuntimeError("Official UDP state differs from incremental replay.")
        best_moves = full_moves
        best_positions = replayed.cube_position.copy()
        best_matches = candidate.matches
        best_fitness = fit
        best_replay_status = "PASS"
        proposals_at_last_improvement = budget.proposals
        no_placement_since = 0
        max_beam = min(args.max_beam_width, max_beam + 2)
        width_history.append({"proposal": budget.proposals,
                              "beam_width": max_beam,
                              "reason": "verified_exact_placement_gain"})
        complete = base.complete_match(best_positions, cube_types,
                                       targets, target_types)
        verified = {
            "algorithm": "incremental target-directed legal macro search",
            "scenario": args.problem, "seed": args.seed,
            "source_result": str(source_path), "cube_count": len(initial),
            "official_command_limit": command_limit,
            "best_verified_official_result": {
                "correct_cubes": best_matches,
                "incorrect_cubes": len(initial) - best_matches,
                "match_percent": 100.0 * best_matches / len(initial),
                "all_positions_and_types_match_target": bool(complete),
                "commands": len(best_moves), "fitness": best_fitness,
                "chromosome": base.make_chromosome(best_moves).tolist(),
                "final_positions": best_positions.tolist(),
                "replay_status": "PASS",
                "verification_method": "independent_replay_from_initial_and_udp_fitness",
            },
        }
        verified_path = out_dir / f"{args.problem.lower()}_{best_matches}_verified.json"
        verified_path.write_text(json.dumps(verified, indent=2), encoding="utf-8")
        save_checkpoint("verified_exact_placement_gain")
        print(f"{args.problem}: verified placement gain {best_matches}/"
              f"{len(initial)} at proposal {budget.proposals}; beam={max_beam}; "
              f"result={verified_path}", flush=True)
        return True, bool(complete)

    if args.resume_checkpoint is not None:
        checkpoint_path = args.resume_checkpoint.expanduser()
        if not checkpoint_path.is_absolute():
            checkpoint_path = project_cwd / checkpoint_path
        saved = _read_checkpoint(checkpoint_path.resolve())
        if (saved.get("source_result_sha256") != source_hash
                or saved.get("input_sha256") != input_hashes
                or saved.get("moveset_sha256") != moveset_hash
                or Path(saved.get("source_result", "")).resolve() != source_path
                or saved.get("start_moves") != [list(move) for move in start_moves]
                or int(saved.get("official_command_limit", -1)) != command_limit):
            raise ValueError("Checkpoint source, ESA data, or moveset does not match this run.")
        root_sim_check, root_accepted = base.replay(initial, start_moves)
        if root_accepted != len(start_moves):
            raise ValueError("Checkpoint warm start no longer replays from Initial.")
        base._compare_saved_state(base.snapshot(root_sim_check), saved["root_state"],
                                  "incremental root")
        if saved.get("root_goals") != {str(cube): list(cell)
                                       for cube, cell in root_goals.items()}:
            raise ValueError("Checkpoint target assignment differs from the current warm start.")
        frontier, visited, failed_dependencies = _restore_tasks(
            saved, initial, start_moves, moveset_hash, cube_types,
            target_sets, root_goals, command_limit)
        rng.bit_generator.state = saved["rng_state"]
        budget.proposals = int(saved["budget"]["proposals"])
        budget.accepted = int(saved["budget"]["accepted"])
        budget.rejected = int(saved["budget"]["rejected"])
        budget.states_explored = int(saved["budget"]["states_explored"])
        budget.limit = budget.proposals + args.max_proposals
        best = saved["best_verified"]
        best_moves = [(int(a), int(b)) for a, b in best["moves"]]
        best_positions = np.asarray(best["positions"], dtype=np.int64)
        best_matches = int(best["matches"])
        best_fitness = float(best["fitness"])
        best_check, best_accepted = base.replay(initial, best_moves)
        if (best_accepted != len(best_moves)
                or not np.array_equal(best_check.cube_position, best_positions)
                or planner._placed_count(best_check.cube_position,
                                         cube_types, target_sets) != best_matches):
            raise ValueError("Checkpoint best result failed independent replay validation.")
        os.chdir(ESA_DIR)
        try:
            checkpoint_fitness = float(
                udp.fitness(base.make_chromosome(best_moves))[0])
        finally:
            os.chdir(project_cwd)
        if (not np.isfinite(checkpoint_fitness)
                or abs(checkpoint_fitness - best_fitness) > 1e-12
                or not np.array_equal(udp.final_cube_positions, best_positions)):
            raise ValueError("Checkpoint best fitness or UDP final state failed validation.")
        fitness_calls = 1
        max_beam = int(saved.get("adaptive_beam", {}).get("current", args.beam_width))
        width_history = list(saved.get("adaptive_beam", {}).get("history", []))
        relative_depth_max = int(saved.get("max_relative_depth", 0))
        unlock_events = int(saved.get("unlock_events", 0))
        saved_counters = saved.get("progress_counters", {})
        focus_expansions = int(saved_counters.get("focus_expansions", 0))
        helper_candidates_considered = int(
            saved_counters.get("helper_candidates_considered", 0))
        helper_actions_ranked = int(saved_counters.get("helper_actions_ranked", 0))
        proposals_at_last_improvement = budget.proposals
        no_placement_since = budget.proposals
        print(f"{args.problem}: resumed verified frontier with {len(frontier)} tasks "
              f"at proposal {budget.proposals}", flush=True)
    else:
        for focus in core_ids:
            task = SearchTask(state=root_state, relative_moves=tuple(),
                              focus_cube=focus, matches=source_matches,
                              state_hash=base.state_hash(root_state[0]))
            enqueue(task)
        save_checkpoint("root_initialized")

    initial_frontier_size = len(frontier)
    stop_reason = "time_or_proposal_limit"
    while frontier and budget.available():
        frontier.sort(key=_task_priority, reverse=True)
        task = frontier.pop(0)
        relative_depth_max = max(relative_depth_max, len(task.relative_moves))
        if len(start_moves) + len(task.relative_moves) >= command_limit:
            failed_dependencies.add(f"{task.state_hash}|command_limit")
            continue

        if task.next_action >= len(task.pending_actions):
            # Select the next still-misplaced core actor. If it is already
            # placed, dependency actors from the prior closure get a turn.
            if planner._cell(task.state[0][task.focus_cube]) in target_sets[
                    int(cube_types[task.focus_cube])]:
                next_core = next((cube for cube in core_ids
                                  if planner._cell(task.state[0][cube]) not in
                                  target_sets[int(cube_types[cube])]), None)
                if next_core is not None:
                    task.focus_cube = int(next_core)
            if task.closure_state_hash != task.state_hash or not task.group_ids:
                group, closure = planner.build_dependency_closure(
                    task.state, (task.focus_cube,), cube_types, target_sets,
                    root_goals, displacements,
                    max_expansions=max(1, min(args.max_closure_rounds,
                                               task.closure_rounds + 1)),
                    known_group_ids=task.group_ids,
                    persistent_goal_ids=task.goal_actor_ids,
                    persistent_destinations=task.required_destinations,
                    include_pattern_details=False, deadline=deadline)
                if closure.get("timed_out") or not budget.available():
                    frontier.append(task)
                    stop_reason = "deadline_during_dependency_closure"
                    break
                task.group_ids = tuple(sorted(group))
                task.goal_actor_ids = tuple(map(int, closure["goal_actor_ids"]))
                task.required_destinations = planner._destination_pairs(
                    closure["required_destinations"])
                task.connectivity_bridge_cells = tuple(
                    planner._cell(cell)
                    for cell in closure["connectivity_bridge_cells"])
                task.vacate_actor_ids = tuple(map(int, closure["vacate_actor_ids"]))
                task.closure_rounds = int(closure["round_limit"])
                task.closure_state_hash = task.state_hash
            else:
                closure = {
                    "goal_actor_ids": list(task.goal_actor_ids),
                    "required_destinations": task.required_destinations,
                    "round_limit": task.closure_rounds,
                    "connectivity_bridge_cells": [], "vacate_actor_ids": [],
                    "timed_out": False,
                }

            actors = tuple(dict.fromkeys((task.focus_cube,) + task.goal_actor_ids))
            for actor in actors:
                if actor == task.focus_cube:
                    continue
                sibling = SearchTask(
                    state=task.state, relative_moves=task.relative_moves,
                    focus_cube=actor, group_ids=task.group_ids,
                    goal_actor_ids=task.goal_actor_ids,
                    required_destinations=task.required_destinations,
                    connectivity_bridge_cells=task.connectivity_bridge_cells,
                    vacate_actor_ids=task.vacate_actor_ids,
                    closure_rounds=task.closure_rounds,
                    closure_state_hash=task.closure_state_hash,
                    helper_depth=task.helper_depth, matches=task.matches,
                    state_hash=task.state_hash)
                enqueue(sibling)

            task, action_model = _build_actions(
                task, core_ids, cube_types, target_sets, root_goals,
                displacements, rng, deadline, args.max_closure_rounds)
            if not budget.available():
                frontier.append(task)
                stop_reason = "deadline_during_candidate_generation"
                break
            focus_expansions += 1
            helper_candidates_considered += int(
                action_model.get("candidate_helpers", 0))
            helper_actions_ranked += int(
                action_model.get("action_candidates", 0))
            actions = tuple(action_model.get("actions", ()))
            if not actions:
                failed_dependencies.add(
                    f"{task.state_hash}|focus={task.focus_cube}|"
                    f"closure={','.join(map(str, task.goal_actor_ids))}")
                continue
            task.pending_actions = actions
            task.next_action = 0
            frontier.append(task)
            continue

        # Consume exactly one ranked action. The cursor is placed back on the
        # frontier before simulator work, so a deadline cannot lose siblings.
        actor, move_id, kind = task.pending_actions[task.next_action]
        task.next_action += 1
        if task.next_action < len(task.pending_actions):
            frontier.append(task)
        branch = base.restore(task.state)
        status = budget.apply(branch, actor, move_id)
        if status is None:
            frontier.append(task)
            stop_reason = "deadline_before_action"
            break
        if status != 1:
            continue
        helper_state = base.snapshot(branch)
        helper_moves = task.relative_moves + ((actor, move_id),)
        relative_depth_max = max(relative_depth_max, len(helper_moves))
        child = SearchTask(
            state=helper_state, relative_moves=helper_moves,
            focus_cube=task.focus_cube, group_ids=task.group_ids,
            goal_actor_ids=task.goal_actor_ids,
            required_destinations=task.required_destinations,
            connectivity_bridge_cells=task.connectivity_bridge_cells,
            vacate_actor_ids=task.vacate_actor_ids,
            closure_rounds=task.closure_rounds,
            helper_depth=(0 if kind == "goal" else task.helper_depth + 1),
            state_hash=base.state_hash(helper_state[0]))
        child = _measure_task(child, task.goal_actor_ids or (task.focus_cube,),
                              root_goals, cube_types, target_sets, core_ids)
        placement_improved, complete_found = verify_candidate(child)

        # Any accepted helper state is retained, even if it temporarily lowers
        # exact placements. A newly legal focus-goal action is executed now as
        # the second half of a coordinated macro, and both states remain options.
        if child.helper_depth <= args.max_helper_depth:
            enqueue(child)
        if kind == "helper" and budget.available():
            occupied = planner._occupied_map(helper_state[0])
            legal_goals = _goal_actions(
                helper_state, task.goal_actor_ids or (task.focus_cube,),
                root_goals, cube_types, target_sets, occupied,
                planner._topology_info(helper_state)[0], {})
            if legal_goals:
                _distance, goal_actor, goal_move = legal_goals[0]
                goal_branch = base.restore(helper_state)
                goal_status = budget.apply(goal_branch, goal_actor, goal_move)
                if goal_status == 1:
                    goal_state = base.snapshot(goal_branch)
                    goal_moves = helper_moves + ((goal_actor, goal_move),)
                    relative_depth_max = max(relative_depth_max, len(goal_moves))
                    goal_child = SearchTask(
                        state=goal_state, relative_moves=goal_moves,
                        focus_cube=goal_actor, group_ids=task.group_ids,
                        goal_actor_ids=task.goal_actor_ids,
                        required_destinations=task.required_destinations,
                        connectivity_bridge_cells=task.connectivity_bridge_cells,
                        vacate_actor_ids=task.vacate_actor_ids,
                        closure_rounds=task.closure_rounds, helper_depth=0,
                        state_hash=base.state_hash(goal_state[0]))
                    goal_child = _measure_task(
                        goal_child, task.goal_actor_ids or (goal_actor,), root_goals,
                        cube_types, target_sets, core_ids)
                    child = goal_child
                    unlock_events += 1
                    enqueue(goal_child)
                    goal_improved, goal_complete = verify_candidate(goal_child)
                    placement_improved = placement_improved or goal_improved
                    complete_found = complete_found or goal_complete
        if not placement_improved:
            no_placement_since += 1

        if budget.proposals - proposals_at_last_improvement >= 50:
            new_width = max(args.beam_width, max_beam - 1)
            if new_width != max_beam:
                max_beam = new_width
                width_history.append({"proposal": budget.proposals,
                                      "beam_width": max_beam,
                                      "reason": "stagnation_reduced_width"})
        if budget.proposals % args.checkpoint_every_proposals == 0:
            save_checkpoint("proposal_batch")
        if budget.proposals > 0 and budget.proposals % 25 == 0:
            print(f"{args.problem}: proposals={budget.proposals}; "
                  f"depth={relative_depth_max}; frontier={len(frontier)}; "
                  f"best={best_matches}/{len(initial)}; beam={max_beam}; "
                  f"unlocks={unlock_events}", flush=True)
        if complete_found:
            stop_reason = "complete_target_found"
            break
        if budget.proposals >= budget.limit or perf_counter() >= deadline:
            break

    if stop_reason == "time_or_proposal_limit" and not budget.available():
        stop_reason = "proposal_or_time_limit"
    if not frontier and stop_reason == "time_or_proposal_limit":
        stop_reason = "frontier_exhausted"
    save_checkpoint("terminal_frontier")

    final_complete = base.complete_match(best_positions, cube_types,
                                         targets, target_types)
    elapsed = perf_counter() - run_started
    final_payload = {
        "algorithm": "incremental target-directed legal macro search",
        "scenario": args.problem, "seed": args.seed,
        "source_result": str(source_path), "cube_count": len(initial),
        "official_command_limit": command_limit,
        "parameters": {"max_proposals": args.max_proposals,
                       "time_limit_seconds": args.time_limit_seconds,
                       "initial_beam_width": args.beam_width,
                       "max_beam_width": args.max_beam_width,
                       "max_helper_depth": args.max_helper_depth,
                       "actions_per_focus": args.actions_per_focus},
        "search": {"stop_reason": stop_reason,
                   "proposals": budget.proposals,
                   "accepted_proposals": budget.accepted,
                   "rejected_proposals": budget.rejected,
                   "distinct_state_focus_pairs": len(visited),
                   "failed_dependency_signatures": len(failed_dependencies),
                   "maximum_relative_move_depth": relative_depth_max,
                   "maximum_helper_depth": args.max_helper_depth,
                   "target_unlock_macros": unlock_events,
                   "focus_expansions": focus_expansions,
                   "helper_candidates_considered": helper_candidates_considered,
                   "helper_actions_ranked": helper_actions_ranked,
                   "adaptive_beam_history": width_history,
                   "proposals_since_last_placement_gain": no_placement_since,
                   "last_verified_gain_proposal": proposals_at_last_improvement,
                   "fitness_calls": fitness_calls,
                   "elapsed_seconds": elapsed,
                   "frontier_size": len(frontier),
                   "initial_frontier_size": initial_frontier_size,
                   "checkpoint_paths": checkpoints},
        "best_verified_official_result": {
            "correct_cubes": best_matches,
            "incorrect_cubes": len(initial) - best_matches,
            "match_percent": 100.0 * best_matches / len(initial),
            "all_positions_and_types_match_target": bool(final_complete),
            "commands": len(best_moves), "fitness": best_fitness,
            "chromosome": base.make_chromosome(best_moves).tolist(),
            "final_positions": best_positions.tolist(),
            "replay_status": best_replay_status,
            "verification_method": ("independent_replay_from_initial_and_udp_fitness"
                                     if fitness_calls else
                                     "warm_start_independently_replayed_from_initial")},
        "complete": bool(final_complete),
    }
    final_path = out_dir / f"{args.problem.lower()}_{best_matches}_final.json"
    final_path.write_text(json.dumps(final_payload, indent=2), encoding="utf-8")
    print(f"{args.problem}: final {best_matches}/{len(initial)}; "
          f"commands={len(best_moves)}/{command_limit}; proposals={budget.proposals}; "
          f"states={budget.states_explored}; move_depth={relative_depth_max}; "
          f"fitness={best_fitness:.12f}; replay={best_replay_status}; "
          f"complete={final_complete}; result={final_path}", flush=True)
    return final_path, checkpoint_dir


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result, checkpoint_dir = run(args)
    print(f"Saved result: {result}\nCheckpoints: {checkpoint_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
