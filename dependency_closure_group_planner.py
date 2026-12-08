"""Dependency-closure group search for ESA Programmable Cubes.

The planner searches legal simulator states, but builds its active cube group
from target occupancy, exact pivot-pattern requirements, articulation cuts,
and cubes that can reach missing support/bridge cells.  Pivot alternatives are
AND/OR structures: one pattern alternative is an OR choice, its occupied and
empty cells are AND requirements, and every earlier pattern contributes an OR
clause that must be broken to respect ESA's pattern precedence.

This module is intentionally separate from all previous planners.  It keeps a
diverse frontier across verified improvements and does not prune a group state
because it temporarily has fewer correctly placed cubes.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque, OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parent
ESA_DIR = ROOT / "SpOC3-main" / "Challenge 3 Programmable Cubes"
sys.path.insert(0, str(ESA_DIR))

import articulation_bridge_planner as bridge  # noqa: E402
import articulation_rewire_planner as rewire  # noqa: E402
import multi_cut_beam_planner as multi_cut  # noqa: E402
import occupied_target_chain_planner as base  # noqa: E402
import precondition_unlock_planner as unlock  # noqa: E402
from programmable_cubes_UDP import ProgrammableCubes, programmable_cubes_UDP  # noqa: E402


Cell = tuple[int, int, int]
Move = tuple[int, int]
State = tuple[np.ndarray, tuple[np.ndarray, ...], tuple[np.ndarray, ...], Any]


@dataclass(frozen=True)
class PrecedenceClause:
    """An OR clause whose satisfaction makes an earlier pattern false.

    Each literal is (cell, should_be_occupied).  A pattern is intercepted if
    all of its occupied cells are occupied and all of its empty cells are
    empty.  To break it, at least one occupied cell must become empty or one
    empty cell must become occupied.
    """

    literals: tuple[tuple[Cell, bool], ...]


@dataclass(frozen=True)
class PatternAlternative:
    cube_id: int
    command: int
    pattern_id: int
    destination: Cell
    occupied_cells: tuple[Cell, ...]
    empty_cells: tuple[Cell, ...]
    precedence_breaks: tuple[PrecedenceClause, ...]
    missing_supports: tuple[Cell, ...]
    current_blockers: tuple[int, ...]
    currently_selected: bool
    goal_progress: bool


@dataclass
class GroupNode:
    state: State
    relative_moves: tuple[Move, ...]
    group_ids: tuple[int, ...]
    goal_actor_ids: tuple[int, ...]
    required_destinations: tuple[tuple[int, Cell], ...]
    displaced_correct_ids: tuple[int, ...]
    closure_rounds: int
    matches: int
    group_placed: int
    group_targets_cleared: int
    open_cuts: int
    pattern_options: int
    required_cell_distance: int
    heuristic_cost: int
    state_hash: str


@dataclass
class ProposalBudget:
    limit: int
    deadline: float
    proposals: int = 0
    accepted: int = 0
    rejected: int = 0
    states_explored: int = 0
    distinct_helper_arrangements: set[str] | None = None

    def available(self) -> bool:
        return self.proposals < self.limit and perf_counter() < self.deadline

    def apply(self, simulator: ProgrammableCubes, cube_id: int, move_id: int) -> int | None:
        if not self.available():
            return None
        self.proposals += 1
        status = int(simulator.apply_single_update_step(int(cube_id), int(move_id)))
        if status == 1:
            self.accepted += 1
            self.states_explored += 1
        elif status == 0:
            self.rejected += 1
        else:
            raise RuntimeError(f"Unexpected ESA movement status: {status}")
        return status


# ESA's moveset is immutable during a search. Keep its Python/Numba typed lists
# converted to plain tuples once per moveset object rather than materializing
# them for every cube and state. Retaining the moveset object in this cache
# prevents object-id reuse and ties the cached tables to their owner.
_MOVE_TABLE_CACHE: dict[int, tuple[Any, tuple[Any, ...]]] = {}
_TOPOLOGY_CACHE_LIMIT = 128
_TOPOLOGY_CACHE: OrderedDict[bytes, tuple[frozenset[int], bool]] = OrderedDict()


def _topology_info(state: State) -> tuple[frozenset[int], bool]:
    """Return exact articulation IDs and connectivity for this position state.

    Legal ESA transitions preserve connectivity. The bounded cache is keyed by
    the ordered int64 position bytes, so a moved cube always yields a new key;
    no legality or topology result can leak into a different state.
    """
    positions, _surroundings, neighbours, _moveset = state
    key = base.state_key(positions)
    cached = _TOPOLOGY_CACHE.get(key)
    if cached is not None:
        _TOPOLOGY_CACHE.move_to_end(key)
        return cached
    articulations = frozenset(rewire._articulation_ids(positions))
    if len(neighbours) <= 1:
        connected = True
    else:
        seen = {0}
        stack = [0]
        while stack:
            current = stack.pop()
            for raw_neighbor in neighbours[current]:
                neighbor = int(raw_neighbor)
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        connected = len(seen) == len(neighbours)
    result = (articulations, connected)
    _TOPOLOGY_CACHE[key] = result
    if len(_TOPOLOGY_CACHE) > _TOPOLOGY_CACHE_LIMIT:
        _TOPOLOGY_CACHE.popitem(last=False)
    return result


def _move_table_metadata(moveset: Any) -> tuple[Any, ...]:
    cache_key = id(moveset)
    cached = _MOVE_TABLE_CACHE.get(cache_key)
    if cached is not None and cached[0] is moveset:
        return cached[1]
    metadata = (
        tuple(tuple(int(value) for value in direction)
              for direction in moveset.move_pattern_mapping),
        tuple(tuple(int(value) for value in pattern)
              for pattern in moveset.move_patterns_occupied),
        tuple(tuple(int(value) for value in pattern)
              for pattern in moveset.move_patterns_empty),
        tuple(tuple(_cell(offset) for offset in axis_offsets)
              for axis_offsets in moveset.diffs_to_surrounding),
        tuple(_cell(value) for value in moveset.displacements),
        int(moveset.number_moves),
    )
    _MOVE_TABLE_CACHE[cache_key] = (moveset, metadata)
    return metadata


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dependency-closure group planner for ESA cubes.")
    parser.add_argument("--problem", choices=("JWST", "Enterprise"), required=True)
    parser.add_argument("--start-result", type=Path, required=True)
    parser.add_argument("--focus-cube", type=int, required=True)
    parser.add_argument("--dependency-cubes", type=int, nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=52123)
    parser.add_argument("--max-proposals", type=int, default=800)
    parser.add_argument("--time-limit-seconds", type=float, default=30.0)
    parser.add_argument("--beam-width", type=int, default=8)
    parser.add_argument("--max-depth", type=int, default=10)
    parser.add_argument("--max-macro-proposals-per-parent", type=int, default=200)
    parser.add_argument("--max-group-macro-depth", type=int, default=3)
    parser.add_argument("--group-macro-beam-width", type=int, default=4)
    parser.add_argument("--initial-closure-rounds", type=int, default=1)
    parser.add_argument("--max-closure-rounds", type=int, default=8)
    parser.add_argument("--checkpoint-every-depth", type=int, default=1)
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--trust-verified-start-state", action="store_true",
                        help="Resume from a source result marked replay PASS without replaying its full prefix. "
                             "The source positions are checked against exact typed-placement metadata; "
                             "every new best and final result is still independently replayed from Initial.")
    parser.add_argument("--restore-root-correct-goals", action="store_true",
                        help="Include each cube already correctly placed in the warm start as an explicit "
                             "goal at its original target cell. This lets group closure plan coordinated "
                             "returns for correct helpers displaced during a macro.")
    parser.add_argument("--dynamic-typed-target-goals", action="store_true",
                        help="Reassign active group cubes to currently open Targets of their type in each "
                             "simulator state. A helper already on any same-type Target is satisfied; it "
                             "need not return to its original cube-specific cell.")
    parser.add_argument("--branch-source-alternatives", action="store_true",
                        help="Keep each source cube for an unmet support/bridge cell as a separate OR "
                             "branch instead of unioning all source cubes into one large group.")
    parser.add_argument("--output-root", type=Path,
                        default=ROOT / "results" / "dependency_closure_group_planner")
    args = parser.parse_args(argv)
    if min(args.max_proposals, args.beam_width, args.max_depth,
           args.initial_closure_rounds, args.max_closure_rounds,
           args.max_macro_proposals_per_parent,
           args.max_group_macro_depth, args.group_macro_beam_width,
           args.checkpoint_every_depth) < 1 or args.time_limit_seconds <= 0:
        parser.error("proposal, beam, depth, checkpoint and time limits must be positive")
    if args.initial_closure_rounds > args.max_closure_rounds:
        parser.error("initial closure rounds cannot exceed max closure rounds")
    if len(set(args.dependency_cubes)) != len(args.dependency_cubes):
        parser.error("dependency cube IDs must be unique")
    if args.focus_cube in args.dependency_cubes:
        parser.error("focus cube must not be repeated in --dependency-cubes")
    if args.resume_checkpoint is not None and args.start_result is None:
        parser.error("resume requires the same --start-result used to create the checkpoint")
    return args


def _cell(value: Iterable[int]) -> Cell:
    return tuple(map(int, value))  # type: ignore[return-value]


def _visit_key(state_hash: str, group_ids: Iterable[int],
               goal_ids: Iterable[int],
               required_destinations: Iterable[tuple[int, Cell]] = ()) -> str:
    """Distinguish physical states with different helper and restore intents."""
    group = ",".join(str(value) for value in sorted(map(int, group_ids)))
    goals = ",".join(str(value) for value in sorted(map(int, goal_ids)))
    destinations = ";".join(
        f"{int(cube_id)}:{','.join(map(str, cell))}"
        for cube_id, cell in sorted(required_destinations))
    return f"{state_hash}|{group}|{goals}|{destinations}"


def _destination_pairs(value: Any) -> tuple[tuple[int, Cell], ...]:
    """Normalize closure cell intents for beam keys and checkpoint files."""
    pairs: list[tuple[int, Cell]] = []
    if isinstance(value, dict):
        for cube_id, cells in value.items():
            for cell in cells:
                pairs.append((int(cube_id), _cell(cell)))
    else:
        for cube_id, cell in value:
            pairs.append((int(cube_id), _cell(cell)))
    return tuple(sorted(set(pairs)))


def _destination_map(value: Any) -> dict[int, set[Cell]]:
    result: dict[int, set[Cell]] = defaultdict(set)
    for cube_id, cell in _destination_pairs(value):
        result[cube_id].add(cell)
    return result


def _occupied_map(positions: np.ndarray) -> dict[Cell, int]:
    return {_cell(position): index for index, position in enumerate(positions)}


def _predicted_legal_moves_with_articulations(
    state: State, cube_id: int, articulation_ids: set[int] | None = None
) -> tuple[list[int], int, int]:
    """Reuse a per-state Tarjan articulation set, then run ESA pivot checks.

    `occupied_target_chain_planner.predicted_legal_moves` performs a full graph
    reachability walk for every queried cube. For one immutable state, a single
    Tarjan pass is equivalent for all removal-connectivity checks; the six ESA
    pivot-pattern checks remain unchanged and authoritative through ESA tables.
    """
    if articulation_ids is None:
        return base.predicted_legal_moves(state, cube_id)
    positions, surroundings, neighbours, moveset = state
    degree = len(neighbours[cube_id])
    if degree == 0 or (degree > 1 and int(cube_id) in articulation_ids):
        return [], 6, 0
    nearby_positions = positions[np.asarray(surroundings[cube_id], dtype=np.int64)]
    legal: list[int] = []
    geometry_skips = 0
    for move_id in range(6):
        axis = move_id // 2
        direction = move_id % 2
        occupancy = base.scan_surrounding(
            positions[cube_id], moveset.diffs_to_surrounding[axis], nearby_positions)
        valid, _pattern_id = base.check_if_move_is_valid(
            direction, occupancy, moveset.move_pattern_mapping,
            moveset.move_patterns_occupied, moveset.move_patterns_empty)
        if bool(valid):
            legal.append(move_id)
        else:
            geometry_skips += 1
    return legal, 0, geometry_skips


def _all_move_displacements(moveset: Any) -> tuple[Cell, ...]:
    values: set[Cell] = set()
    for axis in range(3):
        for direction in range(2):
            for raw_pattern in moveset.move_pattern_mapping[direction]:
                pattern_id = int(raw_pattern)
                index = axis * int(moveset.number_moves) + pattern_id
                values.add(_cell(moveset.displacements[index]))
    return tuple(sorted(values))


def _source_cubes_for_cell(positions: np.ndarray, cell: Cell,
                           displacements: tuple[Cell, ...],
                           exclude: set[int] | None = None,
                           position_index: dict[Cell, int] | None = None) -> set[int]:
    """Return every cube with a move-set displacement landing on `cell`.

    This is a geometric closure, not a legality claim.  Actual successor moves
    are submitted to apply_single_update_step before they enter search.
    """
    excluded = exclude or set()
    result: set[int] = set()
    by_position = position_index if position_index is not None else _occupied_map(positions)
    for displacement in displacements:
        source_cell = tuple(cell[axis] - displacement[axis] for axis in range(3))
        cube_id = by_position.get(source_cell)
        if cube_id is not None and cube_id not in excluded:
            result.add(cube_id)
    return result


def pattern_alternatives(state: State, cube_id: int,
                         goal: Cell | None = None,
                         occupied_map: dict[Cell, int] | None = None,
                         pattern_cache: dict[tuple[int, Cell | None],
                                             list[PatternAlternative]] | None = None
                         ) -> list[PatternAlternative]:
    """Build exact current AND/OR pivot requirements from ESA's move tables."""
    positions, _surroundings, _neighbours, moveset = state
    cache_key = (int(cube_id), goal)
    if pattern_cache is not None and cache_key in pattern_cache:
        return pattern_cache[cache_key]
    current = positions[cube_id]
    occupied = occupied_map if occupied_map is not None else _occupied_map(positions)
    (move_mapping, occupied_patterns, empty_patterns,
     offsets_by_axis, displacements, number_moves) = _move_table_metadata(moveset)
    current_cell = _cell(current)
    alternatives: list[PatternAlternative] = []
    current_distance = (sum(abs(current_cell[i] - goal[i]) for i in range(3))
                        if goal is not None else None)
    for axis in range(3):
        env_cells = [tuple(current_cell[i] + offset[i] for i in range(3))
                     for offset in offsets_by_axis[axis]]
        for direction in range(2):
            command = axis * 2 + direction
            option_patterns = move_mapping[direction]
            previous_patterns: list[tuple[int, tuple[int, ...], tuple[int, ...]]] = []
            satisfied_before = 0
            for option_index, pattern_id in enumerate(option_patterns):
                occupied_indices = occupied_patterns[pattern_id]
                empty_indices = empty_patterns[pattern_id]
                occupied_cells = tuple(env_cells[index] for index in occupied_indices)
                empty_cells = tuple(env_cells[index] for index in empty_indices)
                is_satisfied = (all(cell in occupied for cell in occupied_cells)
                                and all(cell not in occupied for cell in empty_cells))
                displacement_index = axis * number_moves + pattern_id
                displacement = displacements[displacement_index]
                destination = tuple(current_cell[i] + displacement[i]
                                    for i in range(3))
                improves = (goal is not None and sum(
                    abs(destination[i] - goal[i]) for i in range(3)) < current_distance)
                # The AND of target occupied/empty cells must hold.  Every
                # earlier pivot contributes an OR clause that breaks it, even
                # if it is not currently satisfied (another helper could make
                # it satisfied later).
                precedence: list[PrecedenceClause] = []
                for _previous_id, previous_occ, previous_empty in previous_patterns:
                    literals = (tuple((env_cells[index], False) for index in previous_occ)
                                + tuple((env_cells[index], True) for index in previous_empty))
                    precedence.append(PrecedenceClause(literals))
                missing = tuple(cell for cell in occupied_cells if cell not in occupied)
                blockers = tuple(sorted({occupied[cell] for cell in empty_cells if cell in occupied}))
                selected = is_satisfied and satisfied_before == 0
                alternatives.append(PatternAlternative(
                    cube_id=int(cube_id), command=int(command), pattern_id=int(pattern_id),
                    destination=destination, occupied_cells=occupied_cells,
                    empty_cells=empty_cells, precedence_breaks=tuple(precedence),
                    missing_supports=missing, current_blockers=blockers,
                    currently_selected=bool(selected), goal_progress=bool(improves)))
                if is_satisfied:
                    satisfied_before += 1
                previous_patterns.append((pattern_id, occupied_indices, empty_indices))
    if pattern_cache is not None:
        pattern_cache[cache_key] = alternatives
    return alternatives


def _pattern_clause_satisfied(alt: PatternAlternative,
                              occupied: dict[Cell, int]) -> bool:
    if not all(cell in occupied for cell in alt.occupied_cells):
        return False
    if any(cell in occupied for cell in alt.empty_cells):
        return False
    for clause in alt.precedence_breaks:
        if not any((cell in occupied) == should_be_occupied
                   for cell, should_be_occupied in clause.literals):
            return False
    return True


def _get_goals(initial_positions: np.ndarray, cube_types: np.ndarray,
               target_sets: list[set[Cell]],
               include_root_correct: bool = False) -> dict[int, Cell]:
    goals = bridge.assignments_for_state(initial_positions, cube_types, target_sets)
    if include_root_correct:
        # Global assignment intentionally omits cubes that already occupy a
        # same-type Target. Preserve their original cells separately as return
        # goals so a later displaced-correct helper is still a real AND/OR goal.
        for cube_id, position in enumerate(initial_positions):
            cell = _cell(position)
            if cell in target_sets[int(cube_types[cube_id])]:
                goals.setdefault(int(cube_id), cell)
    return goals


def _state_goals(positions: np.ndarray, cube_types: np.ndarray,
                 target_sets: list[set[Cell]], root_goals: dict[int, Cell],
                 dynamic_typed_targets: bool) -> dict[int, Cell]:
    """Use live type-compatible assignments when a group branch changes occupancy."""
    if dynamic_typed_targets:
        return bridge.assignments_for_state(positions, cube_types, target_sets)
    return root_goals


def _pending_restore_ids(state: State, root_correct_ids: Iterable[int],
                         root_positions: np.ndarray, cube_types: np.ndarray,
                         target_sets: list[set[Cell]]) -> set[int]:
    """Return displaced root-correct cubes that are currently off every valid Target.

    Cube IDs of the same type are interchangeable. A helper that moved from one
    same-type Target to another is already correctly placed and must not be
    forced back to its original cell.
    """
    result: set[int] = set()
    for cube_id in root_correct_ids:
        current = _cell(state[0][int(cube_id)])
        if (current != _cell(root_positions[int(cube_id)])
                and current not in target_sets[int(cube_types[int(cube_id)])]):
            result.add(int(cube_id))
    return result


def build_dependency_closure(state: State, core_ids: Iterable[int],
                             cube_types: np.ndarray, target_sets: list[set[Cell]],
                             root_goals: dict[int, Cell],
                             displacements: tuple[Cell, ...],
                             max_expansions: int | None = None,
                             known_group_ids: Iterable[int] = (),
                             restore_ids: Iterable[int] = (),
                             persistent_goal_ids: Iterable[int] = (),
                             persistent_destinations: Iterable[tuple[int, Cell]] = (),
                             include_pattern_details: bool = True,
                             deadline: float | None = None,
                             occupied_map: dict[Cell, int] | None = None,
                             pattern_cache: dict[tuple[int, Cell | None],
                                                 list[PatternAlternative]] | None = None,
                              articulation_ids: set[int] | None = None,
                              branch_source_alternatives: bool = False,
                             ) -> tuple[set[int], dict[str, Any]]:
    """Build a goal-directed fixed-point of AND/OR movement dependencies.

    Only patterns that can advance an active goal, fill an explicitly required
    cell, or vacate a real blocker are expanded. Every OR escape is retained;
    unrelated pivot patterns for every helper are not recursively followed.
    This keeps the dependency group tied to the focus while still adding every
    simulator-supported source for each unmet condition.
    """
    positions, _surroundings, neighbours, moveset = state
    occupied = occupied_map if occupied_map is not None else _occupied_map(positions)
    articulation_ids = (articulation_ids if articulation_ids is not None
                        else _topology_info(state)[0])
    core_set = {int(value) for value in core_ids}
    group = core_set | {int(value) for value in known_group_ids}
    if any(value < 0 or value >= len(positions) for value in group):
        raise ValueError("dependency group contains an invalid cube ID")
    goal_ids = core_set | {int(value) for value in restore_ids} | {
        int(value) for value in persistent_goal_ids}
    if any(value < 0 or value >= len(positions) for value in goal_ids):
        raise ValueError("goal actor set contains an invalid cube ID")
    vacate_ids: set[int] = set()
    required_destinations = _destination_map(persistent_destinations)
    group.update(required_destinations)
    if any(value < 0 or value >= len(positions) for value in group):
        raise ValueError("required destination actor has an invalid cube ID")
    source_requests: dict[Cell, set[int]] = defaultdict(set)
    source_cells: set[Cell] = set()
    connectivity_helpers: set[int] = set()
    bridge_cells_seen: set[Cell] = set()
    pivot_blocker_ids: set[int] = set()
    target_edges: set[tuple[int, int]] = set()
    pivot_helper_edges: set[tuple[int, int]] = set()
    connectivity_edges: set[tuple[int, int]] = set()
    processed_patterns: set[tuple[int, int, int]] = set()
    processed_articulation: set[int] = set()
    processed_source_requests: set[tuple[Cell, int]] = set()
    source_choice_options: dict[tuple[Cell, int], set[int]] = defaultdict(set)
    local_pattern_cache = pattern_cache if pattern_cache is not None else {}
    and_condition_count = 0
    or_literal_count = 0
    precedence_clause_count = 0
    expansion_limit = len(positions) + 1 if max_expansions is None else max_expansions
    rounds = 0
    changed = True
    timed_out = False

    def deadline_reached() -> bool:
        return deadline is not None and perf_counter() >= deadline

    while changed and rounds < expansion_limit:
        if deadline_reached():
            timed_out = True
            break
        changed = False
        rounds += 1

        # Target occupants create a dependency chain. A wrong-type occupant
        # becomes both a group member and an actor whose own target matters.
        for cube_id in sorted(tuple(goal_ids)):
            goal = root_goals.get(cube_id)
            if goal is None:
                continue
            current = _cell(positions[cube_id])
            if current not in target_sets[int(cube_types[cube_id])]:
                blocker = occupied.get(goal)
                if (blocker is not None and blocker != cube_id
                        and int(cube_types[blocker]) != int(cube_types[cube_id])):
                    target_edges.add((cube_id, blocker))
                    if blocker not in vacate_ids:
                        vacate_ids.add(blocker); changed = True
                    if blocker not in group:
                        group.add(blocker); changed = True
                    if blocker not in goal_ids:
                        goal_ids.add(blocker); changed = True

        # Collect relevant desired pivot patterns: progress toward an active
        # target, moves to required support/bridge cells, and (only when stuck)
        # any move that can vacate a cube blocking an empty condition.
        # Connectivity boundary cubes stay in the group as OR helper options,
        # but they do not recursively expand all their own neighbors unless a
        # concrete target, vacate, or required-cell action makes them active.
        # Recursing through every boundary member previously grew a local
        # dependency into almost the entire Enterprise structure.
        active_ids = goal_ids | set(required_destinations) | vacate_ids
        for cube_id in sorted(active_ids):
            if deadline_reached():
                timed_out = True
                break
            if cube_id not in group:
                group.add(cube_id); changed = True
            alternatives = pattern_alternatives(
                state, cube_id, root_goals.get(cube_id), occupied, local_pattern_cache)
            legal_now, _connectivity_skips, _geometry_skips = \
                _predicted_legal_moves_with_articulations(
                    state, cube_id, articulation_ids)
            if (branch_source_alternatives and cube_id in vacate_ids
                    and cube_id not in goal_ids
                    and not legal_now):
                # Do not recursively unfold every pivot pattern of a frozen
                # helper. Retain its immediate connected cubes as lazy action
                # candidates; after one is actually moved, the child state's
                # closure can expose the next dependency in this chain.
                for raw_neighbor in neighbours[cube_id]:
                    neighbor_id = int(raw_neighbor)
                    pivot_helper_edges.add((cube_id, neighbor_id))
                    if neighbor_id not in group:
                        group.add(neighbor_id)
                        changed = True
                continue
            relevant: list[PatternAlternative] = []
            if cube_id in goal_ids:
                goal = root_goals.get(cube_id)
                if goal is not None and _cell(positions[cube_id]) not in target_sets[int(cube_types[cube_id])]:
                    progress_alts = [alt for alt in alternatives if alt.goal_progress]
                    relevant.extend(progress_alts if progress_alts else alternatives)
            for destination in sorted(required_destinations.get(cube_id, set())):
                relevant.extend(alt for alt in alternatives if alt.destination == destination)
            if cube_id in vacate_ids and not legal_now:
                relevant.extend(alternatives)
            if cube_id in connectivity_helpers and not legal_now:
                relevant.extend(alternatives)

            for alt in relevant:
                pattern_key = (cube_id, alt.command, alt.pattern_id)
                if pattern_key in processed_patterns:
                    continue
                processed_patterns.add(pattern_key)
                and_condition_count += len(alt.occupied_cells) + len(alt.empty_cells)
                precedence_clause_count += len(alt.precedence_breaks)
                or_literal_count += sum(len(clause.literals)
                                        for clause in alt.precedence_breaks)
                if _pattern_clause_satisfied(alt, occupied):
                    continue
                # AND occupancy requirements: missing support cubes need to
                # enter the specified cells, while present empty-cell blockers
                # must be moved away.
                for cell in alt.missing_supports:
                    source_requests[cell].add(cube_id)
                    source_cells.add(cell)
                for helper in alt.current_blockers:
                    pivot_blocker_ids.add(helper)
                    if helper not in vacate_ids:
                        vacate_ids.add(helper); changed = True
                    if helper not in group:
                        group.add(helper); changed = True
                # Every earlier ESA pattern is an OR clause. For each still
                # false clause, keep every way to satisfy one literal: move a
                # cube into a required occupied cell, or move the current
                # occupant away from a required empty cell.
                for clause in alt.precedence_breaks:
                    if any((cell in occupied) == should_be_occupied
                           for cell, should_be_occupied in clause.literals):
                        continue
                    for cell, should_be_occupied in clause.literals:
                        if should_be_occupied:
                            if cell not in occupied:
                                source_requests[cell].add(cube_id)
                                source_cells.add(cell)
                        else:
                            blocker = occupied.get(cell)
                            if blocker is not None and blocker != cube_id:
                                pivot_blocker_ids.add(blocker)
                                if blocker not in vacate_ids:
                                    vacate_ids.add(blocker); changed = True
                                if blocker not in group:
                                    group.add(blocker); changed = True

        if timed_out:
            break

        # A blocked move of an articulation cube has a second AND condition:
        # deleting it must leave one connected component. Include boundary
        # members and candidate cubes that can fill every available bridge cell.
        for cube_id in sorted(active_ids):
            if deadline_reached():
                timed_out = True
                break
            if cube_id in processed_articulation:
                continue
            processed_articulation.add(cube_id)
            # Tarjan's articulation set is already computed once for this
            # simulator state. Non-articulation cubes cannot disconnect the
            # occupied structure when removed, so skip the much more costly
            # component enumeration for them.
            if cube_id not in articulation_ids:
                continue
            components, _gap, _near, bridge_cells = \
                multi_cut.articulation_bridge_info(state, cube_id)
            if components <= 1:
                continue
            bridge_cells_seen.update(bridge_cells)
            for neighbor in neighbours[cube_id]:
                neighbor_id = int(neighbor)
                connectivity_edges.add((cube_id, neighbor_id))
                if neighbor_id not in connectivity_helpers:
                    connectivity_helpers.add(neighbor_id); changed = True
                if neighbor_id not in group:
                    group.add(neighbor_id); changed = True
            for cell in bridge_cells:
                source_cells.add(cell)
                source_requests[cell].add(cube_id)

        if timed_out:
            break

        # Expand each unmet cell requirement to all cubes whose actual ESA
        # displacement set can reach it. Each source gets an explicit desired
        # destination so its own blocked route can be expanded next round.
        pending_requests = [(cell, requester)
                            for cell, requesters in source_requests.items()
                            for requester in requesters
                            if (cell, requester) not in processed_source_requests]
        for cell, requester in pending_requests:
            if deadline_reached():
                timed_out = True
                break
            processed_source_requests.add((cell, requester))
            sources = _source_cubes_for_cell(
                positions, cell, displacements, exclude={requester},
                position_index=occupied)
            for source_id in sources:
                pivot_helper_edges.add((requester, source_id))
                if branch_source_alternatives:
                    # Any one source can satisfy this OR request. Keep all
                    # options as lazy boundary candidates. The selected source
                    # is added to that child state only after its move is tested;
                    # unioning every alternative into the shared closure turns
                    # local groups into nearly global groups.
                    source_choice_options[(cell, requester)].add(source_id)
                else:
                    # Preserve legacy all-source closure when the opt-in mode
                    # is disabled, including compatibility with old checkpoints.
                    if cell not in required_destinations[source_id]:
                        required_destinations[source_id].add(cell)
                        changed = True
                    if source_id not in group:
                        group.add(source_id); changed = True

        if timed_out:
            break

        if not changed:
            break

    # Detailed tables are limited to active goals and actual dependency actors;
    # counts below cover every expanded relevant pattern in the closure.
    report_ids = (core_set | goal_ids | vacate_ids | set(required_destinations)
                  | connectivity_helpers)
    serial_patterns: dict[str, list[dict[str, Any]]] = {}
    if include_pattern_details:
        alternatives_seen = [
            pattern_alternatives(state, cube_id, root_goals.get(cube_id),
                                 occupied, local_pattern_cache)
            for cube_id in sorted(report_ids)]
        for cube_id, alternatives in zip(sorted(report_ids), alternatives_seen):
            serial_patterns[str(cube_id)] = [{
                "command": a.command, "pattern_id": a.pattern_id,
                "destination": list(a.destination),
                "occupied_cells": [list(c) for c in a.occupied_cells],
                "empty_cells": [list(c) for c in a.empty_cells],
                "precedence_or_clauses": [
                    [{"cell": list(cell), "occupied": occupied_value}
                     for cell, occupied_value in clause.literals]
                    for clause in a.precedence_breaks],
                "missing_supports": [list(c) for c in a.missing_supports],
                "current_blockers": list(a.current_blockers),
                "currently_selected": a.currently_selected,
                "goal_progress": a.goal_progress,
                "and_conditions_satisfied": _pattern_clause_satisfied(a, occupied),
            } for a in alternatives]
    info = {
        "core_ids": sorted(core_set),
        "goal_actor_ids": sorted(goal_ids),
        "vacate_actor_ids": sorted(vacate_ids),
        "connectivity_helper_ids": sorted(connectivity_helpers),
        "group_ids": sorted(group),
        "rounds": rounds,
        "round_limit": expansion_limit,
        "closure_stable": not changed and not timed_out,
        "timed_out": timed_out,
        "target_dependency_edges": [list(edge) for edge in sorted(target_edges)],
        "pivot_helper_edges": [list(edge) for edge in sorted(pivot_helper_edges)],
        "source_choice_options": [
            {"cell": list(cell), "requester": int(requester),
             "source_ids": sorted(map(int, source_ids))}
            for (cell, requester), source_ids in sorted(source_choice_options.items())],
        "connectivity_dependency_edges": [list(edge) for edge in sorted(connectivity_edges)],
        "support_cells": [list(c) for c in sorted(source_cells)],
        "connectivity_bridge_cells": [list(c) for c in sorted(bridge_cells_seen)],
        "pattern_alternatives": serial_patterns,
        "and_conditions": and_condition_count,
        "processed_pivot_alternatives": len(processed_patterns),
        "or_alternatives": or_literal_count,
        "precedence_or_clauses": precedence_clause_count,
        "detailed_pattern_cube_ids": sorted(report_ids) if include_pattern_details else [],
        "pivot_blocker_ids": sorted(pivot_blocker_ids),
        "required_destinations": {str(cube_id): [list(cell) for cell in sorted(cells)]
                                  for cube_id, cells in sorted(required_destinations.items())},
    }
    return group, info


def _placed_count(positions: np.ndarray, cube_types: np.ndarray,
                  target_sets: list[set[Cell]]) -> int:
    return base.exact_matches(positions, cube_types, target_sets)


def _goal_distance(positions: np.ndarray, group_ids: Iterable[int],
                   goals: dict[int, Cell]) -> int:
    return sum(int(np.abs(positions[cube_id]
                         - np.asarray(goals[cube_id], dtype=np.int64)).sum())
               for cube_id in group_ids if cube_id in goals)


def _open_cut_count(state: State, group_ids: Iterable[int],
                    cube_types: np.ndarray, target_sets: list[set[Cell]]) -> int:
    positions, _surroundings, neighbours, _moveset = state
    articulations, connected = _topology_info(state)
    if connected:
        # In a connected graph, deleting a non-articulation vertex leaves one
        # component. This is exactly bridge_profile(...)[0] == 1, but one
        # Tarjan pass replaces one full BFS per cube in the active group.
        return sum(
            1 for cube_id in group_ids
            if cube_id not in articulations
            and _cell(positions[cube_id])
            not in target_sets[int(cube_types[cube_id])]
        )
    # Preserve the original semantics for an unexpected disconnected input.
    return sum(
        1 for cube_id in group_ids
        if _cell(positions[cube_id]) not in target_sets[int(cube_types[cube_id])]
        and bridge.bridge_profile(state, int(cube_id))[0] == 1
    )


def _resolved_dependency_counts(state: State, root_group_info: dict[str, Any],
                                goals: dict[int, Cell]) -> tuple[int, int]:
    """Count unique root target and articulation dependencies cleared in a state.

    These are state-based counts for the current verified best. They do not
    add events from alternative branches, which would count one condition
    many times and overstate the actual result.
    """
    occupied = _occupied_map(state[0])
    target_edges = {tuple(map(int, edge))
                    for edge in root_group_info.get("target_dependency_edges", [])}
    target_resolved = sum(
        1 for actor, blocker in target_edges
        if goals.get(actor) is not None
        and occupied.get(goals[actor]) != blocker)
    articulation_actors = {int(edge[0])
                           for edge in root_group_info.get(
                               "connectivity_dependency_edges", [])}
    connectivity_resolved = 0
    for actor in articulation_actors:
        components, _gap, _near, _bridge_cells = \
            multi_cut.articulation_bridge_info(state, actor)
        if int(components) <= 1:
            connectivity_resolved += 1
    return int(target_resolved), int(connectivity_resolved)


def _group_placed(positions: np.ndarray, group_ids: Iterable[int],
                  cube_types: np.ndarray, target_sets: list[set[Cell]]) -> int:
    return sum(_cell(positions[cube_id]) in target_sets[int(cube_types[cube_id])]
               for cube_id in group_ids)


def _group_macro_completed(positions: np.ndarray, core_ids: Iterable[int],
                           displaced_correct_ids: Iterable[int],
                           cube_types: np.ndarray,
                           target_sets: list[set[Cell]],
                           baseline_matches: int) -> tuple[bool, int, list[int]]:
    """Require a focus placement, restored correct helpers, and net gain.

    A helper unlock is not a completed macro. Every focus cube must finish on
    a same-type Target, every previously correct cube displaced by this branch
    must finish on some same-type Target, and the whole configuration must have
    more exact typed placements than the macro's starting state.
    """
    placed = _placed_count(positions, cube_types, target_sets)
    focus_done = all(
        _cell(positions[int(cube_id)])
        in target_sets[int(cube_types[int(cube_id)])]
        for cube_id in core_ids)
    unrestored = sorted(
        int(cube_id) for cube_id in displaced_correct_ids
        if _cell(positions[int(cube_id)])
        not in target_sets[int(cube_types[int(cube_id)])])
    return bool(focus_done and not unrestored and placed > baseline_matches), placed, unrestored


def _pattern_cost(state: State, group_ids: Iterable[int],
                  goals: dict[int, Cell], cube_types: np.ndarray,
                  target_sets: list[set[Cell]]) -> int:
    total = 0
    for cube_id in group_ids:
        if _cell(state[0][cube_id]) in target_sets[int(cube_types[cube_id])]:
            continue
        goal = goals.get(cube_id)
        needs = unlock._pattern_needs(state[0], int(cube_id), goal, state[3])
        total += int(min((round(need.cost * 10) for need in needs), default=10000))
    return total


def _node(state: State, relative_moves: tuple[Move, ...], group_ids: set[int],
          goal_actor_ids: Iterable[int], required_destinations: Any,
          moved_correct_ids: set[int], closure_rounds: int,
          core_ids: tuple[int, ...],
          root_positions: np.ndarray, root_correct_ids: set[int],
          cube_types: np.ndarray, target_sets: list[set[Cell]],
          goals: dict[int, Cell]) -> GroupNode:
    positions = state[0]
    group = tuple(sorted(group_ids))
    goal_actors = tuple(sorted(set(map(int, goal_actor_ids))))
    destination_pairs = _destination_pairs(required_destinations)
    matches = _placed_count(positions, cube_types, target_sets)
    group_placed = _group_placed(positions, group, cube_types, target_sets)
    # Count initially occupied wrong-type target cells that are no longer
    # occupied by the same wrong type.  This is dependency progress only.
    root_occupants = _occupied_map(root_positions)
    now_occupied = _occupied_map(positions)
    cleared = 0
    for cube_id in core_ids:
        target = goals.get(cube_id)
        if target is None:
            continue
        original = root_occupants.get(target)
        if original is not None and int(cube_types[original]) != int(cube_types[cube_id]):
            current = now_occupied.get(target)
            if current is None or int(cube_types[current]) == int(cube_types[cube_id]):
                cleared += 1
    cuts = _open_cut_count(state, group, cube_types, target_sets)
    minimum_by_cell: dict[Cell, int] = {}
    for cube_id, destination in destination_pairs:
        distance = int(np.abs(positions[cube_id] - np.asarray(destination, dtype=np.int64)).sum())
        minimum_by_cell[destination] = min(minimum_by_cell.get(destination, distance), distance)
    required_distance = sum(minimum_by_cell.values())
    return GroupNode(
        state=state, relative_moves=relative_moves, group_ids=group,
        goal_actor_ids=goal_actors,
        required_destinations=destination_pairs,
        displaced_correct_ids=tuple(sorted(moved_correct_ids)), matches=matches,
        closure_rounds=int(closure_rounds),
        group_placed=group_placed, group_targets_cleared=cleared, open_cuts=cuts,
        pattern_options=_pattern_cost(state, goal_actors, goals, cube_types, target_sets),
        required_cell_distance=required_distance,
        heuristic_cost=_goal_distance(positions, goal_actors, goals) + required_distance,
        state_hash=base.state_hash(positions))


def _route_one_cube_with_fixed_helpers(
    start: State,
    cube_id: int,
    goal: Cell,
    budget: ProposalBudget,
    proposal_limit: int,
    command_limit: int,
    node_limit: int = 64,
) -> tuple[tuple[Move, ...] | None, State | None, int]:
    """BFS a single cube through legal simulator states with other cubes fixed."""
    current = _cell(start[0][cube_id])
    if current == goal:
        return tuple(), start, 0
    if command_limit <= 0:
        return None, None, 0
    occupant = _occupied_map(start[0]).get(goal)
    if occupant is not None and occupant != cube_id:
        return None, None, 0
    queue = deque([(start, tuple())])
    seen = {current}
    expanded = 0
    proposal_start = budget.proposals
    while (queue and expanded < node_limit and budget.available()
           and budget.proposals - proposal_start < proposal_limit):
        state, path = queue.popleft()
        expanded += 1
        if len(path) >= command_limit:
            continue
        legal_moves, _connectivity_skips, _pattern_skips = \
            base.predicted_legal_moves(state, cube_id)
        for move_id in legal_moves:
            if (not budget.available()
                    or budget.proposals - proposal_start >= proposal_limit):
                break
            branch = base.restore(state)
            if budget.apply(branch, cube_id, int(move_id)) != 1:
                continue
            next_state = base.snapshot(branch)
            next_cell = _cell(next_state[0][cube_id])
            next_path = path + ((int(cube_id), int(move_id)),)
            if next_cell == goal:
                return next_path, next_state, expanded
            if next_cell not in seen:
                seen.add(next_cell)
                queue.append((next_state, next_path))
    return None, None, expanded


def _precondition_unlock_macros(
    parent: GroupNode,
    core_ids: tuple[int, ...],
    cube_types: np.ndarray,
    target_sets: list[set[Cell]],
    goals: dict[int, Cell],
    displacements: tuple[Cell, ...],
    bridge_cells: Iterable[Cell],
    budget: ProposalBudget,
    command_limit: int,
    prefix_command_count: int,
    max_macro_proposals: int = 100,
) -> tuple[list[tuple[State, State, tuple[Move, ...]]], int, int]:
    """Try one legal helper move followed by a newly enabled goal-progress move.

    This is a genuine two-move macro over an AND/OR precondition. Every cube
    in the active dependency group is considered as a helper source; geometry
    filters only actions that touch a currently unsatisfied pivot, precedence,
    target-occupancy, or connectivity-bridge cell. Both actions are then
    accepted by the official simulator before the macro is returned.
    """
    positions = parent.state[0]
    occupied = _occupied_map(positions)
    parent_articulations = _topology_info(parent.state)[0]
    parent_pattern_cache: dict[tuple[int, Cell | None],
                               list[PatternAlternative]] = {}
    active_goals = [cube_id for cube_id in parent.goal_actor_ids
                    if cube_id in goals
                    and _cell(positions[cube_id])
                    not in target_sets[int(cube_types[cube_id])]]
    if not active_goals or prefix_command_count + 2 > command_limit:
        return [], 0, 0
    macro_budget_limit = min(budget.limit, budget.proposals + max_macro_proposals)

    def macro_budget_available() -> bool:
        return budget.available() and budget.proposals < macro_budget_limit
    wrong_type_blockers = {
        occupant for cube_id in active_goals
        if (occupant := occupied.get(goals[cube_id])) is not None
        and occupant != cube_id
        and int(cube_types[occupant]) != int(cube_types[cube_id])
    }
    legal_before_by_goal = {
        cube_id: _predicted_legal_moves_with_articulations(
            parent.state, cube_id, parent_articulations)[0]
        for cube_id in active_goals
    }
    active_goals.sort(key=lambda cube_id: (
        0 if cube_id in wrong_type_blockers else 1,
        0 if not legal_before_by_goal[cube_id] else 1,
        cube_id))

    bridge_set = {_cell(cell) for cell in bridge_cells}
    critical_cells = set(bridge_set)
    cell_priority: dict[Cell, int] = defaultdict(int)
    for cell in bridge_set:
        cell_priority[cell] = max(cell_priority[cell], 6)
    progress_alternatives: dict[int, list[PatternAlternative]] = {}
    progress_legal_before: dict[int, set[tuple[int, Cell]]] = {}
    for cube_id in active_goals:
        goal = goals[cube_id]
        critical_cells.add(goal)
        alternatives = pattern_alternatives(
            parent.state, cube_id, goal, occupied, parent_pattern_cache)
        progress = [alt for alt in alternatives if alt.goal_progress]
        if not progress:
            progress = alternatives
        progress_alternatives[cube_id] = progress
        legal_before = legal_before_by_goal[cube_id]
        progress_legal_before[cube_id] = {
            (alt.command, alt.destination) for alt in progress
            if alt.currently_selected and alt.command in legal_before
        }
        for alt in progress:
            critical_cells.update(alt.occupied_cells)
            critical_cells.update(alt.empty_cells)
            for cell in alt.occupied_cells:
                cell_priority[cell] = max(cell_priority[cell], 3)
            for cell in alt.empty_cells:
                if cell in occupied:
                    cell_priority[cell] = max(cell_priority[cell], 5)
            for clause in alt.precedence_breaks:
                for cell, should_be_occupied in clause.literals:
                    critical_cells.add(cell)
                    if should_be_occupied and cell not in occupied:
                        cell_priority[cell] = max(cell_priority[cell], 4)
                    elif not should_be_occupied and cell in occupied:
                        cell_priority[cell] = max(cell_priority[cell], 5)
        if goal in occupied and occupied[goal] != cube_id:
            cell_priority[goal] = max(cell_priority[goal], 7)

    # Every geometric source for a critical cell is retained; this is not a
    # fixed helper shortlist. Occupants of critical empty cells are included
    # as possible vacate actions.
    helper_ids: set[int] = set()
    for cell in critical_cells:
        occupant = occupied.get(cell)
        if occupant is not None:
            helper_ids.add(occupant)
        helper_ids.update(_source_cubes_for_cell(
            positions, cell, displacements, position_index=occupied))
    helper_ids.intersection_update(parent.group_ids)

    ranked_helper_actions: list[tuple[int, int, int]] = []
    for helper_id in sorted(helper_ids):
        if not macro_budget_available():
            break
        source = _cell(positions[helper_id])
        legal_moves, _connectivity_skips, _pattern_skips = \
            _predicted_legal_moves_with_articulations(
                parent.state, helper_id, parent_articulations)
        if not legal_moves:
            continue
        selected_destinations = {
            alt.command: alt.destination
            for alt in pattern_alternatives(
                parent.state, helper_id, None, occupied, parent_pattern_cache)
            if alt.currently_selected
        }
        for move_id in legal_moves:
            destination = selected_destinations.get(int(move_id))
            if destination is not None and (source in critical_cells or destination in critical_cells):
                priority = max(cell_priority.get(source, 0),
                               cell_priority.get(destination, 0))
                ranked_helper_actions.append((-priority, helper_id, int(move_id)))
    helper_actions = [(helper_id, move_id) for _priority, helper_id, move_id
                      in sorted(ranked_helper_actions)]

    macros: list[tuple[State, State, tuple[Move, ...]]] = []
    seen_final_states: set[str] = set()
    helper_actions_tested = 0
    for helper_id, helper_move in helper_actions:
        if not macro_budget_available():
            break
        helper_branch = base.restore(parent.state)
        helper_actions_tested += 1
        if budget.apply(helper_branch, helper_id, helper_move) != 1:
            continue
        helper_state = base.snapshot(helper_branch)
        helper_occupied = _occupied_map(helper_state[0])
        helper_articulations = _topology_info(helper_state)[0]
        helper_pattern_cache: dict[tuple[int, Cell | None],
                                   list[PatternAlternative]] = {}
        for goal_cube in active_goals:
            if not macro_budget_available():
                break
            if helper_id == goal_cube:
                continue
            goal = goals[goal_cube]
            legal_moves, _connectivity_skips, _pattern_skips = \
                _predicted_legal_moves_with_articulations(
                    helper_state, goal_cube, helper_articulations)
            if not legal_moves:
                continue
            alternatives = pattern_alternatives(
                helper_state, goal_cube, goal, helper_occupied, helper_pattern_cache)
            for alt in alternatives:
                if (not alt.goal_progress or not alt.currently_selected
                        or alt.command not in legal_moves):
                    continue
                if (alt.command, alt.destination) in progress_legal_before[goal_cube]:
                    continue
                if prefix_command_count + 2 > command_limit:
                    break
                goal_branch = base.restore(helper_state)
                if budget.apply(goal_branch, goal_cube, alt.command) != 1:
                    continue
                chain_state = base.snapshot(goal_branch)
                if _cell(chain_state[0][goal_cube]) != alt.destination:
                    continue
                chain_moves: list[Move] = [
                    (helper_id, helper_move), (goal_cube, int(alt.command))]
                routed_ids: set[int] = set()
                def dependency_depth(cube_id: int, now_occupied: dict[Cell, int],
                                     trail: frozenset[int] = frozenset()) -> int:
                    """Return the number of target blockers downstream of a cube.

                    A cube whose target is empty has depth zero and should be
                    routed first. A cycle or a blocker outside this active
                    group receives a large depth and remains unresolved.
                    """
                    target = goals.get(cube_id)
                    blocker = now_occupied.get(target) if target is not None else None
                    if blocker is None or blocker == cube_id:
                        return 0
                    if blocker not in active_goal_set or blocker in trail:
                        return len(active_goals) + 1
                    return 1 + dependency_depth(
                        blocker, now_occupied, trail | {cube_id})

                active_goal_set = set(active_goals)
                # Route the free end of the target-occupancy dependency chain
                # first (e.g. 402, then 839, then 122). This avoids spending
                # route probes on a focus cube whose target is still occupied.
                for _route_round in range(len(active_goals)):
                    routed_one = False
                    current_occupied = _occupied_map(chain_state[0])
                    route_order = sorted(
                        active_goals,
                        key=lambda cube: (dependency_depth(cube, current_occupied), cube))
                    for route_cube in route_order:
                        if route_cube in routed_ids:
                            continue
                        route_goal = goals[route_cube]
                        goal_occupant = _occupied_map(chain_state[0]).get(route_goal)
                        if goal_occupant is not None and goal_occupant != route_cube:
                            continue
                        remaining_macro_budget = macro_budget_limit - budget.proposals
                        if remaining_macro_budget <= 0 or not budget.available():
                            break
                        route_path, route_state, _route_expanded = \
                            _route_one_cube_with_fixed_helpers(
                                chain_state, route_cube, route_goal, budget,
                                proposal_limit=min(64, remaining_macro_budget),
                                command_limit=(command_limit - prefix_command_count
                                               - len(chain_moves)),
                                node_limit=64)
                        if route_path is None:
                            continue
                        routed_ids.add(route_cube)
                        if route_path:
                            chain_moves.extend(route_path)
                            chain_state = route_state
                            routed_one = True
                            break
                    if not routed_one:
                        break
                final_state = chain_state
                final_hash = base.state_hash(final_state[0])
                if final_hash in seen_final_states:
                    continue
                seen_final_states.add(final_hash)
                macros.append((helper_state, final_state, tuple(chain_moves)))

    return macros, len(helper_actions), helper_actions_tested


def _and_or_precondition_cost(
    state: State,
    goal_actor_ids: Iterable[int],
    goals: dict[int, Cell],
    cube_types: np.ndarray,
    target_sets: list[set[Cell]],
    priority_ids: Iterable[int] = (),
    occupied_map: dict[Cell, int] | None = None,
    pattern_cache: dict[tuple[int, Cell | None],
                        list[PatternAlternative]] | None = None,
) -> tuple[float, dict[tuple[Cell, bool], float]]:
    """Measure unsatisfied AND requirements while retaining OR choices.

    For each goal actor, one pivot alternative is selected by minimum cost
    (OR). Its occupied/empty cells and every precedence-break clause are then
    counted together (AND). The returned cell intents guide legal helper
    moves; they are a search heuristic only, never a substitute for ESA.
    """
    occupied = occupied_map if occupied_map is not None else _occupied_map(state[0])
    priority_set = set(map(int, priority_ids))
    total_cost = 0.0
    intents: dict[tuple[Cell, bool], float] = defaultdict(float)
    for cube_id in sorted(set(map(int, goal_actor_ids))):
        goal = goals.get(cube_id)
        if goal is None:
            continue
        if _cell(state[0][cube_id]) in target_sets[int(cube_types[cube_id])]:
            continue
        alternatives = pattern_alternatives(
            state, cube_id, goal, occupied, pattern_cache)
        progress = [alt for alt in alternatives if alt.goal_progress]
        candidates = progress or alternatives
        if not candidates:
            total_cost += 100.0
            continue

        scored: list[tuple[float, PatternAlternative]] = []
        for alt in candidates:
            missing_occupied = [cell for cell in alt.occupied_cells
                                if cell not in occupied]
            blocked_empty = [cell for cell in alt.empty_cells
                             if cell in occupied]
            broken_clause_count = sum(
                not any((cell in occupied) == should_be_occupied
                        for cell, should_be_occupied in clause.literals)
                for clause in alt.precedence_breaks)
            cost = (len(missing_occupied) + len(blocked_empty)
                    + 1.5 * broken_clause_count)
            scored.append((float(cost), alt))
        scored.sort(key=lambda item: (item[0], item[1].command,
                                      item[1].pattern_id, item[1].destination))
        best_cost = scored[0][0]
        actor_weight = 4.0 if cube_id in priority_set else 1.0
        total_cost += actor_weight * best_cost
        # Keep more than one near-best alternative so the beam can preserve
        # different OR branches instead of committing to one pivot pattern.
        near_best = [item for item in scored if item[0] <= best_cost + 1.0][:3]
        weight = actor_weight / max(1, len(near_best))
        for _cost, alt in near_best:
            for cell in alt.occupied_cells:
                if cell not in occupied:
                    intents[(cell, True)] += weight
            for cell in alt.empty_cells:
                if cell in occupied:
                    intents[(cell, False)] += weight
            for clause in alt.precedence_breaks:
                if any((cell in occupied) == should_be_occupied
                       for cell, should_be_occupied in clause.literals):
                    continue
                for cell, should_be_occupied in clause.literals:
                    intents[(cell, should_be_occupied)] += 0.25 * weight

        blocker = occupied.get(goal)
        if blocker is not None and blocker != cube_id:
            # The target cell must eventually be vacated by its occupant.
            intents[(goal, False)] += actor_weight * (
                3.0 if int(cube_types[blocker]) != int(cube_types[cube_id]) else 1.0)
            total_cost += actor_weight * (
                2.0 if int(cube_types[blocker]) != int(cube_types[cube_id]) else 0.5)
    return total_cost, dict(intents)


def _legal_goal_progress_summary(
    state: State,
    goal_actor_ids: Iterable[int],
    goals: dict[int, Cell],
    cube_types: np.ndarray,
    target_sets: list[set[Cell]],
    occupied_map: dict[Cell, int] | None = None,
    pattern_cache: dict[tuple[int, Cell | None],
                        list[PatternAlternative]] | None = None,
    articulation_ids: set[int] | None = None,
) -> tuple[int, int]:
    """Count goal actors and goal-directed commands currently legal in ESA.

    This captures connectivity releases that a pivot-cell distance heuristic
    misses. It is a ranking signal only; each move that enters a path is still
    applied and checked through the official simulator.
    """
    occupied = occupied_map if occupied_map is not None else _occupied_map(state[0])
    articulations = (articulation_ids if articulation_ids is not None
                     else _topology_info(state)[0])
    unblocked_actors = 0
    legal_progress_moves = 0
    for cube_id in sorted(set(map(int, goal_actor_ids))):
        goal = goals.get(cube_id)
        if (goal is None or _cell(state[0][cube_id])
                in target_sets[int(cube_types[cube_id])]):
            continue
        legal, _cut_skips, _pivot_skips = \
            _predicted_legal_moves_with_articulations(state, cube_id, articulations)
        progress_commands = {
            int(alt.command) for alt in pattern_alternatives(
                state, cube_id, goal, occupied, pattern_cache)
            if alt.goal_progress and alt.currently_selected
        }
        available = len(progress_commands.intersection(map(int, legal)))
        legal_progress_moves += available
        unblocked_actors += int(available > 0)
    return unblocked_actors, legal_progress_moves


def _and_or_helper_actions(
    state: State,
    group_ids: Iterable[int],
    goal_actor_ids: Iterable[int],
    cube_types: np.ndarray,
    target_sets: list[set[Cell]],
    goals: dict[int, Cell],
    displacements: tuple[Cell, ...],
    bridge_cells: Iterable[Cell],
    rng: np.random.Generator,
    priority_ids: Iterable[int] = (),
    vacate_actor_ids: Iterable[int] = (),
    max_approach_distance: int = 3,
    occupied_map: dict[Cell, int] | None = None,
    pattern_cache: dict[tuple[int, Cell | None],
                        list[PatternAlternative]] | None = None,
    articulation_ids: set[int] | None = None,
    deadline: float | None = None,
    source_choice_ids: Iterable[int] = (),
) -> list[tuple[float, int, int]]:
    """Rank all legal group actions by their effect on current AND/OR needs.

    There is no fixed helper shortlist: every cube in the current dependency
    closure is considered. Moves that approach a source position for a
    missing support cell can be included even before they touch that cell.
    """
    occupied = occupied_map if occupied_map is not None else _occupied_map(state[0])
    local_pattern_cache = pattern_cache if pattern_cache is not None else {}
    local_articulations = (articulation_ids if articulation_ids is not None
                           else _topology_info(state)[0])
    def time_available() -> bool:
        return deadline is None or perf_counter() < deadline
    _cost, _near_best_intents = _and_or_precondition_cost(
        state, goal_actor_ids, goals, cube_types, target_sets, priority_ids,
        occupied, local_pattern_cache)
    priority_set = set(map(int, priority_ids))
    group = set(map(int, group_ids))
    # OR-source cubes remain available for this expansion without being
    # recursively merged into every node's dependency closure. Once a source
    # is actually moved, its child branch adds it to that branch's group.
    candidate_pool = group | set(map(int, source_choice_ids))
    bridge_set = {_cell(cell) for cell in bridge_cells}
    # Many pivot alternatives reuse the same missing support cell. Store each
    # geometric source only once so repeated patterns cannot inflate a helper
    # move's score and drown out an actual frozen-blocker release action.
    support_sources: dict[Cell, float] = {}
    actor_branches: dict[int, list[list[tuple[Cell, bool, float]]]] = defaultdict(list)
    target_blocker_branches: list[list[tuple[Cell, bool, float]]] = []
    obligation_cells: list[tuple[Cell, bool, float]] = []
    for cube_id in sorted(set(map(int, goal_actor_ids))):
        if not time_available():
            return []
        goal = goals.get(cube_id)
        if goal is None or _cell(state[0][cube_id]) in target_sets[int(cube_types[cube_id])]:
            continue
        alternatives = pattern_alternatives(
            state, cube_id, goal, occupied, local_pattern_cache)
        progress = [alt for alt in alternatives if alt.goal_progress]
        actor_alternatives = progress or alternatives
        if cube_id not in priority_set and actor_alternatives:
            scored_alternatives: list[tuple[float, PatternAlternative]] = []
            for alt in actor_alternatives:
                missing_count = sum(cell not in occupied for cell in alt.occupied_cells)
                blocked_count = sum(cell in occupied for cell in alt.empty_cells)
                broken_count = sum(
                    not any((cell in occupied) == desired
                            for cell, desired in clause.literals)
                    for clause in alt.precedence_breaks)
                scored_alternatives.append((
                    missing_count + blocked_count + 1.5 * broken_count, alt))
            scored_alternatives.sort(key=lambda item: (item[0], item[1].command,
                                                       item[1].pattern_id,
                                                       item[1].destination))
            minimum = scored_alternatives[0][0]
            actor_alternatives = [alt for cost, alt in scored_alternatives
                                  if cost <= minimum + 2.5][:3]
        for alt in actor_alternatives:
            actor_weight = 4.0 if cube_id in priority_set else 1.0
            branch: list[tuple[Cell, bool, float]] = []
            for cell in alt.occupied_cells:
                branch.append((cell, True, actor_weight))
                if cell not in occupied:
                    for displacement in displacements:
                        source_cell = tuple(
                            cell[i] - displacement[i] for i in range(3))
                        support_sources[source_cell] = max(
                            support_sources.get(source_cell, 0.0), actor_weight)
            for cell in alt.empty_cells:
                branch.append((cell, False, actor_weight))
            for clause in alt.precedence_breaks:
                if any((cell in occupied) == desired
                       for cell, desired in clause.literals):
                    continue
                # Each earlier pattern contributes an OR: changing any one
                # literal can break it, so preserve all literal choices.
                for cell, desired in clause.literals:
                    branch.append((cell, desired, 0.25 * actor_weight))
            deduplicated: dict[tuple[Cell, bool], float] = {}
            for cell, desired, weight in branch:
                key = (cell, desired)
                deduplicated[key] = max(deduplicated.get(key, 0.0), weight)
            actor_branches[cube_id].append([
                (cell, desired, weight)
                for (cell, desired), weight in deduplicated.items()])
            obligation_cells.extend(branch)
        blocker = occupied.get(goal)
        if blocker is not None and blocker != cube_id:
            weight = 12.0 if int(cube_types[blocker]) != int(cube_types[cube_id]) else 4.0
            target_blocker_branches.append([(goal, False, weight)])
            obligation_cells.append((goal, False, weight))

    # Explicitly treat a closure-marked vacate actor as a temporary relocation
    # subgoal when it occupies any live empty-cell requirement.
    false_cells = {cell for cell, desired, _weight in obligation_cells if not desired}
    for cube_id in set(map(int, vacate_actor_ids)):
        if not time_available():
            return []
        current_cell = _cell(state[0][cube_id])
        if current_cell in false_cells:
            target_blocker_branches.append([(current_cell, False, 8.0)])
            obligation_cells.append((current_cell, False, 8.0))

    # Give a direct, bounded reward to moving an actual occupant of a required
    # empty cell. This keeps a live pivot blocker visible even when many other
    # pattern alternatives mention distant support cells.
    direct_release_priority: dict[int, float] = {}
    for branches in actor_branches.values():
        for branch in branches:
            for cell, desired, weight in branch:
                blocker = occupied.get(cell) if not desired else None
                if blocker is not None and blocker in candidate_pool:
                    direct_release_priority[blocker] = max(
                        direct_release_priority.get(blocker, 0.0),
                        min(8.0, float(weight)))
    for branch in target_blocker_branches:
        for cell, desired, weight in branch:
            blocker = occupied.get(cell) if not desired else None
            if blocker is not None and blocker in candidate_pool:
                direct_release_priority[blocker] = max(
                    direct_release_priority.get(blocker, 0.0),
                    min(8.0, float(weight)))

    # Restrict expensive move-pattern inspection to actors tied to a live
    # requirement: direct sources, current occupants, nearby route sources,
    # goal actors, and their connectivity neighbors. This set is rebuilt from
    # the current state at every chain node; it is not a fixed helper list.
    relevant: set[int] = set(int(i) for i in goal_actor_ids)
    for cell, desired, _weight in obligation_cells:
        if not time_available():
            return []
        occupant = occupied.get(cell)
        if occupant is not None and occupant in candidate_pool:
            relevant.add(occupant)
        if desired:
            relevant.update(_source_cubes_for_cell(
                state[0], cell, displacements, position_index=occupied))
    if support_sources and candidate_pool:
        group_array = np.asarray(sorted(candidate_pool), dtype=np.int64)
        group_positions = np.asarray(state[0][group_array], dtype=np.int64)
        source_array = np.asarray(list(support_sources), dtype=np.int64)
        # Vectorize proximity over a bounded chunk to avoid a Python O(S*C)
        # loop when dependency closure spans most of a large scenario.
        for source_offset in range(0, len(source_array), 128):
            if not time_available():
                return []
            source_chunk = source_array[source_offset:source_offset + 128]
            distance_matrix = np.abs(
                source_chunk[:, None, :] - group_positions[None, :, :]).sum(axis=2)
            relevant.update(int(cube_id) for cube_id in group_array[
                np.any(distance_matrix <= max_approach_distance, axis=0)])
    for bridge_cell in bridge_set:
        if not time_available():
            return []
        occupant = occupied.get(bridge_cell)
        if occupant is not None and occupant in candidate_pool:
            relevant.add(occupant)
        relevant.update(_source_cubes_for_cell(
            state[0], bridge_cell, displacements, position_index=occupied))
    for actor_id in tuple(relevant):
        if not time_available():
            return []
        if 0 <= actor_id < len(state[2]):
            relevant.update(int(value) for value in state[2][actor_id]
                            if int(value) in candidate_pool)
    relevant.intersection_update(candidate_pool)
    if not relevant:
        relevant = candidate_pool

    legal_cache: dict[int, list[int]] = {}

    def legal_moves_for(cube_id: int) -> list[int]:
        if cube_id not in legal_cache:
            legal_cache[cube_id] = _predicted_legal_moves_with_articulations(
                state, cube_id, local_articulations)[0]
        return legal_cache[cube_id]

    # When an occupied empty-cell requirement is held by a frozen cube, its
    # legal neighbors are high-value connectivity/pivot helpers. If those are
    # also frozen, walk the live neighbor graph a few levels to find movable
    # boundary cubes that can release the chain.
    release_priority: dict[int, float] = {}
    frozen_blockers = {
        occupant for cell, desired, _weight in obligation_cells
        if not desired and (occupant := occupied.get(cell)) is not None
        and occupant in group and not legal_moves_for(occupant)
    }
    for blocker in frozen_blockers:
        if not time_available():
            return []
        visited_neighbors = {int(blocker)}
        level = {int(blocker)}
        for distance in range(1, 4):
            next_level: set[int] = set()
            for current in level:
                for raw_neighbor in state[2][current]:
                    neighbor = int(raw_neighbor)
                    if neighbor in visited_neighbors or neighbor not in group:
                        continue
                    visited_neighbors.add(neighbor)
                    if legal_moves_for(neighbor):
                        release_priority[neighbor] = max(
                            release_priority.get(neighbor, 0.0), 4.0 / distance)
                    else:
                        next_level.add(neighbor)
            level = next_level
            if not level:
                break
    relevant.update(release_priority)
    relevant.update(direct_release_priority)

    candidates: list[tuple[float, int, int]] = []
    for cube_id in sorted(relevant):
        if not time_available():
            break
        legal = legal_moves_for(cube_id)
        if not legal:
            continue
        source = _cell(state[0][cube_id])
        selected_destinations = {
            int(alt.command): alt.destination
            for alt in pattern_alternatives(
                state, cube_id, None, occupied, local_pattern_cache)
            if alt.currently_selected
        }
        old_target = goals.get(cube_id)
        old_target_distance = (sum(abs(source[i] - old_target[i]) for i in range(3))
                               if old_target is not None else 0)
        for move_id in legal:
            destination = selected_destinations.get(int(move_id))
            if destination is None:
                continue
            def branch_gain(branch: list[tuple[Cell, bool, float]]) -> float:
                gain = 0.0
                for cell, desired, weight in branch:
                    before = cell in occupied
                    after = (False if source == cell else
                             (True if destination == cell else before))
                    if before != desired and after == desired:
                        gain += weight
                    elif before == desired and after != desired:
                        gain -= weight
                return gain / max(1.0, len(branch) ** 0.5)

            # OR alternatives are scored independently: helping a costly
            # route is not canceled by hurting a different pivot alternative.
            score = sum(max(0.0, max((branch_gain(branch)
                                     for branch in branches), default=0.0))
                        for branches in actor_branches.values())
            score += sum(max(0.0, branch_gain(branch))
                         for branch in target_blocker_branches)
            if old_target is not None:
                new_target_distance = sum(abs(destination[i] - old_target[i])
                                         for i in range(3))
                # Focus conditions outweigh Manhattan movement. Helper goal
                # distance is only a small tie-breaker after cell clauses.
                goal_weight = 0.05 if cube_id in priority_set else 0.01
                score += goal_weight * (old_target_distance - new_target_distance)
            support_bonus = 0.0
            for support_source, weight in support_sources.items():
                old_distance = sum(abs(source[i] - support_source[i]) for i in range(3))
                new_distance = sum(abs(destination[i] - support_source[i]) for i in range(3))
                if new_distance < old_distance:
                    support_bonus = max(
                        support_bonus,
                        min(0.5, 0.1 * weight * (old_distance - new_distance)))
            score += support_bonus
            if source in bridge_set or destination in bridge_set:
                score += 0.1
            score += release_priority.get(cube_id, 0.0)
            score += direct_release_priority.get(cube_id, 0.0)
            # A small positive floor retains legal group rearrangements that
            # may set up a later condition even if this move is temporarily
            # neutral under the current cell obligations.
            score += 0.001
            candidates.append((score, cube_id, int(move_id)))
    # Seeded tie values retain reproducibility while exposing different
    # helper arrangements when several actions satisfy equal obligations.
    tie = {(cube_id, move_id): float(rng.random())
           for _score, cube_id, move_id in candidates}
    candidates.sort(key=lambda item: (item[0], tie[(item[1], item[2])]), reverse=True)
    return candidates


def _and_or_group_chain_macros(
    parent: GroupNode,
    core_ids: tuple[int, ...],
    cube_types: np.ndarray,
    target_sets: list[set[Cell]],
    goals: dict[int, Cell],
    displacements: tuple[Cell, ...],
    budget: ProposalBudget,
    command_limit: int,
    prefix_command_count: int,
    root_positions: np.ndarray,
    root_correct_ids: set[int],
    initial_closure_rounds: int,
    max_closure_rounds: int,
    initial_bridge_cells: Iterable[Cell],
    initial_vacate_actor_ids: Iterable[int],
    max_helper_depth: int,
    beam_width: int,
    max_proposals: int,
    rng: np.random.Generator,
    dynamic_typed_targets: bool = False,
    branch_source_alternatives: bool = False,
    initial_source_choice_ids: Iterable[int] = (),
) -> tuple[list[tuple[State, State, tuple[Move, ...], set[int], set[int]]],
           int, int, int]:
    """Explore legal multi-helper sequences against the dynamic AND/OR closure.

    Every intermediate helper state is returned as a resumable frontier
    candidate. A candidate goal move is appended only after an ESA-legal
    pattern alternative becomes selected in that state. Temporary placement
    losses are not filtered out.
    """
    proposal_start = budget.proposals
    proposal_cap = min(budget.limit, proposal_start + max_proposals)
    root_live_goals = _state_goals(parent.state[0], cube_types, target_sets,
                                   goals, dynamic_typed_targets)
    active_goals = tuple(sorted(cube_id for cube_id in parent.goal_actor_ids
                                if cube_id in root_live_goals))
    root_occupied = _occupied_map(parent.state[0])
    root_articulations = _topology_info(parent.state)[0]
    root_pattern_cache: dict[tuple[int, Cell | None],
                             list[PatternAlternative]] = {}
    original_progress: set[tuple[int, int]] = set()
    for cube_id in active_goals:
        legal, _c, _p = _predicted_legal_moves_with_articulations(
            parent.state, cube_id, root_articulations)
        original_progress.update(
            (cube_id, int(alt.command))
            for alt in pattern_alternatives(
                parent.state, cube_id, root_live_goals.get(cube_id), root_occupied,
                root_pattern_cache)
            if alt.goal_progress and alt.currently_selected and alt.command in legal)
    root_hash = parent.state_hash
    # tuple fields: simulator state, sequence from this parent, closure group,
    # first helper state, hashes along this path, closure rounds, and the
    # root-correct cubes displaced at any point on this path.
    frontier: list[tuple[State, tuple[Move, ...], set[int], State | None,
                         frozenset[str], int, set[int]]] = [
        (parent.state, tuple(), set(parent.group_ids), None,
         frozenset({root_hash}), parent.closure_rounds,
         set(parent.displaced_correct_ids))]
    returned: dict[tuple[str, tuple[int, ...]],
                   tuple[State, State, tuple[Move, ...], set[int], set[int]]] = {}
    candidate_actions = tested_actions = unique_chain_states = 0

    for depth in range(max_helper_depth):
        if (budget.proposals >= proposal_cap or not budget.available()
                or not frontier):
            break
        next_nodes: list[tuple[State, tuple[Move, ...], set[int], State,
                               frozenset[str], int, set[int]]] = []
        per_node_cap = max(1, (proposal_cap - budget.proposals)
                           // max(1, len(frontier) * (max_helper_depth - depth)))
        for state, path, group_ids, first_state, path_hashes, rounds, displaced_history in frontier:
            if (budget.proposals >= proposal_cap or not budget.available()
                    or len(path) + prefix_command_count >= command_limit):
                break
            # These diagnostics are immutable for the duration of this state
            # expansion. Share them between closure construction, goal checks,
            # and helper ranking instead of recomputing them in each layer.
            state_occupied = _occupied_map(state[0])
            state_articulations = _topology_info(state)[0]
            state_pattern_cache: dict[tuple[int, Cell | None],
                                      list[PatternAlternative]] = {}
            state_goals = _state_goals(state[0], cube_types, target_sets,
                                       goals, dynamic_typed_targets)
            restore_ids = _pending_restore_ids(
                state, root_correct_ids, root_positions, cube_types, target_sets)
            if not path:
                closure = {"connectivity_bridge_cells": list(initial_bridge_cells),
                           "source_choice_options": [
                               {"source_ids": list(map(int, initial_source_choice_ids))}]}
                vacate_actor_ids = set(map(int, initial_vacate_actor_ids))
            else:
                expanded_group, closure = build_dependency_closure(
                    state, core_ids, cube_types, target_sets, state_goals, displacements,
                    max_expansions=min(max_closure_rounds,
                                       max(initial_closure_rounds, rounds) + depth),
                    known_group_ids=group_ids, restore_ids=restore_ids,
                    persistent_goal_ids=parent.goal_actor_ids,
                    persistent_destinations=parent.required_destinations,
                    include_pattern_details=False, deadline=budget.deadline,
                    occupied_map=state_occupied,
                    pattern_cache=state_pattern_cache,
                    articulation_ids=state_articulations,
                    branch_source_alternatives=branch_source_alternatives)
                group_ids.update(expanded_group)
                rounds = max(rounds, int(closure.get("round_limit", rounds)))
                vacate_actor_ids = set(map(int, closure.get("vacate_actor_ids", [])))
                if closure.get("timed_out"):
                    if path:
                        group_key = tuple(sorted(group_ids))
                        returned.setdefault((base.state_hash(state[0]), group_key),
                            (first_state if first_state is not None else state,
                             state, path, set(group_ids), set(displaced_history)))
                    break

            state_goal_ids = set(parent.goal_actor_ids) | restore_ids
            if path:
                state_goal_ids.update(map(int, closure.get("goal_actor_ids", [])))
            state_active_goals = tuple(sorted(
                cube_id for cube_id in state_goal_ids if cube_id in state_goals))

            # Check whether the current group configuration has made a new
            # goal-progress alternative legal. The simulator confirms it.
            for cube_id in state_active_goals:
                if budget.proposals >= proposal_cap or not budget.available():
                    break
                legal, _cut_skips, _pivot_skips = \
                    _predicted_legal_moves_with_articulations(
                        state, cube_id, state_articulations)
                for alt in pattern_alternatives(
                        state, cube_id, state_goals.get(cube_id), state_occupied,
                        state_pattern_cache):
                    if (not alt.goal_progress or not alt.currently_selected
                            or alt.command not in legal
                            or (cube_id, int(alt.command)) in original_progress
                            or prefix_command_count + len(path) + 1 > command_limit):
                        continue
                    branch = base.restore(state)
                    tested_actions += 1
                    if budget.apply(branch, cube_id, int(alt.command)) != 1:
                        continue
                    final_state = base.snapshot(branch)
                    full_path = path + ((cube_id, int(alt.command)),)
                    if first_state is not None and full_path:
                        final_hash = base.state_hash(final_state[0])
                        final_displaced = set(displaced_history)
                        final_displaced.update(
                            root_id for root_id in root_correct_ids
                            if _cell(final_state[0][root_id])
                            != _cell(root_positions[root_id]))
                        group_key = tuple(sorted(group_ids))
                        returned.setdefault((final_hash, group_key),
                            (first_state, final_state, full_path, set(group_ids),
                             final_displaced))

            if budget.proposals >= proposal_cap or not budget.available():
                break
            action_rankings = _and_or_helper_actions(
                state, group_ids, state_active_goals, cube_types, target_sets,
                state_goals, displacements, closure["connectivity_bridge_cells"], rng,
                priority_ids=core_ids,
                vacate_actor_ids=vacate_actor_ids,
                max_approach_distance=max_helper_depth + 1,
                occupied_map=state_occupied,
                pattern_cache=state_pattern_cache,
                articulation_ids=state_articulations,
                deadline=budget.deadline,
                source_choice_ids={
                    int(source_id)
                    for option in closure.get("source_choice_options", [])
                    for source_id in option.get("source_ids", [])})
            candidate_actions += len(action_rankings)
            attempted_here = 0
            for _priority, cube_id, move_id in action_rankings:
                if (attempted_here >= per_node_cap or budget.proposals >= proposal_cap
                        or not budget.available()):
                    break
                if prefix_command_count + len(path) + 1 > command_limit:
                    break
                branch = base.restore(state)
                tested_actions += 1
                attempted_here += 1
                if budget.apply(branch, cube_id, move_id) != 1:
                    continue
                child_state = base.snapshot(branch)
                child_hash = base.state_hash(child_state[0])
                if child_hash in path_hashes:
                    continue
                next_path = path + ((cube_id, move_id),)
                child_first = first_state if first_state is not None else child_state
                child_hashes = path_hashes | {child_hash}
                unique_chain_states += 1
                child_group_ids = set(group_ids)
                child_group_ids.add(int(cube_id))
                child_displaced = set(displaced_history)
                child_displaced.update(
                    root_id for root_id in root_correct_ids
                    if _cell(child_state[0][root_id])
                    != _cell(root_positions[root_id]))
                if next_path:
                    group_key = tuple(sorted(child_group_ids))
                    returned.setdefault((child_hash, group_key),
                        (child_first, child_state, next_path, child_group_ids,
                         child_displaced))
                next_nodes.append((child_state, next_path, child_group_ids,
                                   child_first, child_hashes, rounds, child_displaced))

        if not next_nodes:
            break
        # Rank by exact typed placements and then by the live AND/OR precondition
        # cost, retaining state-hash diversity at each helper-chain depth.
        scored_nodes: list[tuple[tuple[int, int, int, float, int, int],
                                 tuple[State, tuple[Move, ...], set[int], State,
                                       frozenset[str], int, set[int]]]] = []
        seen_level: set[tuple[str, tuple[int, ...]]] = set()
        for item in next_nodes:
            state, path, group_ids, first_state, path_hashes, rounds, _displaced = item
            hash_value = base.state_hash(state[0])
            level_key = (hash_value, tuple(sorted(group_ids)))
            if level_key in seen_level:
                continue
            seen_level.add(level_key)
            node_occupied = _occupied_map(state[0])
            node_pattern_cache: dict[tuple[int, Cell | None],
                                     list[PatternAlternative]] = {}
            condition_cost, _intents = _and_or_precondition_cost(
                state, state_active_goals, state_goals, cube_types, target_sets, core_ids,
                node_occupied, node_pattern_cache)
            matches = _placed_count(state[0], cube_types, target_sets)
            group_placed = _group_placed(state[0], group_ids, cube_types, target_sets)
            accessible_actors, legal_progress = _legal_goal_progress_summary(
                state, state_active_goals, state_goals, cube_types, target_sets,
                node_occupied, node_pattern_cache,
                _topology_info(state)[0])
            scored_nodes.append(((matches, accessible_actors, legal_progress,
                                  -condition_cost, group_placed, -len(path)), item))

        # Preserve distinct search directions. One lane protects the best
        # placement count, while other lanes retain states that unlock focus
        # goals, lower AND/OR cost, or rearrange more of the active group.
        rankings = [
            sorted(scored_nodes, key=lambda pair: (
                pair[0][0], pair[0][1], pair[0][2], pair[0][3], pair[0][4],
                pair[0][5]), reverse=True),
            sorted(scored_nodes, key=lambda pair: (
                pair[0][1], pair[0][2], pair[0][0], pair[0][3], pair[0][4],
                pair[0][5]), reverse=True),
            sorted(scored_nodes, key=lambda pair: (
                pair[0][3], pair[0][1], pair[0][2], pair[0][0], pair[0][4],
                pair[0][5]), reverse=True),
            sorted(scored_nodes, key=lambda pair: (
                pair[0][4], pair[0][1], pair[0][2], pair[0][0], pair[0][3],
                pair[0][5]), reverse=True),
        ]
        diverse_frontier: list[tuple[State, tuple[Move, ...], set[int], State,
                                     frozenset[str], int, set[int]]] = []
        selected_hashes: set[tuple[str, tuple[int, ...]]] = set()
        selected_first_actions: set[Move] = set()
        for ranking in rankings:
            for _score, item in ranking:
                state, path, group_ids, _first, _path_hashes, _rounds, _displaced = item
                first_action = path[0] if path else None
                if first_action is None or first_action in selected_first_actions:
                    continue
                key = (base.state_hash(state[0]), tuple(sorted(group_ids)))
                if key in selected_hashes:
                    continue
                selected_hashes.add(key)
                selected_first_actions.add(first_action)
                diverse_frontier.append(item)
                break
        # When the candidate set has fewer distinct first actions than the
        # beam width, fill the remaining slots with other distinct states.
        if len(diverse_frontier) < beam_width:
            for ranking in rankings:
                for _score, item in ranking:
                    state, _path, group_ids, _first, _path_hashes, _rounds, _displaced = item
                    key = (base.state_hash(state[0]), tuple(sorted(group_ids)))
                    if key in selected_hashes:
                        continue
                    selected_hashes.add(key)
                    diverse_frontier.append(item)
                    if len(diverse_frontier) >= beam_width:
                        break
                if len(diverse_frontier) >= beam_width:
                    break
        frontier = diverse_frontier

    return list(returned.values()), candidate_actions, tested_actions, unique_chain_states


def _helper_signature(node: GroupNode, core_ids: tuple[int, ...]) -> str:
    core = set(core_ids)
    helper_ids = [cube_id for cube_id in node.group_ids if cube_id not in core]
    packed = np.ascontiguousarray(node.state[0][helper_ids], dtype=np.int64).tobytes()
    return hashlib.sha256(packed).hexdigest()


def _diverse_frontier(candidates: list[GroupNode], width: int,
                      core_ids: tuple[int, ...], rng: np.random.Generator) -> list[GroupNode]:
    """Select separate score, group-progress, cut-progress and helper signatures.

    Match count ranks candidates but never acts as a hard filter.  Temporary
    losses of any size remain eligible for archive slots if they change the
    active group or its precondition/connectivity profile.
    """
    unique: dict[tuple[str, tuple[int, ...], tuple[int, ...],
                         tuple[tuple[int, Cell], ...]], GroupNode] = {}
    for item in candidates:
        key = (item.state_hash, item.group_ids, item.goal_actor_ids,
               item.required_destinations)
        old = unique.get(key)
        if old is None or (len(item.relative_moves), item.matches) < (len(old.relative_moves), old.matches):
            unique[key] = item
    nodes = list(unique.values())
    if not nodes:
        return []
    random_key = {node.state_hash: float(rng.random()) for node in nodes}
    tracks = [
        sorted(nodes, key=lambda n: (n.matches, n.group_placed, n.group_targets_cleared,
                                     n.open_cuts, -n.pattern_options,
                                     -n.required_cell_distance, -n.heuristic_cost,
                                     -len(n.relative_moves)), reverse=True),
        sorted(nodes, key=lambda n: (n.group_placed, n.group_targets_cleared, n.open_cuts,
                                     -n.pattern_options, -n.required_cell_distance,
                                     -n.heuristic_cost, n.matches), reverse=True),
        sorted(nodes, key=lambda n: (n.open_cuts, n.group_targets_cleared, n.group_placed,
                                     -n.pattern_options, -n.required_cell_distance,
                                     n.matches), reverse=True),
        sorted(nodes, key=lambda n: (random_key[n.state_hash], -len(n.relative_moves)), reverse=True),
    ]
    selected: list[GroupNode] = []
    state_seen: set[tuple[str, tuple[int, ...], tuple[int, ...],
                           tuple[tuple[int, Cell], ...]]] = set()
    helper_seen: set[str] = set()
    branch_signatures_seen: set[tuple[Move, ...]] = set()
    # A macro can be structurally valuable while its placement score is flat.
    # Reserve one slot so it survives even when all ordinary one-step states
    # rank higher on the current score and cut metrics.
    macro_nodes = [node for node in nodes if len(node.relative_moves) > 1]
    if macro_nodes and width > 0:
        macro_nodes.sort(key=lambda n: (
            n.matches, n.group_placed, n.group_targets_cleared, n.open_cuts,
            -n.pattern_options, -n.required_cell_distance, -n.heuristic_cost,
            -len(n.relative_moves)), reverse=True)
        macro = macro_nodes[0]
        macro_key = (macro.state_hash, macro.group_ids, macro.goal_actor_ids,
                     macro.required_destinations)
        selected.append(macro)
        state_seen.add(macro_key)
        helper_seen.add(_helper_signature(macro, core_ids))
        if macro.relative_moves:
            branch_signatures_seen.add(tuple(macro.relative_moves[-2:]))
    per_track = max(1, (width - len(selected)) // len(tracks))
    for track_index, track in enumerate(tracks):
        count = 0
        for node in track:
            node_key = (node.state_hash, node.group_ids, node.goal_actor_ids,
                        node.required_destinations)
            if node_key in state_seen:
                continue
            branch_signature = tuple(node.relative_moves[-2:])
            if not branch_signature or branch_signature in branch_signatures_seen:
                continue
            sig = _helper_signature(node, core_ids)
            if track_index == 3 and sig in helper_seen:
                continue
            selected.append(node)
            state_seen.add(node_key)
            helper_seen.add(sig)
            branch_signatures_seen.add(branch_signature)
            count += 1
            if count >= per_track or len(selected) >= width:
                break
    if len(selected) < width:
        for node in sorted(nodes, key=lambda n: (n.matches, n.group_placed,
                                                 n.group_targets_cleared, n.open_cuts,
                                                 -n.pattern_options, -n.heuristic_cost), reverse=True):
            node_key = (node.state_hash, node.group_ids, node.goal_actor_ids,
                        node.required_destinations)
            if node_key in state_seen:
                continue
            selected.append(node)
            state_seen.add(node_key)
            if len(selected) >= width:
                break
    return selected[:width]


def _serialize_node(node: GroupNode, moveset_hash: str,
                    start_moves: list[Move]) -> dict[str, Any]:
    return {
        "state": base.serialize_state(node.state, moveset_hash),
        "relative_moves": [list(move) for move in node.relative_moves],
        "full_path_from_initial": [list(move) for move in start_moves + list(node.relative_moves)],
        "depth": len(node.relative_moves), "group_ids": list(node.group_ids),
        "goal_actor_ids": list(node.goal_actor_ids),
        "required_destinations": [[cube_id, list(cell)]
                                  for cube_id, cell in node.required_destinations],
        "displaced_correct_ids": list(node.displaced_correct_ids),
        "closure_rounds": node.closure_rounds,
        "matches": node.matches, "group_placed": node.group_placed,
        "group_targets_cleared": node.group_targets_cleared,
        "open_cuts": node.open_cuts, "pattern_options": node.pattern_options,
        "required_cell_distance": node.required_cell_distance,
        "heuristic_cost": node.heuristic_cost, "state_hash": node.state_hash,
    }


def _write_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    base.write_frontier_checkpoint(path, payload)


def _read_checkpoint(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("format") not in {
            "dependency-closure-group-v2", "dependency-closure-group-v3"}:
        raise ValueError(
            "Unsupported dependency-closure checkpoint format.")
    digest = payload.get("payload_sha256")
    if not isinstance(digest, str) or digest != base._checkpoint_digest(payload):
        raise ValueError("Dependency-closure checkpoint checksum is invalid.")
    return payload


def _compare_checkpoint_state(
    actual: State, saved: dict[str, Any], label: str,
) -> None:
    """Compare simulator states independent of neighbor-list ordering.

    ESA's incremental ``update_ensemble`` preserves insertion order in its
    typed neighbor lists, while ``reset`` rebuilds those lists in cube-ID
    order. The simulator's occupancy and connectivity checks depend on list
    membership, not ordering. Compare sorted rows but retain exact positions,
    row multiplicities, and moveset fingerprint.
    """
    if not np.array_equal(actual[0], np.asarray(saved["positions"], dtype=np.int64)):
        raise ValueError(f"Checkpoint {label}: cube positions do not match replay.")
    for field, rows in (("surroundings", actual[1]), ("neighbors", actual[2])):
        saved_rows = saved[field]
        if len(rows) != len(saved_rows):
            raise ValueError(f"Checkpoint {label}: {field} length does not match replay.")
        for cube_id, (actual_row, saved_row) in enumerate(zip(rows, saved_rows)):
            actual_values = np.sort(np.asarray(actual_row, dtype=np.int64))
            saved_values = np.sort(np.asarray(saved_row, dtype=np.int64))
            if not np.array_equal(actual_values, saved_values):
                raise ValueError(
                    f"Checkpoint {label}: cube {cube_id} {field} membership "
                    "does not match replay.")
    if saved.get("moveset_sha256") != base.moveset_fingerprint(actual[3]):
        raise ValueError(f"Checkpoint {label}: moveset fingerprint differs from replay.")


def _make_payload(*, problem: str, seed: int, start_path: Path, start_hash: str,
                  input_hashes: dict[str, str], moveset_hash: str,
                  start_moves: list[Move], root_state: State, core_ids: tuple[int, ...],
                  focus_ids: tuple[int, ...], root_group_ids: tuple[int, ...],
                  root_goal_actor_ids: tuple[int, ...],
                  root_required_destinations: tuple[tuple[int, Cell], ...],
                  goals: dict[int, Cell],
                  frontier: list[GroupNode], archive: list[GroupNode], visited: set[str],
                  rng: np.random.Generator, budget: ProposalBudget, depth: int,
                  best_moves: list[Move], best_positions: np.ndarray, best_matches: int,
                  temporary_displacements: set[int], restored_cubes: set[int],
                  target_dependencies_resolved: int, connectivity_dependencies_resolved: int,
                  args: argparse.Namespace, remaining_time_seconds: float,
                  proposal_limit: int) -> dict[str, Any]:
    return {
        # v3 changes OR-source membership: alternatives are lazy branch
        # candidates rather than permanent members of the root closure. A v2
        # frontier would therefore resume under different group semantics.
        "format": "dependency-closure-group-v3", "scenario": problem, "seed": seed,
        "source_result": str(start_path), "source_result_sha256": start_hash,
        "input_sha256": input_hashes, "moveset_sha256": moveset_hash,
        "official_command_limit": None,
        "start_moves": [list(move) for move in start_moves],
        "root_state": base.serialize_state(root_state, moveset_hash),
        "core_ids": list(core_ids), "focus_ids": list(focus_ids),
        "root_group_ids": list(root_group_ids),
        "root_goal_actor_ids": list(root_goal_actor_ids),
        "root_required_destinations": [[cube_id, list(cell)]
                                        for cube_id, cell in root_required_destinations],
        "root_goals": {str(k): list(v) for k, v in goals.items()},
        "frontier": [_serialize_node(node, moveset_hash, start_moves) for node in frontier],
        "archive": [_serialize_node(node, moveset_hash, start_moves) for node in archive],
        "visited_node_keys": sorted(visited),
        "visited_state_hashes": sorted({value.split("|", 1)[0] for value in visited}),
        "rng_state": rng.bit_generator.state,
        "depth": depth,
        "budget": {"proposals": budget.proposals, "accepted": budget.accepted,
                   "rejected": budget.rejected, "states_explored": budget.states_explored,
                   "distinct_helper_arrangements": sorted(budget.distinct_helper_arrangements or set()),
                   "remaining_proposals": max(0, proposal_limit - budget.proposals),
                   "remaining_time_seconds": max(0.0, remaining_time_seconds)},
        "best_verified": {"moves": [list(move) for move in best_moves],
                          "positions": np.asarray(best_positions, dtype=np.int64).tolist(),
                          "matches": best_matches},
        "temporary_displacements": sorted(temporary_displacements),
        "successfully_restored_cubes": sorted(restored_cubes),
        "target_dependencies_resolved": target_dependencies_resolved,
        "connectivity_dependencies_resolved": connectivity_dependencies_resolved,
        "parameters": {"max_proposals": args.max_proposals,
                       "time_limit_seconds": args.time_limit_seconds,
                       "beam_width": args.beam_width, "max_depth": args.max_depth,
                       "initial_closure_rounds": args.initial_closure_rounds,
                       "max_closure_rounds": args.max_closure_rounds,
                       "restore_root_correct_goals": bool(
                           args.restore_root_correct_goals),
                       "dynamic_typed_target_goals": bool(
                            args.dynamic_typed_target_goals),
                        "branch_source_alternatives": bool(
                            args.branch_source_alternatives)},
    }


def _validate_checkpoint(payload: dict[str, Any], initial: np.ndarray,
                         source_path: Path, source_hash: str,
                         input_hashes: dict[str, str], moveset_hash: str,
                         command_limit: int, cube_types: np.ndarray,
                         target_sets: list[set[Cell]], goals: dict[int, Cell],
                         start_moves: list[Move],
                         branch_source_alternatives: bool = False
                         ) -> tuple[list[GroupNode], list[GroupNode], set[str]]:
    if (payload.get("input_sha256") != input_hashes
            or payload.get("moveset_sha256") != moveset_hash
            or Path(payload.get("source_result", "")).resolve() != source_path
            or payload.get("source_result_sha256") != source_hash
            or payload.get("start_moves") != [list(move) for move in start_moves]):
        raise ValueError("Checkpoint source, ESA inputs, or moveset differs from this run.")
    if int(payload.get("official_command_limit", command_limit)) != command_limit:
        raise ValueError("Checkpoint command limit differs from ESA configuration.")
    if payload.get("root_goals") != {str(k): list(v) for k, v in goals.items()}:
        raise ValueError("Checkpoint dependency assignment differs from the validated warm start.")
    root_sim, _ = base.replay(initial, start_moves)
    root_state = base.snapshot(root_sim)
    _compare_checkpoint_state(root_state, payload["root_state"], "dependency-closure root")
    root_group, root_model = build_dependency_closure(
        root_state, payload["core_ids"], cube_types, target_sets, goals,
        _all_move_displacements(root_state[3]),
        max_expansions=int(payload["parameters"]["initial_closure_rounds"]),
        include_pattern_details=False,
        branch_source_alternatives=branch_source_alternatives)
    saved_root_group = set(map(int, payload.get("root_group_ids", [])))
    root_group_matches = set(root_group) == saved_root_group
    # v2 eagerly added every OR-source alternative to every group's membership.
    # That is an over-approximation, but it is still safe to resume: paths and
    # simulator states are independently replayed below, while the superset
    # merely exposes extra legal actions. Accept it only in the legacy format.
    if (payload.get("format") == "dependency-closure-group-v2"
            and branch_source_alternatives
            and set(root_group).issubset(saved_root_group)):
        root_group_matches = True
    if (not root_group_matches
            or root_model["goal_actor_ids"] != list(map(
                int, payload.get("root_goal_actor_ids", [])))
            or _destination_pairs(root_model["required_destinations"])
            != _destination_pairs(payload.get("root_required_destinations", []))):
        raise ValueError("Checkpoint root dependency closure differs from recomputation.")
    visited = set(str(value) for value in payload.get("visited_node_keys", []))
    root_key = _visit_key(base.state_hash(root_state[0]), payload.get("root_group_ids", []),
                          payload.get("root_goal_actor_ids", []),
                          payload.get("root_required_destinations", []))
    if not visited or root_key not in visited:
        raise ValueError("Checkpoint visited set is missing the root state and dependency group.")

    initial_closure_rounds = int(payload["parameters"]["initial_closure_rounds"])
    max_closure_rounds = int(payload["parameters"]["max_closure_rounds"])
    dynamic_typed_targets = bool(payload["parameters"].get(
        "dynamic_typed_target_goals", False))
    root_correct = {cube_id for cube_id in range(len(initial))
                    if _cell(root_state[0][cube_id])
                    in target_sets[int(cube_types[cube_id])]}
    displacements = _all_move_displacements(root_state[3])

    def restore_nodes(raw_nodes: list[dict[str, Any]], label: str) -> list[GroupNode]:
        result: list[GroupNode] = []
        for index, raw in enumerate(raw_nodes):
            relative = [(int(a), int(b)) for a, b in raw["relative_moves"]]
            full = [(int(a), int(b)) for a, b in raw["full_path_from_initial"]]
            if full != start_moves + relative or len(relative) != int(raw["depth"]):
                raise ValueError(f"Checkpoint {label} node {index} path/depth mismatch.")
            if len(full) > command_limit:
                raise ValueError(f"Checkpoint {label} node {index} exceeds ESA command limit.")
            # Validate the entire path by applying every relative action to a
            # fresh copy of the independently replayed warm-start state. The
            # payload checksum protects planner metadata; the ESA replay below
            # independently validates every move and every saved state array.
            group_ids = tuple(map(int, raw["group_ids"]))
            goal_actor_ids = tuple(map(int, raw.get("goal_actor_ids", [])))
            required_destinations = _destination_pairs(
                raw.get("required_destinations", []))
            valid_ids = set(range(len(initial)))
            core_ids = set(map(int, payload["core_ids"]))
            if (group_ids != tuple(sorted(set(group_ids)))
                    or not core_ids.issubset(group_ids)
                    or not set(goal_actor_ids).issubset(group_ids)
                    or not core_ids.issubset(goal_actor_ids)
                    or not set(group_ids).issubset(valid_ids)
                    or any(actor not in group_ids or len(cell) != 3
                           for actor, cell in required_destinations)):
                raise ValueError(f"Checkpoint {label} node {index} has invalid closure metadata.")
            closure_rounds = int(raw["closure_rounds"])
            if not initial_closure_rounds <= closure_rounds <= max_closure_rounds:
                raise ValueError(f"Checkpoint {label} node {index} closure depth is inconsistent.")

            simulator = base.restore(root_state)
            displaced: set[int] = set()
            state = root_state
            for relative_step, (cube_id, move_id) in enumerate(relative):
                status = int(simulator.apply_single_update_step(cube_id, move_id))
                if status != 1:
                    raise ValueError(
                        f"Checkpoint {label} node {index} contains an illegal move "
                        f"at relative step {relative_step}: {(cube_id, move_id)}.")
                state = base.snapshot(simulator)
                for moved_id in root_correct:
                    if _cell(state[0][moved_id]) != _cell(root_state[0][moved_id]):
                        displaced.add(moved_id)

            _compare_checkpoint_state(state, raw["state"], f"{label} node {index}")
            saved_displaced = set(map(int, raw.get("displaced_correct_ids", [])))
            if payload.get("format") == "dependency-closure-group-v2":
                # Older macro nodes recorded endpoint displacements only. The
                # replay above reconstructs the full history and the restored
                # GroupNode below stores that corrected value.
                if not saved_displaced.issubset(displaced):
                    raise ValueError(
                        f"Legacy checkpoint {label} node {index} lists a cube "
                        "as displaced even though replay does not.")
            elif displaced != saved_displaced:
                raise ValueError(
                    f"Checkpoint {label} node {index} displaced-cube history differs from replay.")
            state_hash = base.state_hash(state[0])
            matches = _placed_count(state[0], cube_types, target_sets)
            group_placed = _group_placed(state[0], group_ids, cube_types, target_sets)
            if (state_hash != raw["state_hash"] or matches != int(raw["matches"])
                    or group_placed != int(raw["group_placed"])):
                raise ValueError(f"Checkpoint {label} node {index} state metrics differ from replay.")
            root_occupants = _occupied_map(root_state[0])
            now_occupied = _occupied_map(state[0])
            node_goals = _state_goals(state[0], cube_types, target_sets,
                                      goals, dynamic_typed_targets)
            targets_cleared = 0
            for cube_id in core_ids:
                target = node_goals.get(cube_id)
                if target is None:
                    continue
                original = root_occupants.get(target)
                if (original is not None
                        and int(cube_types[original]) != int(cube_types[cube_id])):
                    current = now_occupied.get(target)
                    if current is None or int(cube_types[current]) == int(cube_types[cube_id]):
                        targets_cleared += 1
            minimum_by_cell: dict[Cell, int] = {}
            for actor, destination in required_destinations:
                distance = int(np.abs(state[0][actor]
                                      - np.asarray(destination, dtype=np.int64)).sum())
                minimum_by_cell[destination] = min(
                    minimum_by_cell.get(destination, distance), distance)
            required_distance = sum(minimum_by_cell.values())
            heuristic_cost = (_goal_distance(state[0], goal_actor_ids, node_goals)
                              + required_distance)
            if (targets_cleared != int(raw["group_targets_cleared"])
                    or required_distance != int(raw["required_cell_distance"])
                    or heuristic_cost != int(raw["heuristic_cost"])):
                raise ValueError(f"Checkpoint {label} node {index} closure scores differ from replay.")
            node = GroupNode(
                state=state, relative_moves=tuple(relative), group_ids=group_ids,
                goal_actor_ids=goal_actor_ids,
                required_destinations=required_destinations,
                displaced_correct_ids=tuple(sorted(displaced)),
                closure_rounds=closure_rounds, matches=matches,
                group_placed=group_placed, group_targets_cleared=targets_cleared,
                open_cuts=int(raw["open_cuts"]),
                pattern_options=int(raw["pattern_options"]),
                required_cell_distance=required_distance,
                heuristic_cost=heuristic_cost, state_hash=state_hash)
            if _visit_key(node.state_hash, node.group_ids, node.goal_actor_ids,
                          node.required_destinations) not in visited:
                raise ValueError(f"Checkpoint {label} node {index} is absent from visited hashes.")
            result.append(node)
        return result

    frontier = restore_nodes(payload.get("frontier", []), "frontier")
    archive = restore_nodes(payload.get("archive", []), "archive")
    if not frontier:
        raise ValueError("Checkpoint has no resumable frontier.")
    return frontier, archive, visited


def _result_payload(problem: str, seed: int, command_limit: int,
                    source_path: Path, source_matches: int,
                    args: argparse.Namespace, best_moves: list[Move],
                    best_positions: np.ndarray, best_matches: int, fitness: float,
                    replay_status: str, complete: bool,
                    search: dict[str, Any], group_info: dict[str, Any],
                    all_positions: np.ndarray) -> dict[str, Any]:
    return {
        "algorithm": "dependency-closure AND/OR group search",
        "scenario": problem, "seed": seed, "cube_count": int(len(all_positions)),
        "official_command_limit": command_limit,
        "source_result": str(source_path), "source_correct_cubes": source_matches,
        "parameters": {"max_proposals": args.max_proposals,
                       "time_limit_seconds": args.time_limit_seconds,
                       "beam_width": args.beam_width, "max_depth": args.max_depth,
                       "initial_closure_rounds": args.initial_closure_rounds,
                       "max_closure_rounds": args.max_closure_rounds,
                       "restore_root_correct_goals": bool(
                           args.restore_root_correct_goals),
                       "dynamic_typed_target_goals": bool(
                            args.dynamic_typed_target_goals),
                        "branch_source_alternatives": bool(
                            args.branch_source_alternatives)},
        "dependency_group": group_info,
        "search": search,
        "best_verified_official_result": {
            "correct_cubes": best_matches, "incorrect_cubes": len(all_positions) - best_matches,
            "match_percent": 100.0 * best_matches / len(all_positions),
            "all_positions_and_types_match_target": bool(complete),
            "commands": len(best_moves), "fitness": float(fitness),
            "chromosome": base.make_chromosome(best_moves).tolist(),
            "final_positions": np.asarray(best_positions, dtype=np.int64).tolist(),
            "replay_status": replay_status,
        },
        "complete": bool(complete),
    }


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
    type_count = int(max(cube_types.max(), target_types.max())) + 1
    target_sets = base.make_target_sets(targets, target_types, type_count)
    input_hashes = base.scenario_input_hashes(data_dir, ESA_DIR)
    root_sim = ProgrammableCubes(initial.copy())
    moveset_hash = base.moveset_fingerprint(root_sim.moveset)
    displacements = _all_move_displacements(root_sim.moveset)

    source_path = args.start_result.expanduser()
    if not source_path.is_absolute():
        source_path = project_cwd / source_path
    source_path = source_path.resolve()
    source_json = json.loads(source_path.read_text(encoding="utf-8"))
    if str(source_json.get("scenario", "")).lower() != args.problem.lower():
        raise ValueError("Start result belongs to another scenario.")
    source_best = source_json.get("best_verified_official_result", source_json.get("best", source_json))
    start_moves = base.parse_chromosome(source_best["chromosome"], command_limit)
    if args.trust_verified_start_state:
        if source_best.get("replay_status") != "PASS":
            raise ValueError("Fast warm start requires a source result marked replay PASS.")
        if int(source_best.get("commands", len(start_moves))) != len(start_moves):
            raise ValueError("Warm-start command count differs from its saved chromosome.")
        saved_positions = np.asarray(source_best["final_positions"], dtype=np.int64)
        if saved_positions.shape != initial.shape or len({tuple(row) for row in saved_positions}) != len(initial):
            raise ValueError("Verified warm-start positions have an invalid shape or duplicate cells.")
        source_matches = _placed_count(saved_positions, cube_types, target_sets)
        if source_matches != int(source_best.get("correct_cubes", -1)):
            raise ValueError("Verified warm-start positions disagree with saved exact-placement count.")
        source_fitness = float(source_best["fitness"])
        if not np.isfinite(source_fitness):
            raise ValueError("Verified warm-start fitness is not finite.")
        # Simulator state is a deterministic function of the already replay-
        # verified positions and the immutable ESA moveset. This avoids replaying
        # thousands of trusted prefix moves for every bounded search segment.
        start_sim = ProgrammableCubes(saved_positions.copy())
    else:
        start_sim, _ = base.replay(initial, start_moves)
        if not np.array_equal(start_sim.cube_position,
                              np.asarray(source_best["final_positions"], dtype=np.int64)):
            raise ValueError("Warm start does not independently replay to its saved positions.")
        source_matches = _placed_count(start_sim.cube_position, cube_types, target_sets)
        source_fitness = float(udp.fitness(base.make_chromosome(start_moves))[0])
        if not np.array_equal(udp.final_cube_positions, start_sim.cube_position):
            raise ValueError("Official UDP differs from warm-start replay.")
    source_hash = base.hash_file(source_path)

    core_ids = tuple(dict.fromkeys([int(args.focus_cube)] + list(map(int, args.dependency_cubes))))
    if any(cube_id < 0 or cube_id >= len(initial) for cube_id in core_ids):
        raise ValueError("Focus or dependency cube ID lies outside this scenario.")
    root_state = base.snapshot(start_sim)
    root_goals = _get_goals(root_state[0], cube_types, target_sets,
                            args.restore_root_correct_goals)
    missing_goals = [cube_id for cube_id in core_ids
                     if _cell(root_state[0][cube_id]) not in target_sets[int(cube_types[cube_id])]
                     and cube_id not in root_goals]
    if missing_goals:
        raise ValueError(f"Core cubes have no same-type target assignment: {missing_goals}")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output_root = args.output_root if args.output_root.is_absolute() else project_cwd / args.output_root
    out_dir = output_root / f"dependency_closure_{args.problem}_seed_{args.seed}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_dir = out_dir / "checkpoints"
    checkpoint_dir.mkdir()

    rng = np.random.default_rng(args.seed)
    root_correct_ids = {i for i in range(len(initial))
                        if _cell(root_state[0][i]) in target_sets[int(cube_types[i])]}
    search_deadline = run_started + args.time_limit_seconds
    initial_group, group_info = build_dependency_closure(
        root_state, core_ids, cube_types, target_sets, root_goals, displacements,
        max_expansions=args.initial_closure_rounds, deadline=search_deadline,
        include_pattern_details=False,
        branch_source_alternatives=args.branch_source_alternatives)
    initial_node = _node(root_state, tuple(), initial_group,
                         group_info["goal_actor_ids"], group_info["required_destinations"],
                         set(), int(group_info["round_limit"]), core_ids,
                         root_state[0], root_correct_ids, cube_types, target_sets, root_goals)
    frontier = [initial_node]
    archive: list[GroupNode] = []
    visited = {_visit_key(initial_node.state_hash, initial_node.group_ids,
                          initial_node.goal_actor_ids,
                          initial_node.required_destinations)}
    budget = ProposalBudget(args.max_proposals, search_deadline,
                            distinct_helper_arrangements=set())
    best_moves = list(start_moves)
    best_positions = root_state[0].copy()
    # The source result is already marked replay PASS (or was replayed above).
    # Keep that verified simulator instance and replace it only when a new best
    # is independently replayed from Initial.
    best_replay_sim = start_sim
    best_verification_method = ("verified_source_result" if args.trust_verified_start_state
                                else "independent_start_replay")
    best_matches = source_matches
    best_fitness = source_fitness
    fitness_calls = 0 if args.trust_verified_start_state else 1
    depth = 0
    attempts: list[dict[str, Any]] = []
    temporary_displacements: set[int] = set()
    successfully_restored: set[int] = set()
    target_resolved, connectivity_resolved = _resolved_dependency_counts(
        root_state, group_info, root_goals)

    if args.resume_checkpoint is not None:
        checkpoint_path = args.resume_checkpoint.expanduser()
        if not checkpoint_path.is_absolute():
            checkpoint_path = project_cwd / checkpoint_path
        saved = _read_checkpoint(checkpoint_path.resolve())
        saved_parameters = saved.get("parameters", {})
        saved_initial_rounds = int(saved_parameters.get("initial_closure_rounds", -1))
        saved_max_rounds = int(saved_parameters.get("max_closure_rounds", -1))
        if bool(saved_parameters.get("restore_root_correct_goals", False)) \
                != bool(args.restore_root_correct_goals):
            raise ValueError("Resume root-correct restoration-goal mode differs from checkpoint.")
        if bool(saved_parameters.get("dynamic_typed_target_goals", False)) \
                != bool(args.dynamic_typed_target_goals):
            raise ValueError("Resume dynamic typed-target mode differs from checkpoint.")
        if bool(saved_parameters.get("branch_source_alternatives", False)) \
                != bool(args.branch_source_alternatives):
            raise ValueError("Resume source-alternative mode differs from checkpoint.")
        if saved_initial_rounds != args.initial_closure_rounds:
            raise ValueError("Resume initial closure rounds differ from the saved checkpoint.")
        if args.max_closure_rounds < saved_max_rounds:
            raise ValueError("Resume cannot lower the saved maximum closure rounds.")
        frontier, archive, visited = _validate_checkpoint(
            saved, initial, source_path, source_hash, input_hashes, moveset_hash,
            command_limit, cube_types, target_sets, root_goals, start_moves,
            args.branch_source_alternatives)
        rng.bit_generator.state = saved["rng_state"]
        depth = int(saved["depth"])
        budget.proposals = int(saved["budget"]["proposals"])
        budget.limit = budget.proposals + args.max_proposals
        budget.accepted = int(saved["budget"]["accepted"])
        budget.rejected = int(saved["budget"]["rejected"])
        budget.states_explored = int(saved["budget"]["states_explored"])
        budget.distinct_helper_arrangements = set(saved["budget"].get(
            "distinct_helper_arrangements", []))
        temp_best = saved["best_verified"]
        best_moves = [(int(a), int(b)) for a, b in temp_best["moves"]]
        replayed_best, _ = base.replay(initial, best_moves)
        best_positions = replayed_best.cube_position.copy()
        best_replay_sim = replayed_best
        best_verification_method = "validated_resumed_best_replay"
        if (not np.array_equal(best_positions, np.asarray(temp_best["positions"], dtype=np.int64))
                or _placed_count(best_positions, cube_types, target_sets) != int(temp_best["matches"])):
            raise ValueError("Saved best chromosome differs from independent replay.")
        best_matches = int(temp_best["matches"])
        best_fitness = float(udp.fitness(base.make_chromosome(best_moves))[0]); fitness_calls += 1
        if not np.array_equal(udp.final_cube_positions, best_positions):
            raise ValueError("Official UDP differs from the resumed best replay.")
        temporary_displacements = set(map(int, saved.get("temporary_displacements", [])))
        successfully_restored = set(map(int, saved.get("successfully_restored_cubes", [])))
        target_resolved, connectivity_resolved = _resolved_dependency_counts(
            base.snapshot(replayed_best), group_info, root_goals)
        print(f"{args.problem}: validated resume depth={depth}, frontier={len(frontier)}, "
              f"archive={len(archive)}, visited={len(visited)}", flush=True)

    proposal_budget_start = budget.proposals
    accepted_start = budget.accepted
    rejected_start = budget.rejected
    expanded_at_start = budget.states_explored
    started = perf_counter()
    stop_reason = "depth_or_budget_exhausted"
    checkpoint_paths: list[str] = []
    checkpoint_index = 0
    last_checkpoint_marker: tuple[Any, ...] | None = None
    last_checkpoint_path: Path | None = None

    def save_checkpoint(reason: str) -> Path:
        nonlocal checkpoint_index, last_checkpoint_marker, last_checkpoint_path
        marker = (
            depth, budget.proposals, best_matches, len(visited),
            tuple((node.state_hash, node.group_ids, node.goal_actor_ids,
                   node.required_destinations) for node in frontier),
            tuple((node.state_hash, node.group_ids, node.goal_actor_ids,
                   node.required_destinations) for node in archive),
            repr(rng.bit_generator.state),
        )
        if marker == last_checkpoint_marker and last_checkpoint_path is not None:
            return last_checkpoint_path
        checkpoint_index += 1
        payload = _make_payload(
            problem=args.problem, seed=args.seed, start_path=source_path,
            start_hash=source_hash, input_hashes=input_hashes,
            moveset_hash=moveset_hash, start_moves=start_moves,
            root_state=root_state, core_ids=core_ids, focus_ids=core_ids,
            root_group_ids=initial_node.group_ids,
            root_goal_actor_ids=initial_node.goal_actor_ids,
            root_required_destinations=initial_node.required_destinations,
            goals=root_goals, frontier=frontier, archive=archive,
            visited=visited, rng=rng, budget=budget, depth=depth,
            best_moves=best_moves, best_positions=best_positions,
            best_matches=best_matches, temporary_displacements=temporary_displacements,
            restored_cubes=successfully_restored,
            target_dependencies_resolved=target_resolved,
            connectivity_dependencies_resolved=connectivity_resolved, args=args,
            remaining_time_seconds=budget.deadline - perf_counter(),
            proposal_limit=budget.limit)
        payload["official_command_limit"] = command_limit
        payload["checkpoint_reason"] = reason
        path = checkpoint_dir / f"frontier_{checkpoint_index:05d}_depth_{depth:04d}_p{budget.proposals:08d}.json.gz"
        _write_checkpoint(path, payload)
        checkpoint_paths.append(str(path))
        last_checkpoint_marker = marker
        last_checkpoint_path = path
        print(f"{args.problem}: saved dependency-group checkpoint depth={depth} "
              f"frontier={len(frontier)} archive={len(archive)} proposals={budget.proposals} "
              f"path={path}", flush=True)
        return path

    save_checkpoint("root_initialized")
    while budget.available() and depth < args.max_depth and frontier:
        children: list[GroupNode] = []
        parent_count = len(frontier)
        for parent_index, parent in enumerate(frontier):
            if not budget.available():
                break
            # Dependency closure is monotonic along a path: once a helper has
            # become relevant, keep it available while later moves change the
            # local preconditions. This prevents temporary states from silently
            # dropping a helper that may need to be restored later.
            parent_displaced = set(parent.displaced_correct_ids)
            parent_goals = _state_goals(parent.state[0], cube_types, target_sets,
                                        root_goals,
                                        args.dynamic_typed_target_goals)
            parent_restore_ids = _pending_restore_ids(
                parent.state, root_correct_ids, root_state[0],
                cube_types, target_sets)
            parent_group, parent_model = build_dependency_closure(
                parent.state, core_ids, cube_types, target_sets, parent_goals,
                displacements,
                max_expansions=min(args.max_closure_rounds,
                                   args.initial_closure_rounds + depth),
                known_group_ids=parent.group_ids,
                restore_ids=parent_restore_ids,
                persistent_goal_ids=parent.goal_actor_ids,
                persistent_destinations=parent.required_destinations,
                include_pattern_details=False, deadline=budget.deadline,
                branch_source_alternatives=args.branch_source_alternatives)
            if (parent_group != set(parent.group_ids)
                    or tuple(parent_model["goal_actor_ids"]) != parent.goal_actor_ids
                    or _destination_pairs(parent_model["required_destinations"])
                    != parent.required_destinations
                    or int(parent_model["round_limit"]) != parent.closure_rounds):
                parent = _node(parent.state, parent.relative_moves, parent_group,
                               parent_model["goal_actor_ids"],
                               parent_model["required_destinations"],
                               parent_displaced, int(parent_model["round_limit"]), core_ids,
                               root_state[0], root_correct_ids, cube_types,
                               target_sets, parent_goals)
            if parent_model.get("timed_out") or not budget.available():
                # Keep the same physical node with its latest expanded closure
                # so a checkpoint/resume continues from dependency progress,
                # even when the deadline lands inside closure construction.
                children.append(parent)
                visited.add(_visit_key(parent.state_hash, parent.group_ids,
                                       parent.goal_actor_ids,
                                       parent.required_destinations))
            group_ids = sorted(parent_group)
            group_signature = _helper_signature(parent, core_ids)
            if budget.distinct_helper_arrangements is not None:
                budget.distinct_helper_arrangements.add(group_signature)
            child_counts = Counter()
            state_group_expanded = 0
            macro_proposal_start = budget.proposals
            (macro_candidates, macro_helper_action_candidates,
             macro_helper_actions_tested) = _precondition_unlock_macros(
                parent, core_ids, cube_types, target_sets, parent_goals, displacements,
                parent_model["connectivity_bridge_cells"], budget, command_limit,
                len(start_moves) + len(parent.relative_moves),
                max_macro_proposals=max(1, args.max_macro_proposals_per_parent // 4))
            remaining_parent_macro_budget = max(
                0, args.max_macro_proposals_per_parent
                - (budget.proposals - macro_proposal_start))
            # Leave a bounded reserve for ranked fallback actions; do not let
            # one macro generator consume the whole per-parent budget.
            remaining_macro_proposals = (
                max(1, remaining_parent_macro_budget * 2 // 3)
                if remaining_parent_macro_budget else 0)
            (group_macro_candidates, group_macro_candidate_actions,
             group_macro_actions_tested, group_macro_states_created) = (
                _and_or_group_chain_macros(
                    parent, core_ids, cube_types, target_sets, parent_goals,
                    displacements, budget, command_limit,
                    len(start_moves) + len(parent.relative_moves),
                    root_state[0], root_correct_ids,
                    args.initial_closure_rounds, args.max_closure_rounds,
                    parent_model["connectivity_bridge_cells"],
                    parent_model["vacate_actor_ids"],
                    args.max_group_macro_depth, args.group_macro_beam_width,
                    remaining_macro_proposals, rng,
                     args.dynamic_typed_target_goals,
                      args.branch_source_alternatives,
                      initial_source_choice_ids={
                          int(source_id)
                          for option in parent_model.get("source_choice_options", [])
                          for source_id in option.get("source_ids", [])}))
            all_macro_candidates = [
                (helper_state, macro_state, macro_moves, set(parent_group), None)
                for helper_state, macro_state, macro_moves in macro_candidates]
            all_macro_candidates.extend(group_macro_candidates)
            macro_sequences_added = 0
            for (helper_state, macro_state, macro_moves, candidate_group,
                 candidate_displaced_history) in all_macro_candidates:
                if stop_reason == "complete_target_found":
                    break
                relative = parent.relative_moves + macro_moves
                moved = set(parent.displaced_correct_ids)
                if candidate_displaced_history is not None:
                    moved.update(candidate_displaced_history)
                else:
                    for cube_id in root_correct_ids:
                        if (_cell(helper_state[0][cube_id]) != _cell(root_state[0][cube_id])
                                or _cell(macro_state[0][cube_id]) != _cell(root_state[0][cube_id])):
                            moved.add(cube_id)
                macro_goals = _state_goals(
                    macro_state[0], cube_types, target_sets, root_goals,
                    args.dynamic_typed_target_goals)
                node = _node(macro_state, relative, set(candidate_group),
                             parent.goal_actor_ids, parent.required_destinations,
                             moved, parent.closure_rounds, core_ids,
                             root_state[0], root_correct_ids, cube_types,
                             target_sets, macro_goals)
                key = _visit_key(node.state_hash, node.group_ids, node.goal_actor_ids,
                                 node.required_destinations)
                if key in visited:
                    continue
                visited.add(key)
                for cube_id in moved:
                    if (_cell(macro_state[0][cube_id])
                            in target_sets[int(cube_types[cube_id])]):
                        successfully_restored.add(cube_id)
                temporary_displacements.update(moved)
                children.append(node)
                state_group_expanded += 1
                macro_sequences_added += 1
                budget.distinct_helper_arrangements.add(_helper_signature(node, core_ids))
                group_complete, _group_placed_count, unrestored_group_helpers = (
                    _group_macro_completed(
                        macro_state[0], core_ids, moved, cube_types, target_sets,
                        source_matches))
                if node.matches > best_matches and group_complete:
                    full_moves = start_moves + list(node.relative_moves)
                    replayed, _ = base.replay(initial, full_moves)
                    if not np.array_equal(replayed.cube_position, macro_state[0]):
                        raise RuntimeError("Precondition macro differs from independent replay.")
                    fit = float(udp.fitness(base.make_chromosome(full_moves))[0])
                    fitness_calls += 1
                    if not np.array_equal(udp.final_cube_positions, replayed.cube_position):
                        raise RuntimeError("Official UDP differs from precondition macro replay.")
                    best_moves = full_moves
                    best_positions = replayed.cube_position.copy()
                    best_replay_sim = replayed
                    best_verification_method = "independent_candidate_replay_and_udp_fitness"
                    best_matches = node.matches
                    best_fitness = fit
                    target_resolved, connectivity_resolved = _resolved_dependency_counts(
                        base.snapshot(replayed), group_info, root_goals)
                    attempts.append({"kind": "verified_precondition_macro_improvement",
                                     "matches": node.matches,
                                     "focus_ids": list(core_ids),
                                     "macro_moves": [list(move) for move in macro_moves],
                                     "group_size": len(node.group_ids), "fitness": fit,
                                     "group_complete": True,
                                     "net_gain_from_start": node.matches - source_matches,
                                     "restored_displaced_helpers": sorted(moved),
                                     "unrestored_displaced_helpers": []})
                    result = _result_payload(
                        args.problem, args.seed, command_limit, source_path,
                        source_matches, args, best_moves, best_positions,
                        best_matches, best_fitness, "PASS", False,
                        {"attempts": list(attempts), "proposals": budget.proposals,
                         "accepted_proposals": budget.accepted,
                         "rejected_proposals": budget.rejected,
                         "states_explored": budget.states_explored},
                        group_info, best_positions)
                    result["best_verified_official_result"][
                        "all_positions_and_types_match_target"] = base.complete_match(
                            best_positions, cube_types, targets, target_types)
                    result["complete"] = result["best_verified_official_result"][
                        "all_positions_and_types_match_target"]
                    result_path = out_dir / (
                        f"{args.problem.lower()}_{best_matches}_verified_{len(attempts):03d}.json")
                    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
                    print(f"{args.problem}: replay-verified precondition macro "
                          f"{best_matches}/{len(initial)}; group={len(node.group_ids)} "
                          f"proposals={budget.proposals}", flush=True)
                elif node.matches > best_matches:
                    attempts.append({"kind": "incomplete_group_macro_candidate",
                                     "matches": node.matches,
                                     "focus_ids": list(core_ids),
                                     "macro_moves": [list(move) for move in macro_moves],
                                     "group_size": len(node.group_ids),
                                     "focus_all_typed_targets": all(
                                         _cell(macro_state[0][cube_id])
                                         in target_sets[int(cube_types[cube_id])]
                                         for cube_id in core_ids),
                                     "unrestored_displaced_helpers":
                                         unrestored_group_helpers,
                                     "net_gain_from_start": node.matches - source_matches})
                if base.complete_match(macro_state[0], cube_types, targets, target_types):
                    stop_reason = "complete_target_found"
                    break

            # The old fallback tried every legal move of every possible source
            # cube in the closure. That made local groups nearly global and
            # duplicated macro transitions. Keep OR alternatives separate and
            # spend this reserve only on ranked actions tied to live conditions.
            fallback_budget = max(
                0, args.max_macro_proposals_per_parent
                - (budget.proposals - macro_proposal_start))
            parent_articulations = _topology_info(parent.state)[0]
            fallback_goal_ids = set(parent_model["goal_actor_ids"]) | parent_restore_ids
            fallback_actions = _and_or_helper_actions(
                parent.state, parent_group, fallback_goal_ids,
                cube_types, target_sets, parent_goals, displacements,
                parent_model["connectivity_bridge_cells"], rng,
                priority_ids=core_ids,
                vacate_actor_ids=parent_model["vacate_actor_ids"],
                max_approach_distance=args.max_group_macro_depth + 1,
                occupied_map=_occupied_map(parent.state[0]),
                pattern_cache={}, articulation_ids=parent_articulations,
                deadline=budget.deadline,
                source_choice_ids={
                    int(source_id)
                    for option in parent_model.get("source_choice_options", [])
                    for source_id in option.get("source_ids", [])})
            already_generated_first_actions = {
                (int(macro_moves[0][0]), int(macro_moves[0][1]))
                for _helper_state, _macro_state, macro_moves, _candidate_group, _displaced
                in all_macro_candidates if macro_moves}
            fallback_tested = 0
            for fallback_index in range(len(fallback_actions)):
                if fallback_tested >= fallback_budget or not budget.available():
                    break
                _score, actor, move_id = fallback_actions[fallback_index]
                if (int(actor), int(move_id)) in already_generated_first_actions:
                    continue
                legal_moves = (int(move_id),)
                for move_id in legal_moves:
                    if not budget.available():
                        break
                    if len(start_moves) + len(parent.relative_moves) + 1 > command_limit:
                        continue
                    fallback_tested += 1
                    branch = base.restore(parent.state)
                    status = budget.apply(branch, actor, move_id)
                    if status != 1:
                        continue
                    child_counts["legal_moves"] += 1
                    state = base.snapshot(branch)
                    state_hash = base.state_hash(state[0])
                    relative = parent.relative_moves + ((int(actor), int(move_id)),)
                    moved = set(parent.displaced_correct_ids)
                    for cube_id in root_correct_ids:
                        if _cell(state[0][cube_id]) != _cell(root_state[0][cube_id]):
                            moved.add(cube_id)
                    state_goals = _state_goals(state[0], cube_types, target_sets,
                                               root_goals,
                                               args.dynamic_typed_target_goals)
                    child_group_ids = set(parent_group)
                    child_group_ids.add(int(actor))
                    node = _node(state, relative, child_group_ids,
                                 parent.goal_actor_ids, parent.required_destinations,
                                 moved, parent.closure_rounds, core_ids,
                                 root_state[0], root_correct_ids, cube_types,
                                 target_sets, state_goals)
                    key = _visit_key(state_hash, node.group_ids, node.goal_actor_ids,
                                     node.required_destinations)
                    if key in visited:
                        continue
                    visited.add(key)
                    for cube_id in moved:
                        if _cell(state[0][cube_id]) in target_sets[int(cube_types[cube_id])]:
                            successfully_restored.add(cube_id)
                    temporary_displacements.update(moved)
                    children.append(node)
                    state_group_expanded += 1
                    budget.distinct_helper_arrangements.add(_helper_signature(node, core_ids))
                    # A true score increase is replayed and officially evaluated
                    # immediately. It is saved, but the active beam/archive is
                    # retained and continues searching from all alternatives.
                    group_complete, _group_placed_count, unrestored_group_helpers = (
                        _group_macro_completed(
                            state[0], core_ids, moved, cube_types, target_sets,
                            source_matches))
                    if node.matches > best_matches and group_complete:
                        full_moves = start_moves + list(node.relative_moves)
                        replayed, _ = base.replay(initial, full_moves)
                        if not np.array_equal(replayed.cube_position, state[0]):
                            raise RuntimeError("New group candidate differs from independent replay.")
                        fit = float(udp.fitness(base.make_chromosome(full_moves))[0]); fitness_calls += 1
                        if not np.array_equal(udp.final_cube_positions, replayed.cube_position):
                            raise RuntimeError("Official UDP differs from group candidate replay.")
                        best_moves = full_moves
                        best_positions = replayed.cube_position.copy()
                        best_replay_sim = replayed
                        best_verification_method = "independent_candidate_replay_and_udp_fitness"
                        best_matches = node.matches
                        best_fitness = fit
                        target_resolved, connectivity_resolved = _resolved_dependency_counts(
                            base.snapshot(replayed), group_info, root_goals)
                        event = {"kind": "verified_group_match_improvement",
                                 "matches": node.matches, "focus_ids": list(core_ids),
                                 "group_size": len(node.group_ids),
                                 "relative_moves": [list(move) for move in node.relative_moves],
                                 "fitness": fit, "group_complete": True,
                                 "net_gain_from_start": node.matches - source_matches,
                                 "unrestored_displaced_helpers": []}
                        attempts.append(event)
                        result = _result_payload(
                            args.problem, args.seed, command_limit, source_path,
                            source_matches, args, best_moves, best_positions,
                            best_matches, best_fitness, "PASS", False,
                            {"attempts": list(attempts), "proposals": budget.proposals,
                             "accepted_proposals": budget.accepted,
                             "rejected_proposals": budget.rejected,
                             "states_explored": budget.states_explored},
                            group_info, best_positions)
                        result["best_verified_official_result"]["all_positions_and_types_match_target"] = \
                            base.complete_match(best_positions, cube_types, targets, target_types)
                        result["complete"] = result["best_verified_official_result"][
                            "all_positions_and_types_match_target"]
                        result_path = out_dir / f"{args.problem.lower()}_{best_matches}_verified_{len(attempts):03d}.json"
                        result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
                        print(f"{args.problem}: replay-verified group improvement "
                              f"{best_matches}/{len(initial)}; group={len(node.group_ids)} "
                              f"proposals={budget.proposals}", flush=True)
                    elif node.matches > best_matches:
                        attempts.append({"kind": "incomplete_group_candidate",
                                         "matches": node.matches,
                                         "focus_ids": list(core_ids),
                                         "relative_moves": [list(move) for move in node.relative_moves],
                                         "group_size": len(node.group_ids),
                                         "focus_all_typed_targets": all(
                                             _cell(state[0][cube_id])
                                             in target_sets[int(cube_types[cube_id])]
                                             for cube_id in core_ids),
                                         "unrestored_displaced_helpers":
                                             unrestored_group_helpers,
                                         "net_gain_from_start": node.matches - source_matches})
                    if base.complete_match(state[0], cube_types, targets, target_types):
                        stop_reason = "complete_target_found"
                        break
                if stop_reason == "complete_target_found":
                    break
            attempts.append({"kind": "parent_expanded", "depth": depth,
                             "parent_hash": parent.state_hash,
                             "group_size": len(parent_group),
                             "group_ids": sorted(parent_group),
                             "dependency_edges": parent_model["target_dependency_edges"],
                             "support_cells": parent_model["support_cells"],
                             "bridge_cells": parent_model["connectivity_bridge_cells"],
                             "closure_timed_out": bool(parent_model.get("timed_out")),
                             "macro_helper_action_candidates": macro_helper_action_candidates,
                             "macro_helper_actions_tested": macro_helper_actions_tested,
                             "and_or_group_macro_candidate_actions": group_macro_candidate_actions,
                             "and_or_group_macro_actions_tested": group_macro_actions_tested,
                             "and_or_group_macro_states_created": group_macro_states_created,
                             "macro_sequences_added": macro_sequences_added,
                             "legal_actions_generated": int(child_counts["legal_moves"]),
                             "distinct_child_states": state_group_expanded,
                             "best_matches": best_matches})
            if stop_reason == "complete_target_found":
                break
            if budget.proposals >= budget.limit or perf_counter() >= budget.deadline:
                break
        if stop_reason == "complete_target_found":
            break
        if not children:
            stop_reason = "frontier_exhausted"
            break
        depth += 1
        # Preserve prior live frontier entries as well as new children in the
        # archive; this archive is not reset when a verified global best rises.
        archive.extend(frontier)
        archive = _diverse_frontier(archive, max(args.beam_width * 2, args.beam_width),
                                    core_ids, rng)
        frontier = _diverse_frontier(children + archive, args.beam_width, core_ids, rng)
        print(f"{args.problem}: dependency closure depth={depth} frontier={len(frontier)} "
              f"archive={len(archive)} group_max={max((len(n.group_ids) for n in frontier), default=0)} "
              f"states={budget.states_explored} best={best_matches}/{len(initial)} "
              f"proposals={budget.proposals}", flush=True)
        if depth % args.checkpoint_every_depth == 0:
            save_checkpoint("depth_complete")
        if budget.proposals >= budget.limit or perf_counter() >= budget.deadline:
            stop_reason = "proposal_or_time_limit"
            break

    # Every saved best has already passed an independent replay from Initial
    # and official fitness evaluation when it became best. If no improvement
    # occurred, the source JSON carries the same replay PASS. Re-running the
    # complete chromosome here would duplicate thousands of simulator commands.
    final_sim = best_replay_sim
    if not np.array_equal(final_sim.cube_position, best_positions):
        raise RuntimeError("Verified best simulator state differs from saved positions.")
    final_fit = best_fitness
    complete = base.complete_match(final_sim.cube_position, cube_types, targets, target_types)
    target_resolved, connectivity_resolved = _resolved_dependency_counts(
        base.snapshot(final_sim), group_info, root_goals)
    restored_anywhere = sorted(successfully_restored)
    best_segment = best_moves[len(start_moves):]
    best_moved_ids = {int(cube_id) for cube_id, _move_id in best_segment}
    best_path_temporary = sorted(
        cube_id for cube_id in root_correct_ids & best_moved_ids
        if _cell(final_sim.cube_position[cube_id])
        not in target_sets[int(cube_types[cube_id])])
    best_path_restored = sorted(
        cube_id for cube_id in root_correct_ids & best_moved_ids
        if _cell(final_sim.cube_position[cube_id])
        in target_sets[int(cube_types[cube_id])])
    target_dependency_total = len({tuple(map(int, edge))
                                   for edge in group_info.get("target_dependency_edges", [])})
    connectivity_dependency_total = len({int(edge[0])
                                         for edge in group_info.get(
                                             "connectivity_dependency_edges", [])})
    successfully_restored = set(best_path_restored)
    # Write the terminal frontier before the result JSON so its path is
    # included in the result's checkpoint list.
    save_checkpoint("final_state")
    final_search = {
        "stop_reason": stop_reason, "proposals": budget.proposals,
        "segment_proposals": budget.proposals - proposal_budget_start,
        "accepted_proposals": budget.accepted, "rejected_proposals": budget.rejected,
        "segment_accepted": budget.accepted - accepted_start,
        "segment_rejected": budget.rejected - rejected_start,
        "states_explored": budget.states_explored,
        "distinct_states_visited": len(visited),
        "legal_state_transitions": budget.states_explored,
        "segment_states_explored": budget.states_explored - expanded_at_start,
        "distinct_helper_arrangements": len(budget.distinct_helper_arrangements or set()),
        "temporary_displacements": sorted(temporary_displacements),
        "successfully_restored_cubes": sorted(successfully_restored),
        "search_temporary_displacements": sorted(temporary_displacements),
        "best_path_temporary_displacements": best_path_temporary,
        "restored_anywhere_during_search": restored_anywhere,
        "target_dependencies_resolved": target_resolved,
        "target_dependencies_total": target_dependency_total,
        "connectivity_dependencies_resolved": connectivity_resolved,
        "connectivity_dependency_actors_total": connectivity_dependency_total,
        "fitness_calls": fitness_calls,
        "elapsed_seconds": perf_counter() - run_started,
        "attempts": attempts,
        "checkpoint_paths": checkpoint_paths,
        "frontier_size": len(frontier), "archive_size": len(archive),
        "visited_states": len(visited),
    }
    final_result = _result_payload(
        args.problem, args.seed, command_limit, source_path, source_matches,
        args, best_moves, final_sim.cube_position, best_matches, final_fit,
        "PASS", complete, final_search, group_info, final_sim.cube_position)
    final_result["best_verified_official_result"]["verification_method"] = \
        best_verification_method
    final_path = out_dir / f"{args.problem.lower()}_{best_matches}_final.json"
    final_path.write_text(json.dumps(final_result, indent=2), encoding="utf-8")
    print(f"{args.problem}: final {best_matches}/{len(initial)}; "
          f"commands={len(best_moves)}/{command_limit}; proposals={budget.proposals}; "
          f"states={budget.states_explored}; fitness={final_fit:.12f}; "
          f"replay=PASS; complete={complete}; result={final_path}", flush=True)
    return final_path, checkpoint_dir


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result, checkpoint_dir = run(args)
    print(f"Saved result: {result}\nCheckpoints: {checkpoint_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
