"""Incremental, target-precondition-directed search for ESA cube moves.

Unlike the earlier broad helper expansion, each successor here is generated
from an unsatisfied ESA pivot literal, a connectivity bridge cell, or an
immediately legal target-progress move. A best-first frontier is advanced one
transition at a time, so useful deeper nodes are explored before a wide layer
has been exhausted. Frontier checkpoints keep full states, complete relative
paths, action cursors, visited hashes, and RNG state; every loaded node is
replayed and compared before it is trusted.
"""
from __future__ import annotations

import argparse
import gzip
import heapq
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

import articulation_bridge_planner as bridge  # noqa: E402
import dependency_closure_group_planner as dep  # noqa: E402
import incremental_goal_macro_planner as macros  # noqa: E402
import multi_cut_beam_planner as multi_cut  # noqa: E402
import occupied_target_chain_planner as base  # noqa: E402
from programmable_cubes_UDP import programmable_cubes_UDP  # noqa: E402

Cell = tuple[int, int, int]
Move = tuple[int, int]
State = tuple[np.ndarray, tuple[np.ndarray, ...], tuple[np.ndarray, ...], Any]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--problem", choices=("JWST", "Enterprise"), required=True)
    p.add_argument("--start-result", type=Path, required=True)
    p.add_argument("--focus-cube", type=int, default=None)
    p.add_argument("--focus-target", type=int, nargs=3, default=None,
                   help="override the assigned typed target for one explicit focus-cube subproblem")
    p.add_argument("--resume-checkpoint", type=Path, default=None)
    p.add_argument("--seed", type=int, default=52123)
    p.add_argument("--time-limit-seconds", type=float, default=45.0)
    p.add_argument("--max-expansions", type=int, default=300)
    p.add_argument("--max-proposals", type=int, default=1200)
    p.add_argument("--max-expansions-per-focus", type=int, default=18)
    p.add_argument("--max-proposals-per-focus", type=int, default=150)
    p.add_argument("--max-depth", type=int, default=14)
    p.add_argument("--dependency-depth", type=int, default=3)
    p.add_argument("--max-candidates-per-node", type=int, default=16)
    p.add_argument("--max-dependency-requests", type=int, default=120)
    p.add_argument("--max-frontier", type=int, default=3000)
    p.add_argument("--checkpoint-every", type=int, default=20)
    p.add_argument("--restore-depth", type=int, default=2)
    p.add_argument("--output-root", type=Path,
                   default=ROOT / "results" / "incremental_anytime_goal_search")
    a = p.parse_args(argv)
    if min(a.max_expansions, a.max_proposals, a.max_expansions_per_focus,
           a.max_proposals_per_focus, a.max_depth, a.max_frontier,
           a.max_candidates_per_node, a.max_dependency_requests,
           a.checkpoint_every) < 1 or min(a.dependency_depth, a.restore_depth) < 0:
        p.error("expansion, proposal, depth and checkpoint limits are invalid")
    if a.time_limit_seconds <= 0:
        p.error("time limit must be positive")
    if a.focus_target is not None and a.focus_cube is None:
        p.error("--focus-target requires --focus-cube")
    return a


def _cell(value: Any) -> Cell:
    return tuple(map(int, value))  # type: ignore[return-value]


def _distance(a: Cell, b: Cell) -> int:
    return sum(abs(a[i] - b[i]) for i in range(3))


def _state_with_move(state: State, action: Move) -> tuple[State | None, int]:
    """Run one proposed transition through the official simulator."""
    sim = base.restore(state)
    status = int(sim.apply_single_update_step(int(action[0]), int(action[1])))
    if status != 1:
        return None, status
    return base.snapshot(sim), status


def _bridge_requests(state: State, actor: int,
                     displacements: tuple[Cell, ...]) -> list[tuple[str, int, Cell]]:
    components, _gap, _near, cells = multi_cut.articulation_bridge_info(state, actor)
    if components <= 1:
        return []
    occupied = dep._occupied_map(state[0])
    reqs: list[tuple[str, int, Cell]] = []
    for cell in cells:
        if cell in occupied:
            continue
        for source in dep._source_cubes_for_cell(
                state[0], cell, displacements, exclude={actor}, position_index=occupied):
            reqs.append(("fill", int(source), cell))
    return reqs


def _pattern_requests(state: State, actor: int, alt: Any,
                      displacements: tuple[Cell, ...]) -> list[tuple[str, int, Cell]]:
    """Return one-step obligations for this pattern, preserving AND/OR logic."""
    occupied = dep._occupied_map(state[0])
    reqs: list[tuple[str, int, Cell]] = []
    # All occupied pivot cells and all empty pivot cells are AND conditions.
    for cell in alt.occupied_cells:
        if cell not in occupied:
            reqs.extend(("fill", int(source), cell) for source in
                        dep._source_cubes_for_cell(
                            state[0], cell, displacements, exclude={actor},
                            position_index=occupied))
    for cell in alt.empty_cells:
        blocker = occupied.get(cell)
        if blocker is not None and blocker != actor:
            reqs.append(("vacate", int(blocker), cell))
    # Each unsatisfied earlier-pattern clause is an OR: each literal is kept
    # as a separate possible action branch.
    for clause in alt.precedence_breaks:
        if any((cell in occupied) == desired for cell, desired in clause.literals):
            continue
        for cell, desired in clause.literals:
            if desired and cell not in occupied:
                reqs.extend(("fill", int(source), cell) for source in
                            dep._source_cubes_for_cell(
                                state[0], cell, displacements, exclude={actor},
                                position_index=occupied))
            elif not desired:
                blocker = occupied.get(cell)
                if blocker is not None and blocker != actor:
                    reqs.append(("vacate", int(blocker), cell))
    return reqs


def _direct_pattern_move(state: State, actor: int, goal: Cell | None,
                         alt: Any, allow_nonprogress: bool = False) -> bool:
    if not alt.currently_selected:
        return False
    if goal is not None and not alt.goal_progress and not allow_nonprogress:
        return False
    if goal is None and alt.destination == _cell(state[0][actor]):
        return False
    articulation = dep._topology_info(state)[0]
    return not (len(state[2][actor]) > 1 and actor in articulation)


def _verified_target_macro_starters(state: State, focus: int, goal: Cell,
                                   displacements: tuple[Cell, ...],
                                   stats: dict[str, int],
                                   max_starters: int,
                                   cube_types: np.ndarray | None = None,
                                   targets_by_type: list[set[Cell]] | None = None
                                   ) -> list[Move]:
    """Find short helper prefixes that the official simulator proves complete a goal.

    This is deliberately a narrow, tactical search: it considers moves that
    fill an actually missing pivot support or vacate an actually occupied
    pivot/precedence cell, then checks the focus move in the resulting states.
    The focus move must strictly reduce its remaining distance to the assigned
    target; it need not land at the final target in one step. The returned move
    is only the first move of a verified one- or two-helper macro. Search still
    commits moves one at a time and rechecks the next state.
    """
    occupied = dep._occupied_map(state[0])
    start_distance = _distance(_cell(state[0][focus]), goal)
    alternatives = [alt for alt in dep.pattern_alternatives(state, focus, goal,
                    occupied, {}) if alt.goal_progress]
    found: dict[Move, tuple[int, int]] = {}
    baseline_matches = (dep._placed_count(state[0], cube_types, targets_by_type)
                        if cube_types is not None and targets_by_type is not None else 0)
    # A small cap keeps the tactical probe cheap on the large Enterprise graph.
    checks_left = 120
    for alt in alternatives:
        required_fill = set(alt.missing_supports)
        required_vacate = {cell for cell in alt.empty_cells
                           if cell in occupied and occupied[cell] != focus}
        possible_fill = set(required_fill)
        possible_vacate = set(required_vacate)
        for clause in alt.precedence_breaks:
            if any((cell in occupied) == desired for cell, desired in clause.literals):
                continue
            for cell, should_be_occupied in clause.literals:
                if should_be_occupied and cell not in occupied:
                    possible_fill.add(cell)
                elif (not should_be_occupied and cell in occupied
                      and occupied[cell] != focus):
                    possible_vacate.add(cell)

        helper_ids: set[int] = set()
        for cell in possible_fill:
            helper_ids.update(dep._source_cubes_for_cell(
                state[0], cell, displacements, exclude={focus},
                position_index=occupied))
        helper_ids.update(occupied[cell] for cell in possible_vacate
                          if cell in occupied and occupied[cell] != focus)

        # Save only simulator-accepted helper moves that actually change one
        # of the relevant occupancy literals. This avoids spending the pair
        # search on merely nearby cubes.
        helper_children: dict[Move, State] = {}
        for actor in sorted(helper_ids):
            legal_moves, _connectivity_skips, _geometry_skips = \
                base.predicted_legal_moves(state, actor)
            for move_id in legal_moves:
                if checks_left <= 0:
                    break
                action = (int(actor), int(move_id))
                child, _status = _state_with_move(state, action)
                checks_left -= 1
                stats["macro_move_checks"] = stats.get("macro_move_checks", 0) + 1
                if child is None:
                    continue
                after_occupied = dep._occupied_map(child[0])
                filled = any(cell not in occupied and cell in after_occupied
                             for cell in possible_fill)
                vacated = any(cell in occupied and cell not in after_occupied
                              for cell in possible_vacate)
                if filled or vacated:
                    helper_children[action] = child
            if checks_left <= 0:
                break

        # First try a single helper. Then combine two different legal helper
        # moves in both orders; each second transition is tested on the state
        # produced by the first, so stale legality is never reused.
        successful: list[tuple[tuple[Move, ...], State]] = []
        for first, first_state in sorted(helper_children.items()):
            if checks_left <= 0:
                break
            after_one, _status = _state_with_move(first_state, (focus, alt.command))
            checks_left -= 1
            stats["macro_move_checks"] = stats.get("macro_move_checks", 0) + 1
            if (after_one is not None
                    and _distance(_cell(after_one[0][focus]), goal) < start_distance):
                successful.append(((first,), after_one))
                continue

            for second_actor in sorted(helper_ids):
                second_legal, _connectivity_skips, _geometry_skips = \
                    base.predicted_legal_moves(first_state, second_actor)
                for second_move in second_legal:
                    second = (int(second_actor), int(second_move))
                    if second == first or second_actor == first[0] or checks_left <= 0:
                        continue
                    after_two, _status = _state_with_move(first_state, second)
                    checks_left -= 1
                    stats["macro_move_checks"] = stats.get("macro_move_checks", 0) + 1
                    if after_two is None:
                        continue
                    before_occupied = dep._occupied_map(first_state[0])
                    after_occupied = dep._occupied_map(after_two[0])
                    filled = any(cell not in before_occupied and cell in after_occupied
                                 for cell in possible_fill)
                    vacated = any(cell in before_occupied and cell not in after_occupied
                                  for cell in possible_vacate)
                    if not (filled or vacated):
                        continue
                    final, _status = _state_with_move(after_two, (focus, alt.command))
                    checks_left -= 1
                    stats["macro_move_checks"] = stats.get("macro_move_checks", 0) + 1
                    if (final is not None
                            and _distance(_cell(final[0][focus]), goal) < start_distance):
                        successful.append(((first, second), final))
                        break
                if checks_left <= 0 or any(row[0][0] == first for row in successful):
                    break
        for sequence, final_state in successful:
            first = sequence[0]
            final_matches = (dep._placed_count(final_state[0], cube_types, targets_by_type)
                             if cube_types is not None and targets_by_type is not None
                             else baseline_matches)
            rank = (int(final_matches - baseline_matches), len(sequence))
            if (first not in found or rank[0] > found[first][0]
                    or (rank[0] == found[first][0] and rank[1] < found[first][1])):
                found[first] = rank
            stats["macro_hits"] = stats.get("macro_hits", 0) + 1
            if len(found) >= max_starters:
                break
        if len(found) >= max_starters or checks_left <= 0:
            break
    # Choose macros by their actual typed-placement change first, then length.
    # This tends to use already-misplaced helpers before disrupting correct ones.
    return sorted(found, key=lambda action: (-found[action][0], found[action][1], action))


def _actions_for_focus(state: State, focus: int, goal: Cell,
                       displacements: tuple[Cell, ...], dependency_depth: int,
                       deadline: float, stats: dict[str, int],
                       max_candidates: int, max_requests: int,
                       cube_types: np.ndarray | None = None,
                       targets_by_type: list[set[Cell]] | None = None
                       ) -> list[tuple[int, int]]:
    """Recursively expand pivot/connectivity preconditions into relevant moves."""
    action_depth: dict[Move, float] = {}
    request_seen: set[tuple[str, int, Cell, int]] = set()
    per_state_patterns: dict[tuple[int, Cell | None], list[Any]] = {}
    request_work = 0

    def solve_request(mode: str, actor: int, destination: Cell,
                      depth: int) -> None:
        nonlocal request_work
        if perf_counter() >= deadline or depth > dependency_depth:
            return
        request_work += 1
        if request_work > max_requests:
            return
        actor = int(actor)
        current = _cell(state[0][actor])
        if mode == "fill" and current == destination:
            return
        if mode == "vacate" and current != destination:
            return
        key = (mode, actor, destination, depth)
        if key in request_seen:
            return
        request_seen.add(key)
        route_goal = destination if mode == "fill" else None
        alternatives = dep.pattern_alternatives(
            state, actor, route_goal, dep._occupied_map(state[0]), per_state_patterns)
        wanted = [alt for alt in alternatives if
                  (alt.goal_progress if mode == "fill" else
                   alt.destination != current)]
        wanted.sort(key=lambda alt: (
            not alt.currently_selected,
            _distance(alt.destination, destination) if mode == "fill" else 0,
            alt.command, alt.pattern_id))
        direct_found: list[Move] = []
        for alt in wanted:
            if perf_counter() >= deadline or request_work > max_requests:
                return
            if _direct_pattern_move(state, actor, route_goal, alt):
                move = (actor, int(alt.command))
                # Goal-directed moves are preferred over support setup moves.
                delta = (_distance(alt.destination, destination)
                         - _distance(current, destination)) if mode == "fill" else 0
                action_depth[move] = min(float(depth) + min(0, delta),
                                         action_depth.get(move, 10**6))
                direct_found.append(move)
                continue
        # If the requested actor can move now, spend this branch on that move;
        # do not recursively enumerate unrelated ways to prepare the same
        # actor's other patterns.
        if direct_found:
            return
        # A support cube can require a legal sideways move before it can enter
        # its requested pivot cell. Manhattan-monotone routing used to discard
        # such moves completely. Keep a few currently selected, simulator-
        # legal non-progress pivots as setup actions; search state hashing and
        # the depth/budget limits prevent cycling.
        if mode == "fill":
            current_distance = _distance(current, destination)
            setup_alts = [alt for alt in alternatives
                          if (not alt.goal_progress and alt.currently_selected
                              and _direct_pattern_move(
                                  state, actor, destination, alt,
                                  allow_nonprogress=True))]
            setup_alts.sort(key=lambda alt: (
                _distance(alt.destination, destination) - current_distance,
                alt.command, alt.pattern_id))
            for alt in setup_alts[:2]:
                move = (actor, int(alt.command))
                extra = max(0, _distance(alt.destination, destination) - current_distance)
                action_depth[move] = min(float(depth) + 0.5 + extra,
                                         action_depth.get(move, 10**6))
            if setup_alts:
                return
        for alt in wanted:
            if perf_counter() >= deadline or request_work > max_requests:
                return
            nested = _pattern_requests(state, actor, alt, displacements)
            nested.extend(_bridge_requests(state, actor, displacements))
            if depth < dependency_depth:
                # A pattern alternative is an AND of pivot cells plus OR
                # precedence clauses. Branch on each currently unsatisfied
                # literal; later states recompute the entire condition set.
                nested.sort(key=lambda request: (
                    0 if request[0] == "vacate" else 1,
                    _distance(_cell(state[0][request[1]]), request[2]),
                    request[1], request[2]))
                for nested_mode, nested_actor, nested_cell in nested:
                    solve_request(nested_mode, nested_actor, nested_cell, depth + 1)
                    if request_work > max_requests or perf_counter() >= deadline:
                        return

    # If the focus already has a legal target-directed pivot, execute it before
    # considering helpers. This makes useful routes deepen immediately.
    focus_alts = dep.pattern_alternatives(
        state, focus, goal, dep._occupied_map(state[0]), per_state_patterns)
    for alt in focus_alts:
        if alt.goal_progress and _direct_pattern_move(state, focus, goal, alt):
            action_depth[(focus, int(alt.command))] = 0
    if action_depth:
        return sorted(action_depth, key=lambda a: (action_depth[a], a[0] != focus, a))

    # Prefer a short helper sequence only when the official simulator confirms
    # that the sequence unlocks this exact target move. Generic dependency
    # closure remains below as a fallback and its sibling actions are retained.
    macro_starters = _verified_target_macro_starters(
        state, focus, goal, displacements, stats, max(1, min(max_candidates, 8)),
        cube_types, targets_by_type)
    for index, action in enumerate(macro_starters):
        action_depth[action] = -100.0 + float(index)

    for alt in focus_alts:
        if not alt.goal_progress:
            continue
        requests = _pattern_requests(state, focus, alt, displacements)
        requests.extend(_bridge_requests(state, focus, displacements))
        requests.sort(key=lambda request: (
            0 if request[0] == "vacate" else 1,
            _distance(_cell(state[0][request[1]]), request[2]),
            request[1], request[2]))
        for mode, actor, destination in requests:
            if perf_counter() >= deadline:
                break
            solve_request(mode, actor, destination, 1)
            if (len(action_depth) >= max_candidates
                    or request_work > max_requests or perf_counter() >= deadline):
                break
    stats["dependency_requests"] += len(request_seen)
    ordered = sorted(action_depth, key=lambda a: (action_depth[a], a[0] != focus, a))
    stats["generated_actions"] += len(ordered[:max_candidates])
    return ordered[:max_candidates]


def _focus_heuristic(state: State, focus: int, goal: Cell) -> float:
    current = _cell(state[0][focus])
    distance = _distance(current, goal)
    occupied = dep._occupied_map(state[0])
    alts = dep.pattern_alternatives(state, focus, goal, occupied, {})
    deficits: list[int] = []
    for alt in alts:
        if not alt.goal_progress:
            continue
        d = sum(cell not in occupied for cell in alt.occupied_cells)
        d += sum(cell in occupied for cell in alt.empty_cells)
        d += sum(not any((cell in occupied) == desired
                         for cell, desired in clause.literals)
                 for clause in alt.precedence_breaks)
        if d == 0 and _direct_pattern_move(state, focus, goal, alt):
            d = 0
        elif d == 0:
            comps = multi_cut.articulation_bridge_info(state, focus)[0]
            d = max(1, comps - 1) if comps > 1 else 1
        deficits.append(d)
    deficit = min(deficits, default=4)
    return float(distance + 1.5 * deficit)


def _node_priority(state: State, focus: int, goal: Cell, depth: int,
                   sibling_cursor: int = 0, has_siblings: bool = False) -> float:
    """Depth-first best-first score: deepen a legal chain, retain its siblings.

    Target distance/precondition cost still orders choices at a given depth.
    The depth bonus ensures one helper branch is continued before its parent's
    remaining alternatives. A large parent penalty leaves every sibling in
    the heap/checkpoint but prevents them from making the frontier shallow.
    """
    score = _focus_heuristic(state, focus, goal) - 10.0 * int(depth)
    if has_siblings:
        score += 100.0 + 0.01 * int(sibling_cursor)
    return score


def _direct_goal_action_count(state: State, focus: int, goal: Cell) -> int:
    """Cheaply prefer foci with an immediately legal selected ESA target pivot."""
    articulation = dep._topology_info(state)[0]
    if len(state[2][focus]) > 1 and focus in articulation:
        return 0
    occupied = dep._occupied_map(state[0])
    return sum(1 for alt in dep.pattern_alternatives(state, focus, goal, occupied, {})
               if alt.goal_progress and alt.currently_selected)


def _rank_focuses(state: State, cube_types: np.ndarray,
                  target_sets: list[set[Cell]], focus_filter: int | None
                  ) -> list[tuple[int, int, int, Cell, int]]:
    goals = bridge.assignments_for_state(state[0], cube_types, target_sets)
    candidates: list[tuple[int, int, int, Cell, int]] = []
    for cube, goal in goals.items():
        cube = int(cube)
        if focus_filter is not None and cube != focus_filter:
            continue
        if _cell(state[0][cube]) in target_sets[int(cube_types[cube])]:
            continue
        distance = _distance(_cell(state[0][cube]), goal)
        direct = _direct_goal_action_count(state, cube, goal)
        candidates.append((int(direct == 0), distance, cube, goal, direct))
    # Exact typed placement is the objective: prefer the closest assigned
    # target first. A legal but merely distance-reducing move must not outrank
    # a one-step target that is blocked and needs helper planning.
    return sorted(candidates, key=lambda row: (row[1], row[0], -row[4], row[2]))


def _try_restore(state: State, focus: int, goal: Cell,
                 displaced: dict[int, Cell], cube_types: np.ndarray,
                 targets_by_type: list[set[Cell]], depth_limit: int,
                 deadline: float, stats: dict[str, int]) -> tuple[State, list[Move]]:
    """Restore displaced exact helpers with a small official-simulator BFS."""
    current = state
    restored: list[Move] = []
    for helper, old_cell in reversed(list(displaced.items())):
        if perf_counter() >= deadline or _cell(current[0][focus]) != goal:
            break
        if _cell(current[0][helper]) in targets_by_type[int(cube_types[helper])]:
            continue
        frontier: list[tuple[State, tuple[Move, ...]]] = [(current, tuple())]
        seen = {base.state_hash(current[0])}
        found: tuple[State, tuple[Move, ...]] | None = None
        for _ in range(depth_limit):
            next_frontier: list[tuple[State, tuple[Move, ...]]] = []
            for node_state, path in frontier:
                for move_id in range(6):
                    if perf_counter() >= deadline:
                        break
                    stats["restore_proposals"] += 1
                    child, status = _state_with_move(node_state, (helper, move_id))
                    if child is None:
                        stats["restore_rejected"] += 1
                        continue
                    stats["restore_accepted"] += 1
                    child_path = path + ((helper, move_id),)
                    if (_cell(child[0][helper]) == old_cell
                            and _cell(child[0][focus]) == goal):
                        found = (child, child_path)
                        break
                    key = base.state_hash(child[0])
                    if key not in seen:
                        seen.add(key)
                        next_frontier.append((child, child_path))
                if found or perf_counter() >= deadline:
                    break
            if found:
                break
            frontier = next_frontier
            if not frontier:
                break
        if found:
            current = found[0]
            restored.extend(found[1])
    return current, restored


def _write_checkpoint(path: Path, args: argparse.Namespace, source: Path,
                      input_hashes: dict[str, str], moveset_hash: str,
                      root_state: State, root_moves: list[Move], focus: int,
                      goal: Cell, heap: list[tuple[float, float, dict[str, Any]]],
                      visited: set[str], rng: np.random.Generator,
                      stats: dict[str, int], attempted_foci: set[int],
                      focus_start_expansions: int,
                      focus_start_proposals: int) -> None:
    frontier = []
    for score, tie, node in sorted(heap, key=lambda row: (row[0], row[1])):
        frontier.append({
            "state": base.serialize_state(node["state"], moveset_hash),
            "relative_path": [list(move) for move in node["path"]],
            "depth": len(node["path"]), "score": score, "tie": tie,
            "actions": node.get("actions"), "cursor": int(node.get("cursor", 0)),
            "focus_cube": int(node.get("focus_cube", 0)),
            "focus_goal": list(node.get("focus_goal", (0, 0, 0))),
            "restoration_goal": bool(node.get("restoration_goal", False)),
            "displaced": [[cube, list(cell)] for cube, cell in node["displaced"].items()],
        })
    payload = {
        "format": "incremental-goal-frontier-v1", "scenario": args.problem,
        "scheduler_policy": "deep-first-v2",
        "source_result": str(source), "input_sha256": input_hashes,
        "moveset_sha256": moveset_hash, "root_moves": [list(x) for x in root_moves],
        "root_state": base.serialize_state(root_state, moveset_hash),
        "focus_cube": focus, "goal": list(goal), "frontier": frontier,
        "attempted_focus_cubes": sorted(attempted_foci),
        "focus_start_expansions": focus_start_expansions,
        "focus_start_proposals": focus_start_proposals,
        "visited_state_hashes": sorted(visited), "rng_state": rng.bit_generator.state,
        "statistics": stats, "saved_utc": datetime.now(timezone.utc).isoformat(),
    }
    base.write_frontier_checkpoint(path, payload)


def _read_checkpoint(path: Path, args: argparse.Namespace, source: Path,
                     initial: np.ndarray, input_hashes: dict[str, str],
                     moveset_hash: str, root_state: State,
                     root_moves: list[Move], rng: np.random.Generator,
                     stats: dict[str, int]
                     ) -> tuple[int, Cell, list[Any], set[str], set[int], int, int]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("payload_sha256") != base._checkpoint_digest(payload):
        raise ValueError("Incremental checkpoint checksum is missing or invalid.")
    if payload.get("format") != "incremental-goal-frontier-v1":
        raise ValueError("Unsupported incremental goal checkpoint.")
    if payload.get("scenario") != args.problem or Path(payload["source_result"]).resolve() != source.resolve():
        raise ValueError("Checkpoint scenario or warm-start source differs.")
    if payload.get("input_sha256") != input_hashes or payload.get("moveset_sha256") != moveset_hash:
        raise ValueError("Checkpoint ESA data or simulator fingerprint differs.")
    if payload.get("root_moves") != [list(x) for x in root_moves]:
        raise ValueError("Checkpoint warm-start chromosome differs.")
    base._compare_saved_state(root_state, payload["root_state"], "incremental root")
    focus, goal = int(payload["focus_cube"]), _cell(payload["goal"])
    raw_frontier = payload["frontier"]
    trie: dict[str, Any] = {"children": {}, "terminals": []}
    for index, raw in enumerate(raw_frontier):
        path_moves = tuple((int(a), int(b)) for a, b in raw["relative_path"])
        if len(path_moves) != int(raw["depth"]):
            raise ValueError(f"Checkpoint node {index} has inconsistent depth/path.")
        branch = trie
        for move in path_moves:
            branch = branch["children"].setdefault(move, {"children": {}, "terminals": []})
        branch["terminals"].append(index)
    validated_states: dict[int, State] = {}

    def validate_trie(state: State, branch: dict[str, Any]) -> None:
        for index in branch["terminals"]:
            raw = raw_frontier[index]
            base._compare_saved_state(state, raw["state"], f"incremental node {index}")
            state_hash = base.state_hash(state[0])
            if (state_hash not in payload["visited_state_hashes"]
                    and not any(value.startswith(state_hash + "|")
                                for value in payload["visited_state_hashes"])):
                raise ValueError(f"Checkpoint node {index} is absent from the visited set.")
            validated_states[index] = state
        for action, child_branch in branch["children"].items():
            child_state, status = _state_with_move(state, action)
            if child_state is None:
                raise ValueError(f"Checkpoint path contains invalid official move {action} (status {status}).")
            validate_trie(child_state, child_branch)

    # Paths that share prefixes replay each legal transition only once.
    validate_trie(root_state, trie)
    frontier = []
    for index, raw in enumerate(raw_frontier):
        path_moves = tuple((int(a), int(b)) for a, b in raw["relative_path"])
        state = validated_states[index]
        actions = raw.get("actions")
        if actions is not None:
            actions = [(int(a), int(b)) for a, b in actions]
        node = {"state": state, "path": path_moves, "actions": actions,
                "cursor": int(raw.get("cursor", 0)),
                "focus_cube": int(raw.get("focus_cube", focus)),
                "focus_goal": _cell(raw.get("focus_goal", goal)),
                "restoration_goal": bool(raw.get("restoration_goal", False)),
                "displaced": {int(c): _cell(cell) for c, cell in raw.get("displaced", [])}}
        score = _node_priority(
            node["state"], node["focus_cube"], node["focus_goal"], len(node["path"]),
            int(node["cursor"]),
            node["actions"] is not None and int(node["cursor"]) < len(node["actions"]))
        if node["restoration_goal"]:
            score -= 60.0
        frontier.append((score, float(raw["tie"]), node))
    if not isinstance(payload.get("visited_state_hashes"), list):
        raise ValueError("Checkpoint visited-state set is malformed.")
    rng.bit_generator.state = payload["rng_state"]
    stats.update({key: int(value) for key, value in payload.get("statistics", {}).items()
                  if key in stats})
    attempted = set(map(int, payload.get("attempted_focus_cubes", [focus])))
    return (focus, goal, frontier, set(payload["visited_state_hashes"]), attempted,
            int(payload.get("focus_start_expansions", stats["expanded_nodes"])),
            int(payload.get("focus_start_proposals", stats["proposals"])))


def run(args: argparse.Namespace) -> tuple[Path | None, Path]:
    started = perf_counter()
    project_cwd = Path.cwd()
    os.chdir(ESA_DIR)
    udp = programmable_cubes_UDP(args.problem)
    data = Path(udp.setup["path"])
    initial = np.load(data / "Initial_Config.npy").astype(np.int64)
    cube_types = np.load(data / "Initial_Cube_Types.npy").astype(np.int64)
    targets = np.load(data / "Target_Config.npy").astype(np.int64)
    target_types = np.load(data / "Target_Cube_Types.npy").astype(np.int64)
    command_limit = int(udp.setup["max_cmds"])
    target_sets = base.make_target_sets(targets, target_types,
        int(max(cube_types.max(), target_types.max())) + 1)
    source = args.start_result.expanduser()
    if not source.is_absolute():
        source = project_cwd / source
    source = source.resolve()
    initial_source = source
    doc = json.loads(source.read_text(encoding="utf-8"))
    best_doc = doc.get("best_verified_official_result", doc.get("best", doc))
    if doc.get("scenario", "").lower() != args.problem.lower() or best_doc.get("replay_status") != "PASS":
        raise ValueError("Warm start must be a verified result for this scenario.")
    root_moves = base.parse_chromosome(best_doc["chromosome"], command_limit)
    root_sim, accepted = base.replay(initial, root_moves)
    if accepted != len(root_moves) or not np.array_equal(
            root_sim.cube_position, np.asarray(best_doc["final_positions"], dtype=np.int64)):
        raise ValueError("Warm start failed independent replay from Initial.")
    root_state = base.snapshot(root_sim)
    baseline = dep._placed_count(root_state[0], cube_types, target_sets)
    if baseline != int(best_doc["correct_cubes"]):
        raise ValueError("Warm-start exact typed-placement count is inconsistent.")
    if len(root_moves) > command_limit:
        raise ValueError("Warm start exceeds the official command limit.")
    displacements = dep._all_move_displacements(root_state[3])
    moveset_hash = base.moveset_fingerprint(root_state[3])
    data_hashes = base.scenario_input_hashes(data, ESA_DIR)
    rng = np.random.default_rng(args.seed)
    stats = {name: 0 for name in (
        "expanded_nodes", "generated_actions", "proposals", "accepted_moves",
        "rejected_moves", "duplicate_states", "dependency_requests",
        "target_moves", "target_placements", "restored_helpers",
        "restore_proposals", "restore_accepted", "restore_rejected",
        "macro_move_checks", "macro_hits")}
    ranked_foci = _rank_focuses(root_state, cube_types, target_sets, args.focus_cube)
    if not ranked_foci:
        raise ValueError("No misplaced focus cubes found for this warm start/filter.")
    _no_direct, _distance_to_goal, focus, goal, direct_count = ranked_foci[0]
    if args.focus_target is not None:
        explicit_goal = _cell(args.focus_target)
        if explicit_goal not in target_sets[int(cube_types[focus])]:
            raise ValueError("Explicit focus target is not a Target cell of the focus cube's type.")
        goal = explicit_goal
        direct_count = _direct_goal_action_count(root_state, focus, goal)
    print(f"{args.problem}: selected focus={focus} target={goal}; "
          f"distance={_distance(_cell(root_state[0][focus]), goal)}; "
          f"immediate-target-pivots={direct_count}", flush=True)
    heap: list[tuple[float, float, dict[str, Any]]] = []
    visited: set[str] = set()
    attempted_foci: set[int] = {focus}
    focus_start_expansions = 0
    focus_start_proposals = 0
    if args.resume_checkpoint:
        checkpoint = args.resume_checkpoint.expanduser()
        if not checkpoint.is_absolute():
            checkpoint = project_cwd / checkpoint
        (focus, goal, heap, visited, attempted_foci,
         focus_start_expansions, focus_start_proposals) = _read_checkpoint(
            checkpoint.resolve(), args, source, initial, data_hashes, moveset_hash,
            root_state, root_moves, rng, stats)
        if args.focus_cube is not None and focus != args.focus_cube:
            raise ValueError("Checkpoint focus differs from requested focus cube.")
    else:
        root_hash = base.state_hash(root_state[0])
        visited.add(f"{root_hash}|{focus}|{','.join(map(str, goal))}")
        root_node = {"state": root_state, "path": tuple(), "actions": None,
                     "cursor": 0, "displaced": {}, "focus_cube": focus,
                     "focus_goal": goal}
        heapq.heappush(heap, (_node_priority(root_state, focus, goal, 0),
                              float(rng.random()), root_node))

    out_root = args.output_root if args.output_root.is_absolute() else project_cwd / args.output_root
    out_dir = out_root / args.problem
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / f"{args.problem.lower()}_frontier_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')}.json.gz"
    search_started = perf_counter()
    deadline = search_started + args.time_limit_seconds
    best_path: Path | None = None
    best_count = baseline
    best_fitness = float(udp.fitness(base.make_chromosome(root_moves))[0])
    best_complete = base.complete_match(root_state[0], cube_types, targets, target_types)

    def save_checkpoint() -> None:
        _write_checkpoint(checkpoint_path, args, source, data_hashes, moveset_hash,
                          root_state, root_moves, focus, goal, heap, visited, rng,
                          stats, attempted_foci, focus_start_expansions,
                          focus_start_proposals)
        print(f"{args.problem}: checkpoint saved; frontier={len(heap)} visited={len(visited)} "
              f"depth={max((len(n['path']) for _, _, n in heap), default=0)} "
              f"path={checkpoint_path}", flush=True)

    while (perf_counter() < deadline
           and stats["expanded_nodes"] < args.max_expansions
           and stats["proposals"] < args.max_proposals):
        focus_expansions = stats["expanded_nodes"] - focus_start_expansions
        focus_proposals = stats["proposals"] - focus_start_proposals
        focus_stagnated = (not heap
            or focus_expansions >= args.max_expansions_per_focus
            or focus_proposals >= args.max_proposals_per_focus)
        if focus_stagnated and args.focus_cube is None:
            if heap:
                save_checkpoint()
            attempted_foci.add(focus)
            next_focus = next((row for row in ranked_foci
                               if row[2] not in attempted_foci), None)
            if next_focus is None:
                break
            _nd, _dist, focus, goal, direct_count = next_focus
            focus_start_expansions = stats["expanded_nodes"]
            focus_start_proposals = stats["proposals"]
            root_hash = base.state_hash(root_state[0])
            visited = {root_hash}
            heap = []
            root_node = {"state": root_state, "path": tuple(), "actions": None,
                         "cursor": 0, "displaced": {}, "focus_cube": focus,
                         "focus_goal": goal}
            heapq.heappush(heap, (_node_priority(root_state, focus, goal, 0),
                                  float(rng.random()), root_node))
            checkpoint_path = out_dir / (
                f"{args.problem.lower()}_frontier_"
                f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')}.json.gz")
            print(f"{args.problem}: switching after bounded plateau to focus={focus} "
                  f"target={goal}; immediate-target-pivots={direct_count}", flush=True)
            continue
        if not heap:
            break
        score, tie, node = heapq.heappop(heap)
        state = node["state"]
        path = node["path"]
        if len(path) > args.max_depth:
            continue
        node_focus = int(node.get("focus_cube", focus))
        node_goal = _cell(node.get("focus_goal", goal))
        if _cell(state[0][node_focus]) == node_goal:
            stats["target_placements"] += 1
            placed_helpers = dict(node["displaced"])
            restored_state, restore_moves = _try_restore(
                state, node_focus, node_goal, placed_helpers, cube_types, target_sets,
                args.restore_depth, deadline, stats)
            candidate_path = list(path) + restore_moves
            count = dep._placed_count(restored_state[0], cube_types, target_sets)
            if count > best_count:
                full_moves = root_moves + candidate_path
                if len(full_moves) > command_limit:
                    raise RuntimeError("Candidate exceeds official command limit.")
                replayed, replay_count = base.replay(initial, full_moves)
                if replay_count != len(full_moves) or not np.array_equal(
                        replayed.cube_position, restored_state[0]):
                    raise RuntimeError("Candidate failed independent replay/state comparison.")
                complete = base.complete_match(replayed.cube_position, cube_types,
                                               targets, target_types)
                chromosome = base.make_chromosome(full_moves)
                fitness = float(udp.fitness(chromosome)[0])
                if not np.array_equal(udp.final_cube_positions, replayed.cube_position):
                    raise RuntimeError("udp.fitness final configuration differs from replay.")
                best_count, best_fitness, best_complete = count, fitness, complete
                stats["restored_helpers"] += len(restore_moves)
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
                best_path = out_dir / f"{args.problem.lower()}_{count}_verified_{stamp}.json"
                best_path.write_text(json.dumps({
                    "algorithm": "incremental precondition-directed anytime goal search",
                    "scenario": args.problem, "seed": args.seed,
                    "source_result": str(source), "focus_cube": node_focus,
                    "focus_target": list(node_goal), "cube_count": len(initial),
                    "official_command_limit": command_limit,
                    "search_statistics_at_save": dict(stats),
                    "best_verified_official_result": {
                        "correct_cubes": count, "incorrect_cubes": len(initial) - count,
                        "match_percent": 100.0 * count / len(initial),
                        "all_positions_and_types_match_target": complete,
                        "commands": len(full_moves), "fitness": fitness,
                        "chromosome": chromosome.tolist(),
                        "final_positions": replayed.cube_position.tolist(),
                        "replay_status": "PASS",
                        "verification_method": "independent replay from Initial and official udp.fitness",
                    }, "relative_macro": [list(move) for move in candidate_path],
                }, indent=2), encoding="utf-8")
                print(f"{args.problem}: VERIFIED placement gain {count}/{len(initial)} "
                      f"(+{count-baseline}); focus={node_focus}; commands={len(full_moves)}; "
                      f"fitness={fitness:.12f}; replay=PASS; {best_path}", flush=True)
                if complete:
                    break
                if args.focus_cube is None and perf_counter() < deadline:
                    # Re-root immediately at the verified result and continue
                    # with a fresh target assignment. This lets one bounded
                    # segment complete several placements instead of ending
                    # after the first single-cube route.
                    source = best_path
                    root_moves = full_moves
                    root_state = base.snapshot(replayed)
                    attempted_foci = set()
                    ranked_foci = _rank_focuses(
                        root_state, cube_types, target_sets, None)
                    if not ranked_foci:
                        break
                    _nd, _dist, focus, goal, direct_count = ranked_foci[0]
                    attempted_foci.add(focus)
                    focus_start_expansions = stats["expanded_nodes"]
                    focus_start_proposals = stats["proposals"]
                    print(f"{args.problem}: continuing from verified root at "
                          f"{best_count}/{len(initial)}; next focus={focus} "
                          f"target={goal}; immediate-target-pivots={direct_count}",
                          flush=True)
                    heap = []
                    visited = {f"{base.state_hash(root_state[0])}|{focus}|"
                               f"{','.join(map(str, goal))}"}
                    root_node = {"state": root_state, "path": tuple(),
                                 "actions": None, "cursor": 0, "displaced": {},
                                 "focus_cube": focus, "focus_goal": goal}
                    heapq.heappush(heap, (_node_priority(root_state, focus, goal, 0),
                                          float(rng.random()), root_node))
                    checkpoint_path = out_dir / (
                        f"{args.problem.lower()}_frontier_"
                        f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')}.json.gz")
                    save_checkpoint()
                    continue
            # If a target-reaching route sacrifices initially correct helpers,
            # keep the exact target cube fixed and search each helper's return
            # route as a new goal. This is a coordinated multi-stage plan, not
            # a discarded temporary-placement branch.
            remaining_displaced = {
                helper: old_cell for helper, old_cell in placed_helpers.items()
                if _cell(restored_state[0][helper]) not in
                target_sets[int(cube_types[helper])]
            }
            if remaining_displaced and len(root_moves) + len(candidate_path) <= command_limit:
                for helper, old_cell in remaining_displaced.items():
                    visit_key = (f"{base.state_hash(restored_state[0])}|{helper}|"
                                 f"{','.join(map(str, old_cell))}")
                    if visit_key in visited:
                        continue
                    visited.add(visit_key)
                    restore_node = {
                        "state": restored_state, "path": tuple(candidate_path),
                        "actions": None, "cursor": 0,
                        "displaced": dict(remaining_displaced),
                        "focus_cube": int(helper), "focus_goal": old_cell,
                        "restoration_goal": True,
                    }
                    restore_score = _node_priority(
                        restored_state, helper, old_cell, len(candidate_path)) - 60.0
                    heapq.heappush(heap, (restore_score, float(rng.random()), restore_node))
                if remaining_displaced:
                    print(f"{args.problem}: keeping target-complete temporary branch; "
                          f"net={count}/{best_count}; helper-return goals="
                          f"{sorted(remaining_displaced)}", flush=True)
            continue

        if node["actions"] is None:
            if len(path) >= args.max_depth:
                continue
            actions = _actions_for_focus(state, node_focus, node_goal, displacements,
                                         args.dependency_depth, deadline, stats,
                                         args.max_candidates_per_node,
                                         args.max_dependency_requests,
                                         cube_types, target_sets)
            node["actions"] = actions
            node["cursor"] = 0
            stats["expanded_nodes"] += 1
            if actions:
                heapq.heappush(heap, (_node_priority(state, node_focus, node_goal, len(path)),
                                      tie, node))
            if stats["expanded_nodes"] % args.checkpoint_every == 0:
                save_checkpoint()
            continue

        cursor = int(node["cursor"])
        actions = node["actions"]
        if cursor >= len(actions):
            continue
        action = tuple(map(int, actions[cursor]))
        node["cursor"] = cursor + 1
        if node["cursor"] < len(actions):
            # Yield to a child immediately; keep every sibling and its cursor
            # but delay them until this child branch has been explored deeper.
            heapq.heappush(heap, (_node_priority(
                state, node_focus, node_goal, len(path), int(node["cursor"]), True),
                rng.random(), node))
        stats["proposals"] += 1
        child_state, status = _state_with_move(state, action)
        if child_state is None:
            stats["rejected_moves"] += 1
            continue
        stats["accepted_moves"] += 1
        child_path = path + (action,)
        if action[0] == node_focus:
            stats["target_moves"] += 1
        key = (f"{base.state_hash(child_state[0])}|{node_focus}|"
               f"{','.join(map(str, node_goal))}")
        if key in visited:
            stats["duplicate_states"] += 1
            continue
        visited.add(key)
        displaced = dict(node["displaced"])
        actor = action[0]
        old_cell = _cell(state[0][actor])
        new_cell = _cell(child_state[0][actor])
        if actor in displaced and new_cell in target_sets[int(cube_types[actor])]:
            displaced.pop(actor, None)
        elif old_cell in target_sets[int(cube_types[actor])] \
                and new_cell not in target_sets[int(cube_types[actor])]:
            displaced.setdefault(actor, old_cell)
        child = {"state": child_state, "path": child_path, "actions": None,
                 "cursor": 0, "displaced": displaced,
                 "focus_cube": node_focus, "focus_goal": node_goal,
                 "restoration_goal": bool(node.get("restoration_goal", False))}
        child_score = _node_priority(child_state, node_focus, node_goal, len(child_path))
        if child["restoration_goal"]:
            child_score -= 60.0
        heapq.heappush(heap, (child_score, float(rng.random()), child))
        if len(heap) > args.max_frontier:
            heap.sort(key=lambda row: (row[0], row[1]))
            del heap[args.max_frontier:]
            heapq.heapify(heap)
        if stats["proposals"] % 50 == 0:
            print(f"{args.problem}: placements={best_count}/{len(initial)} "
                  f"depth={len(child_path)} focus={node_focus}@{_cell(child_state[0][node_focus])} "
                  f"frontier={len(heap)} proposals={stats['proposals']} "
                  f"accepted={stats['accepted_moves']} rejected={stats['rejected_moves']}",
                  flush=True)

    save_checkpoint()
    stats["elapsed_seconds_x1000"] = int((perf_counter() - started) * 1000)
    summary_path = out_dir / f"{args.problem.lower()}_summary_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')}.json"
    summary_path.write_text(json.dumps({
        "algorithm": "incremental precondition-directed anytime goal search",
        "scenario": args.problem, "seed": args.seed,
        "initial_source_result": str(initial_source),
        "current_root_result": str(source),
        "starting_exact_placements": baseline, "best_exact_placements": best_count,
        "new_exact_placements": best_count - baseline,
        "all_positions_and_types_match_target": best_complete,
        "best_fitness": best_fitness, "best_result": None if best_path is None else str(best_path),
        "checkpoint": str(checkpoint_path), "checkpoint_resume_validated": bool(args.resume_checkpoint),
        "statistics": stats, "remaining_frontier_nodes": len(heap),
        "visited_states": len(visited), "active_focus_cube": focus,
        "focus_target": list(goal),
    }, indent=2), encoding="utf-8")
    print(f"{args.problem}: segment complete; exact={best_count}/{len(initial)} "
          f"new={best_count-baseline}; expansions={stats['expanded_nodes']} "
          f"proposals={stats['proposals']} accepted={stats['accepted_moves']} "
          f"rejected={stats['rejected_moves']} elapsed={stats['elapsed_seconds_x1000']/1000:.2f}s "
          f"checkpoint={checkpoint_path}; summary={summary_path}", flush=True)
    os.chdir(project_cwd)
    return best_path, summary_path


if __name__ == "__main__":
    run(parse_args())
