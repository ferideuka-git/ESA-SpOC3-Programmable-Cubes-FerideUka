"""Find short, simulator-validated macros that complete exact cube placements.

This planner searches one focus cube's full target route. It alternates
target-progress moves with bounded helper moves, recomputes ESA pivot and
connectivity conditions after each transition, then tries to restore any
previously correct helpers. A route is saved only when independent replay
proves a net increase in exact typed placements.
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

import occupied_target_chain_planner as base  # noqa: E402
import dependency_closure_group_planner as planner  # noqa: E402
from programmable_cubes_UDP import programmable_cubes_UDP  # noqa: E402


Cell = tuple[int, int, int]
Move = tuple[int, int]
State = tuple[np.ndarray, tuple[np.ndarray, ...], tuple[np.ndarray, ...], Any]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search bounded helper/target/restore routes to exact cube targets.")
    parser.add_argument("--problem", choices=("JWST", "Enterprise"), required=True)
    parser.add_argument("--start-result", type=Path, required=True)
    parser.add_argument("--focus-cubes", type=int, nargs="*", default=None,
                        help="optionally restrict this segment to named misplaced cubes")
    parser.add_argument("--seed", type=int, default=52123)
    parser.add_argument("--time-limit-seconds", type=float, default=60.0)
    parser.add_argument("--max-targets", type=int, default=300)
    parser.add_argument("--max-helper-actions", type=int, default=5000)
    parser.add_argument("--max-placements", type=int, default=10)
    parser.add_argument("--max-helper-depth", type=int, default=3)
    parser.add_argument("--max-search-nodes", type=int, default=5000)
    parser.add_argument("--max-distance", type=int, default=4)
    parser.add_argument("--output-root", type=Path,
                        default=ROOT / "results" / "exact_target_placement")
    args = parser.parse_args(argv)
    if (args.time_limit_seconds <= 0 or args.max_targets < 1
            or args.max_helper_actions < 1 or args.max_placements < 1
            or args.max_helper_depth < 0 or args.max_search_nodes < 1
            or args.max_distance < 1):
        parser.error("time, target, action, placement, and distance limits must be positive")
    return args


def _target_condition_helpers(state: State, focus: int, goal: Cell,
                              displacements: tuple[Cell, ...],
                              deadline: float | None = None
                              ) -> tuple[set[int], dict[str, Any]]:
    """Return cubes directly implicated by target pivot and precedence clauses."""
    positions = state[0]
    occupied = planner._occupied_map(positions)
    helpers: set[int] = set()
    alternatives = [alt for alt in planner.pattern_alternatives(
        state, focus, goal, occupied, {})
        if alt.goal_progress]
    clauses_seen = 0
    support_cells: set[Cell] = set()
    blocker_ids: set[int] = set()

    for alt in alternatives:
        if deadline is not None and perf_counter() >= deadline:
            break
        # Occupied pivot cells are AND requirements. Add every cube that can
        # actually enter a missing cell according to ESA's displacement table.
        for cell in alt.occupied_cells:
            if cell not in occupied:
                support_cells.add(cell)
                helpers.update(planner._source_cubes_for_cell(
                    positions, cell, displacements, exclude={focus},
                    position_index=occupied))
        # Empty pivot cells must be vacated by their current occupants.
        for cell in alt.empty_cells:
            blocker = occupied.get(cell)
            if blocker is not None and blocker != focus:
                blocker_ids.add(int(blocker))
                helpers.add(int(blocker))
        # Earlier ESA pivot patterns are OR conditions: retain all cubes that
        # could satisfy any currently unsatisfied literal.
        for clause in alt.precedence_breaks:
            if deadline is not None and perf_counter() >= deadline:
                break
            if any((cell in occupied) == desired
                   for cell, desired in clause.literals):
                continue
            clauses_seen += 1
            for cell, desired in clause.literals:
                if desired and cell not in occupied:
                    support_cells.add(cell)
                    helpers.update(planner._source_cubes_for_cell(
                        positions, cell, displacements, exclude={focus},
                        position_index=occupied))
                elif not desired:
                    blocker = occupied.get(cell)
                    if blocker is not None and blocker != focus:
                        blocker_ids.add(int(blocker))
                        helpers.add(int(blocker))

    helpers.discard(focus)
    helpers.intersection_update(range(len(positions)))
    # If a direct blocker or the focus itself is frozen by connectivity, add
    # its actual graph neighborhood as possible articulation-release helpers.
    # This expands from simulator connectivity, not a fixed cube-ID shortlist.
    articulations = planner._topology_info(state)[0]
    # A graph articulation is definitely frozen against removal. Checking
    # every blocker with a full connectivity traversal on every search node
    # was both redundant and a source of unbounded candidate-generation time.
    frozen_roots = {int(cube) for cube in blocker_ids if cube in articulations}
    # For a few non-articulation blockers, test the actual preconditions as
    # well so pivot-frozen cubes can still recruit their local helpers.
    remaining_tests = 4
    for cube in sorted(blocker_ids - frozen_roots):
        if (remaining_tests <= 0
                or (deadline is not None and perf_counter() >= deadline)):
            break
        remaining_tests -= 1
        if not planner._predicted_legal_moves_with_articulations(
                state, int(cube), articulations)[0]:
            frozen_roots.add(int(cube))
    if focus in articulations:
        frozen_roots.add(int(focus))
    for root in frozen_roots:
        seen = {root}
        frontier = {root}
        for _depth in range(2):
            if deadline is not None and perf_counter() >= deadline:
                break
            next_frontier: set[int] = set()
            for current in frontier:
                for raw_neighbor in state[2][current]:
                    neighbor = int(raw_neighbor)
                    if neighbor in seen:
                        continue
                    seen.add(neighbor)
                    helpers.add(neighbor)
                    next_frontier.add(neighbor)
            frontier = next_frontier
            if not frontier:
                break
    helpers.discard(focus)
    helpers.intersection_update(range(len(positions)))
    return helpers, {
        "goal_pattern_alternatives": len(alternatives),
        "unsatisfied_precedence_clauses": clauses_seen,
        "missing_support_cells": len(support_cells),
        "direct_blockers": len(blocker_ids),
        "direct_blocker_ids": sorted(blocker_ids),
    }


def _legal_target_moves(state: State, focus: int, goal: Cell) -> list[tuple[float, Move]]:
    """Return currently selected, simulator-legal moves that reduce target distance."""
    actions = incremental_goal_actions(state, focus, goal)
    deduplicated: dict[int, float] = {}
    for distance, actor, move in actions:
        if actor == focus:
            deduplicated[move] = min(distance, deduplicated.get(move, float("inf")))
    return sorted(((distance, (focus, move))
                   for move, distance in deduplicated.items()),
                  key=lambda item: (item[0], item[1][1]))


def incremental_goal_actions(state: State, focus: int, goal: Cell
                             ) -> list[tuple[float, int, int]]:
    """Use live ESA-derived pivot selections, then the official move check."""
    occupied = planner._occupied_map(state[0])
    articulations = planner._topology_info(state)[0]
    legal = set(planner._predicted_legal_moves_with_articulations(
        state, focus, articulations)[0])
    if not legal:
        return []
    result: list[tuple[float, int, int]] = []
    for alt in planner.pattern_alternatives(state, focus, goal, occupied, {}):
        if (alt.goal_progress and alt.currently_selected
                and alt.command in legal):
            distance = sum(abs(alt.destination[i] - goal[i]) for i in range(3))
            result.append((float(distance), focus, int(alt.command)))
    result.sort(key=lambda item: (item[0], item[2]))
    return result


def _search_focus_route(state: State, focus: int, goal: Cell,
                        cube_types: np.ndarray,
                        target_sets: list[set[Cell]],
                        displacements: tuple[Cell, ...],
                        args: argparse.Namespace, deadline: float,
                        counters: dict[str, int]
                        ) -> list[dict[str, Any]]:
    """Search legal target-progress and helper moves until focus reaches goal."""
    terminals: list[dict[str, Any]] = []
    seen: set[tuple[str, int, tuple[tuple[int, Cell], ...]]] = set()

    def visit(current: State, path: tuple[Move, ...],
              helper_origins: tuple[tuple[int, Cell], ...],
              helper_depth: int) -> None:
        if (perf_counter() >= deadline
                or counters["search_nodes"] >= args.max_search_nodes
                or counters["helper_actions_proposed"] >= args.max_helper_actions
                or len(terminals) >= 64):
            return
        counters["search_nodes"] += 1
        current_cell = planner._cell(current[0][focus])
        if current_cell == goal:
            terminals.append({"state": current, "path": path,
                              "helper_origins": helper_origins,
                              "helper_depth": helper_depth})
            return
        key = (base.state_hash(current[0]), helper_depth, helper_origins)
        if key in seen:
            return
        seen.add(key)

        current_distance = sum(abs(current_cell[i] - goal[i]) for i in range(3))
        target_actions = _legal_target_moves(current, focus, goal)
        # Explore target-progress moves first, keeping each move inside the
        # official simulator and recomputing the next condition from its state.
        for distance, (actor, move_id) in target_actions:
            if distance >= current_distance:
                continue
            if (perf_counter() >= deadline
                    or counters["search_nodes"] >= args.max_search_nodes):
                return
            branch = base.restore(current)
            status = int(branch.apply_single_update_step(actor, move_id))
            if status != 1:
                counters["target_actions_rejected"] += 1
                continue
            counters["target_actions_accepted"] += 1
            visit(base.snapshot(branch), path + ((actor, move_id),),
                  helper_origins, helper_depth)
            if len(terminals) >= 64:
                return

        if helper_depth >= args.max_helper_depth:
            return
        helpers, details = _target_condition_helpers(
            current, focus, goal, displacements, deadline)
        if perf_counter() >= deadline:
            return
        articulations = planner._topology_info(current)[0]
        occupied = planner._occupied_map(current[0])
        blocker_ids = set(map(int, details["direct_blocker_ids"]))
        # Direct blockers are tried before support sources, then other
        # simulator-neighbor helpers. All candidates are rechecked by ESA.
        helper_order = sorted(helpers, key=lambda cube: (
            0 if cube in blocker_ids else 1,
            cube))
        for helper in helper_order:
            if (perf_counter() >= deadline
                    or counters["search_nodes"] >= args.max_search_nodes
                    or counters["helper_actions_proposed"] >= args.max_helper_actions):
                return
            legal = planner._predicted_legal_moves_with_articulations(
                current, helper, articulations)[0]
            for helper_move in legal:
                if (perf_counter() >= deadline
                        or counters["search_nodes"] >= args.max_search_nodes
                        or counters["helper_actions_proposed"] >= args.max_helper_actions):
                    return
                counters["helper_actions_proposed"] += 1
                branch = base.restore(current)
                status = int(branch.apply_single_update_step(helper, helper_move))
                if status != 1:
                    counters["helper_actions_rejected"] += 1
                    continue
                counters["helper_actions_accepted"] += 1
                old_cell = planner._cell(current[0][helper])
                origins = helper_origins
                if (helper not in {cube for cube, _cell in origins}
                        and old_cell in target_sets[int(cube_types[helper])]):
                    origins = origins + ((int(helper), old_cell),)
                visit(base.snapshot(branch), path + ((int(helper), int(helper_move)),),
                      origins, helper_depth + 1)
                if len(terminals) >= 64:
                    return

    visit(state, tuple(), tuple(), 0)
    return terminals


def _try_restore_helper(state: State, helper: int, old_cell: Cell,
                        focus: int, goal: Cell,
                        cube_types: np.ndarray,
                        target_sets: list[set[Cell]],
                        max_depth: int = 5,
                        max_nodes: int = 120) -> tuple[State, list[Move] | None]:
    """Route a displaced helper to any reachable same-type Target.

    The old implementation only accepted a single move back to ``old_cell``.
    Cubes of a type are interchangeable for target validation, so a helper can
    be restored to another currently empty Target of its type. Search only the
    helper's position graph while holding every other cube fixed. Each edge is
    still checked with ESA's official simulator.
    """
    if planner._cell(state[0][focus]) != goal:
        return state, None
    helper_type = int(cube_types[helper])
    helper_targets = target_sets[helper_type]
    start = planner._cell(state[0][helper])
    if start in helper_targets:
        return state, None

    queue: list[tuple[State, tuple[Move, ...]]] = [(state, tuple())]
    seen = {start}
    cursor = 0
    while cursor < len(queue) and cursor < max_nodes:
        current, path = queue[cursor]
        cursor += 1
        if len(path) >= max_depth:
            continue
        articulations = planner._topology_info(current)[0]
        legal = planner._predicted_legal_moves_with_articulations(
            current, helper, articulations)[0]
        for move_id in legal:
            branch = base.restore(current)
            if int(branch.apply_single_update_step(helper, int(move_id))) != 1:
                continue
            if planner._cell(branch.cube_position[focus]) != goal:
                continue
            destination = planner._cell(branch.cube_position[helper])
            child_path = path + ((int(helper), int(move_id)),)
            if destination in helper_targets:
                return base.snapshot(branch), list(child_path)
            if destination in seen:
                continue
            seen.add(destination)
            queue.append((base.snapshot(branch), child_path))
    return state, None


def _save_verified(args: argparse.Namespace, out_dir: Path,
                   initial: np.ndarray, cube_types: np.ndarray,
                   targets: np.ndarray, target_types: np.ndarray,
                   command_limit: int, udp: Any, start_result: Path,
                   start_moves: list[Move], macro: list[Move],
                   helper_details: dict[str, Any], focus: int, goal: Cell,
                   helper_old_cell: Cell | None, starting_count: int,
                   current_best: int) -> tuple[Path, list[Move], State, int, float, bool]:
    full_moves = start_moves + macro
    if len(full_moves) > command_limit:
        raise RuntimeError("Candidate exceeds the official ESA command limit.")
    replayed, accepted = base.replay(initial, full_moves)
    if accepted != len(full_moves):
        raise RuntimeError("Candidate macro failed independent replay from Initial.")
    state = base.snapshot(replayed)
    target_sets = base.make_target_sets(
        targets, target_types,
        int(max(cube_types.max(), target_types.max())) + 1)
    count = planner._placed_count(state[0], cube_types, target_sets)
    if count <= current_best:
        raise ValueError("Only a strict exact-placement gain is saved as a best result.")
    complete = base.complete_match(state[0], cube_types, targets, target_types)
    chromosome = base.make_chromosome(full_moves)
    fitness = float(udp.fitness(chromosome)[0])
    if not np.array_equal(udp.final_cube_positions, state[0]):
        raise RuntimeError("Official UDP final state differs from replayed state.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    result_path = out_dir / f"{args.problem.lower()}_{count}_verified_{stamp}.json"
    result = {
        "algorithm": "exact target-placement helper macro planner",
        "scenario": args.problem, "seed": args.seed,
        "source_result": str(start_result),
        "cube_count": len(initial),
        "official_command_limit": command_limit,
        "placement_macro": {
            "focus_cube": int(focus), "focus_type": int(cube_types[focus]),
            "focus_target": list(goal), "helper_details": helper_details,
            "helper_original_position": (None if helper_old_cell is None
                                         else list(helper_old_cell)),
            "moves": [list(move) for move in macro],
        },
        "best_verified_official_result": {
            "correct_cubes": count,
            "incorrect_cubes": len(initial) - count,
            "match_percent": 100.0 * count / len(initial),
            "all_positions_and_types_match_target": bool(complete),
            "commands": len(full_moves), "fitness": fitness,
            "chromosome": chromosome.tolist(),
            "final_positions": state[0].tolist(),
            "replay_status": "PASS",
            "verification_method": "independent_replay_from_Initial_and_udp_fitness",
        },
        "progress": {
            "starting_exact_placements": int(starting_count),
            "ending_exact_placements": int(count),
            "new_exact_placements": int(count - starting_count),
        },
    }
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result_path, full_moves, state, count, fitness, bool(complete)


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
    target_sets = base.make_target_sets(
        targets, target_types, int(max(cube_types.max(), target_types.max())) + 1)
    source = args.start_result.expanduser()
    if not source.is_absolute():
        source = project_cwd / source
    source = source.resolve()
    source_doc = json.loads(source.read_text(encoding="utf-8"))
    source_best = source_doc.get(
        "best_verified_official_result", source_doc.get("best", source_doc))
    if source_doc.get("scenario", "").lower() != args.problem.lower():
        raise ValueError("Warm start belongs to another scenario.")
    if source_best.get("replay_status") != "PASS":
        raise ValueError("Warm start must have replay_status PASS.")
    moves = base.parse_chromosome(source_best["chromosome"], command_limit)
    sim, accepted = base.replay(initial, moves)
    if (accepted != len(moves)
            or not np.array_equal(sim.cube_position,
                                  np.asarray(source_best["final_positions"], dtype=np.int64))):
        raise ValueError("Warm start failed replay from the official Initial configuration.")
    state = base.snapshot(sim)
    best_count = planner._placed_count(state[0], cube_types, target_sets)
    if best_count != int(source_best["correct_cubes"]):
        raise ValueError("Warm-start typed-placement count does not match replay.")
    initial_best_count = best_count
    displacements = planner._all_move_displacements(state[3])
    out_root = args.output_root if args.output_root.is_absolute() else project_cwd / args.output_root
    out_dir = out_root / args.problem / "macro_search"
    out_dir.mkdir(parents=True, exist_ok=True)

    counters = {
        "target_cubes_examined": 0, "search_nodes": 0,
        "target_actions_accepted": 0, "target_actions_rejected": 0,
        "helper_actions_proposed": 0,
        "helper_actions_accepted": 0, "helper_actions_rejected": 0,
        "restore_actions_accepted": 0,
        "complete_target_macros": 0, "verified_placement_gains": 0,
        "elapsed_seconds": 0.0,
    }
    saved_paths: list[str] = []
    no_gain_rounds = 0
    focus_filter = (None if args.focus_cubes is None
                    else set(map(int, args.focus_cubes)))

    while (perf_counter() - started < args.time_limit_seconds
           and counters["verified_placement_gains"] < args.max_placements
           and len(saved_paths) < args.max_placements):
        goals = planner._get_goals(state[0], cube_types, target_sets)
        candidates: list[tuple[int, int, Cell]] = []
        for focus, goal in goals.items():
            if focus_filter is not None and int(focus) not in focus_filter:
                continue
            if planner._cell(state[0][focus]) in target_sets[int(cube_types[focus])]:
                continue
            distance = sum(abs(int(state[0][focus][axis]) - goal[axis])
                           for axis in range(3))
            if distance <= args.max_distance:
                candidates.append((distance, int(focus), goal))
        candidates.sort(key=lambda item: (item[0], item[1]))
        candidates = candidates[:args.max_targets]
        if not candidates:
            break
        placement_found = False
        for distance, focus, goal in candidates:
            if perf_counter() - started >= args.time_limit_seconds:
                break
            counters["target_cubes_examined"] += 1
            start_state = state
            start_count = best_count
            terminals = _search_focus_route(
                start_state, focus, goal, cube_types, target_sets,
                displacements, args, started + args.time_limit_seconds,
                counters)
            for terminal in terminals:
                branch = base.restore(terminal["state"])
                macro = list(terminal["path"])
                restore_log: list[list[int]] = []
                # Restore correctly placed helpers in reverse displacement
                # order, preserving the completed focus target throughout.
                for helper, old_cell in reversed(terminal["helper_origins"]):
                    restored, restore_moves = _try_restore_helper(
                        base.snapshot(branch), helper, old_cell, focus, goal,
                        cube_types, target_sets)
                    if restore_moves:
                        branch = base.restore(restored)
                        macro.extend(restore_moves)
                        restore_log.extend([list(move) for move in restore_moves])
                        counters["restore_actions_accepted"] += len(restore_moves)
                expected_state = base.snapshot(branch)
                if planner._cell(expected_state[0][focus]) != goal:
                    continue
                count = planner._placed_count(
                    expected_state[0], cube_types, target_sets)
                counters["complete_target_macros"] += 1
                if count <= best_count:
                    continue
                details = {
                    "kind": "complete_target_route",
                    "target_distance_at_start": distance,
                    "helper_depth": terminal["helper_depth"],
                    "helper_origins": [[cube, list(cell)]
                                       for cube, cell in terminal["helper_origins"]],
                    "helpers_restored": restore_log,
                }
                result_path, new_moves, verified_state, verified_count, fitness, complete = _save_verified(
                    args, out_dir, initial, cube_types, targets, target_types,
                    command_limit, udp, source, moves, macro, details, focus,
                    goal, None, start_count, best_count)
                if not np.array_equal(verified_state[0], expected_state[0]):
                    raise RuntimeError("Verified replay does not match the macro state.")
                moves = new_moves
                state = verified_state
                best_count = verified_count
                counters["verified_placement_gains"] += 1
                saved_paths.append(str(result_path))
                placement_found = True
                print(f"{args.problem}: exact target placement {best_count}/"
                      f"{len(initial)}; focus={focus} target={goal}; "
                      f"route={macro}; commands={len(moves)}; "
                      f"fitness={fitness:.12f}; replay=PASS; result={result_path}",
                      flush=True)
                if complete:
                    print(f"{args.problem}: all typed target positions reached.", flush=True)
                break
            if placement_found:
                break
        if not placement_found:
            no_gain_rounds += 1
            break

    counters["elapsed_seconds"] = perf_counter() - started
    summary_path = out_dir / (
        f"{args.problem.lower()}_macro_summary_"
        f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')}.json")
    summary_path.write_text(json.dumps({
        "algorithm": "exact target-placement helper macro planner",
        "scenario": args.problem, "seed": args.seed,
        "source_result": str(source),
        "starting_exact_placements": initial_best_count,
        "final_exact_placements": best_count,
        "new_exact_placements": best_count - initial_best_count,
        "all_positions_and_types_match_target": base.complete_match(
            state[0], cube_types, targets, target_types),
        "commands": len(moves),
        "fitness": float(udp.fitness(base.make_chromosome(moves))[0]),
        "replay_status": "PASS",
        "search_statistics": counters,
        "no_gain_rounds": no_gain_rounds,
        "verified_result_paths": saved_paths,
        "limits": {
            "time_limit_seconds": args.time_limit_seconds,
            "max_targets": args.max_targets,
            "max_helper_actions": args.max_helper_actions,
            "max_helper_depth": args.max_helper_depth,
            "max_search_nodes": args.max_search_nodes,
            "max_placements": args.max_placements,
            "max_distance": args.max_distance,
        },
    }, indent=2), encoding="utf-8")
    print(f"{args.problem}: placement search {initial_best_count}->"
          f"{best_count}; examined={counters['target_cubes_examined']}; "
          f"helper_actions={counters['helper_actions_proposed']}; "
          f"macros={counters['complete_target_macros']}; "
          f"elapsed={counters['elapsed_seconds']:.2f}s; "
          f"summary={summary_path}", flush=True)
    os.chdir(project_cwd)
    return summary_path


def main(argv: list[str] | None = None) -> int:
    run(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
