"""Global configuration Monte Carlo Tree Search for ESA SpOC-3.

This is a separate experimental planner. Every candidate action is checked by
the original ESA ProgrammableCubes simulator. The search objective is the
type-aware target occupancy count; Manhattan distance is only a small guide.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np
from numba.typed import List as NumbaList


ROOT = Path(__file__).resolve().parent
ESA_DIR = ROOT / "SpOC3-main" / "Challenge 3 Programmable Cubes"
PROBLEMS = ("ISS", "JWST", "Enterprise")
WARM_STARTS = {
    "ISS": ROOT / "results" / "parallel_goal_directed_parallelized_experiments_20261123"
    / "parallel_goal_directed_ISS_seed_12345_20261122T233616_326198Z" / "iss_seed_12345.json",
    "JWST": ROOT / "results" / "parallel_goal_directed_intensification_20261123"
    / "parallel_goal_directed_JWST_seed_52123_20261122T234316_049826Z" / "jwst_seed_52123.json",
    "Enterprise": ROOT / "results" / "parallel_goal_directed_parallelized_experiments_20261123"
    / "parallel_goal_directed_Enterprise_seed_12345_20261122T233919_588292Z" / "enterprise_seed_12345.json",
}

if not ESA_DIR.is_dir():
    raise FileNotFoundError(f"ESA challenge folder not found: {ESA_DIR}")
sys.path.insert(0, str(ESA_DIR))
from programmable_cubes_UDP import (  # noqa: E402
    ProgrammableCubes,
    programmable_cubes_UDP,
)


@dataclass
class SearchNode:
    """One complete simulator configuration stored in the MCTS tree."""

    positions: np.ndarray
    surroundings: tuple[np.ndarray, ...]
    neighbours: tuple[np.ndarray, ...]
    parent: int
    edge_moves: tuple[tuple[int, int], ...]
    depth: int
    command_count: int
    digest: bytes
    exact_matches: int
    distance_sum: int
    wrong_target_occupants: int
    reward: float
    visits: int = 0
    value_sum: float = 0.0
    children: list[int] = field(default_factory=list)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Global configuration MCTS for Programmable Cubes.")
    parser.add_argument("--problem", choices=PROBLEMS, required=True)
    parser.add_argument("--seed", type=int, default=52123)
    parser.add_argument("--warm-result", type=Path, default=None,
                        help="Verified best JSON to use as the starting state; scenario default if omitted.")
    parser.add_argument("--time-limit-seconds", type=float, default=120.0)
    parser.add_argument("--max-proposals", type=int, default=20_000)
    parser.add_argument("--max-nodes", type=int, default=400,
                        help="Hard cap on stored configurations (bounds memory use).")
    parser.add_argument("--branching", type=int, default=4,
                        help="Maximum macro alternatives stored per tree node.")
    parser.add_argument("--macro-moves", type=int, default=4,
                        help="Accepted legal moves in one coordinated macro, at most.")
    parser.add_argument("--proposals-per-move", type=int, default=8,
                        help="Legal-move proposals sampled while choosing each macro step.")
    parser.add_argument("--max-depth", type=int, default=30,
                        help="Maximum number of macro levels beyond the verified warm start.")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "global_configuration_mcts")
    args = parser.parse_args(argv)
    if args.time_limit_seconds <= 0 or args.max_proposals < 1 or args.max_nodes < 2:
        parser.error("time, proposal and node budgets must be positive")
    if min(args.branching, args.macro_moves, args.proposals_per_move, args.max_depth) < 1:
        parser.error("branching and macro/search limits must be positive")
    return args


def _moves_from_chromosome(values: list[int] | np.ndarray) -> list[tuple[int, int]]:
    array = np.asarray(values, dtype=np.int64)
    stops = np.flatnonzero(array == -1)
    if len(stops) != 1 or int(stops[0]) != len(array) - 1 or int(stops[0]) % 2:
        raise ValueError("Warm-start chromosome must be cube/move pairs followed by one -1.")
    stop = int(stops[0])
    return [(int(array[i]), int(array[i + 1])) for i in range(0, stop, 2)]


def _chromosome(moves: list[tuple[int, int]]) -> np.ndarray:
    values = [value for pair in moves for value in pair]
    values.append(-1)
    return np.asarray(values, dtype=np.int64)


def _copy_typed(values: tuple[np.ndarray, ...]) -> Any:
    result = NumbaList()
    for value in values:
        result.append(np.asarray(value, dtype=np.int64).copy())
    return result


def _snapshot(sim: ProgrammableCubes) -> tuple[np.ndarray, tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    return (
        sim.cube_position.copy(),
        tuple(np.asarray(v, dtype=np.int64).copy() for v in sim.cube_surroundings),
        tuple(np.asarray(v, dtype=np.int64).copy() for v in sim.cube_neighbours),
    )


def _simulator_from_node(node: SearchNode, moveset: Any) -> ProgrammableCubes:
    sim = object.__new__(ProgrammableCubes)
    sim.cube_position = node.positions.copy()
    sim.cube_surroundings = _copy_typed(node.surroundings)
    sim.cube_neighbours = _copy_typed(node.neighbours)
    sim.moveset = moveset
    return sim


def _canonical_digest(positions: np.ndarray, cube_types: np.ndarray, type_count: int) -> bytes:
    """Hash the physical typed arrangement, treating same-type cubes as interchangeable."""
    chunks: list[bytes] = []
    for cube_type in range(type_count):
        points = np.asarray(positions[cube_types == cube_type], dtype=np.int64)
        if len(points):
            order = np.lexsort((points[:, 2], points[:, 1], points[:, 0]))
            chunks.append(points[order].tobytes())
    return hashlib.blake2b(b"".join(chunks), digest_size=16).digest()


class GlobalConfigurationMCTS:
    """MCTS over complete cube configurations and short legal move macros."""

    def __init__(
        self,
        args: argparse.Namespace,
        initial: np.ndarray,
        cube_types: np.ndarray,
        targets: np.ndarray,
        target_types: np.ndarray,
        simulator: ProgrammableCubes,
        warm_moves: list[tuple[int, int]],
        command_limit: int,
        started: float,
    ) -> None:
        self.args = args
        self.initial = initial.copy()
        self.cube_types = cube_types.copy()
        self.targets = targets.copy()
        self.target_types = target_types.copy()
        self.type_count = int(np.max(np.concatenate((cube_types, target_types)))) + 1
        self.targets_by_type = [targets[target_types == t] for t in range(self.type_count)]
        self.target_sets = [
            {tuple(map(int, p)) for p in self.targets_by_type[t]} for t in range(self.type_count)
        ]
        self.target_type_at = {
            tuple(map(int, point)): int(t) for point, t in zip(targets, target_types)
        }
        self.distance_cache: dict[tuple[int, int, int, int], int] = {}
        self.reference_distance = 1
        self.reference_wrong = 1
        self.rng = np.random.default_rng(args.seed)
        self.started = started
        self.warm_moves = list(warm_moves)
        self.command_limit = int(command_limit)
        self.proposals = 0
        self.simulator_accepted = 0
        self.simulator_rejected = 0
        self.cycle_pruned = 0
        self.committed_macro_moves = 0
        self.macros_completed = 0
        self.duplicate_states = 0
        self.node_expansions = 0
        self.replay_checks = 0
        self.history: list[dict[str, Any]] = []
        self.seen: set[bytes] = set()

        root_pos, root_sur, root_nei = _snapshot(simulator)
        metrics = self._metrics(root_pos)
        self.nodes: list[SearchNode] = [SearchNode(
            positions=root_pos,
            surroundings=root_sur,
            neighbours=root_nei,
            parent=-1,
            edge_moves=(),
            depth=0,
            command_count=len(warm_moves),
            digest=self._digest(root_pos),
            **metrics,
        )]
        self.seen.add(self.nodes[0].digest)
        self.best_node = 0
        self.initial_metrics: dict[str, Any] = {}
        self.reference_distance = max(1, int(metrics["distance_sum"]))
        self.reference_wrong = max(1, int(metrics["wrong_target_occupants"]))
        self._refresh_root_reward()

    def _digest(self, positions: np.ndarray) -> bytes:
        return _canonical_digest(positions, self.cube_types, self.type_count)

    def _distance(self, cube_type: int, point: np.ndarray) -> int:
        key = (cube_type, int(point[0]), int(point[1]), int(point[2]))
        cached = self.distance_cache.get(key)
        if cached is None:
            goals = self.targets_by_type[cube_type]
            cached = int(np.min(np.abs(goals - point).sum(axis=1))) if len(goals) else 0
            self.distance_cache[key] = cached
        return cached

    def _metrics(self, positions: np.ndarray) -> dict[str, Any]:
        exact = 0
        distance_sum = 0
        wrong_target_occupants = 0
        for cube_id, point in enumerate(positions):
            cube_type = int(self.cube_types[cube_id])
            key = tuple(map(int, point))
            exact += key in self.target_sets[cube_type]
            distance_sum += self._distance(cube_type, point)
            target_type = self.target_type_at.get(key)
            wrong_target_occupants += target_type is not None and target_type != cube_type
        return {
            "exact_matches": int(exact),
            "distance_sum": int(distance_sum),
            "wrong_target_occupants": int(wrong_target_occupants),
            "reward": self._reward(int(exact), int(distance_sum), int(wrong_target_occupants)),
        }

    def _reward(self, exact: int, distance: int, wrong: int) -> float:
        # Exact type-aware target matches dominate; the other terms only guide exploration.
        n = len(self.initial)
        distance_component = 1.0 - distance / self.reference_distance
        wrong_component = 1.0 - wrong / self.reference_wrong
        return 0.80 * exact / n + 0.15 * distance_component + 0.05 * wrong_component

    def _refresh_root_reward(self) -> None:
        node = self.nodes[0]
        node.reward = self._reward(node.exact_matches, node.distance_sum, node.wrong_target_occupants)

    def _cube_weights(self, positions: np.ndarray) -> np.ndarray:
        occupancy = {tuple(map(int, p)): i for i, p in enumerate(positions)}
        unmet_targets: list[np.ndarray] = []
        for point, target_type in zip(self.targets, self.target_types):
            occupant_id = occupancy.get(tuple(map(int, point)))
            if occupant_id is None or int(self.cube_types[occupant_id]) != int(target_type):
                unmet_targets.append(point)
        unmet = np.asarray(unmet_targets, dtype=np.int64).reshape((-1, 3)) if unmet_targets else np.empty((0, 3), dtype=np.int64)

        weights = np.empty(len(positions), dtype=np.float64)
        for cube_id, point in enumerate(positions):
            cube_type = int(self.cube_types[cube_id])
            key = tuple(map(int, point))
            exact = key in self.target_sets[cube_type]
            distance = self._distance(cube_type, point)
            if exact:
                # Correct cubes remain eligible as temporary blockers, but are sampled less often.
                weight = 0.08
            else:
                weight = 0.35 + 1.0 / (1.0 + distance)
            if key in self.target_type_at and self.target_type_at[key] != cube_type:
                weight += 3.0
            if len(unmet):
                near_unmet = int(np.min(np.abs(unmet - point).sum(axis=1)))
                if near_unmet <= 2:
                    weight += (0.8 if exact else 0.4) / (1 + near_unmet)
            weights[cube_id] = weight
        total = float(weights.sum())
        return weights / total if total > 0 else np.full(len(weights), 1.0 / len(weights))

    def _remaining(self) -> bool:
        return self.proposals < self.args.max_proposals and perf_counter() - self.started < self.args.time_limit_seconds

    def _macro(self, parent: SearchNode, moveset: Any) -> tuple[tuple[tuple[int, int], ...], np.ndarray, tuple[np.ndarray, ...], tuple[np.ndarray, ...]] | None:
        """Build a coordinated short trajectory, sampling and testing each move in ESA."""
        sim = _simulator_from_node(parent, moveset)
        macro: list[tuple[int, int]] = []
        local_states = {self._digest(sim.cube_position)}
        for _ in range(self.args.macro_moves):
            if not self._remaining() or parent.command_count + len(macro) >= self.command_limit:
                break
            legal_options: list[tuple[float, int, int, bytes]] = []
            weights = self._cube_weights(sim.cube_position)
            for _proposal in range(self.args.proposals_per_move):
                if not self._remaining():
                    break
                cube_id = int(self.rng.choice(len(weights), p=weights))
                move_id = int(self.rng.integers(0, 6))
                self.proposals += 1
                state_before = sim.cube_position.copy()
                accepted = int(sim.apply_single_update_step(cube_id, move_id))
                if accepted != 1:
                    self.simulator_rejected += 1
                    continue
                self.simulator_accepted += 1
                child_positions = sim.cube_position.copy()
                child_digest = self._digest(child_positions)
                if child_digest in local_states or child_digest == parent.digest:
                    self.cycle_pruned += 1
                    if sim.apply_single_update_step(cube_id, move_id ^ 1) != 1:
                        raise RuntimeError("ESA rejected an inverse while pruning a macro cycle.")
                    if not np.array_equal(sim.cube_position, state_before):
                        raise RuntimeError("Inverse failed to restore a pruned cycle proposal.")
                    continue
                child_metrics = self._metrics(child_positions)
                legal_options.append((float(child_metrics["reward"]), cube_id, move_id, child_digest))
                if sim.apply_single_update_step(cube_id, move_id ^ 1) != 1:
                    raise RuntimeError("ESA rejected an inverse after evaluating a legal macro proposal.")
                if not np.array_equal(sim.cube_position, state_before):
                    raise RuntimeError("Inverse move failed to restore the macro proposal state.")

            if not legal_options:
                break

            rewards = np.asarray([item[0] for item in legal_options], dtype=np.float64)
            temperature = 0.15 / max(1, len(self.initial))
            logits = (rewards - float(np.max(rewards))) / temperature
            soft = np.exp(np.clip(logits, -50.0, 0.0))
            soft /= float(soft.sum())
            # A fixed exploration mixture keeps lower-scoring temporary moves possible.
            probabilities = 0.85 * soft + 0.15 / len(legal_options)
            chosen = legal_options[int(self.rng.choice(len(legal_options), p=probabilities))]
            _, cube_id, move_id, chosen_digest = chosen
            if int(sim.apply_single_update_step(cube_id, move_id)) != 1:
                raise RuntimeError("A previously legal macro proposal became illegal on replay.")
            if self._digest(sim.cube_position) != chosen_digest:
                raise RuntimeError("Macro proposal replay produced a different state.")
            macro.append((cube_id, move_id))
            local_states.add(chosen_digest)
            self.committed_macro_moves += 1

        if not macro:
            return None
        self.macros_completed += 1
        pos, surroundings, neighbours = _snapshot(sim)
        return tuple(macro), pos, surroundings, neighbours

    def _select(self) -> int:
        current = 0
        while True:
            node = self.nodes[current]
            viable_children = [child_id for child_id in node.children
                               if self.nodes[child_id].depth < self.args.max_depth]
            if node.depth >= self.args.max_depth or not viable_children:
                return current
            if len(node.children) < self.args.branching and len(self.nodes) < self.args.max_nodes:
                return current
            log_parent = math.log(max(1, node.visits))
            best_child = max(
                viable_children,
                key=lambda child_id: (
                    self.nodes[child_id].value_sum / max(1, self.nodes[child_id].visits)
                    + math.sqrt(2.0 * log_parent / max(1, self.nodes[child_id].visits))
                ),
            )
            current = best_child

    def _path_to(self, node_id: int) -> list[tuple[int, int]]:
        edges: list[tuple[tuple[int, int], ...]] = []
        current = node_id
        while current > 0:
            node = self.nodes[current]
            edges.append(node.edge_moves)
            current = node.parent
        moves = list(self.warm_moves)
        for edge in reversed(edges):
            moves.extend(edge)
        return moves

    def _record_best(self, node_id: int) -> None:
        candidate = self.nodes[node_id]
        best = self.nodes[self.best_node]
        if (candidate.exact_matches, -candidate.distance_sum, -candidate.command_count) <= (
            best.exact_matches, -best.distance_sum, -best.command_count
        ):
            return
        self.best_node = node_id
        elapsed = perf_counter() - self.started
        event = {
            "elapsed_seconds": elapsed,
            "node_id": node_id,
            "exact_matches": candidate.exact_matches,
            "cube_count": len(self.initial),
            "distance_sum": candidate.distance_sum,
            "wrong_target_occupants": candidate.wrong_target_occupants,
            "command_count": candidate.command_count,
            "proposals_so_far": self.proposals,
        }
        self.history.append(event)
        print(
            f"improved {candidate.exact_matches}/{len(self.initial)} exact, "
            f"commands={candidate.command_count}, proposals={self.proposals}, t={elapsed:.1f}s",
            flush=True,
        )

    def _backpropagate(self, node_id: int, reward: float) -> None:
        current = node_id
        while current >= 0:
            node = self.nodes[current]
            node.visits += 1
            node.value_sum += reward
            current = node.parent

    def run(self, moveset: Any) -> dict[str, Any]:
        while self._remaining() and len(self.nodes) < self.args.max_nodes:
            parent_id = self._select()
            parent = self.nodes[parent_id]
            if parent.depth >= self.args.max_depth:
                break
            generated = self._macro(parent, moveset)
            self.node_expansions += 1
            if generated is None:
                parent.visits += 1
                continue
            edge_moves, positions, surroundings, neighbours = generated
            digest = self._digest(positions)
            if digest in self.seen:
                self.duplicate_states += 1
                parent.visits += 1
                continue
            command_count = parent.command_count + len(edge_moves)
            if command_count > self.command_limit:
                parent.visits += 1
                continue
            self.seen.add(digest)
            metrics = self._metrics(positions)
            node = SearchNode(
                positions=positions,
                surroundings=surroundings,
                neighbours=neighbours,
                parent=parent_id,
                edge_moves=edge_moves,
                depth=parent.depth + 1,
                command_count=command_count,
                digest=digest,
                **metrics,
            )
            child_id = len(self.nodes)
            self.nodes.append(node)
            parent.children.append(child_id)
            self._record_best(child_id)
            self._backpropagate(child_id, node.reward)
        return {
            "best_node_id": self.best_node,
            "best_moves": self._path_to(self.best_node),
            "stats": {
                "proposals": self.proposals,
                "simulator_accepted_proposals": self.simulator_accepted,
                "simulator_rejected_proposals": self.simulator_rejected,
                "cycle_pruned_legal_proposals": self.cycle_pruned,
                "committed_macro_moves": self.committed_macro_moves,
                "macros_completed": self.macros_completed,
                "unique_states": len(self.seen),
                "duplicate_states_pruned": self.duplicate_states,
                "nodes_stored": len(self.nodes),
                "node_expansions": self.node_expansions,
                "distance_cache_entries": len(self.distance_cache),
            },
        }


def _replay(initial: np.ndarray, moves: list[tuple[int, int]]) -> np.ndarray:
    sim = ProgrammableCubes(initial.copy())
    for step, (cube_id, move_id) in enumerate(moves):
        if sim.apply_single_update_step(cube_id, move_id, step=step) != 1:
            raise RuntimeError(f"Independent replay rejected command {step}: {(cube_id, move_id)}")
    return sim.cube_position.copy()


def _target_metrics(positions: np.ndarray, cube_types: np.ndarray, targets: np.ndarray,
                    target_types: np.ndarray) -> dict[str, Any]:
    sets = [{tuple(map(int, p)) for p in targets[target_types == t]}
            for t in range(int(max(np.max(cube_types), np.max(target_types))) + 1)]
    exact = sum(tuple(map(int, positions[i])) in sets[int(cube_types[i])] for i in range(len(positions)))
    return {
        "correct_cubes": int(exact),
        "incorrect_cubes": int(len(positions) - exact),
        "match_percent": 100.0 * exact / len(positions),
        "all_positions_and_types_match_target": bool(exact == len(positions)),
    }


def _unique_output_dir(root: Path, scenario: str, seed: int) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path = root / f"global_configuration_mcts_{scenario}_seed_{seed}_{stamp}"
    path.mkdir(parents=False, exist_ok=False)
    return path


def run(args: argparse.Namespace) -> Path:
    started = perf_counter()
    os.chdir(ESA_DIR)
    source = args.warm_result or WARM_STARTS[args.problem]
    if not source.is_absolute():
        source = ROOT / source
    saved = json.loads(source.read_text(encoding="utf-8"))
    if str(saved.get("scenario", "")).lower() != args.problem.lower():
        raise ValueError("Warm-start scenario does not match --problem.")
    # Support both the original MCTS warm-start schema and the current
    # independently verified result objects produced by other planners.
    saved_best = saved.get("best_verified_official_result", saved.get("best"))
    if not isinstance(saved_best, dict):
        raise ValueError("Warm-start JSON has no supported best-result object.")
    warm_moves = _moves_from_chromosome(saved_best["chromosome"])

    udp = programmable_cubes_UDP(args.problem)
    data_dir = Path(udp.setup["path"])
    initial_path = data_dir / "Initial_Config.npy"
    target_path = data_dir / "Target_Config.npy"
    initial = np.asarray(np.load(initial_path), dtype=np.int64)
    cube_types = np.asarray(np.load(data_dir / "Initial_Cube_Types.npy"), dtype=np.int64)
    targets = np.asarray(np.load(target_path), dtype=np.int64)
    target_types = np.asarray(np.load(data_dir / "Target_Cube_Types.npy"), dtype=np.int64)
    command_limit = int(udp.setup["max_cmds"])
    if len(warm_moves) > command_limit:
        raise ValueError("Warm-start exceeds ESA's scenario command limit.")

    warm_positions = _replay(initial, warm_moves)
    saved_positions = np.asarray(saved_best["final_positions"], dtype=np.int64)
    if not np.array_equal(warm_positions, saved_positions):
        raise RuntimeError("Warm-start replay differs from the positions stored in its JSON.")
    warm_metrics = _target_metrics(warm_positions, cube_types, targets, target_types)
    saved_count = saved_best.get("correct_cubes", saved_best.get("correct_positions"))
    if saved_count is None or warm_metrics["correct_cubes"] != int(saved_count):
        raise RuntimeError("Warm-start type-aware target count differs from its JSON.")

    baseline_fitness = float(udp.fitness(_chromosome([]))[0])
    baseline_positions = np.asarray(udp.final_cube_positions, dtype=np.int64).copy()
    if not np.array_equal(baseline_positions, initial):
        raise RuntimeError("ESA baseline fitness did not start from Initial_Config.")
    warm_sim = ProgrammableCubes(warm_positions.copy())
    search = GlobalConfigurationMCTS(
        args, initial, cube_types, targets, target_types, warm_sim, warm_moves,
        command_limit, started
    )
    search.reference_distance = max(1, int(search.nodes[0].distance_sum))
    search.reference_wrong = max(1, int(search.nodes[0].wrong_target_occupants))
    search._refresh_root_reward()
    result = search.run(warm_sim.moveset)
    best_node = search.nodes[result["best_node_id"]]
    best_moves = result["best_moves"]
    if len(best_moves) != best_node.command_count or len(best_moves) > command_limit:
        raise RuntimeError("Best command count does not match its node or exceeds the ESA limit.")

    replay_started = perf_counter()
    final_positions = _replay(initial, best_moves)
    if not np.array_equal(final_positions, best_node.positions):
        raise RuntimeError("Independent replay positions differ from the selected MCTS state.")
    replay_seconds = perf_counter() - replay_started
    official_fitness = float(udp.fitness(_chromosome(best_moves))[0])
    fitness_positions = np.asarray(udp.final_cube_positions, dtype=np.int64)
    if not np.array_equal(fitness_positions, final_positions):
        raise RuntimeError("Official udp.fitness replay differs from independent replay.")
    replay_metrics = _target_metrics(final_positions, cube_types, targets, target_types)
    if replay_metrics["correct_cubes"] != best_node.exact_matches:
        raise RuntimeError("Final type-aware target score differs from the MCTS state score.")
    if int(search.simulator_accepted) + int(search.simulator_rejected) != int(search.proposals):
        raise RuntimeError("Proposal accounting does not balance.")

    output_root = args.output_root if args.output_root.is_absolute() else ROOT / args.output_root
    out_dir = _unique_output_dir(output_root, args.problem, args.seed)
    total_runtime = perf_counter() - started
    result_json = {
        "algorithm": "Global Configuration MCTS with legal coordinated macros",
        "scenario": args.problem,
        "seed": args.seed,
        "source_warm_result": str(source.resolve()),
        "initial_configuration": str(initial_path.resolve()),
        "target_configuration": str(target_path.resolve()),
        "cube_count": len(initial),
        "official_command_limit": command_limit,
        "parameters": {
            "time_limit_seconds": args.time_limit_seconds,
            "max_proposals": args.max_proposals,
            "max_nodes": args.max_nodes,
            "branching": args.branching,
            "macro_moves": args.macro_moves,
            "proposals_per_move": args.proposals_per_move,
            "max_depth": args.max_depth,
            "target_objective": "maximize exact occupied target cells with matching cube type",
            "temporary_correct_cube_relocation_allowed": True,
        },
        "initial": {
            "correct_cubes": int(_target_metrics(initial, cube_types, targets, target_types)["correct_cubes"]),
            "fitness": baseline_fitness,
        },
        "warm_start": {
            **warm_metrics,
            "commands": len(warm_moves),
            "fitness_in_source_json": float(saved_best["fitness"]),
            "replay_pass": True,
        },
        "best": {
            **replay_metrics,
            "commands": len(best_moves),
            "fitness": official_fitness,
            "chromosome": _chromosome(best_moves).tolist(),
            "final_positions": final_positions.tolist(),
            "distance_sum_guidance": int(best_node.distance_sum),
            "wrong_type_target_occupants": int(best_node.wrong_target_occupants),
        },
        "search_statistics": {
            **result["stats"],
            "proposals_accepted_by_official_simulator": int(search.simulator_accepted),
            "proposals_rejected_by_official_simulator": int(search.simulator_rejected),
            "acceptance_rate": search.simulator_accepted / max(1, search.proposals),
            "proposal_accounting_balanced": True,
            "official_fitness_calls": 2,
            "baseline_fitness_calls": 1,
            "final_verification_fitness_calls": 1,
        },
        "verification": {
            "independent_replay_pass": True,
            "all_replayed_moves_accepted": True,
            "positions_match_saved_best": True,
            "fitness_positions_match_independent_replay": True,
            "replay_seconds": replay_seconds,
            "fitness_matches_udp": True,
            "all_positions_and_types_match_target": replay_metrics["all_positions_and_types_match_target"],
        },
        "timing": {
            "total_seconds_including_replay_and_fitness": total_runtime,
            "elapsed_at_search_stop_seconds": total_runtime - replay_seconds,
        },
        "best_improvement_history": search.history,
    }
    (out_dir / f"{args.problem.lower()}_seed_{args.seed}.json").write_text(
        json.dumps(result_json, indent=2), encoding="utf-8"
    )
    print(
        f"{args.problem} seed={args.seed}: {replay_metrics['correct_cubes']}/{len(initial)} "
        f"({replay_metrics['match_percent']:.2f}%), fitness={official_fitness:.12f}, "
        f"commands={len(best_moves)}, proposals={search.proposals} "
        f"(accepted={search.simulator_accepted}, rejected={search.simulator_rejected}), "
        f"replay=PASS, full_target={replay_metrics['all_positions_and_types_match_target']}, "
        f"time={total_runtime:.1f}s, results={out_dir}",
        flush=True,
    )
    return out_dir


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
