"""Sample-check precondition filtering against official simulator transitions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
ESA_DIR = ROOT / "SpOC3-main" / "Challenge 3 Programmable Cubes"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ESA_DIR))

import two_scaffold_route_search as routes  # noqa: E402
import scaffold_mobility_search as clones  # noqa: E402
from programmable_cubes_UDP import ProgrammableCubes  # noqa: E402


def audit(result_path: Path, sample_cube_count: int = 8) -> dict:
    doc = json.loads(result_path.read_text(encoding="utf-8"))
    result = doc.get("best_verified_official_result", doc.get("best", doc))
    positions = np.asarray(result["final_positions"], dtype=np.int64)
    scenario = str(result.get("scenario", doc.get("scenario", "")))
    if not scenario:
        raise ValueError("Could not determine scenario from result JSON")
    initial = np.load(ESA_DIR / "data" / scenario / "Initial_Config.npy").astype(np.int64)
    chromosome = result["chromosome"]
    moves = [(int(chromosome[i]), int(chromosome[i + 1]))
             for i in range(0, len(chromosome) - 1, 2)
             if int(chromosome[i]) >= 0]
    prefix = min(400, len(moves))
    prefix_sim = ProgrammableCubes(initial.copy())
    for step, (cube, move) in enumerate(moves[:prefix]):
        if int(prefix_sim.apply_single_update_step(cube, move, step=step)) != 1:
            raise ValueError(f"source replay rejected prefix command {step}")
    states = {
        "initial": ProgrammableCubes(initial.copy()),
        "prefix": prefix_sim,
        "final": ProgrammableCubes(positions.copy()),
    }
    rng = np.random.default_rng(52123)
    reports = []
    for label, sim in states.items():
        ids = np.sort(rng.choice(len(sim.cube_position),
                                 size=min(sample_cube_count, len(sim.cube_position)),
                                 replace=False))
        checked = legal = inverse_restored = 0
        before = sim.cube_position.copy()
        for cube in map(int, ids):
            for move in range(6):
                predicted, reason = routes._reason(sim, cube, move)
                trial = clones._clone_simulator(sim)
                actual = int(trial.apply_single_update_step(cube, move)) == 1
                checked += 1
                if bool(predicted) != actual:
                    raise AssertionError(
                        f"predicate mismatch at {label}: cube={cube}, move={move}, reason={reason}"
                    )
                if actual:
                    legal += 1
                    inverse = int(trial.apply_single_update_step(cube, move ^ 1))
                    if inverse == 1 and np.array_equal(trial.cube_position, before):
                        caches_equal = all(
                            sorted(map(int, np.asarray(getattr(trial, name)[i]).tolist()))
                            == sorted(map(int, np.asarray(getattr(sim, name)[i]).tolist()))
                            for name in ("cube_neighbours", "cube_surroundings")
                            for i in range(len(before))
                        )
                        if not caches_equal:
                            raise AssertionError("inverse restored coordinates but not simulator caches")
                        inverse_restored += 1
        if not np.array_equal(sim.cube_position, before):
            raise AssertionError("sampling mutated the source simulator")
        reports.append({"state": label, "proposals_checked": checked,
                        "legal_by_official_simulator": legal,
                        "inverse_moves_restored_full_state": inverse_restored})
    result_doc = {"scenario": scenario, "result": str(result_path.resolve()),
                  "predicate_equivalence": "PASS", "sampled_states": reports}
    print(json.dumps(result_doc, indent=2))
    return result_doc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--sample-cubes", type=int, default=8)
    args = parser.parse_args()
    audit(args.result, args.sample_cubes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
