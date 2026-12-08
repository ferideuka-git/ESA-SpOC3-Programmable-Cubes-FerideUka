"""Apply and independently verify group-window replacement proposals.

This utility never modifies its source result or proposal summary. It saves a
new result only after official replay from Initial and UDP fitness agree.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
ESA_DIR = ROOT / "SpOC3-main" / "Challenge 3 Programmable Cubes"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ESA_DIR))

import occupied_target_chain_planner as replay_tools  # noqa: E402
from programmable_cubes_UDP import ProgrammableCubes, programmable_cubes_UDP  # noqa: E402


def verify(source_path: Path, proposal_path: Path, output_dir: Path) -> Path:
    output_dir = output_dir.expanduser()
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir = output_dir.resolve()
    source_doc = json.loads(source_path.read_text(encoding="utf-8"))
    source = source_doc.get("best_verified_official_result", source_doc.get("best", source_doc))
    proposal = json.loads(proposal_path.read_text(encoding="utf-8"))
    problem = str(source["scenario"])
    if str(proposal.get("scenario", "")).lower() != problem.lower():
        raise ValueError("Proposal scenario does not match the source result")
    moves = replay_tools.parse_chromosome(source["chromosome"], 1000000)
    replacements = [r for r in proposal.get("tested_windows", [])
                    if r.get("route") is not None
                    and len(r["route"]) < int(r["old_length"])]
    replacements.sort(key=lambda x: int(x["start"]))
    for left, right in zip(replacements, replacements[1:]):
        if int(left["end"]) > int(right["start"]):
            raise ValueError("Proposed rewrite windows overlap")
    saved = sum(int(r["old_length"]) - len(r["route"]) for r in replacements)
    rewritten = list(moves)
    for row in reversed(replacements):
        rewritten[int(row["start"]):int(row["end"])] = [tuple(x) for x in row["route"]]

    os.chdir(ESA_DIR)
    udp = programmable_cubes_UDP(problem)
    data_dir = Path(udp.setup["path"])
    initial = np.asarray(np.load(data_dir / "Initial_Config.npy"), dtype=np.int64)
    cube_types = np.asarray(np.load(data_dir / "Initial_Cube_Types.npy"), dtype=np.int64)
    targets = np.asarray(np.load(data_dir / "Target_Config.npy"), dtype=np.int64)
    target_types = np.asarray(np.load(data_dir / "Target_Cube_Types.npy"), dtype=np.int64)
    if len(rewritten) > int(udp.setup["max_cmds"]):
        raise ValueError("Rewritten path exceeds the official command limit")
    sim = ProgrammableCubes(initial.copy())
    for step, (cube_id, move_id) in enumerate(rewritten):
        if int(sim.apply_single_update_step(cube_id, move_id, step=step)) != 1:
            raise ValueError(f"Official simulator rejected command {step}")
    positions = np.asarray(sim.cube_position, dtype=np.int64)
    saved_positions = np.asarray(source["final_positions"], dtype=np.int64)
    if not np.array_equal(positions, saved_positions):
        raise ValueError("Rewritten path final positions differ from source")
    fitness_raw = udp.fitness(replay_tools.make_chromosome(rewritten))
    fitness = float(np.asarray(fitness_raw).reshape(-1)[0])
    udp_positions = np.asarray(udp.final_cube_positions, dtype=np.int64)
    if not np.array_equal(positions, udp_positions):
        raise ValueError("Independent replay positions differ from udp.fitness positions")
    target_sets = replay_tools.make_target_sets(
        targets, target_types, int(max(cube_types.max(), target_types.max())) + 1)
    count = replay_tools.exact_matches(positions, cube_types, target_sets)
    if count != int(source.get("correct_cubes", count)):
        raise ValueError("Exact typed-target count changed unexpectedly")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{problem.lower()}_group_shortened_{stamp}.json"
    payload = {
        "algorithm": "exact mixed-cube segment rewriting",
        "scenario": problem,
        "source_result": str(source_path.resolve()),
        "proposal_summary": str(proposal_path.resolve()),
        "correct_cubes": count,
        "incorrect_cubes": len(cube_types) - count,
        "all_positions_and_types_match_target": count == len(cube_types),
        "source_commands": len(moves),
        "commands": len(rewritten),
        "commands_removed": saved,
        "official_command_limit": int(udp.setup["max_cmds"]),
        "fitness": fitness,
        "chromosome": replay_tools.make_chromosome(rewritten).tolist(),
        "final_positions": positions.tolist(),
        "replay_status": "PASS",
        "independent_replay": True,
        "accepted_commands": len(rewritten),
        "saved_positions_match": True,
        "udp_positions_match": True,
        "fitness_matches_udp": True,
        "rewritten_segments": [
            {"start": int(r["start"]), "end": int(r["end"]),
             "old_length": int(r["old_length"]), "new_length": len(r["route"]),
             "route": r["route"]} for r in replacements],
    }
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))
    print(json.dumps({"result": str(output_path), "placements": count,
                      "commands": len(rewritten), "commands_removed": saved,
                      "fitness": fitness, "replay": "PASS"}, indent=2))
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--proposals", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    verify(args.source, args.proposals, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
