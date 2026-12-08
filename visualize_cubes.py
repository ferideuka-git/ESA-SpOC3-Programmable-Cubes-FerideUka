"""Standalone 3D comparison and replay viewer for ESA cube scenarios.

Examples:
    python visualize_cubes.py --problem ISS --result results/.../iss_seed_52123.json
    python visualize_cubes.py --problem JWST --result results/.../jwst_seed_52123.json --animate
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent
ESA_CHALLENGE_DIR = PROJECT_DIR / "SpOC3-main" / "Challenge 3 Programmable Cubes"
PROBLEMS = ("ISS", "JWST", "Enterprise")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Display ESA initial, target, and optimized cube configurations in 3D."
    )
    parser.add_argument("--problem", choices=PROBLEMS, required=True)
    parser.add_argument(
        "--result",
        type=Path,
        default=None,
        help="Optimization result JSON; without it, the final panel shows the initial state.",
    )
    parser.add_argument(
        "--animate",
        action="store_true",
        help="Replay the saved chromosome in the final panel as an animation.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Save the static comparison as a PNG at this path.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not open a desktop plotting window (useful when saving PNGs).",
    )
    args = parser.parse_args(argv)
    if args.animate and args.result is None:
        parser.error("--animate requires --result with a saved chromosome")
    return args


def _configuration(problem: str) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with (ESA_CHALLENGE_DIR / "problems" / f"{problem}.json").open(encoding="utf-8") as source:
        setup = json.load(source)
    data_dir = ESA_CHALLENGE_DIR / setup["path"]
    initial = np.load(data_dir / "Initial_Config.npy")
    initial_types = np.load(data_dir / "Initial_Cube_Types.npy")
    target = np.load(data_dir / "Target_Config.npy")
    target_types = np.load(data_dir / "Target_Cube_Types.npy")
    return setup, initial, initial_types, target, target_types


def _type_match_flags(
    positions: np.ndarray,
    cube_types: np.ndarray,
    target_positions: np.ndarray,
    target_types: np.ndarray,
) -> np.ndarray:
    target_sets = [
        {tuple(map(int, p)) for p in target_positions[target_types == cube_type]}
        for cube_type in range(int(target_types.max()) + 1)
    ]
    return np.asarray(
        [tuple(map(int, positions[i])) in target_sets[int(cube_types[i])] for i in range(len(positions))],
        dtype=bool,
    )


def _load_result(
    result_path: Path | None,
    problem: str,
    initial: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any] | None, np.ndarray | None]:
    if result_path is None:
        return initial.copy(), None, None
    path = result_path if result_path.is_absolute() else PROJECT_DIR / result_path
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("scenario", problem).lower() != problem.lower():
        raise ValueError(
            f"Result scenario {result.get('scenario')!r} does not match {problem}."
        )
    best = result.get("best", {})
    if "final_positions" not in best:
        raise ValueError("The result JSON has no best.final_positions array.")
    final_positions = np.asarray(best["final_positions"], dtype=np.int64)
    if final_positions.shape != initial.shape:
        raise ValueError(
            f"Saved final positions have shape {final_positions.shape}; expected {initial.shape}."
        )
    chromosome = (
        np.asarray(best["chromosome"], dtype=np.int64)
        if "chromosome" in best
        else None
    )
    return final_positions, result, chromosome


def _replay_states(
    initial: np.ndarray,
    expected_final: np.ndarray,
    chromosome: np.ndarray,
    max_frames: int = 240,
) -> tuple[list[np.ndarray], list[int]]:
    """Replay every stored move legally, saving a bounded number of display frames."""
    if not ESA_CHALLENGE_DIR.is_dir():
        raise FileNotFoundError(f"Could not find the ESA challenge directory: {ESA_CHALLENGE_DIR}")
    sys.path.insert(0, str(ESA_CHALLENGE_DIR))
    from programmable_cubes_UDP import ProgrammableCubes  # noqa: PLC0415

    marker = np.flatnonzero(chromosome == -1)
    if len(marker) == 0 or int(marker[0]) % 2 != 0:
        raise ValueError("Saved chromosome does not have ESA's pair-aligned -1 terminator.")
    command_count = int(marker[0] // 2)
    stride = max(1, math.ceil(max(command_count, 1) / max_frames))
    simulator = ProgrammableCubes(initial.copy())
    states = [initial.copy()]
    command_indices = [0]
    for index in range(command_count):
        cube_id = int(chromosome[2 * index])
        move_id = int(chromosome[2 * index + 1])
        accepted = simulator.apply_single_update_step(cube_id, move_id, step=index)
        if accepted != 1:
            raise RuntimeError(f"Saved command {index} was rejected during visualization replay.")
        if (index + 1) % stride == 0 or index + 1 == command_count:
            states.append(simulator.cube_position.copy())
            command_indices.append(index + 1)
    if not np.array_equal(simulator.cube_position, expected_final):
        raise RuntimeError("Visualization replay does not match best.final_positions in the JSON.")
    return states, command_indices


def _draw_panel(
    axis: Any,
    positions: np.ndarray,
    cube_types: np.ndarray,
    colours: list[str],
    title: str,
    limits: tuple[tuple[float, float], ...],
    correct_flags: np.ndarray | None = None,
    marker_size: float = 18.0,
) -> None:
    axis.clear()
    for cube_type in range(len(colours)):
        selected = np.flatnonzero(cube_types == cube_type)
        if selected.size == 0:
            continue
        group = positions[selected]
        if correct_flags is None:
            edge_colours: Any = "black"
            line_width = 0.25
        else:
            edge_colours = ["limegreen" if correct_flags[index] else "crimson" for index in selected]
            line_width = 0.8
        axis.scatter(
            group[:, 0],
            group[:, 1],
            group[:, 2],
            s=marker_size,
            c=colours[cube_type],
            edgecolors=edge_colours,
            linewidths=line_width,
            depthshade=False,
        )
    axis.set_title(title)
    axis.set_xlabel("X")
    axis.set_ylabel("Y")
    axis.set_zlabel("Z")
    axis.set_xlim(*limits[0])
    axis.set_ylim(*limits[1])
    axis.set_zlim(*limits[2])
    axis.set_box_aspect([max(1.0, hi - lo) for lo, hi in limits])
    axis.view_init(elev=22, azim=-58)


def show_comparison(
    problem: str,
    result_path: Path | None = None,
    animate: bool = False,
    output_path: Path | None = None,
    show: bool = True,
) -> Path | None:
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    setup, initial, initial_types, target, target_types = _configuration(problem)
    final, result, chromosome = _load_result(result_path, problem, initial)
    colors = setup["colours"]
    correct = _type_match_flags(final, initial_types, target, target_types)
    correct_count = int(correct.sum())
    incorrect_count = len(final) - correct_count

    all_points = np.concatenate([initial, target, final], axis=0)
    lo = all_points.min(axis=0) - 1
    hi = all_points.max(axis=0) + 1
    limits = tuple((float(lo[i]), float(hi[i])) for i in range(3))
    marker_size = max(3.5, 18.0 - len(initial) / 120.0)

    figure = plt.figure(figsize=(17, 6.5))
    axes = [figure.add_subplot(1, 3, i + 1, projection="3d") for i in range(3)]
    _draw_panel(axes[0], initial, initial_types, colors, f"{problem}: Initial", limits, marker_size=marker_size)
    _draw_panel(axes[1], target, target_types, colors, f"{problem}: Target", limits, marker_size=marker_size)
    result_label = "Initial (no result)" if result is None else "Optimized final"
    final_title = f"{problem}: {result_label} — {correct_count}/{len(final)} correct"
    _draw_panel(
        axes[2], final, initial_types, colors, final_title, limits,
        correct_flags=correct, marker_size=marker_size,
    )

    legend_handles = [
        Patch(facecolor=colors[t], edgecolor="black", label=f"Cube type {t}")
        for t in range(len(colors))
    ]
    legend_handles.extend(
        [
            Line2D([0], [0], marker="o", color="white", markerfacecolor="gray",
                   markeredgecolor="limegreen", label="Correct type and target position", markersize=8),
            Line2D([0], [0], marker="o", color="white", markerfacecolor="gray",
                   markeredgecolor="crimson", label="Not in a matching target position", markersize=8),
        ]
    )
    figure.legend(handles=legend_handles, loc="lower center", ncol=min(6, len(legend_handles)))
    figure.suptitle(
        f"{problem} — {correct_count} cubes correctly placed; {incorrect_count} not yet correct",
        fontsize=14,
    )
    figure.tight_layout(rect=(0, 0.12, 1, 0.94))

    if animate:
        if chromosome is None:
            raise ValueError("The selected result does not contain a chromosome to replay.")
        states, command_indices = _replay_states(initial, final, chromosome)
        if show:
            def update(frame: int) -> tuple[Any, ...]:
                state = states[frame]
                frame_correct = _type_match_flags(state, initial_types, target, target_types)
                _draw_panel(
                    axes[2], state, initial_types, colors,
                    f"{problem}: after {command_indices[frame]} accepted commands — "
                    f"{int(frame_correct.sum())}/{len(state)} correct",
                    limits, correct_flags=frame_correct, marker_size=marker_size,
                )
                return tuple(axes)

            animation = FuncAnimation(
                figure,
                update,
                frames=len(states),
                interval=250,
                blit=False,
                repeat=False,
            )
            # Keep the animation alive until the interactive window is closed.
            _ = animation
        else:
            print(
                f"Validated {len(command_indices) - 1} replay frames for {problem}; "
                "omit --no-show to play the animation."
            )

    if output_path is not None:
        destination = output_path if output_path.is_absolute() else PROJECT_DIR / output_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=150, bbox_inches="tight")
        print(f"Saved 3D comparison to: {destination}")
    print(
        f"{problem}: {correct_count}/{len(final)} cubes match both a target position and type; "
        f"{incorrect_count} do not."
    )
    if result is not None:
        print(f"Fitness from saved result: {result.get('best', {}).get('fitness')}")
    if show:
        plt.show()
    else:
        plt.close(figure)
    return output_path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    show_comparison(
        problem=args.problem,
        result_path=args.result,
        animate=args.animate,
        output_path=args.output,
        show=not args.no_show,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
