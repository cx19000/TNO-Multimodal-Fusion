"""Single-pair demo for the TNO VIS/LWIR fusion project.

Reads ONE VIS/LWIR pair that ships with the repository, calls the four
methods already defined in ``run_experiment.py``, and writes one readable
comparison figure plus a short JSON summary.

Scope and non-claims
--------------------
* Exactly one scene folder, one image pair, no degradation conditions.
* No Ssrc / Eedge / entropy / Sstab is computed or reported: a single pair
  cannot support any project-level statement.
* The figure is annotated as a demo. It is not evidence of overall
  performance, and it must not be quoted as a result of the experiments.

The fusion functions are imported from ``run_experiment.py``; this script
does not re-implement or modify any algorithm.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

# Scene folder -> (VIS filename, LWIR filename), matching run_experiment.PAIRS.
SCENES = {
    "jeep_in_smoke": ("VIS_R.bmp", "LWIR_B.bmp"),
    "barbed_wire_1": ("R_Vis.tif", "B_LWIR.tif"),
    "barbed_wire_2": ("a_VIS-MarnehNew_24RGB_1110.tif", "c_LWIR-MarnehNew_24RGB_1110.tif"),
}

# Order matters for the figure: sources first, then the three fusion outputs.
DEMO_METHODS = ["VIS", "IR", "Mean", "Pyramid", "Proposed"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one VIS/LWIR pair through the project's fusion methods and save a comparison figure.",
        epilog="Demo only: one image pair, no degradation matrix, no aggregate metrics.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory holding <scene>/<vis> and <scene>/<lwir>. Default: <script dir>/data",
    )
    parser.add_argument(
        "--scene",
        default="jeep_in_smoke",
        choices=sorted(SCENES),
        help="Scene folder to use (default: jeep_in_smoke)",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output directory. Must not exist, or must be empty. Existing results are never overwritten.",
    )
    parser.add_argument(
        "--code-root",
        type=Path,
        default=None,
        help="Directory containing run_experiment.py. Default: the directory of this script.",
    )
    parser.add_argument("--dpi", type=int, default=140, help="Figure resolution (default: 140)")
    return parser.parse_args()


def resolve_code_root(explicit: Path | None) -> Path:
    root = explicit if explicit is not None else Path(__file__).resolve().parent
    if not (root / "run_experiment.py").is_file():
        raise SystemExit(
            f"run_experiment.py not found in {root}. "
            "Place demo.py next to run_experiment.py, or pass --code-root."
        )
    return root


def resolve_data_dir(explicit: Path | None) -> Path:
    return explicit if explicit is not None else Path(__file__).resolve().parent / "data"


def ensure_empty_target(out_dir: Path) -> None:
    """Refuse to touch anything that already holds files."""
    if out_dir.exists():
        if not out_dir.is_dir():
            raise SystemExit(f"Output path exists and is not a directory: {out_dir}")
        if any(out_dir.iterdir()):
            raise SystemExit(
                f"Refusing to write into a non-empty directory: {out_dir}\n"
                "Choose a new --out path; existing results are never overwritten."
            )
    out_dir.mkdir(parents=True, exist_ok=True)


def main() -> int:
    args = parse_args()

    code_root = resolve_code_root(args.code_root)
    data_dir = resolve_data_dir(args.data_dir)
    scene = args.scene
    vis_name, ir_name = SCENES[scene]

    vis_path = data_dir / scene / vis_name
    ir_path = data_dir / scene / ir_name
    for path in (vis_path, ir_path):
        if not path.is_file():
            raise SystemExit(f"Missing input image: {path}")

    # Import after argument handling so --help works without the baseline present.
    sys.path.insert(0, str(code_root))
    import run_experiment as baseline  # noqa: E402  (path must be set first)

    vis = baseline.read(vis_path)
    ir = baseline.read(ir_path)
    if vis.shape != ir.shape:
        raise SystemExit(f"VIS and LWIR differ in shape: {vis.shape} vs {ir.shape}")

    ensure_empty_target(args.out)

    fused = {method: baseline.fuse(vis, ir, method) for method in DEMO_METHODS}

    import matplotlib.pyplot as plt  # noqa: E402  (backend already set to Agg)

    height, width = vis.shape
    fig, axes = plt.subplots(1, len(DEMO_METHODS), figsize=(16, 3.6))
    for axis, method in zip(axes, DEMO_METHODS):
        axis.imshow(fused[method], cmap="gray", vmin=0.0, vmax=1.0)
        axis.set_title(method, fontsize=11)
        axis.axis("off")
    fig.suptitle(
        f"Single-pair demo: {scene} ({width}x{height} px, one VIS/LWIR pair, no degradation)",
        fontsize=12,
    )
    fig.text(
        0.5,
        0.015,
        "Demo example only - one image pair, no aggregate metrics, not evidence of overall performance.",
        ha="center",
        fontsize=9,
        style="italic",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))

    figure_name = f"{scene}_demo.png"
    fig.savefig(args.out / figure_name, dpi=args.dpi)
    plt.close(fig)

    summary = {
        "demo": True,
        "note": (
            "Single-pair demo. One scene, one VIS/LWIR pair, no degradation conditions, "
            "no aggregate metrics. Not evidence of overall performance."
        ),
        "scene": scene,
        "vis_file": vis_name,
        "ir_file": ir_name,
        "width": int(width),
        "height": int(height),
        "methods": DEMO_METHODS,
        "figure": figure_name,
        "dpi": args.dpi,
        "metrics_computed": False,
    }
    summary_path = args.out / f"{scene}_demo.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps({"status": "ok", "scene": scene, "size": f"{width}x{height}", "figure": str(args.out / figure_name), "summary": str(summary_path)}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
