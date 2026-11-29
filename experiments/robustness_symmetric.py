from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

CODE_ROOT = Path(__file__).resolve().parents[1]
if not (CODE_ROOT / "run_experiment.py").is_file():
    raise SystemExit(f"run_experiment.py not found beside experiments/: {CODE_ROOT}")
sys.path.insert(0, str(CODE_ROOT))
import run_experiment as baseline


METHODS = ["VIS", "IR", "Mean", "Pyramid", "Proposed", "NoReliability"]
SEEDS = [0, 1, 2]
SIGMAS = [0.05, 0.10]


def read_gray(archive: zipfile.ZipFile, path: str) -> np.ndarray:
    with Image.open(io.BytesIO(archive.read(path))) as image:
        array = np.asarray(image)
    if array.ndim == 3:
        if np.array_equal(array[..., 0], array[..., 1]) and np.array_equal(array[..., 0], array[..., 2]):
            array = array[..., 0]
        else:
            array = np.asarray(Image.fromarray(array).convert("L"))
    return array.astype(np.float64) / 255.0


def pair_key(pair: dict[str, str]) -> tuple[str, str, str]:
    return pair["pair_id"], pair["vis_sha256"], pair["ir_sha256"]


def load_pairs(index_path: Path, selected_scenes: set[str] | None, include_sequences: bool,
               selected_pair_ids: set[str] | None):
    with index_path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    pairs = []
    for row in rows:
        if row["valid_pair"] != "true":
            continue
        if not include_sequences and row["pair_type"] == "sequence":
            continue
        if selected_scenes and row["scene_id"] not in selected_scenes:
            continue
        if selected_pair_ids and row["pair_id"] not in selected_pair_ids:
            continue
        pairs.append(row)
    return pairs


def symmetric_degrade(vis, infrared, damaged_modality: str, sigma: float, seed: int):
    rng = np.random.default_rng(seed)
    noisy_vis, noisy_ir = vis.copy(), infrared.copy()
    target = noisy_vis if damaged_modality == "VIS" else noisy_ir
    target[:] = np.clip(target + rng.normal(0.0, sigma, size=target.shape), 0.0, 1.0)
    return noisy_vis, noisy_ir


def run(index_path: Path, archive_path: Path, output_dir: Path, selected_scenes: set[str] | None,
        include_sequences: bool, selected_pair_ids: set[str] | None = None):
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    pairs = load_pairs(index_path, selected_scenes, include_sequences, selected_pair_ids)
    if not pairs:
        raise ValueError("No valid pairs match the requested filters")

    rows = []
    with zipfile.ZipFile(archive_path) as archive:
        for pair in pairs:
            vis = read_gray(archive, pair["vis_path"])
            infrared = read_gray(archive, pair["ir_path"])
            if vis.shape != infrared.shape:
                raise ValueError(f"Index marked an unequal pair valid: {pair['scene_id']}")
            clean_outputs = {method: baseline.fuse(vis, infrared, method) for method in METHODS}
            for modality in ("IR", "VIS"):
                for sigma in SIGMAS:
                    for seed in SEEDS:
                        noisy_vis, noisy_ir = symmetric_degrade(vis, infrared, modality, sigma, seed)
                        for method in METHODS:
                            fused = baseline.fuse(noisy_vis, noisy_ir, method)
                            metrics = baseline.metrics(fused, vis, infrared, clean_outputs[method])
                            rows.append({
                                "pair_id": pair["pair_id"],
                                "scene_id": pair["scene_id"],
                                "sequence_id": pair["sequence_id"],
                                "frame_id": pair["frame_id"],
                                "pair_type": pair["pair_type"],
                                "vis_path": pair["vis_path"],
                                "ir_path": pair["ir_path"],
                                "vis_sha256": pair["vis_sha256"],
                                "ir_sha256": pair["ir_sha256"],
                                "width": pair["width"],
                                "height": pair["height"],
                                "damaged_modality": modality,
                                "noise_type": "gaussian_additive_zero_mean",
                                "sigma_normalized_0_1": sigma,
                                "seed": seed,
                                "method": method,
                                **metrics,
                            })

    fields = list(rows[0].keys())
    with (output_dir / "robustness_symmetric.csv").open("w", encoding="utf-8-sig", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "archive": str(archive_path),
        "archive_sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
        "index": str(index_path),
        "pair_count": len(pairs),
        "pair_ids": [pair["scene_id"] for pair in pairs],
        "methods": METHODS,
        "damaged_modalities": ["IR", "VIS"],
        "noise": "zero-mean Gaussian, added in float [0,1], clipped to [0,1]",
        "sigmas": SIGMAS,
        "seeds": SEEDS,
        "row_count": len(rows),
        "quality_metrics": ["source_ssim", "edge_mae", "entropy", "stability_ssim"],
        "aggregation": "Raw per-pair, per-seed rows; no scene/frame pooling in this file.",
    }
    (output_dir / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"pairs": len(pairs), "rows": len(rows), "csv": str(output_dir / "robustness_symmetric.csv")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Symmetric VIS/IR Gaussian-noise robustness test.")
    parser.add_argument("--index", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "dataset_index_pairid.csv")
    parser.add_argument("--archive", type=Path, required=True, help="Path to TNO_Image_Fusion_Dataset.zip (read-only input).")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--scenes", nargs="*", help="Optional scene IDs from dataset_index.csv")
    parser.add_argument("--pair-ids", nargs="*", help="Optional stable pair IDs from dataset_index_pairid.csv")
    parser.add_argument("--include-sequences", action="store_true", help="Include all sequence frames; usually use static scenes for independent-scene robustness summaries.")
    args = parser.parse_args()
    run(args.index, args.archive, args.out, set(args.scenes) if args.scenes else None,
        args.include_sequences, set(args.pair_ids) if args.pair_ids else None)


if __name__ == "__main__":
    main()
