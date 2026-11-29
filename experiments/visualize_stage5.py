from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, laplace

CODE_ROOT = Path(__file__).resolve().parents[1]
if not (CODE_ROOT / "run_experiment.py").is_file():
    raise SystemExit(f"run_experiment.py not found beside experiments/: {CODE_ROOT}")
sys.path.insert(0, str(CODE_ROOT))
import run_experiment as baseline

METHODS = ["VIS", "IR", "Mean", "Pyramid", "Proposed", "NoReliability"]
STRENGTHS = [("noise05", 0.05), ("noise10", 0.10)]
WEIGHT_PAIR_ID = "Triclobs_images__jeep_in_smoke"
TRADEOFF_PAIR_IDS = {"Triclobs_images__jeep_in_smoke", "Triclobs_images__barbed_wire_2"}
TEAM_SCENES = {"jeep_in_smoke", "barbed_wire_1", "barbed_wire_2"}


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def write_rows(path: Path, rows):
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_gray(archive: zipfile.ZipFile, path: str):
    with Image.open(io.BytesIO(archive.read(path))) as image:
        values = np.asarray(image.convert("L"), dtype=np.uint8)
    return values.astype(np.float64) / 255.0


def add_noise(vis, infrared, modality: str, sigma: float, seed: int):
    rng = np.random.default_rng(seed)
    damaged_vis, damaged_ir = vis.copy(), infrared.copy()
    target = damaged_vis if modality == "VIS" else damaged_ir
    target[:] = np.clip(target + rng.normal(0.0, sigma, size=target.shape), 0.0, 1.0)
    return damaged_vis, damaged_ir


def proposed_and_mean_detail_weight(vis, infrared):
    vis_noise = baseline.noise(vis)
    ir_noise = baseline.noise(infrared)
    smoothed_vis = gaussian_filter(vis, 0.65)
    smoothed_ir = gaussian_filter(infrared, 0.65)
    scales = [1.0, 2.0, 4.0]
    output = np.zeros_like(vis)
    weights = np.zeros_like(vis)
    for scale in scales:
        vis_base = gaussian_filter(smoothed_vis, scale)
        ir_base = gaussian_filter(smoothed_ir, scale)
        vis_detail = smoothed_vis - vis_base
        ir_detail = smoothed_ir - ir_base
        vis_energy = gaussian_filter(vis_detail * vis_detail, 1.0) / (vis_noise * vis_noise + 1e-4)
        ir_energy = gaussian_filter(ir_detail * ir_detail, 1.0) / (ir_noise * ir_noise + 1e-4)
        weight = vis_energy / (vis_energy + ir_energy + 1e-8)
        output += (vis_base + ir_base) / 2.0 + weight * vis_detail + (1.0 - weight) * ir_detail
        weights += weight
    return np.clip(output / len(scales), 0.0, 1.0), weights / len(scales)


def cluster_id(pair_id: str):
    parts = pair_id.split("__")
    if parts[-1].startswith("view_") and len(parts) >= 3:
        return "__".join(parts[:-1])
    return pair_id


def save_weight_figure(path: Path, vis, infrared, weight, fused, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(15, 4.5))
    axes[0].imshow(vis, cmap="gray", vmin=0.0, vmax=1.0)
    axes[0].set_title("VIS input")
    axes[1].imshow(infrared, cmap="gray", vmin=0.0, vmax=1.0)
    axes[1].set_title("LWIR input")
    weight_image = axes[2].imshow(weight, cmap="viridis", vmin=0.0, vmax=1.0)
    axes[2].set_title("VIS detail weight (mean of 3 scales)")
    fig.colorbar(weight_image, ax=axes[2], fraction=0.046, pad=0.04, label="VIS detail weight w")
    axes[3].imshow(fused, cmap="gray", vmin=0.0, vmax=1.0)
    axes[3].set_title("Proposed fusion")
    for axis in axes:
        axis.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_robustness(rows, destination: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grouped = defaultdict(list)
    for row in rows:
        pair_group = "team_original" if row["scene_id"] in TEAM_SCENES else "static_extension"
        grouped[(pair_group, cluster_id(row["pair_id"]), row["damaged_modality"], row["sigma_normalized_0_1"], row["method"])].append(float(row["source_ssim"]))
    cluster_means = {
        key: float(np.mean(values))
        for key, values in grouped.items()
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    colors = {"Mean": "#3366cc", "Pyramid": "#dd8833", "Proposed": "#228833", "NoReliability": "#cc6677", "VIS": "#777777", "IR": "#aa4499"}
    for axis, modality in zip(axes, ["IR", "VIS"]):
        for method in METHODS:
            values = []
            for sigma in [0.05, 0.10]:
                candidates = [value for (group, cluster, damaged, strength, name), value in cluster_means.items()
                              if group == "static_extension" and damaged == modality and float(strength) == sigma and name == method]
                values.append(float(np.mean(candidates)) if candidates else np.nan)
            axis.plot([0.05, 0.10], values, marker="o", linewidth=1.8, color=colors[method], label=method)
        axis.set_title(f"{modality} damaged")
        axis.set_xlabel("Gaussian noise sigma (normalized [0,1])")
        axis.set_xticks([0.05, 0.10])
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Mean source SSIM proxy (higher is better)")
    axes[1].legend(loc="best", fontsize=8)
    fig.suptitle("Symmetric single-modality noise robustness — static extension clusters")
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return cluster_means


def plot_tradeoff(noise_rows, efficiency_rows, destination: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    wanted_methods = ["Mean", "Pyramid", "Proposed", "NoReliability"]
    noise_means = defaultdict(list)
    for row in noise_rows:
        if row["pair_id"] in TRADEOFF_PAIR_IDS and row["damaged_modality"] == "IR" and float(row["sigma_normalized_0_1"]) == 0.10:
            noise_means[(row["pair_id"], row["method"])].append(float(row["source_ssim"]))
    efficiency = {(row["pair_id"], row["method"]): float(row["median_latency_ms"]) for row in efficiency_rows}
    fig, axis = plt.subplots(figsize=(8, 5.5))
    colors = {"Mean": "#3366cc", "Pyramid": "#dd8833", "Proposed": "#228833", "NoReliability": "#cc6677"}
    markers = {"Triclobs_images__jeep_in_smoke": "o", "Triclobs_images__barbed_wire_2": "s"}
    scenes = {"Triclobs_images__jeep_in_smoke": "jeep_in_smoke", "Triclobs_images__barbed_wire_2": "barbed_wire_2"}
    for pair_id in sorted(TRADEOFF_PAIR_IDS):
        for method in wanted_methods:
            latency = efficiency.get((pair_id, method))
            quality = noise_means.get((pair_id, method), [])
            if latency is None or not quality:
                continue
            score = float(np.mean(quality))
            axis.scatter(latency, score, color=colors[method], marker=markers[pair_id], s=65,
                         label=f"{method} — {scenes[pair_id]}")
            axis.annotate(f"{method}, {scenes[pair_id]}", (latency, score), xytext=(5, 4), textcoords="offset points", fontsize=7)
    axis.set_xlabel("Median single-image latency (ms), 640×480")
    axis.set_ylabel("Source SSIM proxy, IR sigma=0.10 (higher is better)")
    axis.set_title("Quality–latency trade-off on shared original scenes")
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def run(index_path: Path, archive_path: Path, noise_path: Path, efficiency_path: Path,
        output_dir: Path, seed: int, sigma: float):
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    index = read_csv(index_path)
    pair = next((row for row in index if row["pair_id"] == WEIGHT_PAIR_ID and row["valid_pair"] == "true"), None)
    if pair is None:
        raise ValueError(f"Reference pair not available in index: {WEIGHT_PAIR_ID}")
    noise_rows = read_csv(noise_path)
    efficiency_rows = read_csv(efficiency_path)

    validation = []
    with zipfile.ZipFile(archive_path) as archive:
        clean_vis = load_gray(archive, pair["vis_path"])
        clean_ir = load_gray(archive, pair["ir_path"])
        if clean_vis.shape != clean_ir.shape:
            raise ValueError("Reference image pair dimensions differ")
        for name, modality in [("weight_clean.png", "clean"), ("weight_ir_noise.png", "IR"), ("weight_vis_noise.png", "VIS")]:
            if modality == "clean":
                vis_input, ir_input = clean_vis.copy(), clean_ir.copy()
            else:
                vis_input, ir_input = add_noise(clean_vis, clean_ir, modality, sigma, seed)
            diagnostic_fused, weight = proposed_and_mean_detail_weight(vis_input, ir_input)
            baseline_fused = baseline.fuse(vis_input, ir_input, "Proposed")
            max_difference = float(np.max(np.abs(diagnostic_fused - baseline_fused)))
            if max_difference > 1e-12:
                raise ValueError(f"Diagnostic recomputation changed Proposed output: max diff={max_difference}")
            if weight.shape != clean_vis.shape or not np.isfinite(weight).all() or float(weight.min()) < 0 or float(weight.max()) > 1:
                raise ValueError(f"Invalid weight matrix for {name}")
            save_weight_figure(output_dir / name, vis_input, ir_input, weight, diagnostic_fused,
                               f"{modality} condition; seed={seed}, sigma={sigma if modality != 'clean' else 0.0:g}")
            validation.append({
                "case": modality,
                "pair_id": pair["pair_id"],
                "seed": seed if modality != "clean" else "not_used",
                "sigma_normalized_0_1": sigma if modality != "clean" else 0.0,
                "weight_mean": float(np.mean(weight)),
                "weight_median": float(np.median(weight)),
                "weight_p10": float(np.percentile(weight, 10)),
                "weight_p90": float(np.percentile(weight, 90)),
                "weight_min": float(np.min(weight)),
                "weight_max": float(np.max(weight)),
                "diagnostic_vs_baseline_max_abs_difference": max_difference,
            })

    cluster_means = plot_robustness(noise_rows, output_dir / "robustness_comparison.png")
    plot_tradeoff(noise_rows, efficiency_rows, output_dir / "efficiency_quality_tradeoff.png")
    validation_path = output_dir / "visualization_validation.csv"
    write_rows(validation_path, validation)
    report = {
        "index": str(index_path),
        "archive": str(archive_path),
        "noise_csv": str(noise_path),
        "efficiency_csv": str(efficiency_path),
        "reference_pair_id": WEIGHT_PAIR_ID,
        "weight_visualization": "mean of the three per-scale VIS detail weights; not total source contribution",
        "weight_cases": validation,
        "weight_computation_output_equivalence_tolerance": 1e-12,
        "robustness_plot_scope": "static extension clusters only; repeated views grouped by scene cluster; equal cluster weighting",
        "efficiency_quality_plot_scope": "two original 640x480 scenes shared with the efficiency benchmark; Ssrc proxy under IR sigma 0.10 versus per-scene median latency",
        "weight_change_is_visualized_not_assumed_beneficial": True,
    }
    (output_dir / "run.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"cases": len(validation), "outputs": sorted(path.name for path in output_dir.iterdir()), "weight_means": {row['case']: round(row['weight_mean'], 5) for row in validation}}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Stage 5 visualization from existing robustness/efficiency CSVs.")
    parser.add_argument("--index", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "dataset_index_pairid.csv")
    parser.add_argument("--archive", type=Path, required=True, help="Path to TNO_Image_Fusion_Dataset.zip (read-only input).")
    parser.add_argument("--noise-csv", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "robustness_symmetric_corrected" / "robustness_symmetric.csv")
    parser.add_argument("--efficiency-csv", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "stage4_efficiency_v1" / "efficiency.csv")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sigma", type=float, default=0.10)
    args = parser.parse_args()
    run(args.index, args.archive, args.noise_csv, args.efficiency_csv, args.out, args.seed, args.sigma)


if __name__ == "__main__":
    main()
