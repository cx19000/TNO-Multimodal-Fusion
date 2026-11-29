from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import statistics
import sys
import time
import zipfile
from pathlib import Path

for variable in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[variable] = "1"

import numpy as np
from PIL import Image

CODE_ROOT = Path(__file__).resolve().parents[1]
if not (CODE_ROOT / "run_experiment.py").is_file():
    raise SystemExit(f"run_experiment.py not found beside experiments/: {CODE_ROOT}")
sys.path.insert(0, str(CODE_ROOT))
import run_experiment as baseline


METHODS = ["Mean", "Pyramid", "Proposed", "NoReliability"]
PAIR_IDS = [
    "Triclobs_images__Bosnia",
    "Triclobs_images__barbed_wire_2",
    "Triclobs_images__jeep_in_smoke",
    "Triclobs_images__soldier_behind_smoke",
    "Triclobs_images__square_with_houses",
]
WIDTH = 640
HEIGHT = 480
WARMUP_RUNS = 20
MEASURED_RUNS = 100


def load_pairs(index_path: Path, pair_ids: set[str]):
    with index_path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    mapping = {row["pair_id"]: row for row in rows if row["pair_type"] == "static" and row["valid_pair"] == "true"}
    missing = pair_ids - set(mapping)
    if missing:
        raise ValueError(f"Pair IDs missing from valid static index: {sorted(missing)}")
    selected = [mapping[pair_id] for pair_id in PAIR_IDS]
    for row in selected:
        if (int(row["width"]), int(row["height"])) != (WIDTH, HEIGHT):
            raise ValueError(f"Unexpected input size for {row['pair_id']}: {row['width']}x{row['height']}")
    return selected


def read_gray(archive: zipfile.ZipFile, path: str) -> np.ndarray:
    with Image.open(io.BytesIO(archive.read(path))) as image:
        gray = image.convert("L")
        array = np.asarray(gray, dtype=np.uint8)
    if array.shape != (HEIGHT, WIDTH):
        raise ValueError(f"Unexpected decoded dimensions for {path}: {array.shape}")
    return array.astype(np.float64) / 255.0


def append_rows(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    exists = path.exists()
    with path.open("a", encoding="utf-8-sig", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)
        destination.flush()
        os.fsync(destination.fileno())


def summarize(raw_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[float]] = {}
    metadata = {}
    for row in raw_rows:
        key = (str(row["pair_id"]), str(row["method"]))
        grouped.setdefault(key, []).append(float(row["latency_ms"]))
        metadata[key] = row
    results = []
    for key, values in sorted(grouped.items()):
        if len(values) != MEASURED_RUNS:
            raise ValueError(f"Expected {MEASURED_RUNS} timings for {key}, got {len(values)}")
        median = float(np.median(values))
        q1, q3 = np.percentile(values, [25, 75], method="linear")
        p90 = float(np.percentile(values, 90, method="linear"))
        row = metadata[key]
        results.append({
            "pair_id": key[0], "scene_id": row["scene_id"], "method": key[1],
            "width": WIDTH, "height": HEIGHT, "input_dtype": "float64",
            "measured_runs": len(values), "median_latency_ms": median,
            "p90_latency_ms": p90, "iqr_latency_ms": float(q3 - q1),
            "equivalent_fps_single_image": 1000.0 / median,
            "model_parameters": "not_applicable_traditional_filtering",
            "flops": "not_measured_not_comparable_for_this_classical_pipeline",
            "gpu_memory": "not_applicable_cpu_run",
        })
    return results


def save_plot(summary_rows: list[dict[str, object]], destination: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    methods = METHODS
    scenes = list(dict.fromkeys(str(row["scene_id"]) for row in summary_rows))
    width = 0.18
    offsets = np.linspace(-1.5, 1.5, len(methods)) * width
    for method_index, method in enumerate(methods):
        latencies = [next(float(r["median_latency_ms"]) for r in summary_rows if r["scene_id"] == scene and r["method"] == method) for scene in scenes]
        p90 = [next(float(r["p90_latency_ms"]) for r in summary_rows if r["scene_id"] == scene and r["method"] == method) for scene in scenes]
        positions = np.arange(len(scenes)) + offsets[method_index]
        axes[0].bar(positions, latencies, width=width, label=method)
        axes[1].bar(positions, p90, width=width, label=method)
    axes[0].set_xticks(np.arange(len(scenes)), scenes, rotation=35, ha="right")
    axes[0].set_ylabel("Median single-image latency (ms)")
    axes[0].set_title("Fixed 640×480 inputs")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend()
    axes[1].set_xticks(np.arange(len(scenes)), scenes, rotation=35, ha="right")
    axes[1].set_ylabel("P90 single-image latency (ms)")
    axes[1].set_title("P90 latency by scene and method")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def run(index_path: Path, archive_path: Path, output_dir: Path, pair_ids: set[str], resume: bool) -> None:
    if output_dir.exists() and any(output_dir.iterdir()) and not resume:
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    visualization_dir = output_dir / "visualization"
    visualization_dir.mkdir(exist_ok=True)
    raw_path = output_dir / "benchmark_raw.csv"
    summary_path = output_dir / "efficiency.csv"
    metadata_path = output_dir / "run.json"

    pairs = load_pairs(index_path, pair_ids)
    archive_sha256 = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    index_sha256 = hashlib.sha256(index_path.read_bytes()).hexdigest()
    config = {
        "archive_sha256": archive_sha256, "index_sha256": index_sha256,
        "pair_ids": [row["pair_id"] for row in pairs], "methods": METHODS,
        "width": WIDTH, "height": HEIGHT, "warmup_runs": WARMUP_RUNS,
        "measured_runs_per_pair_method": MEASURED_RUNS,
        "thread_environment": {name: os.environ[name] for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]},
        "clock": "time.perf_counter_ns; per-call wall latency; input decode outside timed region",
    }
    raw_rows = []
    completed = set()
    if resume and raw_path.exists():
        if not metadata_path.exists():
            raise ValueError("Cannot resume without matching run.json config")
        old_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if old_metadata.get("checkpoint_config") != config:
            raise ValueError("Existing benchmark checkpoint config differs; refusing mixed results")
        with raw_path.open(encoding="utf-8-sig", newline="") as source:
            raw_rows = list(csv.DictReader(source))
        completed = {(row["pair_id"], row["method"]) for row in raw_rows}

    raw_fields = ["pair_id", "scene_id", "method", "run_index", "latency_ms", "width", "height", "input_dtype"]
    with zipfile.ZipFile(archive_path) as archive:
        for pair in pairs:
            vis = read_gray(archive, pair["vis_path"])
            infrared = read_gray(archive, pair["ir_path"])
            for method in METHODS:
                key = (pair["pair_id"], method)
                if key in completed:
                    print(f"Skipping completed {key[0]} / {method}", flush=True)
                    continue
                for _ in range(WARMUP_RUNS):
                    output = baseline.fuse(vis, infrared, method)
                    if output.shape != (HEIGHT, WIDTH) or not np.isfinite(output).all():
                        raise ValueError(f"Invalid output during warm-up: {key}")
                measurements = []
                for run_index in range(1, MEASURED_RUNS + 1):
                    start = time.perf_counter_ns()
                    output = baseline.fuse(vis, infrared, method)
                    elapsed_ns = time.perf_counter_ns() - start
                    if output.shape != (HEIGHT, WIDTH) or not np.isfinite(output).all():
                        raise ValueError(f"Invalid output during benchmark: {key}")
                    row = {
                        "pair_id": pair["pair_id"], "scene_id": pair["scene_id"], "method": method,
                        "run_index": run_index, "latency_ms": elapsed_ns / 1_000_000.0,
                        "width": WIDTH, "height": HEIGHT, "input_dtype": "float64",
                    }
                    measurements.append(row)
                append_rows(raw_path, measurements, raw_fields)
                raw_rows.extend(measurements)
                completed.add(key)
                meta = {
                    **config, "checkpoint_config": config,
                    "completed_pair_method_count": len(completed),
                    "completed_pair_methods": [list(item) for item in sorted(completed)],
                    "raw_rows": len(raw_rows),
                    "status": "running",
                    "python": sys.version,
                    "platform": platform.platform(),
                    "processor": platform.processor(),
                    "logical_cpu_count": os.cpu_count(),
                }
                metadata_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                print(f"Completed {pair['pair_id']} / {method}: {len(raw_rows)} timing rows saved", flush=True)

    expected_count = len(pairs) * len(METHODS) * MEASURED_RUNS
    if len(raw_rows) != expected_count:
        raise ValueError(f"Expected {expected_count} raw timing rows, got {len(raw_rows)}")
    summaries = summarize(raw_rows)
    with summary_path.open("w", encoding="utf-8-sig", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    save_plot(summaries, visualization_dir / "efficiency_comparison.png")
    meta = {
        **config, "checkpoint_config": config, "status": "complete",
        "pair_count": len(pairs), "completed_pair_method_count": len(completed),
        "raw_rows": len(raw_rows), "summary_rows": len(summaries),
        "python": sys.version, "platform": platform.platform(),
        "processor": platform.processor(), "logical_cpu_count": os.cpu_count(),
        "cpu_memory": "not measured; optional",
        "gpu_memory": "not applicable; CPU implementation",
        "parameters": "not applicable; no learned model parameters",
        "flops": "not measured; classical Gaussian/Sobel-style filtering operation count not comparable via neural-network MAC counters",
        "fps_definition": "1000 / median single-image latency in milliseconds; not batch throughput",
    }
    metadata_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({"status": "complete", "pairs": len(pairs), "raw_rows": len(raw_rows), "summary_rows": len(summaries), "output": str(output_dir)}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Fixed-resolution repeated CPU latency benchmark for TNO fusion methods.")
    parser.add_argument("--index", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "dataset_index_pairid.csv")
    parser.add_argument("--archive", type=Path, required=True, help="Path to TNO_Image_Fusion_Dataset.zip (read-only input).")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pair-ids", nargs="*", default=PAIR_IDS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.index, args.archive, args.out, set(args.pair_ids), args.resume)


if __name__ == "__main__":
    main()
