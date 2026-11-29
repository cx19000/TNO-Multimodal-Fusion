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
OFFSETS = [0, 1, 2, 4]
REVIEWED_SEQUENCES = {"Duine_sequence", "Nato_camp_sequence", "Tree_sequence"}


def read_sensor(archive: zipfile.ZipFile, path: str, sensor: str) -> np.ndarray:
    with Image.open(io.BytesIO(archive.read(path))) as image:
        array = np.asarray(image)
    if array.ndim == 3:
        if sensor == "VIS" and "/DHV_images/Fire_sequence/" in path:
            array = array[..., 0]
        elif sensor == "IR" and np.array_equal(array[..., 0], array[..., 1]) and np.array_equal(array[..., 0], array[..., 2]):
            array = array[..., 0]
        else:
            raise ValueError(f"Refusing multichannel image without a reviewed sensor-channel rule: {path}")
    return array.astype(np.float64) / 255.0


def load_frames(index_path: Path, selected_sequences: set[str] | None):
    with index_path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    frames = {}
    for row in rows:
        if row["pair_type"] != "sequence" or row["valid_pair"] != "true":
            continue
        if selected_sequences and row["sequence_id"] not in selected_sequences:
            continue
        frames.setdefault(row["sequence_id"], {})[int(row["frame_id"])] = row
    return frames


def run(index_path: Path, archive_path: Path, output_dir: Path, selected_sequences: set[str] | None,
        offsets: list[int], directions: list[str], frame_limit: int | None, resume: bool):
    output_csv = output_dir / "temporal_misalignment.csv"
    run_path = output_dir / "run.json"
    if output_dir.exists() and any(output_dir.iterdir()) and not (resume and output_csv.exists()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    sequences_to_frames = load_frames(index_path, selected_sequences)
    if not sequences_to_frames:
        raise ValueError("No valid dynamic sequences match the requested filters")

    rows = []
    completed_sequences = set()
    archive_sha256 = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    config = {
        "archive_sha256": archive_sha256,
        "index_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest(),
        "sequences": sorted(sequences_to_frames),
        "methods": METHODS,
        "nominal_frame_offsets": offsets,
        "directions": directions,
        "frame_limit_per_sequence": frame_limit,
    }
    if resume and output_csv.exists():
        if not run_path.exists():
            raise ValueError("Cannot resume a CSV without run.json checkpoint metadata")
        old_metadata = json.loads(run_path.read_text(encoding="utf-8"))
        if old_metadata.get("checkpoint_config") != config:
            raise ValueError("Checkpoint config differs; refusing to mix result batches")
        with output_csv.open(encoding="utf-8-sig", newline="") as source:
            prior_rows = list(csv.DictReader(source))
        completed_sequences = {row["sequence_id"] for row in prior_rows}
        if completed_sequences - set(sequences_to_frames):
            raise ValueError("Checkpoint contains sequences outside the current selection")
        rows.extend(prior_rows)
    offset_tests = [("synchronized", 0)] + [
        (direction, offset) for direction in directions for offset in offsets if offset != 0
    ]
    with zipfile.ZipFile(archive_path) as archive:
        for sequence_id, frames in sorted(sequences_to_frames.items()):
            if sequence_id in completed_sequences:
                print(f"Skipping completed sequence {sequence_id} from checkpoint", flush=True)
                continue
            all_ids = sorted(frames)
            frame_ids = [
                frame_id for frame_id in all_ids
                if all(frame_id + delta in frames and frame_id - delta in frames for delta in offsets)
            ]
            if frame_limit is not None and frame_limit < len(frame_ids):
                middle = len(frame_ids) // 2
                start = max(0, middle - frame_limit // 2)
                frame_ids = frame_ids[start:start + frame_limit]
            if not frame_ids:
                print(f"Skipping {sequence_id}: no common reference frames for offsets {offsets}", flush=True)
                continue
            cache = {}

            def get_pair(frame_id):
                if frame_id not in cache:
                    pair = frames[frame_id]
                    vis = read_sensor(archive, pair["vis_path"], "VIS")
                    infrared = read_sensor(archive, pair["ir_path"], "IR")
                    if vis.shape != infrared.shape:
                        raise ValueError(f"Unequal paired frame dimensions: {sequence_id} frame {frame_id}")
                    cache[frame_id] = (vis, infrared, pair)
                return cache[frame_id]

            clean_outputs = {}
            for frame_id in frame_ids:
                vis, infrared, _ = get_pair(frame_id)
                clean_outputs[frame_id] = {method: baseline.fuse(vis, infrared, method) for method in METHODS}

            for direction, offset in offset_tests:
                for vis_frame_id in frame_ids:
                    if offset == 0:
                        ir_frame_id = vis_frame_id
                    elif direction == "ir_earlier":
                        ir_frame_id = vis_frame_id - offset
                    else:
                        ir_frame_id = vis_frame_id + offset
                    if ir_frame_id not in frames:
                        continue
                    vis, synchronized_ir, vis_record = get_pair(vis_frame_id)
                    _, selected_ir, ir_record = get_pair(ir_frame_id)
                    for method in METHODS:
                        fused = baseline.fuse(vis, selected_ir, method)
                        metrics = baseline.metrics(fused, vis, synchronized_ir, clean_outputs[vis_frame_id][method])
                        rows.append({
                            "sequence_id": sequence_id,
                            "pair_id": vis_record["pair_id"],
                            "vis_frame_id": vis_frame_id,
                            "ir_frame_id": ir_frame_id,
                            "frame_index_offset_signed": ir_frame_id - vis_frame_id,
                            "direction": "synchronized" if offset == 0 else direction,
                            "nominal_offset_frames": offset,
                            "time_unit_available": "no_frame_rate_or_timestamp_in_archive",
                            "method": method,
                            "vis_path": vis_record["vis_path"],
                            "ir_path": ir_record["ir_path"],
                            "width": vis_record["width"],
                            "height": vis_record["height"],
                            **metrics,
                        })

            write_rows(output_csv, rows)
            completed_sequences.add(sequence_id)
            checkpoint = {
                **config,
                "checkpoint_config": config,
                "completed_sequences": sorted(completed_sequences),
                "row_count": len(rows),
                "time_unit": "frame index only; no timestamp or frame rate found",
                "channel_policy": "FEL grayscale retained; DHV pseudo-color VIS uses R channel per bundled DHV README; DHV thermal is grayscale.",
            }
            run_path.write_text(json.dumps(checkpoint, indent=2), encoding="utf-8")
            print(f"Completed {sequence_id}: {len(rows)} rows saved", flush=True)

    if not rows:
        raise ValueError("No offset experiments could be formed; sequence bounds may be too short")
    write_rows(output_csv, rows)
    metadata = {
        **config,
        "archive": str(archive_path),
        "archive_sha256": archive_sha256,
        "index": str(index_path),
        "sequences": sorted(sequences_to_frames),
        "sequence_frame_counts": {key: len(value) for key, value in sequences_to_frames.items()},
        "methods": METHODS,
        "nominal_frame_offsets": offsets,
        "directions": directions,
        "time_unit": "frame index only; no timestamp or frame rate found",
        "row_count": len(rows),
        "frame_limit_per_sequence": frame_limit,
        "channel_policy": "FEL grayscale retained; DHV pseudo-color VIS uses R channel per bundled DHV README; DHV thermal is grayscale.",
        "completed_sequences": sorted(completed_sequences),
        "checkpoint_config": config,
        "metrics_reference": "Ssrc/Eedge compare fused output against VIS[t] and synchronized LWIR[t]; Sstable compares against the same method at synchronized t.",
    }
    run_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"sequences": len(sequences_to_frames), "rows": len(rows), "csv": str(output_csv)}, indent=2), flush=True)


def write_rows(path: Path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Frame-index offset test for paired TNO VIS/LWIR sequences.")
    parser.add_argument("--index", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "dataset_index_pairid.csv")
    parser.add_argument("--archive", type=Path, required=True, help="Path to TNO_Image_Fusion_Dataset.zip (read-only input).")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sequences", nargs="*", help="Optional sequence IDs from sequence_index.csv")
    parser.add_argument("--offsets", nargs="+", type=int, default=OFFSETS)
    parser.add_argument("--directions", nargs="+", choices=["ir_earlier", "ir_later"], default=["ir_earlier", "ir_later"])
    parser.add_argument("--frame-limit", type=int, help="Optional centered pilot sample per sequence")
    parser.add_argument("--resume", action="store_true", help="Continue after sequence batches already present in output CSV")
    args = parser.parse_args()
    if any(offset < 0 for offset in args.offsets):
        parser.error("Offsets must be non-negative frame counts")
    run(args.index, args.archive, args.out, set(args.sequences) if args.sequences else None,
        args.offsets, args.directions, args.frame_limit, args.resume)


if __name__ == "__main__":
    main()
