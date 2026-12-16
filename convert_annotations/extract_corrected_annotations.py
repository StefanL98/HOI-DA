#!/usr/bin/env python3
"""Extract corrected frames and write normalized metadata for both datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from annotation_io import JsonArrayWriter, iter_json_array, write_json


METADATA_FIELDS = ("video_name", "video_id", "video_length", "frames", "frame_ids")
DATASETS = {
    "vidhoi": ("train", "val"),
    "ag": ("train", "val"),
}


def parse_args() -> argparse.Namespace:
    repository_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vidhoi-root", type=Path, required=True)
    parser.add_argument("--ag-root", type=Path, required=True)
    parser.add_argument(
        "--output-root", type=Path, default=repository_root / "annotations"
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=tuple(DATASETS),
        default=tuple(DATASETS),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_metadata(path: Path) -> dict[str, list[dict[str, Any]]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Metadata root must be an object: {path}")
    return value


def metadata_frames(records: Sequence[dict[str, Any]], split: str) -> set[str]:
    frames: set[str] = set()
    for record in records:
        record_frames = record.get("frames", record.get("images"))
        if not isinstance(record_frames, list):
            raise ValueError(f"Missing frames/images list in {split} metadata.")
        for frame in record_frames:
            if frame in frames:
                raise ValueError(f"Duplicate frame {frame!r} in {split} metadata.")
            frames.add(frame)
    return frames


def normalized_metadata(
    metadata: dict[str, list[dict[str, Any]]],
    split_names: Sequence[tuple[str, str]],
) -> dict[str, list[dict[str, Any]]]:
    output: dict[str, list[dict[str, Any]]] = {}
    for source_split, output_split in split_names:
        if source_split not in metadata:
            raise KeyError(f"Metadata does not contain split {source_split!r}.")
        output[output_split] = []
        for record in metadata[source_split]:
            missing = [field for field in METADATA_FIELDS if field not in record]
            if missing:
                raise KeyError(f"Metadata record is missing fields: {missing}")
            output[output_split].append(
                {field: record[field] for field in METADATA_FIELDS}
            )
    return output


def extract_split(
    source: Path,
    target: Path,
    expected_frames: set[str],
    overwrite: bool,
) -> int:
    found: set[str] = set()
    with JsonArrayWriter(target, overwrite=overwrite) as writer:
        for item in iter_json_array(source):
            frame = item.get("file_name")
            if frame not in expected_frames:
                continue
            if frame in found:
                raise ValueError(f"Duplicate corrected frame {frame!r} in {source}.")
            writer.write(item)
            found.add(frame)
    missing = expected_frames - found
    if missing:
        examples = ", ".join(sorted(missing)[:5])
        raise ValueError(
            f"{source} is missing {len(missing):,} corrected frames; examples: {examples}"
        )
    return len(found)


def process_dataset(
    name: str,
    source_root: Path,
    output_root: Path,
    overwrite: bool,
) -> None:
    output_splits = DATASETS[name]
    augmented_path = source_root / "meta_data.json"
    baseline_path = source_root / "meta_data_wo_aug.json"
    for path in (augmented_path, baseline_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    augmented = load_metadata(augmented_path)
    baseline = load_metadata(baseline_path)
    target_dir = output_root / name

    split_names: list[tuple[str, str]] = []
    for output_split in output_splits:
        candidates = (
            ("val", "test")
            if name == "ag" and output_split == "val"
            else (output_split,)
        )
        source_split = next(
            (
                candidate
                for candidate in candidates
                if candidate in augmented
                and candidate in baseline
                and (source_root / f"{candidate}_frame_hoia.json").is_file()
            ),
            None,
        )
        if source_split is None:
            names = ", ".join(candidates)
            raise FileNotFoundError(
                f"No complete source split found for {name}/{output_split}; "
                f"checked: {names}."
            )
        split_names.append((source_split, output_split))

    for source_split, output_split in split_names:
        if source_split not in augmented or source_split not in baseline:
            raise KeyError(
                f"Split {source_split!r} is missing from {name} metadata."
            )
        augmented_frames = metadata_frames(
            augmented[source_split], source_split
        )
        baseline_frames = metadata_frames(baseline[source_split], source_split)
        removed = baseline_frames - augmented_frames
        if removed:
            raise ValueError(
                f"{name}/{output_split}: augmented metadata removes "
                f"{len(removed):,} baseline frames."
            )
        added = augmented_frames - baseline_frames
        source = source_root / f"{source_split}_frame_hoia.json"
        if not source.is_file():
            raise FileNotFoundError(source)
        target = target_dir / f"{output_split}_frame_corrected.json"
        count = extract_split(source, target, added, overwrite)
        print(f"{name}/{output_split}: wrote {count:,} corrected frames")

    metadata = normalized_metadata(augmented, split_names)
    write_json(target_dir / "meta_data.json", metadata, overwrite=overwrite)
    print(f"{name}: wrote normalized metadata")


def main() -> None:
    args = parse_args()
    roots = {"vidhoi": args.vidhoi_root, "ag": args.ag_root}
    for dataset in args.datasets:
        process_dataset(
            dataset, roots[dataset], args.output_root, overwrite=args.overwrite
        )


if __name__ == "__main__":
    main()
