#!/usr/bin/env python3
"""Convert the public VidHOI frame annotations to the baseline HOIA format."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from annotation_io import JsonArrayWriter, iter_json_array


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotation-root",
        type=Path,
        required=True,
        help="Directory containing train_frame_annots.json and val_frame_annots.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for the generated HOIA files.",
    )
    parser.add_argument(
        "--splits", nargs="+", choices=("train", "val"), default=("train", "val")
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def frame_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return str(row["video_folder"]), str(row["video_id"]), str(row["frame_id"])


def grouped_frames(rows: Iterable[dict[str, Any]]) -> Iterator[tuple[tuple[str, str, str], list[dict[str, Any]]]]:
    current_key = None
    current_rows: list[dict[str, Any]] = []
    for row in rows:
        key = frame_key(row)
        if current_key is not None and key != current_key:
            yield current_key, current_rows
            current_rows = []
        current_key = key
        current_rows.append(row)
    if current_key is not None:
        yield current_key, current_rows


def valid_interaction(row: dict[str, Any]) -> bool:
    fields = ("person_id", "object_id", "object_class", "action_class")
    return all(int(row[field]) >= 0 for field in fields)


def xyxy(box: dict[str, Any]) -> list[float | int]:
    return [box["xmin"], box["ymin"], box["xmax"], box["ymax"]]


def add_entity(
    annotations: list[dict[str, Any]],
    local_entities: dict[int, int],
    video_tracks: dict[int, int],
    raw_id: int,
    category_id: int,
    bbox: list[float | int],
) -> int:
    if raw_id in local_entities:
        local_id = local_entities[raw_id]
        existing = annotations[local_id]
        if existing["category_id"] != category_id or existing["bbox"] != bbox:
            raise ValueError(f"Conflicting annotation for track {raw_id} in one frame.")
        return local_id

    if raw_id not in video_tracks:
        video_tracks[raw_id] = len(video_tracks) + 1
    local_id = len(annotations)
    local_entities[raw_id] = local_id
    annotations.append(
        {"bbox": bbox, "category_id": category_id, "id": video_tracks[raw_id]}
    )
    return local_id


def convert_split(source: Path, target: Path, overwrite: bool) -> tuple[int, int]:
    output_id = 0
    skipped = 0
    active_video: tuple[str, str] | None = None
    completed_videos: set[tuple[str, str]] = set()
    video_tracks: dict[int, int] = {}

    with JsonArrayWriter(target, overwrite=overwrite) as writer:
        for (folder, video, frame), rows in grouped_frames(iter_json_array(source)):
            video_key = (folder, video)
            if video_key != active_video:
                if video_key in completed_videos:
                    raise ValueError(f"Video {folder}/{video} is not stored contiguously.")
                if active_video is not None:
                    completed_videos.add(active_video)
                active_video = video_key
                video_tracks = {}

            interactions = [row for row in rows if valid_interaction(row)]
            if not interactions:
                skipped += 1
                continue

            annotations: list[dict[str, Any]] = []
            local_entities: dict[int, int] = OrderedDict()
            hoi_annotations: list[dict[str, int]] = []
            for row in interactions:
                subject_id = add_entity(
                    annotations,
                    local_entities,
                    video_tracks,
                    int(row["person_id"]),
                    0,
                    xyxy(row["person_box"]),
                )
                object_id = add_entity(
                    annotations,
                    local_entities,
                    video_tracks,
                    int(row["object_id"]),
                    int(row["object_class"]),
                    xyxy(row["object_box"]),
                )
                hoi_annotations.append(
                    {
                        "subject_id": subject_id,
                        "category_id": int(row["action_class"]),
                        "object_id": object_id,
                    }
                )

            output_id += 1
            writer.write(
                {
                    "file_name": f"{folder}/{video}/{video}_{frame}.jpg",
                    "id": output_id,
                    "annotations": annotations,
                    "hoi_annotation": hoi_annotations,
                }
            )
    return output_id, skipped


def main() -> None:
    args = parse_args()
    for split in args.splits:
        source = args.annotation_root / f"{split}_frame_annots.json"
        target = args.output_dir / f"{split}_frame_hoia_wo_aug.json"
        if not source.is_file():
            raise FileNotFoundError(source)
        kept, skipped = convert_split(source, target, args.overwrite)
        print(f"{split}: wrote {kept:,} frames; skipped {skipped:,} empty frames")


if __name__ == "__main__":
    main()
