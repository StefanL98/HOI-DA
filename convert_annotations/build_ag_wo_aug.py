#!/usr/bin/env python3
"""Convert the public Action Genome annotations to the baseline HOIA format."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import tempfile
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from annotation_io import JsonArrayWriter, iter_json_object


RELATION_FIELDS = (
    "attention_relationship",
    "spatial_relationship",
    "contacting_relationship",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        required=True,
        help="Directory containing frame_list.txt and the two source JSON files.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--work-dir",
        type=Path,
        help="Directory for the temporary frame index (defaults to the system temp directory).",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def normalized(label: str) -> str:
    return re.sub(r"[^a-z0-9]", "", label.lower())


def load_classes(path: Path) -> dict[str, int]:
    labels = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    mapping = {normalized(label): index for index, label in enumerate(labels)}
    if len(mapping) != len(labels):
        raise ValueError(f"Duplicate normalized labels in {path}.")
    return mapping


def build_object_index(source: Path, database: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(database)
    connection.execute("PRAGMA journal_mode=OFF")
    connection.execute("PRAGMA synchronous=OFF")
    connection.execute("CREATE TABLE objects (frame TEXT PRIMARY KEY, payload TEXT NOT NULL) WITHOUT ROWID")
    batch: list[tuple[str, str]] = []
    count = 0
    for frame, objects in iter_json_object(source):
        batch.append((frame, json.dumps(objects, ensure_ascii=False, separators=(",", ":"))))
        if len(batch) >= 2000:
            connection.executemany("INSERT INTO objects VALUES (?, ?)", batch)
            count += len(batch)
            batch.clear()
    if batch:
        connection.executemany("INSERT INTO objects VALUES (?, ?)", batch)
        count += len(batch)
    connection.commit()
    print(f"indexed {count:,} object-annotation frames")
    return connection


def convert_bbox(box: list[float | int]) -> list[float | int]:
    if len(box) != 4:
        raise ValueError(f"Expected a four-value object box, got {box!r}.")
    x, y, width, height = box
    return [x, y, x + width, y + height]


def frame_split(objects: list[dict[str, Any]], frame: str) -> str | None:
    splits = {
        item.get("metadata", {}).get("set")
        for item in objects
        if item.get("metadata", {}).get("set") is not None
    }
    if not splits:
        return None
    if len(splits) != 1:
        raise ValueError(f"Frame {frame} has inconsistent split labels: {sorted(splits)}")
    split = splits.pop()
    if split not in {"train", "test"}:
        raise ValueError(f"Frame {frame} has unsupported split label {split!r}.")
    return "val" if split == "test" else split


def build_frame(
    frame: str,
    split: str,
    person: dict[str, Any],
    objects: list[dict[str, Any]],
    object_classes: dict[str, int],
    relationship_classes: dict[str, int],
    video_tracks: dict[str, int],
) -> dict[str, Any] | None:
    person_boxes = person.get("bbox") or []
    if len(person_boxes) != 1:
        if person_boxes:
            raise ValueError(f"Frame {frame} contains {len(person_boxes)} person boxes.")

    def training_track(track_key: str) -> int:
        if track_key not in video_tracks:
            video_tracks[track_key] = len(video_tracks)
        return video_tracks[track_key]

    if person_boxes and split == "train":
        training_track("__person__")
    annotations = (
        [
            {
                "bbox": person_boxes[0],
                "category_id": 0,
                "id": training_track("__person__") if split == "train" else 0,
            }
        ]
        if person_boxes
        else []
    )
    hoi_annotations: list[dict[str, int]] = []
    for item in objects:
        if not item.get("visible", False):
            continue
        box = item.get("bbox")
        if box is None:
            raise ValueError(f"Visible object without a box in frame {frame}.")
        class_key = normalized(str(item["class"]))
        if class_key not in object_classes:
            raise ValueError(f"Unknown object class {item['class']!r} in frame {frame}.")
        tag = item.get("metadata", {}).get("tag")
        if not isinstance(tag, str) or "/" not in tag:
            raise ValueError(f"Visible object without a valid track tag in frame {frame}.")
        track_key = tag.rsplit("/", 1)[0]
        track_id = (
            training_track(track_key) if split == "train" else len(annotations)
        )
        if not person_boxes:
            continue
        object_id = len(annotations)
        annotations.append(
            {
                "bbox": convert_bbox(box),
                "category_id": object_classes[class_key],
                "id": track_id,
            }
        )
        for field in RELATION_FIELDS:
            for relationship in item.get(field) or []:
                relationship_key = normalized(str(relationship))
                if relationship_key not in relationship_classes:
                    raise ValueError(
                        f"Unknown relationship {relationship!r} in frame {frame}."
                    )
                hoi_annotations.append(
                    {
                        "subject_id": 0,
                        "category_id": relationship_classes[relationship_key],
                        "object_id": object_id,
                    }
                )

    if not hoi_annotations:
        return None
    return {
        "file_name": frame,
        "annotations": annotations,
        "hoi_annotation": hoi_annotations,
    }


def convert(args: argparse.Namespace, database: Path) -> None:
    source = args.source_dir
    object_classes = load_classes(source / "object_classes.txt")
    relationship_classes = load_classes(source / "relationship_classes.txt")
    connection = build_object_index(source / "object_bbox_and_relationship.json", database)
    counts = {"train": 0, "val": 0}
    skipped = 0
    active_video: str | None = None
    completed_videos: set[str] = set()
    video_tracks: dict[str, int] = {}

    try:
        with ExitStack() as stack:
            writers = {
                split: stack.enter_context(
                    JsonArrayWriter(
                        args.output_dir / f"{split}_frame_hoia_wo_aug.json",
                        overwrite=args.overwrite,
                    )
                )
                for split in ("train", "val")
            }
            frame_handle = stack.enter_context(
                (source / "frame_list.txt").open("r", encoding="utf-8")
            )
            person_iterator = iter(iter_json_object(source / "person_bbox.json"))

            for line_number, line in enumerate(frame_handle, start=1):
                frame = line.strip()
                if not frame:
                    raise ValueError(f"Blank frame name at line {line_number}.")
                try:
                    person_frame, person = next(person_iterator)
                except StopIteration as error:
                    raise ValueError("person_bbox.json ended before frame_list.txt.") from error
                if person_frame != frame:
                    raise ValueError(
                        f"Frame order differs at line {line_number}: {frame!r} != {person_frame!r}."
                    )

                video = frame.split("/", 1)[0]
                if video != active_video:
                    if video in completed_videos:
                        raise ValueError(f"Video {video} is not stored contiguously.")
                    if active_video is not None:
                        completed_videos.add(active_video)
                    active_video = video
                    video_tracks = {}

                row = connection.execute(
                    "SELECT payload FROM objects WHERE frame = ?", (frame,)
                ).fetchone()
                objects = json.loads(row[0]) if row is not None else []
                split = frame_split(objects, frame)
                result = build_frame(
                    frame,
                    split,
                    person,
                    objects,
                    object_classes,
                    relationship_classes,
                    video_tracks,
                )
                if split is None or result is None:
                    skipped += 1
                    continue
                counts[split] += 1
                result["id"] = counts[split]
                ordered_result = {
                    "file_name": result["file_name"],
                    "id": result["id"],
                    "annotations": result["annotations"],
                    "hoi_annotation": result["hoi_annotation"],
                }
                writers[split].write(ordered_result)

            try:
                extra_frame, _ = next(person_iterator)
            except StopIteration:
                pass
            else:
                raise ValueError(
                    f"person_bbox.json contains an extra frame after frame_list.txt: {extra_frame}"
                )
    finally:
        connection.close()

    print(
        f"train: wrote {counts['train']:,} frames; "
        f"val: wrote {counts['val']:,} frames; skipped {skipped:,} empty frames"
    )


def main() -> None:
    args = parse_args()
    required = (
        "frame_list.txt",
        "person_bbox.json",
        "object_bbox_and_relationship.json",
        "object_classes.txt",
        "relationship_classes.txt",
    )
    for name in required:
        path = args.source_dir / name
        if not path.is_file():
            raise FileNotFoundError(path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.work_dir is not None:
        args.work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.work_dir) as temporary_directory:
        convert(args, Path(temporary_directory) / "objects.sqlite3")


if __name__ == "__main__":
    main()
