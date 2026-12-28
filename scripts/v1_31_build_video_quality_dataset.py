from __future__ import annotations

import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]

SOURCE_VERSIONS = {
    "v1.15", "v1.16", "v1.17", "v1.18",
    "v1.19", "v1.21", "v1.23", "v1.24",
    "v1.30",
}

DATA_DIR = PROJECT / "data/benchmark/video_quality"
RESULT_DIR = PROJECT / "results/v1.31"


def file_sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def probe_video(path):
    command = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries",
        "stream=width,height,nb_frames,r_frame_rate:"
        "format=duration,size",
        "-of", "json",
        str(path),
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=True,
    )

    data = json.loads(result.stdout)

    stream = data["streams"][0]
    fmt = data["format"]

    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "duration_sec": float(fmt["duration"]),
        "frame_count": (
            int(stream["nb_frames"])
            if str(stream.get("nb_frames", "")).isdigit()
            else None
        ),
        "fps": stream.get("r_frame_rate"),
        "size_bytes": int(fmt["size"]),
    }


def classify_video(path):
    name = path.name.lower()

    if (
        "assembled" in path.parts
        or "assembled" in name
        or "continuity" in name
        or "final" in name
    ):
        return "assembled_video"

    if "segments" in path.parts:
        return "scene_segment"

    return "single_video"


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    groups = {}
    errors = []

    for version in sorted(SOURCE_VERSIONS):
        folder = PROJECT / "results" / version

        for path in sorted(folder.rglob("*.mp4")):
            if not path.is_file() or path.stat().st_size == 0:
                continue

            digest = file_sha256(path)

            groups.setdefault(digest, []).append(path)

    records = []

    for digest, paths in sorted(groups.items()):
        path = paths[0]

        try:
            media = probe_video(path)
        except Exception as exc:
            errors.append({
                "path": str(path.relative_to(PROJECT)),
                "error": str(exc),
            })
            continue

        aliases = [
            str(p.relative_to(PROJECT))
            for p in paths
        ]

        versions = sorted({
            p.relative_to(PROJECT).parts[1]
            for p in paths
        })

        record = {
            "video_id": "video_" + digest[:16],
            "sha256": digest,
            "video_path": str(path.relative_to(PROJECT)),
            "aliases": aliases,
            "source_versions": versions,
            "video_type": classify_video(path),
            "media": media,
            "content_group_id": None,
            "source_prompt": None,
            "annotation_status": "pending",
            "human_scores": {
                "subject_consistency": None,
                "action_reasonableness": None,
                "motion_naturalness": None,
                "deformation_free": None,
                "text_free": None,
                "scene_transition": None,
            },
            "human_accepted": None,
            "review_note": None,
        }

        records.append(record)

    dataset = DATA_DIR / "video_quality_v1.jsonl"

    with dataset.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(
                json.dumps(record, ensure_ascii=False)
                + "\n"
            )

    summary = {
        "version": "v1.31",
        "source_files": sum(
            len(paths) for paths in groups.values()
        ),
        "unique_hashes": len(groups),
        "duplicate_copies": sum(
            len(paths) - 1 for paths in groups.values()
        ),
        "valid_media_records": len(records),
        "probe_failed": len(errors),
        "video_type_counts": dict(
            Counter(r["video_type"] for r in records)
        ),
        "total_duration_sec": round(
            sum(
                r["media"]["duration_sec"]
                for r in records
            ),
            3,
        ),
        "annotation_pending": len(records),
        "gpu_used": False,
        "errors": errors,
        "note": (
            "SHA256-deduplicated video inventory. "
            "Human quality labels are not assigned yet."
        ),
    }

    output = RESULT_DIR / "video_quality_dataset_summary.json"

    output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("dataset:", dataset)
    print("summary:", output)


if __name__ == "__main__":
    main()
