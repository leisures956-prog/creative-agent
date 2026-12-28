import hashlib
import json
from pathlib import Path
from collections import Counter
from creative_agent.workflow.v1_36_review import attach_review


def read(path, key):
    rows = [json.loads(s) for s in Path(path).read_text(encoding="utf8").splitlines() if s.strip()]
    idx = {r[key]: r for r in rows}
    if len(idx) != len(rows) or len(idx) != 33:
        raise ValueError(path)
    return idx


def main():
    media = read("data/benchmark/video_quality/video_quality_v1.jsonl", "video_id")
    pred = read("results/v1.34/D/full_predictions.jsonl", "id")
    if media.keys() != pred.keys():
        raise ValueError("Prediction IDs differ from inventory")
    items = []
    for key, row in media.items():
        artifact = {"uri": row["video_path"]}
        out = attach_review({"video_artifact": artifact}, lambda path: pred[key],
                            assembled=row["video_type"] == "assembled_video")
        decision = out["review"]
        if decision["sha256"] != row["sha256"] or key != "video_" + row["sha256"][:16]:
            raise ValueError("Media mismatch " + key)
        items.append(dict(id=key, path=artifact["uri"], **decision))

    # Only now read human labels and previous replay for verification.
    ref = read("results/v1.35/replay/videos.jsonl", "id")
    if media.keys() != ref.keys():
        raise ValueError("Replay IDs differ")
    order = {"priority_review": 0, "manual_check": 1, "standard_review": 2}
    items.sort(key=lambda x: (order[x["queue"]], x["id"]))
    counts = Counter(x["queue"] for x in items)
    hits = Counter(x["queue"] for x in items if ref[x["id"]]["human"])
    mismatch = sum(x["queue"] == "manual_check" or
                   x["flags"] != sorted(ref[x["id"]]["D"]) for x in items)
    summary = dict(mode="cached_D_post_generation", videos=len(items),
                   queues=dict(counts), human_flagged_by_queue=dict(hits),
                   replay_mismatch=mismatch, auto_released=sum(x["release_allowed"] for x in items))
    print(json.dumps(summary, indent=2))
    if mismatch or summary["auto_released"]:
        raise ValueError("Review mismatch. No queue published.")
    root = Path("results/v1.36")
    root.mkdir(exist_ok=True, parents=True)
    with (root/"review_queue.jsonl").open("w", encoding="utf8") as f:
        for x in items:
            print(json.dumps(x, ensure_ascii=False), file=f)
    (root/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
