"""Guard for the grouped (leakage-free) MinneApple split. eval/reproduce.sh runs it before every
step, so a data folder that was NOT produced by the group split can never be reused silently.

    python eval/verify_split.py --data data/minneapple_grouped [--expect-videos N]

FAILS (exit code 1) when:
  * split_manifest.json is missing, or was not written by the group split;
  * a train/val/test json is missing;
  * any video (file name without trailing frame number) appears in more than one split;
  * the videos per split in the json files differ from the manifest;
  * the image counts per split differ from the manifest;
  * --expect-videos is given and the number of videos differs.
Prints the number of videos and images per split. Reads only; writes nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_minneapple import video_of  # noqa: E402


def verify(data: Path, expect_videos: int | None = None) -> tuple[list[str], dict]:
    problems: list[str] = []
    man_path = data / "split_manifest.json"
    if not man_path.exists():
        return [f"{man_path} missing - this folder was not made by 'prepare_minneapple.py --split group'"], {}
    man = json.loads(man_path.read_text())
    if man.get("split") != "group" or "videos" not in man:
        return [f"{man_path} is not a group-split manifest"], {}
    seen: dict[str, str] = {}
    per_split: dict[str, dict] = {}
    for split in ("train", "val", "test"):
        f = data / f"{split}.json"
        if not f.exists():
            problems.append(f"{f} missing")
            continue
        ims = json.loads(f.read_text())["images"]
        vids = sorted({video_of(Path(im["file_name"])) for im in ims})
        per_split[split] = {"images": len(ims), "videos": vids}
        for v in vids:
            if v in seen and seen[v] != split:
                problems.append(f"LEAKAGE: video {v} is in {seen[v]} and {split}")
            seen.setdefault(v, split)
        want = sorted(g for g, info in man["videos"].items() if info["split"] == split)
        if vids != want:
            problems.append(f"{split}: videos in json {vids} != manifest {want}")
        want_n = sum(info["images"] for info in man["videos"].values() if info["split"] == split)
        if len(ims) != want_n:
            problems.append(f"{split}: {len(ims)} images in json != {want_n} in manifest")
    n_vid = len(man["videos"])
    if expect_videos is not None and n_vid != expect_videos:
        problems.append(f"{n_vid} videos in manifest, expected {expect_videos}")
    summary = {"n_videos": n_vid, "splits": per_split,
               "manifest_sha256": hashlib.sha256(man_path.read_bytes()).hexdigest()}
    return problems, summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--expect-videos", type=int, default=None)
    ap.add_argument("--print-hash", action="store_true", help="print only the manifest hash (used by reproduce.sh)")
    a = ap.parse_args()
    problems, s = verify(Path(a.data), a.expect_videos)
    if a.print_hash and not problems:
        print(s["manifest_sha256"])
        return
    if s:
        print(f"grouped split {a.data}: {s['n_videos']} videos")
        for split, v in s["splits"].items():
            print(f"  {split:5s}: {v['images']} images from {len(v['videos'])} video(s): {', '.join(v['videos'])}")
    for p in problems:
        print("FAIL:", p)
    if problems:
        print(f"Grouped split NOT valid. Delete {a.data} and run: python eval/prepare_minneapple.py --split group ...")
        sys.exit(1)
    print("grouped split OK - no video in more than one split")


if __name__ == "__main__":
    main()
