"""Audit official Ref-DAVIS expressions against complete unsupervised masks.

This prepares private source mappings, not Agent input. It does not move or
rewrite the original DAVIS release or expose object IDs to the tested Agent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


FILES = [
    ("Davis17_annot1.txt", "utf-8"),
    ("Davis17_annot1_full_video.txt", "utf-8"),
    ("Davis17_annot2.txt", "latin-1"),
    ("Davis17_annot2_full_video.txt", "latin-1"),
]
ALIASES = {"clasic-car": "classic-car", "dog-scale": "dogs-scale", "motor-bike": "motorbike"}
# The pinned annotator-2 full-video file uses a CP1252 opening single quote
# and an ASCII closing double quote on paragliding-launch target 3. The author
# strips these two boundary characters; retain exactly the intervening text.
QUOTE_PAIRS = {('"', '"'), ("'", "'"), ("\x91", '"')}


def parse_expressions(path, encoding, allowed_videos=None):
    videos = {}
    for line in Path(path).read_text(encoding=encoding).splitlines():
        if not line.strip():
            continue
        fields = line.strip().split(maxsplit=2)
        if len(fields) != 3:
            raise ValueError("Malformed official expression line")
        video, target, quoted = fields
        video = ALIASES.get(video, video)
        if allowed_videos is not None and video not in allowed_videos:
            continue
        if not target.isdigit() or not 0 < int(target) < 255:
            raise ValueError("Invalid official target ID")
        if len(quoted) < 3 or (quoted[0], quoted[-1]) not in QUOTE_PAIRS:
            raise ValueError("Official expression must retain its quoted text")
        rows = videos.setdefault(video, {})
        if target in rows:
            raise ValueError("Duplicate target in one annotator file")
        rows[target] = " ".join(line.split()[2:])[1:-1]
    if not videos:
        raise ValueError("Empty expression source")
    return videos


def align_expressions(sources, video):
    if len(sources) != 4 or any(video not in source for source in sources):
        raise ValueError("Every video needs all four official expression sources")
    targets = set(sources[0][video])
    if any(set(source[video]) != targets for source in sources[1:]):
        raise ValueError("Annotators disagree on target inventory; never truncate zip")
    result = {}
    # Preserve the author's string ordering of IDs and exact four-source order.
    for target in sorted(targets):
        for source in sources:
            result[str(len(result))] = {"exp": source[video][target], "obj_id": target}
    return result


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def export(davis, text, output, *, split="val", videos=None):
    import numpy as np
    from PIL import Image

    davis, text, output = Path(davis), Path(text), Path(output)
    if output.exists():
        raise ValueError("Use a new output root; retain prior preparation evidence")
    splits = {split: (davis / "ImageSets/2017" / (split + ".txt")).read_text().split() for split in ("train", "val")}
    if (
        len(splits["train"]) != 60
        or len(splits["val"]) != 30
        or set(splits["train"]) & set(splits["val"])
        or any(len(set(rows)) != len(rows) for rows in splits.values())
    ):
        raise ValueError("Unexpected official DAVIS train/val split")
    if split not in splits:
        raise ValueError("Name the intended official split")
    selected = splits[split] if videos is None else videos
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(splits[split]):
        raise ValueError("Explicit unique members of the intended split required")
    sources = [parse_expressions(text / name, encoding, set(selected)) for name, encoding in FILES]
    output.mkdir(parents=True, mode=0o700)
    audit, all_videos = {}, {}
    for split, videos in [(split, selected)]:
        mapping = {}
        for video in videos:
            expressions = align_expressions(sources, video)
            rgb = sorted((davis / "JPEGImages/480p" / video).glob("*.jpg"))
            masks = sorted((davis / "Annotations_unsupervised/480p" / video).glob("*.png"))
            if not rgb or [p.stem for p in rgb] != [p.stem for p in masks]:
                raise ValueError("Complete RGB and unsupervised annotation timelines differ")
            seen = set()
            for frame, mask in zip(rgb, masks, strict=True):
                with Image.open(frame) as image, Image.open(mask) as labels:
                    value = np.asarray(labels)
                    if image.size != labels.size or value.ndim != 2:
                        raise ValueError("Mask geometry differs from the official RGB frame")
                    seen.update(int(v) for v in np.unique(value))
            targets = {int(x["obj_id"]) for x in expressions.values()}
            if not targets or not targets <= seen - {0, 255}:
                raise ValueError("An official expression target is absent from all masks")
            mapping[video] = {"expressions": expressions, "frames": [p.stem for p in rgb]}
            audit[video] = {
                "split": split,
                "frames": len(rgb),
                "targets": len(targets),
                "expressions": len(expressions),
            }
        (output / (split + "-expressions.json")).write_text(json.dumps({"videos": mapping}, sort_keys=True) + "\n")
        all_videos.update(mapping)
    receipt = {
        "schema": "avb.ref-davis-mapping.v1",
        "videos": len(audit),
        "frames": sum(row["frames"] for row in audit.values()),
        "expressions": sum(row["expressions"] for row in audit.values()),
        "mask_source": "Annotations_unsupervised/480p",
        "selected_split": split,
        "official_split_count": len(splits[split]),
        "selection": list(selected),
        "expression_order": [name for name, _ in FILES],
        "text_rule": "Author token whitespace join and outer-character removal; no inferred text correction",
        "source_files": {name: sha(text / name) for name, _ in FILES},
        "mappings": {split: sha(output / (split + "-expressions.json"))},
        "inventory": audit,
        "new_model_requests": 0,
        "new_gpu_forwards": 0,
    }
    (output / "mapping-seal.json").write_text(json.dumps(receipt, sort_keys=True) + "\n")
    return {k: v for k, v in receipt.items() if k != "inventory"}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--davis", type=Path, required=True)
    p.add_argument("--text", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", choices=["train", "val"], default="val")
    p.add_argument("--video", action="append", help="Explicit development subset; otherwise complete official split")
    a = p.parse_args()
    print(json.dumps(export(a.davis, a.text, a.output, split=a.split, videos=a.video)))
