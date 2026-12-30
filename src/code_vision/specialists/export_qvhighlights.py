"""One-pass, bounded extraction of preselected complete QVHighlights videos.

Streams the existing gzip archive once, verifies its complete original hash,
and maps every selected qid to exactly one full video. No feature files or
quality-based selection are used. Annotation payload remains preparation-only.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import time

from expert_adapter import digest, file_hash, write


class HashedReader:
    def __init__(self, stream, deadline):
        self.stream, self.deadline = stream, deadline
        self.hash, self.bytes = hashlib.sha256(), 0

    def read(self, count=-1):
        if time.time() >= self.deadline:
            raise TimeoutError("Frozen archive preparation window elapsed")
        if count < 0:
            raise ValueError("Unbounded archive read is not permitted")
        value = self.stream.read(count)
        self.hash.update(value)
        self.bytes += len(value)
        return value


def select_members(rows, seed, count):
    """Choose video IDs first, then one query per video, without reading scores."""
    if not isinstance(seed, str) or not seed or type(count) is not int or count < 1:
        raise ValueError("Explicit finite quality-independent selection required")
    by_video, qids = {}, set()
    for row in rows:
        qid, vid = str(row["qid"]), row["vid"]
        if qid in qids or not isinstance(vid, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", vid):
            raise ValueError("Duplicate query or invalid source video ID")
        qids.add(qid)
        by_video.setdefault(vid, []).append(row)
    if len(by_video) < count:
        raise ValueError("Not enough complete source videos")
    order = lambda text: hashlib.sha256((seed + "\0" + text).encode()).digest()
    videos = sorted(by_video, key=order)[:count]
    return [{"vid": vid, "qid": min(by_video[vid], key=lambda row: order(str(row["qid"])))["qid"]} for vid in videos]


def _recovery_sources(plan, recovery, selected):
    """Bind a finite continuation to preserved original bytes and receipts."""
    fields = {
        "schema",
        "prior_output",
        "prior_plan",
        "prior_plan_sha256",
        "prior_intent_sha256",
        "prior_progress_sha256",
    }
    if set(recovery) != fields or recovery["schema"] != "avb.qv-source-recovery.v1":
        raise ValueError("An explicit source recovery receipt is required")
    prior, plan_path = Path(recovery["prior_output"]), Path(recovery["prior_plan"])
    if any(p.is_symlink() for p in [prior, *prior.parents, plan_path, *plan_path.parents]):
        raise ValueError("Recovery cannot follow source symlinks")
    intent, progress = prior / "export-intent.json", prior / "extraction-progress.json"
    for path, key in [
        (plan_path, "prior_plan_sha256"),
        (intent, "prior_intent_sha256"),
        (progress, "prior_progress_sha256"),
    ]:
        if path.is_symlink() or file_hash(path) != recovery[key]:
            raise ValueError("Preserved source recovery receipt changed")
    old = json.loads(plan_path.read_text())
    old_intent, old_progress = json.loads(intent.read_text()), json.loads(progress.read_text())
    if (
        prior.joinpath("export-seal.json").exists()
        or time.time() < old["deadline_epoch"]
        or plan["deadline_epoch"] <= time.time()
        or {k: v for k, v in plan.items() if k != "deadline_epoch"}
        != {k: v for k, v in old.items() if k != "deadline_epoch"}
        or old_intent["identity"]["plan_sha256"] != digest(old)
        or old_progress["identity"] != old_intent["identity"]
    ):
        raise ValueError("Recovery must preserve the expired original selection and source identity")
    completed = old_progress["completed_videos"]
    if len(completed) != len(set(completed)) or set(completed) - set(selected):
        raise ValueError("Original completed video inventory differs")
    sources = {}
    for path in (prior / "videos").iterdir():
        if path.is_symlink() or not path.is_file() or path.name != path.stem + ".mp4" or path.stem not in selected:
            raise ValueError("Unsafe or unselected preserved video")
        sources[path.stem] = {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": file_hash(path),
            "completed": path.stem in completed,
        }
    if set(completed) - set(sources):
        raise ValueError("A previously completed video is missing")
    return sources


def export(plan, output, *, recovery=None):
    if (
        plan.get("schema") != "avb.qv-source-export.v1"
        or type(plan.get("maximum_output_bytes")) is not int
        or plan["maximum_output_bytes"] <= 0
        or type(plan.get("reserve_free_bytes")) is not int
        or plan["reserve_free_bytes"] <= 0
    ):
        raise ValueError("Explicit finite QVHighlights source plan required")
    archive, annotations, output = Path(plan["archive"]), Path(plan["annotations"]), Path(output).absolute()
    if any(p.is_symlink() for p in [archive, annotations, output, *output.parents]):
        raise ValueError("Preparation paths must not follow symlinks")
    if archive.stat().st_size != plan["archive_bytes"] or file_hash(annotations) != plan["annotations_sha256"]:
        raise ValueError("Frozen source/annotation identity differs")
    rows = [json.loads(line) for line in annotations.read_text().splitlines() if line.strip()]
    index = {str(row["qid"]): row for row in rows}
    if len(index) != len(rows):
        raise ValueError("Ambiguous original query IDs")
    members, selected = plan["members"], {}
    for member in members:
        row = index[str(member["qid"])]
        if row["vid"] != member["vid"] or row["vid"] in selected:
            raise ValueError("Each selected query must map to a distinct frozen video")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", row["vid"]):
            raise ValueError("Invalid original video identifier")
        selected[row["vid"]] = row
    if not selected:
        raise ValueError("A nonempty exact selection is required")
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    identity = {"plan_sha256": digest(plan), "exporter_sha256": file_hash(__file__)}
    prior_sources = _recovery_sources(plan, recovery, selected) if recovery is not None else {}
    if recovery is not None:
        if output == Path(recovery["prior_output"]).absolute():
            raise ValueError("Recovery must preserve the original output directory")
        identity["recovery_sha256"] = digest(recovery)
    seal = output / "export-seal.json"
    if seal.exists():
        result = json.loads(seal.read_text())
        if result["identity"] != identity:
            raise ValueError("Completed export identity differs")
        for name, row in result["files"].items():
            if file_hash(output / name) != row["sha256"]:
                raise ValueError("Completed export artifact changed")
        return result
    intent = output / "export-intent.json"
    if intent.exists():
        raise ValueError("Preserve and diagnose the interrupted export before explicit recovery")
    if shutil.disk_usage(output).free < plan["reserve_free_bytes"] + plan["maximum_output_bytes"]:
        raise ValueError("Insufficient disk reserve for the complete selection")
    write(intent, {"identity": identity, "started_epoch": time.time(), "new_model_requests": 0})
    if recovery is not None:
        write(
            output / "recovery-binding.json",
            {
                "recovery": recovery,
                "preserved_sources": prior_sources,
                "original_deadline_and_artifacts_preserved": True,
                "network_downloads": 0,
            },
        )
    videos = output / "videos"
    videos.mkdir()
    files, seen, total = {}, set(), 0
    with archive.open("rb") as source:
        reader = HashedReader(source, plan["deadline_epoch"])
        with tarfile.open(fileobj=reader, mode="r|gz") as tar:
            for member in tar:
                path = PurePosixPath(member.name)
                if path.stem not in selected or path.suffix.lower() != ".mp4":
                    continue
                if (
                    not member.isfile()
                    or path.is_absolute()
                    or ".." in path.parts
                    or "\\" in member.name
                    or path.stem in seen
                    or member.size <= 0
                ):
                    raise ValueError("Selected original video is ambiguous or unsafe")
                total += member.size
                if total > plan["maximum_output_bytes"]:
                    raise ValueError("Complete selected videos exceed the frozen disk allowance")
                target = videos / (path.stem + ".mp4")
                checksum, count = hashlib.sha256(), 0
                previous = prior_sources.get(path.stem)
                if previous and (
                    previous["bytes"] > member.size or (previous["completed"] and previous["bytes"] != member.size)
                ):
                    raise ValueError("Preserved complete/partial video size differs from the original archive")
                with ExitStack() as stack:
                    stream = stack.enter_context(tar.extractfile(member))
                    destination = stack.enter_context(target.open("xb"))
                    prior_file = stack.enter_context(Path(previous["path"]).open("rb")) if previous else None
                    while block := stream.read(1024 * 1024):
                        if (
                            time.time() >= plan["deadline_epoch"]
                            or shutil.disk_usage(output).free < plan["reserve_free_bytes"]
                        ):
                            raise TimeoutError("Source preparation time or disk reserve reached")
                        if prior_file:
                            prefix = prior_file.read(min(len(block), max(0, previous["bytes"] - count)))
                            if prefix != block[: len(prefix)] or len(prefix) != min(
                                len(block), max(0, previous["bytes"] - count)
                            ):
                                raise ValueError("Preserved video prefix differs from the authenticated archive")
                        count += len(block)
                        checksum.update(block)
                        destination.write(block)
                    destination.flush()
                    os.fsync(destination.fileno())
                if count != member.size:
                    raise ValueError("Incomplete selected original video")
                seen.add(path.stem)
                files[str(target.relative_to(output))] = {"bytes": count, "sha256": checksum.hexdigest()}
                write(
                    output / "extraction-progress.json",
                    {
                        "identity": identity,
                        "completed_videos": sorted(seen),
                        "selected_bytes": total,
                        "archive_bytes_read": reader.bytes,
                    },
                )
        while reader.read(4 * 1024 * 1024):
            pass
        if reader.bytes != plan["archive_bytes"] or reader.hash.hexdigest() != plan["archive_sha256"]:
            raise ValueError("Complete original archive SHA256 differs; no export is accepted")
    if seen != set(selected):
        raise ValueError("The archive is missing a preselected complete video")
    if recovery is not None and _recovery_sources(plan, recovery, selected) != prior_sources:
        raise ValueError("Original recovery evidence changed during continuation")
    target = output / "selected-annotations.jsonl"
    with target.open("x") as stream:
        for member in members:
            stream.write(json.dumps(selected[member["vid"]], sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    files[target.name] = {"bytes": target.stat().st_size, "sha256": file_hash(target)}
    result = {
        "schema": "avb.qv-source-export-seal.v1",
        "identity": identity,
        "members": members,
        "files": files,
        "selected_video_bytes": total,
        "archive_verified": True,
        "new_model_requests": 0,
        "new_gpu_forwards": 0,
        "decoded_public_inputs_ready": False,
    }
    if recovery is not None:
        result["recovery"] = {
            "recovery_sha256": digest(recovery),
            "validated_previous_complete_videos": sum(x["completed"] for x in prior_sources.values()),
            "validated_previous_bytes": sum(x["bytes"] for x in prior_sources.values()),
            "original_artifacts_unchanged": True,
            "network_downloads": 0,
        }
    write(seal, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--recovery", help="Explicit expired-source recovery binding; never modifies the original directory"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            export(
                json.loads(Path(args.plan).read_text()),
                args.output,
                recovery=json.loads(Path(args.recovery).read_text()) if args.recovery else None,
            ),
            sort_keys=True,
        )
    )
