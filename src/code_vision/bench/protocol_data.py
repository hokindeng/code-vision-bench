"""Local dataset adapters with separate public inputs and private annotations.

These converters do not download data, choose confirmation members or authorize
experiments. A reviewed plan names complete source sequences and identities.
"""

from __future__ import annotations

import configparser
import csv
import io
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from .common import (
    Invalid,
    canonical,
    digest,
    environment_identity,
    file_hash,
    finite,
    identifier,
    inside,
    integer,
    load_json,
    tree_manifest,
)
from .data_io import Source, Writer, associate_times, numeric_rows, prepare_rgb, read_flo, timestamp_files
from .manifest import Sample, validate_manifest
from .protocol_settings import validate_settings


class SampleConverter:
    def __init__(self, source, writer, recipe, frames, labels, duration, policy):
        self.source, self.writer, self.recipe = source, writer, recipe
        self.frames, self.labels, self.duration = frames, labels, duration
        self.policy = policy
        self.ann = recipe["annotations"]
        self.files = {}
        self.prefix = recipe["id"]
        self.payload = {
            "schema": "avb.protocol-annotation.v1",
            "task_id": recipe["task_id"],
            "protocol_sha256": digest(policy),
        }

    def bytes(self, name, data):
        relative = self.prefix + "/" + name
        path = self.writer.bytes("private/" + relative, data)
        self.files[relative] = file_hash(path)
        return relative

    def array(self, name, data):
        relative = self.prefix + "/" + name
        path = self.writer.array("private/" + relative, np.asarray(data))
        self.files[relative] = file_hash(path)
        return relative

    def image(self, name, frame):
        with Image.open(self.source.path(name)) as im:
            if im.size != (frame["width"], frame["height"]):
                raise Invalid("Annotation raster does not match the original RGB frame")
            data = np.asarray(im).copy()
        if data.ndim != 2:
            raise Invalid("Annotation must have a single channel")
        return data

    def matched_files(self, directory, suffixes, count):
        names = self.source.directory(directory, suffixes)
        if len(names) != count or (self.labels and [Path(n).stem for n in names] != self.labels[:count]):
            raise Invalid("Annotation inventory differs from the complete RGB timeline")
        return names

    def V01(self):
        names = self.matched_files(self.ann["masks_directory"], {".png"}, len(self.frames))
        # Referring expressions must come from an explicitly reviewed mapping;
        # numeric masks alone never determine an expression or target choice.
        mapping = load_json(self.source.path(self.ann["expression_mapping"]))
        try:
            item = mapping["videos"][self.ann["video_key"]]["expressions"][str(self.ann["expression_id"])]
            target = int(item["obj_id"])
            expression = item["exp"]
        except (KeyError, ValueError, TypeError) as error:
            raise Invalid("Missing reviewed expression-to-object mapping") from error
        integer(target, "referred object label", 1, 254)
        rows, seen_target = [], False
        for frame, name in zip(self.frames, names, strict=True):
            labels = self.image(name, frame)
            seen_target |= bool(np.any(labels == target))
            rows.append(
                {
                    "frame": frame["index"],
                    "mask": self.array(f"mask-{frame['index']:06d}.npy", (labels == target).astype(np.uint8)),
                    "void": self.array(f"void-{frame['index']:06d}.npy", labels == 255),
                }
            )
        if not seen_target:
            raise Invalid("Referred object is absent from the complete annotation sequence; review the mapping")
        self.payload.update(masks=rows, object_id=target, expression_id=str(self.ann["expression_id"]))
        return {"expression": expression}

    def V02(self):
        count = len(self.frames)
        boxes = numeric_rows(self.source, self.ann["boxes"], 4)
        if boxes.shape != (count, 4):
            raise Invalid("LaSOT boxes must cover the full RGB sequence")
        # Native release flags: full occlusion OR out of view. Never interpret
        # a partially occluded target as absent.
        flags = []
        for key in ("full_occlusion", "out_of_view"):
            flag = np.asarray([float(x) for x in self.source.text(self.ann[key]).replace(",", " ").split()])
            if flag.shape != (count,) or not np.isin(flag, [0, 1]).all():
                raise Invalid("LaSOT absent flags must cover every frame")
            flags.append(flag.astype(bool))
        boxes[:, :2] -= 1
        self.payload.update(
            boxes=self.array("boxes.npy", boxes),
            absent=self.array("absent.npy", flags[0] | flags[1]),
            absent_rule="full_occlusion_or_out_of_view",
        )
        return {"initial_box": boxes[0].tolist()}

    def V03(self):
        config = configparser.ConfigParser()
        config.read_string(self.source.text(self.ann["seqinfo"]))
        try:
            seq = config["Sequence"]
            if (
                int(seq["seqLength"]) != len(self.frames)
                or any((f["width"], f["height"]) != (int(seq["imWidth"]), int(seq["imHeight"])) for f in self.frames)
                or not np.allclose(
                    np.diff([f["timestamp_s"] for f in self.frames]), 1 / float(seq["frameRate"]), rtol=0, atol=1e-9
                )
            ):
                raise Invalid("DanceTrack seqinfo and full RGB timeline differ")
        except (KeyError, ValueError, ZeroDivisionError) as error:
            raise Invalid("Invalid DanceTrack sequence metadata") from error
        gt = numeric_rows(self.source, self.ann["mot_gt"])
        if (
            gt.shape[1] != 9
            or np.any(gt[:, 0] != np.floor(gt[:, 0]))
            or np.any((gt[:, 0] < 1) | (gt[:, 0] > len(self.frames)))
            or np.any(gt[:, 1] != np.floor(gt[:, 1]))
            or np.any(gt[:, 1] < 0)
            or np.any(gt[:, 4:6] < 0)
            or not np.isin(gt[:, 6], [0, 1]).all()
            or not np.isin(gt[:, 7], np.arange(1, 14)).all()
            or len({tuple(r[:2]) for r in gt}) != len(gt)
        ):
            raise Invalid("Invalid or duplicate DanceTrack MOT annotations")
        self.payload["mot_gt"] = self.bytes("gt.txt", self.source.path(self.ann["mot_gt"]).read_bytes())
        return {}

    def V04(self):
        count = len(self.frames)
        if len({(f["width"], f["height"]) for f in self.frames}) != 1:
            raise Invalid("TAP-Vid needs a fixed original raster")
        # Safe NPY export of the official video/points/occluded entry. Arbitrary
        # pickles are deliberately not accepted by this preparation process.
        tracks = self.source.array(self.ann["points"], kinds="f")
        if tracks.ndim != 3 or tracks.shape[1:] != (count, 2) or not np.isfinite(tracks).all():
            raise Invalid("Complete TAP point trajectories required")
        occluded = self.source.array(self.ann["occluded"], kinds="b", shape=tracks.shape[:2])
        if self.ann["coordinates"] != "normalized_xy" or self.ann["component"] not in self.policy["components"]:
            raise Invalid("Explicit TAP normalized coordinates and component required")
        width, height = self.frames[0]["width"], self.frames[0]["height"]
        selected = np.flatnonzero(np.any(~occluded, axis=1))
        if not len(selected):
            raise Invalid("TAP video contains no visible first queries")
        pixels = np.asarray(tracks[selected], dtype=np.float64) * [width, height]
        selected_occluded = np.asarray(occluded[selected], dtype=bool)
        queries = []
        for i, original in enumerate(selected):
            first = int(np.flatnonzero(~selected_occluded[i])[0])
            x, y = pixels[i, first]
            queries.append({"id": f"point-{original:06d}", "frame": first, "x": float(x), "y": float(y)})
        if not any(np.any(~selected_occluded[i, q["frame"] + 1 :]) for i, q in enumerate(queries)):
            raise Invalid("No visible evaluation frames after TAP first queries")
        self.payload.update(
            tracks=self.array("tracks.npy", pixels),
            occluded=self.array("occluded.npy", selected_occluded),
            query_ids=[q["id"] for q in queries],
            component=self.ann["component"],
            original_point_indices=selected.tolist(),
        )
        return {"queries": queries, "query_mode": "first"}

    def V05(self):
        count = len(self.frames) - 1
        if self.ann["rendering"] not in self.policy["renderings"]:
            raise Invalid("Sintel rendering is not in the frozen protocol")
        names = self.matched_files(self.ann["flows_directory"], {".flo"}, count)
        # The official archive includes an invalid mask for the terminal RGB
        # frame, although that frame has no forward flow. Accept exactly the
        # pair timeline or exactly the RGB timeline, never arbitrary extras.
        mask_count = len(self.source.directory(self.ann["invalid_directory"], {".png"}))
        if mask_count not in {count, len(self.frames)}:
            raise Invalid("Sintel invalid mask inventory differs from the complete RGB timeline")
        masks = self.matched_files(self.ann["invalid_directory"], {".png"}, mask_count)
        if mask_count == len(self.frames):
            terminal = self.image(masks[-1], self.frames[-1])
            if not np.isin(terminal, [0, 1, 255]).all():
                raise Invalid("Sintel terminal invalid mask must be binary")
            masks = masks[:-1]
        rows, valid_pixels = [], 0
        for frame, name, mask in zip(self.frames[:-1], names, masks, strict=True):
            shape = (frame["height"], frame["width"])
            invalid = self.image(mask, frame)
            if not np.isin(invalid, [0, 1, 255]).all():
                raise Invalid("Sintel invalid mask must be binary")
            valid_pixels += int(np.count_nonzero(invalid == 0))
            rows.append(
                {
                    "frame": frame["index"],
                    "flow": self.array(f"flow-{frame['index']:06d}.npy", read_flo(self.source, name, shape)),
                    "valid": self.array(f"valid-{frame['index']:06d}.npy", invalid == 0),
                }
            )
        if not valid_pixels:
            raise Invalid("No valid optical-flow annotations on the complete timeline")
        self.payload.update(flows=rows, rendering=self.ann["rendering"], invalid_mask_inventory_frames=mask_count)
        return {}

    def associations(self, timestamps):
        match = associate_times([f["timestamp_s"] for f in self.frames], timestamps, self.ann["max_delta_s"])
        minimum = finite(self.ann["min_association_fraction"], "minimum annotation association coverage")
        if not 0 < minimum <= 1 or len(match) / len(self.frames) < minimum:
            raise Invalid("Annotation association coverage is below the predeclared minimum")
        self.payload["association"] = {
            "rule": "tum_global_nearest_one_to_one",
            "max_delta_s": self.ann["max_delta_s"],
            "matched_frames": len(match),
            "all_frames": len(self.frames),
            "min_fraction": minimum,
        }
        return match

    def V06(self):
        depth_files = timestamp_files(self.source, self.ann["depth_list"])
        match = self.associations([r[0] for r in depth_files])
        units = finite(self.ann["depth_units_per_metre"], "raw depth unit scale")
        if not 0 < units <= 1_000_000:
            raise Invalid("An explicit positive raw-depth scale is required")
        rows, valid_pixels = [], 0
        for f in self.frames:
            i = f["index"]
            shape = (f["height"], f["width"])
            if i in match:
                raw = self.image(depth_files[match[i]][1], f)
                if raw.dtype.kind not in "ui" or np.any(raw < 0):
                    raise Invalid("Bonn raw depth must be nonnegative integer samples")
                depth = raw.astype(np.float64) / units
                valid = (depth > self.policy["min_depth_m"]) & (depth < self.policy["max_depth_m"])
            else:
                depth, valid = np.zeros(shape, dtype=np.float64), np.zeros(shape, dtype=bool)
            valid_pixels += int(valid.sum())
            rows.append(
                {
                    "frame": i,
                    "depth": self.array(f"depth-{i:06d}.npy", depth),
                    "valid": self.array(f"valid-{i:06d}.npy", valid),
                    "annotation_timestamp_s": depth_files[match[i]][0] if i in match else None,
                }
            )
        if not valid_pixels:
            raise Invalid("No valid metric-depth annotations on the complete timeline")
        self.payload.update(depths=rows, raw_depth_units_per_metre=units)
        return {"intrinsics": self.ann["intrinsics"]}

    def V07(self):
        from scipy.spatial.transform import Rotation

        gt = numeric_rows(self.source, self.ann["trajectory"], 8)
        # The official TUM reader constructs dict((timestamp, values), ...),
        # retaining the last row for duplicate timestamps. Several official
        # freiburg2 trajectories contain such duplicates with different poses.
        # Canonicalize annotations only; never remove/reorder RGB frames.
        last = {float(row[0]): index for index, row in enumerate(gt)}
        indices = [last[timestamp] for timestamp in sorted(last)]
        if indices != list(range(len(gt))):
            self.payload["trajectory_input_canonicalization"] = {
                "rule": "tum_read_file_list_last_record_per_timestamp_then_sorted",
                "original_rows": len(gt),
                "unique_timestamps": len(indices),
                "duplicate_rows": len(gt) - len(indices),
                "rgb_frames_removed": 0,
            }
        gt = gt[indices]
        match = self.associations(gt[:, 0])
        if len(match) < 3:
            raise Invalid("At least three associated camera poses are required")
        q = gt[:, 4:8]
        if not np.allclose(np.linalg.norm(q, axis=1), 1, rtol=0, atol=1e-3):
            raise Invalid("TUM quaternion is not unit length in xyzw order")
        poses = np.repeat(np.eye(4)[None], len(self.frames), axis=0)
        valid = np.zeros(len(self.frames), dtype=bool)
        for i, j in match.items():
            poses[i, :3, :3] = Rotation.from_quat(q[j]).as_matrix()
            poses[i, :3, 3] = gt[j, 1:4]
            valid[i] = True
        if not np.any(valid[:-1] & valid[1:]):
            raise Invalid("No adjacent associated poses for the frozen RPE")
        self.payload.update(
            poses=self.array("poses.npy", poses),
            valid=self.array("valid.npy", valid),
            convention="camera_to_world",
            quaternion="xyzw",
        )
        return {"intrinsics": self.ann["intrinsics"]}

    def V08(self):
        rows = list(csv.DictReader(io.StringIO(self.source.text(self.ann["csv"]))))
        matches = [r for r in rows if r[self.ann["video_column"]] == self.ann["video_id"]]
        if len(matches) != 1:
            raise Invalid("RepCount must match exactly one predeclared video row")
        try:
            count = float(matches[0][self.ann["count_column"]])
        except (ValueError, KeyError) as error:
            raise Invalid("Missing RepCount count field") from error
        if not np.isfinite(count) or count < 0 or count != int(count):
            raise Invalid("RepCount annotation must be a nonnegative integer")
        self.payload.update(count=int(count), video_id=self.ann["video_id"])
        return {"instruction": "Count the complete repetitions of the primary action over the whole video."}

    def V09(self):
        import json

        rows = [json.loads(line) for line in self.source.text(self.ann["jsonl"]).splitlines() if line.strip()]
        matches = [r for r in rows if str(r["qid"]) == str(self.ann["qid"])]
        if len(matches) != 1 or matches[0]["vid"] != self.ann["video_id"]:
            raise Invalid("QVHighlights query/video mapping is missing or ambiguous")
        row = matches[0]
        duration = finite(row["duration"], "QV video duration")
        tolerance = finite(self.ann["duration_tolerance_s"], "video/annotation duration tolerance")
        if self.duration is None or not 0 <= tolerance <= 1 or abs(self.duration - duration) > tolerance:
            raise Invalid("QV annotation and complete video duration differ")
        windows = row["relevant_windows"]
        if not windows or any(
            not isinstance(w, list)
            or len(w) != 2
            or not 0 <= finite(w[0], "window start") < finite(w[1], "window end") <= duration
            for w in windows
        ):
            raise Invalid("Invalid QVHighlights target windows")
        self.payload.update(qid=row["qid"], video_id=row["vid"], relevant_windows=windows)
        timeline = self.ann.get("duration_policy", "official-annotation")
        if timeline == "complete-media-and-annotation":
            expected = finite(self.ann["expected_media_duration_s"], "audited complete media duration")
            if abs(self.duration - expected) > 1e-6 or self.frames[-1]["timestamp_s"] >= self.duration:
                raise Invalid("QV complete media timeline differs from its audited duration")
            self.payload["timeline"] = {
                "policy": timeline,
                "official_annotation_duration_s": duration,
                "decoded_media_duration_s": self.duration,
            }
            duration = max(duration, self.duration)
        elif timeline != "official-annotation":
            raise Invalid("Unknown QV complete timeline policy")
        return {"query": row["query"], "duration_s": duration}

    def convert(self):
        inputs = getattr(self, self.recipe["task_id"])()
        payload_name = self.bytes("annotation.json", (canonical(self.payload) + "\n").encode())
        return inputs, {"files": self.files, "metadata": {"payload": payload_name}}


def prepare_dataset(plan_path, source_root, output, settings_document):
    """Resume only byte-identical source/plan/code; seal only complete datasets."""
    settings = validate_settings(settings_document)
    plan = load_json(plan_path)
    if (
        set(plan) != {"schema", "samples", "maximum_output_bytes", "reserve_free_bytes"}
        or plan["schema"] != "avb.dataset-plan.v1"
    ):
        raise Invalid("Explicit bounded dataset plan required")
    recipes = plan["samples"]
    if not isinstance(recipes, list) or not recipes or len({r["id"] for r in recipes}) != len(recipes):
        raise Invalid("Unique dataset recipe identifiers required")
    if len({r["synthetic"] for r in recipes}) != 1:
        raise Invalid("Synthetic fixtures and real dataset members must remain separate")
    if {r["task_id"] for r in recipes} != set(settings):
        raise Invalid("Dataset plan and protocol setting tasks differ")
    output = Path(output).resolve()
    source_root = Path(source_root).resolve()
    if output == source_root or output in source_root.parents or source_root in output.parents:
        raise Invalid("Prepared data must be separate from the original source tree")
    writer = Writer(output, plan["maximum_output_bytes"], plan["reserve_free_bytes"])
    modules = ("data_io.py", "protocol_data.py", "protocol_settings.py", "manifest.py", "tasks.py", "common.py")
    identity = {
        "schema": "avb.dataset-preparation.v1",
        "plan": plan,
        "settings": settings_document,
        "adapter": {name: file_hash(Path(__file__).parent / name) for name in modules},
        "environment": environment_identity(),
        "ffprobe_sha256": file_hash(shutil.which("ffprobe"))
        if any(r["rgb"]["kind"] == "video" for r in recipes) and shutil.which("ffprobe")
        else None,
    }
    writer.bytes("preparation-lock.json", (canonical(identity) + "\n").encode())
    paths, annotations, receipts = [], [], []
    for recipe in recipes:
        identifier(recipe["id"], "dataset sample id")
        expected_fields = {
            "id",
            "task_id",
            "benchmark",
            "split",
            "source_id",
            "source_family",
            "synthetic",
            "provenance",
            "rgb",
            "annotations",
        }
        if set(recipe) != expected_fields:
            raise Invalid("Unknown dataset recipe fields")
        name = recipe["id"]
        public_root = output / "public" / name
        receipt_path = output / "private" / (name + ".receipt.json")
        if receipt_path.exists():
            receipt = load_json(receipt_path)
            if receipt["preparation_sha256"] != digest(identity) or receipt["recipe_sha256"] != digest(recipe):
                raise Invalid("Cannot resume a changed dataset recipe")
            for path, expected in receipt["source_files"].items():
                if file_hash(inside(source_root, path)) != expected:
                    raise Invalid("Raw dataset changed since preparation")
            inventory = Source(source_root)
            for directory, record in receipt["source_directories"].items():
                if inventory.directory(directory, set(record["suffixes"])) != record["files"]:
                    raise Invalid("Raw dataset inventory changed since preparation")
            if (
                tree_manifest(public_root) != receipt["public_files"]
                or tree_manifest(output / "private" / name) != receipt["private_files"]
            ):
                raise Invalid("Prepared dataset artifacts changed")
            annotation = receipt["annotation"]
        else:
            source = Source(source_root)
            frames, labels, duration = prepare_rgb(source, writer, "public/" + name, recipe["rgb"])
            converter = SampleConverter(source, writer, recipe, frames, labels, duration, settings[recipe["task_id"]])
            inputs, annotation = converter.convert()
            public = {k: recipe[k] for k in expected_fields - {"rgb", "annotations"}}
            public.update(schema="avb.sample.v1", frames=frames, inputs=inputs)
            validate_manifest(public)
            writer.bytes("public/" + name + "/sample.json", (canonical(public) + "\n").encode())
            sample = Sample(public_root / "sample.json")
            annotation["sample_sha256"] = sample.sha256
            source.verify()
            receipt = {
                "schema": "avb.dataset-sample-receipt.v1",
                "preparation_sha256": digest(identity),
                "recipe_sha256": digest(recipe),
                "source_files": source.files,
                "source_directories": source.directories,
                "sample_sha256": sample.sha256,
                "public_files": tree_manifest(public_root),
                "private_files": tree_manifest(output / "private" / name),
                "annotation": annotation,
                "frames": len(frames),
                "synthetic": recipe["synthetic"],
            }
            writer.bytes("private/" + name + ".receipt.json", (canonical(receipt) + "\n").encode())
        paths.append(str(public_root / "sample.json"))
        annotations.append(annotation)
        receipts.append(
            {
                "id": name,
                "receipt_sha256": file_hash(receipt_path),
                "frames": receipt["frames"],
                "sample_sha256": receipt["sample_sha256"],
            }
        )
    writer.bytes("samples.json", (canonical(paths) + "\n").encode())
    writer.bytes(
        "private/annotations.json",
        (canonical({"schema": "avb.annotations.v1", "samples": annotations}) + "\n").encode(),
    )
    result = {
        "schema": "avb.dataset-seal.v1",
        "preparation_sha256": digest(identity),
        "samples": receipts,
        "annotation_manifest_sha256": file_hash(output / "private" / "annotations.json"),
        "public_samples_sha256": file_hash(output / "samples.json"),
        "synthetic": all(r["synthetic"] for r in recipes),
        "scientific_acceptance": False,
        "model_requests": 0,
        "gpu_operations": 0,
    }
    writer.bytes("dataset-seal.json", (canonical(result) + "\n").encode())
    return {
        "samples": len(paths),
        "frames": sum(r["frames"] for r in receipts),
        "public_samples": str(output / "samples.json"),
        "private_annotations": str(output / "private" / "annotations.json"),
        "dataset_identity": digest(result),
        "scientific_acceptance": False,
        "resumable": True,
    }
