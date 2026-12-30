"""Tiny synthetic raw dataset layouts, never benchmark or model evidence."""

from __future__ import annotations

import copy
from pathlib import Path
import struct

import numpy as np
from PIL import Image

from code_vision.bench.common import write_json
from code_vision.bench.protocol_data import prepare_dataset
from code_vision.bench.protocol_metrics import AnnotationReader
from code_vision.bench.protocol_settings import settings_template
from code_vision.bench.tasks import TASKS


def raw_fixtures(root, tasks=None, *, both_components=False):
    root = Path(root)
    root.mkdir(parents=True)
    tasks = list(tasks or TASKS)
    settings = settings_template(tasks)
    if "V04" in tasks and not both_components:
        settings["protocols"]["V04"]["components"] = ["davis"]
    if "V05" in tasks and not both_components:
        settings["protocols"]["V05"]["renderings"] = ["clean"]
    recipes = []
    for task in tasks:
        directory = root / task
        images = directory / "rgb"
        images.mkdir(parents=True)
        for i in range(5):
            image = np.zeros((24, 32, 3), dtype=np.uint8)
            image[5:9, 4 + i : 8 + i] = [200, 50, 25]
            Image.fromarray(image).save(images / f"{i + 1:06d}.png")
        recipe = {
            "id": task.lower() + "-fixture",
            "task_id": task,
            "benchmark": TASKS[task].benchmark,
            "split": "discovery-dev",
            "source_id": task.lower() + "-source",
            "source_family": task.lower() + "-family",
            "synthetic": True,
            "provenance": {
                "source_uri": "synthetic:raw-layout-test",
                "license": "project fixture",
                "exposure": "synthetic",
            },
            "rgb": {"kind": "directory", "directory": task + "/rgb", "fps": 2.0, "expected_frames": 5},
        }

        def save(name, value):
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(value, np.ndarray):
                np.save(path, value, allow_pickle=False)
            else:
                path.write_text(value)
            return task + "/" + name

        if task == "V01":
            (directory / "masks").mkdir()
            for i in range(5):
                labels = np.zeros((24, 32), dtype=np.uint8)
                labels[5:9, 4 + i : 8 + i] = 1
                labels[0, 0] = 255
                Image.fromarray(labels).save(directory / "masks" / f"{i + 1:06d}.png")
            write_json(
                directory / "expressions.json",
                {"videos": {"fixture": {"expressions": {"0": {"exp": "the moving red square", "obj_id": "1"}}}}},
            )
            ann = {
                "masks_directory": task + "/masks",
                "expression_mapping": task + "/expressions.json",
                "video_key": "fixture",
                "expression_id": "0",
            }
        elif task == "V02":
            ann = {
                "boxes": save("groundtruth.txt", "\n".join(f"{5 + i},6,4,4" for i in range(5)) + "\n"),
                "full_occlusion": save("full_occlusion.txt", "0,0,1,0,0\n"),
                "out_of_view": save("out_of_view.txt", "0,0,0,0,1\n"),
            }
        elif task == "V03":
            ann = {
                "mot_gt": save("gt.txt", "\n".join(f"{i + 1},1,{5 + i},6,4,4,1,1,1" for i in range(5)) + "\n"),
                "seqinfo": save(
                    "seqinfo.ini", "[Sequence]\nseqLength=5\nimWidth=32\nimHeight=24\nframeRate=2\nimDir=rgb\n"
                ),
            }
        elif task == "V04":
            points = np.empty((3, 5, 2), dtype=np.float32)
            points[:] = [0.25, 0.5]
            points[0, :, 0] += np.arange(5) * 0.01
            points[1, :, 1] += np.arange(5) * 0.01
            occluded = np.array([[False] * 5, [True, True, False, False, True], [True] * 5])
            ann = {
                "points": save("points.npy", points),
                "occluded": save("occluded.npy", occluded),
                "coordinates": "normalized_xy",
                "component": "davis",
            }
        elif task == "V05":
            (directory / "flow").mkdir()
            (directory / "invalid").mkdir()
            for i in range(4):
                flow = np.zeros((24, 32, 2), dtype="<f4")
                flow[:, :, 0] = i + 1
                (directory / "flow" / f"{i + 1:06d}.flo").write_bytes(
                    struct.pack("<4sii", b"PIEH", 32, 24) + flow.tobytes()
                )
                invalid = np.zeros((24, 32), dtype=np.uint8)
                invalid[:, -1] = 255
                Image.fromarray(invalid).save(directory / "invalid" / f"{i + 1:06d}.png")
            ann = {"flows_directory": task + "/flow", "invalid_directory": task + "/invalid", "rendering": "clean"}
        elif task in {"V06", "V07"}:
            rgb_list = save(
                "rgb.txt", "\n".join(f"{1 + i * 0.1:.3f} {task}/rgb/{i + 1:06d}.png" for i in range(5)) + "\n"
            )
            recipe["rgb"] = {"kind": "timestamp_list", "list": rgb_list, "expected_frames": 5}
            ann = {
                "intrinsics": [[20, 0, 16], [0, 20, 12], [0, 0, 1]],
                "max_delta_s": 0.02,
                "min_association_fraction": 1.0,
            }
            if task == "V06":
                (directory / "depth").mkdir()
                for i in range(5):
                    depth = np.full((24, 32), (i + 1) * 5000, dtype=np.uint16)
                    depth[0, 0] = 0
                    Image.fromarray(depth).save(directory / "depth" / f"{i + 1:06d}.png")
                ann.update(
                    depth_list=save(
                        "depth.txt",
                        "\n".join(f"{1.001 + i * 0.1:.3f} {task}/depth/{i + 1:06d}.png" for i in range(5)) + "\n",
                    ),
                    depth_units_per_metre=5000,
                )
            else:
                ann["trajectory"] = save(
                    "groundtruth.txt",
                    "\n".join(f"{1.001 + i * 0.1:.3f} {i} {i * i / 3} 0 0 0 0 1" for i in range(5)) + "\n",
                )
        elif task == "V08":
            ann = {
                "csv": save("annotations.csv", "name,count\nfixture.mp4,3\n"),
                "video_column": "name",
                "count_column": "count",
                "video_id": "fixture.mp4",
            }
        elif task == "V09":
            row = {
                "qid": 7,
                "vid": "fixture",
                "query": "The square moves right.",
                "duration": 2.5,
                "relevant_windows": [[0.5, 1.5]],
            }
            write_json(directory / "annotations.jsonl", row)
            ann = {"jsonl": task + "/annotations.jsonl", "qid": 7, "video_id": "fixture", "duration_tolerance_s": 0.0}
        recipe["annotations"] = ann
        recipes.append(recipe)
        if both_components and task in {"V04", "V05"}:
            other = copy.deepcopy(recipe)
            other["id"] += "-second"
            if task == "V04":
                other["annotations"]["component"] = "rgb_stacking"
                other["source_id"] += "-second"
                other["source_family"] += "-second"
            else:
                other["annotations"]["rendering"] = "final"
            recipes.append(other)
    plan = {
        "schema": "avb.dataset-plan.v1",
        "samples": recipes,
        "maximum_output_bytes": 50_000_000,
        "reserve_free_bytes": 0,
    }
    plan_path = root.parent / "dataset-plan.json"
    write_json(plan_path, plan)
    return plan_path, settings


def prepared_fixtures(root, tasks=None, *, both_components=False):
    root = Path(root)
    plan_path, settings = raw_fixtures(root / "source", tasks, both_components=both_components)
    prepared = root / "prepared"
    prepare_dataset(plan_path, root / "source", prepared, settings)
    return prepared, settings


def perfect_prediction(sample, private_root, record, output):
    """Evaluator-only oracle fixtures; never staged into an Agent's inputs."""
    output = Path(output)
    output.mkdir(parents=True)
    reader = AnnotationReader(private_root, record)
    payload = reader.payload
    task = sample["task_id"]
    if task in {"V01", "V05", "V06"}:
        key = {"V01": "masks", "V05": "flows", "V06": "depths"}[task]
        target = {"V01": "mask", "V05": "flow", "V06": "depth"}[task]
        rows = []
        for row in payload[key]:
            array = np.load(reader.path(row[target]), allow_pickle=False).copy()
            if task == "V06":
                array[array <= 0] = 1.0
            path = f"{row['frame']:06d}.npy"
            np.save(output / path, array, allow_pickle=False)
            rows.append({"frame": row["frame"], "path": path})
        prediction = {key: rows}
        if task == "V06":
            prediction["unit"] = "m"
    elif task == "V02":
        boxes = np.load(reader.path(payload["boxes"]), allow_pickle=False)
        prediction = {"boxes": [{"frame": i, "box": box.tolist()} for i, box in enumerate(boxes)]}
    elif task == "V03":
        rows = np.loadtxt(reader.path(payload["mot_gt"]), delimiter=",", ndmin=2)
        prediction = {
            "frame_count": len(sample["frames"]),
            "detections": [
                {"frame": int(r[0]) - 1, "id": int(r[1]), "box": [r[2] - 1, r[3] - 1, r[4], r[5]], "score": 1.0}
                for r in rows
                if r[6] and r[7] == 1
            ],
        }
    elif task == "V04":
        for name in ("tracks", "occluded"):
            np.save(
                output / (name + ".npy"), np.load(reader.path(payload[name]), allow_pickle=False), allow_pickle=False
            )
        prediction = {"tracks": "tracks.npy", "occluded": "occluded.npy", "query_ids": payload["query_ids"]}
    elif task == "V07":
        poses = np.load(reader.path(payload["poses"]), allow_pickle=False)
        prediction = {
            "convention": "camera_to_world",
            "poses": [
                {"frame": f["index"], "timestamp_s": f["timestamp_s"], "matrix": pose.tolist()}
                for f, pose in zip(sample["frames"], poses, strict=True)
            ],
        }
    elif task == "V08":
        prediction = {"count": float(payload["count"])}
    else:
        prediction = {
            "moments": [{"start_s": start, "end_s": end, "score": 1.0} for start, end in payload["relevant_windows"]]
        }
    write_json(output / "prediction.json", prediction)
    return output
