"""The reference answer of an input, written in the format an agent must use."""
import json
import pathlib

import numpy as np


def perfect(sample, labels, out):
    """sample: input.json. labels: folder with the unpacked label archive. out: existing folder for prediction.json."""
    labels, out = pathlib.Path(labels), pathlib.Path(out)
    record = json.loads((labels / sample["id"] / "record.json").read_text(encoding="utf-8"))
    note = json.loads((labels / record["metadata"]["payload"]).read_text(encoding="utf-8"))
    task, frames = sample["task_id"], sample["frames"]

    def load(name):
        return np.load(labels / name, allow_pickle=False)

    if task in ("V01", "V05", "V06"):
        plural, single = {"V01": ("masks", "mask"), "V05": ("flows", "flow"), "V06": ("depths", "depth")}[task]
        rows = []
        for row in note[plural]:
            array = load(row[single])
            if task == "V06":  # the label is float64, and 0 where the sensor saw nothing
                array = np.where(array > 0, array, 1.0).astype(np.float32)
            name = f"{row['frame']:06d}.npy"
            np.save(out / name, array, allow_pickle=False)
            rows.append({"frame": row["frame"], "path": name})
        answer = {plural: rows, **({"unit": "m"} if task == "V06" else {})}
    elif task == "V02":
        answer = {"boxes": [{"frame": i, "box": box.tolist()} for i, box in enumerate(load(note["boxes"]))]}
    elif task == "V03":  # MOT text counts frames and pixels from 1; column 7 marks rows that count, column 8 people
        rows = np.loadtxt(labels / note["mot_gt"], delimiter=",", ndmin=2)
        answer = {"frame_count": len(frames), "detections": [
            {"frame": int(r[0]) - 1, "id": int(r[1]), "box": [r[2] - 1, r[3] - 1, r[4], r[5]], "score": 1.0}
            for r in rows if r[6] and r[7] == 1]}
    elif task == "V04":
        for name in ("tracks", "occluded"):
            np.save(out / (name + ".npy"), load(note[name]), allow_pickle=False)
        answer = {"tracks": "tracks.npy", "occluded": "occluded.npy", "query_ids": note["query_ids"]}
    elif task == "V07":
        answer = {"convention": "camera_to_world", "poses": [
            {"frame": f["index"], "timestamp_s": f["timestamp_s"], "matrix": pose.tolist()}
            for f, pose in zip(frames, load(note["poses"]), strict=True)]}
    elif task == "V08":
        answer = {"count": float(note["count"])}
    elif task == "V09":
        answer = {"moments": [{"start_s": a, "end_s": b, "score": 1.0} for a, b in note["relevant_windows"]]}
    else:
        raise ValueError(f"unknown task {task}")
    (out / "prediction.json").write_text(json.dumps(answer), encoding="utf-8")
