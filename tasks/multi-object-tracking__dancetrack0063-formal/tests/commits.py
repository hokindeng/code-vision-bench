"""Turn the frame server's log into the complete prediction of an online task."""
import json


def to_prediction(path, task_id, frame_count):
    """(prediction, frames committed), or (None, frames committed) if the video was not finished.

    The log has one line per commit: {"frame": t, "prediction": {"box": ...} or {"detections": [...]}}.
    Only the server writes it, and it writes an empty log before the agent starts. So a missing log, a gap or a
    repeated frame is an error of the benchmark, not of the agent.
    """
    rows = []
    text = path.read_text(encoding="utf-8")
    for line in text[:text.rfind("\n") + 1].splitlines():  # a last line without its end was never confirmed
        row = json.loads(line)
        if row["frame"] != len(rows) or len(rows) >= frame_count:
            raise RuntimeError(f"{path}: line {len(rows) + 1} has frame {row['frame']}")
        rows.append(row["prediction"])
    if len(rows) < frame_count:
        return None, len(rows)
    if task_id == "V02":
        return {"boxes": [{"frame": t, "box": p["box"]} for t, p in enumerate(rows)]}, len(rows)
    return {"frame_count": frame_count, "detections": [
        {**d, "frame": t} for t, p in enumerate(rows) for d in p["detections"]]}, len(rows)
