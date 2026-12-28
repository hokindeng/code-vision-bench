"""Send the reference answer through the frame server, one frame at a time, like an agent."""
import json
import pathlib
import sys
import tempfile

sys.path.insert(0, "/input")
import native_stream  # noqa: E402
from perfect import perfect  # noqa: E402


def rows_of(answer, count):
    """What to commit for each frame."""
    if "boxes" in answer:
        return [{"box": row["box"]} for row in answer["boxes"]]
    rows = [{"detections": []} for _ in range(count)]
    for d in answer["detections"]:
        rows[d["frame"]]["detections"].append({k: d[k] for k in ("id", "box", "score")})
    return rows


def main(labels):
    view = native_stream.current()
    count = view["frame_count"]
    with tempfile.TemporaryDirectory() as folder:
        perfect({**view, "frames": [{}] * count}, labels, folder)
        answer = json.loads((pathlib.Path(folder) / "prediction.json").read_text(encoding="utf-8"))
    rows = rows_of(answer, count)
    while view["frames"]:
        view = native_stream.commit(view["current_frame"], rows[view["current_frame"]])
    print(f"{count} frames committed")


if __name__ == "__main__":
    main(sys.argv[1])
