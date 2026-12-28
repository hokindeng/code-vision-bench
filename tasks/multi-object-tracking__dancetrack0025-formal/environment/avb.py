#!/usr/bin/env python3
"""The avb command of an online task.

    avb current                show the question and the frame to answer now
    avb commit FRAME JSON      seal the prediction for one frame and release the next; - reads the JSON from stdin
    avb validate               how many frames are committed
    avb submit                 the same check at the end; every committed frame is already handed in

No command says anything about quality.
"""
import json
import sys

sys.path.insert(0, "/input")
import native_stream  # noqa: E402


def run(arguments):
    match arguments:
        case ["current"]:
            return native_stream.current()
        case ["commit", frame, prediction]:
            return native_stream.commit(int(frame), json.loads(sys.stdin.read() if prediction == "-" else prediction))
        case ["validate" | "submit" as command]:
            view = native_stream.current()
            done, total = view["current_frame"], view["frame_count"]
            if done < total:
                raise ValueError(f"{done} of {total} frames are committed. Every frame is required")
            return {"valid" if command == "validate" else "submitted": True, "frames_committed": done,
                    "frame_count": total, "quality_feedback": None}
    sys.exit(__doc__)


if __name__ == "__main__":
    try:
        print(json.dumps(run(sys.argv[1:]), ensure_ascii=False))
    except (ValueError, OSError) as error:
        print(json.dumps({"error": str(error), "quality_feedback": None}, ensure_ascii=False))
        sys.exit(1)
