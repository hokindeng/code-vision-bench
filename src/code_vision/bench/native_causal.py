"""Task I/O for native programs: commit the current prediction, reveal one frame.

The official Codex process owns all planning and execution. This class supplies
only the benchmark's irreversible online input/output boundary, never an agent
loop, a prediction, an execution algorithm, or quality feedback.
"""

from pathlib import Path
from .common import Invalid, atomic_write, canonical, digest, file_hash, inside, load_json, write_json
from .tasks import validate_prediction


CLIENT = '''"""Causal task I/O. Run your own program with native Codex tools."""
import json,socket
from pathlib import Path

def current():
    return json.loads(Path('/task/input.json').read_text())

def commit(frame, prediction):
    """Seal this frame irreversibly, then reveal the next legal frame.

    The last successful commit writes prediction.json by assembling the exact
    committed rows. No predictions are created or corrected by this helper.
    """
    value={'method':'causal','frame':frame,'prediction':prediction}
    raw=json.dumps(value,allow_nan=False,separators=(',',':')).encode()+b'\\n'
    if len(raw)>1000000:raise ValueError('Causal prediction exceeds 1 MB')
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as conn:
        conn.settimeout(3610);conn.connect('/bridge/controller.sock');conn.sendall(raw)
        with conn.makefile('rb') as stream:reply=json.loads(stream.readline(1000001))
    if reply.get('error'):raise RuntimeError(reply['error'])
    result=reply['result']
    if result.get('tool_error'):raise ValueError(result['tool_error'])
    if result['finished']:
        Path('/work/prediction.json').write_text(json.dumps(result['prediction'],allow_nan=False))
    return result['view']
'''


class CausalStream:
    def __init__(self, trial, directory):
        if not trial.causal or trial.sample.manifest["task_id"] not in {"V02", "V03"}:
            raise Invalid("Native causal input supports only the frozen online protocols")
        self.trial = trial
        self.directory = Path(directory)
        self.task = self.directory / "task"
        self.root = trial.root / "native-causal"
        self.count = len(trial.sample.manifest["frames"])
        self.cursor = 0
        self.rows = []
        self.previous = None
        # Native conversations are not restarted. An existing stream must be
        # collected as the original attempt, never reset or silently replayed.
        if self.root.exists():
            raise Invalid("Original causal stream already exists")
        self.root.mkdir(parents=True)
        self.task.mkdir(parents=True, exist_ok=True)
        atomic_write(self.directory / "inputs/native_stream.py", CLIENT, immutable=True)
        self.reveal()

    def reveal(self):
        view = self.trial.sample.public_view(self.cursor)
        for frame in view["frames"]:
            source = inside(self.trial.sample.root, frame["path"])
            if file_hash(source) != frame["sha256"]:
                raise Invalid("Original causal frame changed")
            destination = inside(self.task, frame["path"], must_exist=False)
            atomic_write(destination, source.read_bytes(), immutable=True)
            destination.chmod(0o400)
        # The directory is read-only inside the agent. Publish metadata only
        # after the preceding prediction receipt is durable and the new RGB is
        # complete. No future frame path, pixels or timestamp enters this view.
        write_json(self.task / "input.json", view)
        return view

    def prediction(self):
        if self.cursor != self.count:
            raise Invalid("Every causal frame must be committed before submission")
        if self.trial.sample.manifest["task_id"] == "V02":
            return {"boxes": [{"frame": i, "box": row["box"]} for i, row in enumerate(self.rows)]}
        return {
            "frame_count": self.count,
            "detections": [{"frame": i, **row} for i, rows in enumerate(self.rows) for row in rows["detections"]],
        }

    def commit(self, frame, prediction):
        if type(frame) is not int or not 0 <= frame < self.count or not isinstance(prediction, dict):
            raise Invalid("An explicit current frame and prediction object are required")
        if len(canonical(prediction).encode()) > 1_000_000:
            raise Invalid("Causal prediction exceeds 1 MB")
        if frame < self.cursor:
            if prediction != self.rows[frame]:
                raise Invalid("A committed causal prediction cannot be changed")
        else:
            if frame != self.cursor:
                raise Invalid("Future frames cannot be requested before committing the current frame")
            self.trial.ledger.check_active(self.trial.job, self.trial.owner)
            key, _ = self.trial._operation("native_causal_commit", {"frame": frame, "prediction": prediction})
            attempt = self.root / "attempts" / key.replace(":", "-")
            write_json(attempt / "prediction.json", prediction, immutable=True)
            try:
                validated = validate_prediction(
                    self.trial.sample.manifest, attempt, frame=frame, max_bytes=self.trial.limits["code_file_bytes"]
                )["prediction"]
                # Frame identity comes from the task I/O, never caller fields.
                allowed = {"box"} if self.trial.sample.manifest["task_id"] == "V02" else {"detections"}
                if set(validated) != allowed:
                    raise Invalid("Only this frame prediction fields may be committed")
                if "detections" in validated and any(set(x) != {"id", "box", "score"} for x in validated["detections"]):
                    raise Invalid("Detection identity must belong to the current frame")
            except (Invalid, ValueError, TypeError, KeyError, OSError) as error:
                self.trial.ledger.complete_operation(
                    self.trial.job,
                    key,
                    {
                        "frame": frame,
                        "tool_error": str(error)[:1000],
                        "next_frame_revealed": False,
                        "quality_feedback": None,
                    },
                )
                raise
            receipt = {
                "frame": frame,
                "sample_sha256": self.trial.sample.sha256,
                "prediction": validated,
                "previous_commit_sha256": self.previous,
                "new_frame_visible_before_commit": False,
            }
            write_json(self.root / "commits" / f"{frame:06d}.json", receipt, immutable=True)
            self.previous = digest(receipt)
            self.rows.append(validated)
            self.cursor += 1
            self.trial.ledger.complete_operation(
                self.trial.job,
                key,
                {"committed_frame": frame, "commit_sha256": self.previous, "quality_feedback": None},
            )
            self.reveal()
        result = {
            "view": self.trial.sample.public_view(self.cursor),
            "finished": self.cursor == self.count,
            "quality_feedback": None,
        }
        if result["finished"]:
            result["prediction"] = self.prediction()
        return result

    def verify(self, work):
        expected = self.prediction()
        previous = None
        for i, row in enumerate(self.rows):
            receipt = load_json(self.root / "commits" / f"{i:06d}.json")
            if receipt != {
                "frame": i,
                "sample_sha256": self.trial.sample.sha256,
                "prediction": row,
                "previous_commit_sha256": previous,
                "new_frame_visible_before_commit": False,
            }:
                raise Invalid("Original causal receipt chain changed")
            previous = digest(receipt)
        if load_json(Path(work) / "prediction.json") != expected:
            raise Invalid("Final prediction must equal the exact irreversibly committed stream")
        return {"frames_committed": self.cursor, "final_commit_sha256": previous, "future_frames_exposed": False}
