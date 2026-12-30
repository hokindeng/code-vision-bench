"""A complete agent for the Code Vision tasks. It calls no model and costs nothing.

    PYTHONPATH=. harbor run -c https://github.com/hokindeng/code-vision-bench/blob/v1.0/configs/quick.yaml -a my_agent:MyAgent --job-name mine

It runs one shell command at a time in the task container and reads the output, as most coding agents do. To test
your own agent, replace `next_command` and keep the rest. The commands it gives now hand in a constant answer for
any of the nine tasks, so scores are low. This class runs on your computer. An agent that has to be installed in the
container is a different class: see docs/custom-agents.md.
"""

import json

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext


class MyAgent(BaseAgent):
    max_commands = 64

    @staticmethod
    def name() -> str:
        return "my-agent"

    def version(self) -> str:
        return "1.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        """Runs before the hour starts. The container can reach npm only. Use environment.upload_file for your own files."""

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        """Runs for at most one hour. Only a submitted answer counts, or for online tasks every committed frame."""
        history = []
        for _ in range(self.max_commands):
            command = await self.next_command(instruction, history)
            if command is None:
                break
            result = await environment.exec(command, cwd="/work")
            history.append(
                {
                    "command": command,
                    "exit_code": result.return_code,
                    "output": (result.stdout or "") + (result.stderr or ""),
                }
            )
            (self.logs_dir / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
        context.metadata = {"commands": len(history)}  # n_input_tokens, n_output_tokens and cost_usd go here too

    async def next_command(self, instruction: str, history: list[dict]) -> str | None:
        """REPLACE THIS. Send the instruction and the history to your model, return its next command or None to stop.

        self.model_name is the value of `-m`. To show your model a picture from the container, fetch it in `run`:
        await environment.download_file("/input/initial-00.png", self.logs_dir / "initial-00.png")
        """
        if history and history[-1]["exit_code"]:
            return None
        commands = [f"cat > baseline.py <<'END'\n{BASELINE}END\npython baseline.py", "avb validate", "avb submit"]
        return commands[len(history)] if len(history) < len(commands) else None


BASELINE = r"""
import json, shutil, sys
import numpy as np

task = json.load(open("/task/input.json"))
frames, question = task["frames"], task["inputs"]
n, height, width = len(frames), frames[0]["height"], frames[0]["width"]

def same_array(key, array, count, **more):
    np.save("same.npy", array)
    for i in range(count):
        shutil.copyfile("same.npy", f"{i}.npy")
    return {key: [{"frame": i, "path": f"{i}.npy"} for i in range(count)], **more}

match task["task_id"]:
    case "V01":  # segmentation: mark nothing
        answer = same_array("masks", np.zeros((height, width), np.uint8), n)
    case "V02" | "V03":  # tracking, online: the next frame arrives after this one is committed
        sys.path.insert(0, "/input")
        from native_stream import current, commit
        prediction = {"box": question["initial_box"]} if task["task_id"] == "V02" else {"detections": []}
        view = current()
        while view["frames"]:
            view = commit(view["current_frame"], prediction)
        sys.exit()
    case "V04":  # point tracking: every point stays where it was
        points = question["queries"]
        np.save("tracks.npy", np.array([[[p["x"], p["y"]]] * n for p in points], float))
        np.save("occluded.npy", np.zeros((len(points), n), bool))
        answer = {"tracks": "tracks.npy", "occluded": "occluded.npy", "query_ids": [p["id"] for p in points]}
    case "V05":  # optical flow: nothing moves
        answer = same_array("flows", np.zeros((height, width, 2), np.float32), n - 1)
    case "V06":  # depth: a wall two metres away
        answer = same_array("depths", np.full((height, width), 2, np.float32), n, unit="m")
    case "V07":  # camera trajectory: the camera stands still
        answer = {"convention": "camera_to_world", "poses": [
            {"frame": i, "timestamp_s": f["timestamp_s"], "matrix": np.eye(4).tolist()} for i, f in enumerate(frames)]}
    case "V08":  # repetition counting: four times
        answer = {"count": 4.0}
    case "V09":  # moment retrieval: the whole video
        answer = {"moments": [{"start_s": 0.0, "end_s": question["duration_s"], "score": 0.5}]}
json.dump(answer, open("prediction.json", "w"))
"""
