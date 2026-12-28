# Test your own agent

[Overview](../README.md) · [Requirements, rules and differences from the paper](harbor.md) · [Send us a result](../CONTRIBUTING.md)

There are three ways, depending on where your agent runs.

| Your agent | Use |
| --- | --- |
| is one that Harbor has | `-a codex -m openai/YOUR-MODEL` or `-a claude-code -m anthropic/YOUR-MODEL`. `harbor run --help` lists the names. Set the key of the model first, `export OPENAI_API_KEY=...` or `export ANTHROPIC_API_KEY=...`. [Others need more hosts for their setup](harbor.md#installing-other-agents), and [Gemini needs a relay](harbor.md#gemini) |
| is a loop on your computer that sends shell commands | [`examples/my_agent.py`](../examples/my_agent.py), below |
| is a program that has to be installed in the container | [a small class](#an-agent-that-runs-in-the-container) |

## A loop on your computer

[`my_agent.py`](../examples/my_agent.py) is a complete agent. It calls no model, so you can run it before you change anything.

```sh
curl -LO https://raw.githubusercontent.com/hokindeng/code-vision-bench/v1.0/examples/my_agent.py
PYTHONPATH=. harbor run -c https://github.com/hokindeng/code-vision-bench/blob/v1.0/configs/quick.yaml \
  -a my_agent:MyAgent --job-name mine
```

It hands in constant answers, so its scores are low: it counts four repetitions in every video and calls every camera still. Then replace one method:

```python
async def next_command(self, instruction, history):
    reply = await my_model(self.model_name, instruction, history)   # yours
    return reply.command                                            # or None to stop
```

- `instruction` is the full text of the task. `history` has every command so far with its output and exit code.
- `self.model_name` is what you pass with `-m`.
- To show your model a picture, fetch it in `run`: `await environment.download_file("/task/frames/000000.png", self.logs_dir / "0.png")`. The names of the frames are in `/task/input.json`. Up to four small previews are at `/input/initial-00.png` and on.
- Your model is called from your computer. The container needs no access to it.
- Everything you write to `self.logs_dir` ends up in the job folder, in `agent/`.
- Set `context.n_input_tokens`, `context.n_output_tokens` and `context.cost_usd`. Harbor then reports them.

`No module named 'my_agent'` means that `PYTHONPATH=.` is missing, or that you are in another folder.

## An agent that runs in the container

Harbor installs the program before the hour starts. The container can then reach npm, but not PyPI or GitHub, [because they lead to reference answers](harbor.md#installing-other-agents). So upload everything that is not on npm from your computer. During the hour only your model can be reached. This is the whole class. Put your own files and command in it.

```python
import shlex
from pathlib import Path

from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template


class MyCli(BaseInstalledAgent):
    @staticmethod
    def name() -> str:
        return "my-cli"

    async def install(self, environment):
        await environment.upload_dir(Path(__file__).parent / "wheels", "/opt/wheels")  # pip download -d wheels my-package
        await self.exec_as_agent(environment, "pip install --user --no-index --find-links /opt/wheels my-package")

    @with_prompt_template
    async def run(self, instruction, environment, context):
        command = f"~/.local/bin/my-command {shlex.quote(instruction)}"
        await self.exec_as_agent(environment, f"{command} 2>&1 | tee /logs/agent/output.txt")  # kept in the job folder
```

```sh
PYTHONPATH=. harbor run -c <config> -a my_cli:MyCli \
  --allow-agent-host api.example.com --ae MY_API_KEY=$MY_API_KEY
```

Everything in `/logs/agent` ends up in `agent/` of the trial. Let your program print its commands there: it is the only record of what the agent did. Name every host the agent needs during its hour. Get the wheels for Linux and Python 3.12. The container has Python 3.12, NumPy, SciPy, Pillow, OpenCV, Node 22, npm, git, curl and ripgrep, and the agent is the user `agent`. The Harbor documentation has [more on custom agents](https://docs.harborframework.com/agents/custom-agents), such as reading tokens and trajectories.

## What the agent finds

| Path | |
| --- | --- |
| `/task/input.json` | The question, and one record for each frame with path, size and time |
| `/task/frames/` | All frames. For the two tracking tasks with boxes, only the frames released so far |
| `/work` | Its folder. The answer goes to `/work/prediction.json`, with arrays beside it as `.npy` files |
| `avb validate` | Checks the format, and that no frame or question is missing. Says nothing about quality |
| `avb submit` | Hands in the answer. **An answer that was not submitted counts as a failure.** It may submit again, and the last accepted answer counts. When the hour is over it is final |

Single- and multi-object tracking are online. The agent gets one frame, commits the boxes for it, and only then gets the next one. A committed frame cannot be changed, and all frames have to be committed.

```python
import sys; sys.path.insert(0, "/input")
from native_stream import current, commit

view = current()
while view["frames"]:
    image = "/task/" + view["frames"][0]["path"]
    view = commit(view["current_frame"], {"box": [x, y, width, height]})
```

The format of each answer is part of the task text. The nine formats, with the exact checks, are in [`tasks.py`](../packages/agent-vision-bench/src/agent_video_bench/tasks.py). `my_agent.py` writes a valid answer for all of them.
