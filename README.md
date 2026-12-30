<h1 align="center"><b><i>Code Vision Bench</i></b></h1>
<p align="center">
  <strong>Coding Agents Are State-of-the-Art Computer Vision Models</strong><br>
  <a href="https://code-vision-model.com/">Website</a> ·
  <a href="https://huggingface.co/datasets/Omni-Reason/code-vision">Dataset</a>
</p>

Test your coding agent on computer vision. It gets the frames of a video and a question, writes programs, and hands in an answer. There are 303 visual samples in nine tasks, each scored with the metric of its field and compared with a specialist model.

<p align="center">
  <img src="https://raw.githubusercontent.com/hokindeng/code-vision-bench/v1.0/assets/nine-tasks.jpg" width="960" alt="One sample for each of nine tasks, with the prediction and score of the agent and of the specialist. The agent scores better on the samples shown for segmentation, point tracking, depth, camera trajectory, moment retrieval and repetition counting. The specialist scores better on the samples shown for single-object tracking, multi-object tracking and optical flow.">
</p>

## Quick start

You need Linux, Docker with buildx, and [uv](https://docs.astral.sh/uv/).

```sh
curl -LO https://raw.githubusercontent.com/hokindeng/code-vision-bench/main/bench.py

uv run bench.py codex                # Codex, with your login or OPENAI_API_KEY
uv run bench.py claude-code          # Claude Code, with CLAUDE_CODE_OAUTH_TOKEN or ANTHROPIC_API_KEY
uv run bench.py openai/YOUR-MODEL    # any model
uv run bench.py my_agent.py          # your own agent
```

Each runs two short samples and prints a table of scores. Add `--sample` for one sample of each task, or `--all` for all 303. The full set downloads 18.8 GB and took 52.7 hours of sessions and 153.8 million input tokens in the paper.

`uv run bench.py check` tests your machine with known answers, without a model.

**Any model.** A simple agent is included. Set the key of the provider, as in [LiteLLM](https://docs.litellm.ai/docs/providers). For your own server, such as vLLM, also set `OPENAI_BASE_URL=http://localhost:8000/v1`.

**Your own agent.** Write a file with one function:

```python
def agent(instruction, shell):
    # shell("ls /task") runs a command where the video is and returns its output
    # shell.read("/input/initial-00.png") returns the bytes of a picture
    ...  # give the instruction to your agent
```

If it needs packages: `uv run --with PACKAGE bench.py my_agent.py`.

The answers are public, so give your agent no web access and no trained vision models. This version has not been run with a real model yet, so scores may differ from the paper. Its results and code are in [v1.0](https://github.com/hokindeng/code-vision-bench/tree/v1.0).

## License

Our own files are under the [Apache License 2.0](LICENSE), copyright 2026 Hokin Deng. This also applies to our own files in v1.0 and all earlier commits, which still carry the previous license text.

The videos, the questions and annotations taken from the nine source datasets (also those copied into `tasks/`), and the specialist models belong to their authors and keep their own terms. Some allow non-commercial use only. See [SOURCES.md](https://huggingface.co/datasets/Omni-Reason/code-vision/blob/main/SOURCES.md). The frames in the picture come from Ref-DAVIS17, TAP-Vid (RGB-Stacking), Bonn RGB-D Dynamic, TUM RGB-D, QVHighlights, RepCount-A, LaSOT, DanceTrack and MPI Sintel (© Blender Foundation, [durian.blender.org](https://durian.blender.org/)).
