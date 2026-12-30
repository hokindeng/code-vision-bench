<h1 align="center"><b><i>Code Vision Bench</i></b></h1>
<p align="center">
  <strong>Coding Agents Are State-of-the-Art Computer Vision Models</strong><br>
  <a href="https://code-vision-model.com/">Website</a> ·
  <a href="https://huggingface.co/datasets/Omni-Reason/code-vision">Dataset</a>
</p>

<p align="center">
  Coding agents write programs. <b>Can they write programs that see?</b><br>
  303 visual samples · nine tasks · each scored with the metric of its field
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/hokindeng/code-vision-bench/v1.0/assets/nine-tasks.jpg" width="960" alt="One sample for each of nine tasks, with the prediction and score of the agent and of the specialist. The agent scores better on the samples shown for segmentation, point tracking, depth, camera trajectory, moment retrieval and repetition counting. The specialist scores better on the samples shown for single-object tracking, multi-object tracking and optical flow.">
</p>

## Nine tasks

| Task | The agent finds | Samples | Metric |
|---|---|---:|---|
| **Segmentation** | the object that a sentence describes | 30 | J&F ↑ |
| **Single-object tracking** | one object in every frame | 31 | success AUC ↑ |
| **Multi-object tracking** | every person, and who is who | 13 | HOTA ↑ |
| **Point tracking** | where given points move | 75 | AJ ↑ |
| **Optical flow** | the motion of every pixel | 12 | EPE ↓ |
| **Depth** | the distance of every pixel | 9 | AbsRel ↓ |
| **Camera trajectory** | the path of the camera | 11 | ATE RMSE ↓ |
| **Repetition counting** | how often an action repeats | 24 | normalized MAE ↓ |
| **Moment retrieval** | the moments that match a sentence | 98 | moment mAP ↑ |

## Quick start

You need Linux, Docker with buildx, and [uv](https://docs.astral.sh/uv/).

```sh
curl -LO https://raw.githubusercontent.com/hokindeng/code-vision-bench/main/bench.py

# test your machine, without a model
uv run bench.py check

# two short samples
uv run bench.py codex                # your login or OPENAI_API_KEY
uv run bench.py claude-code          # CLAUDE_CODE_OAUTH_TOKEN or ANTHROPIC_API_KEY
uv run bench.py openai/YOUR-MODEL    # the key of your provider, as in LiteLLM
uv run bench.py my_agent.py          # your own function: agent(instruction, shell)

# one sample of each task, or all 303 (18.8 GB)
uv run bench.py codex --sample
uv run bench.py codex --all
```

**Your own agent** is a file with one function:

```python
def agent(instruction, shell):
    # shell("ls /task") runs a command where the video is and returns its output
    # shell.read("/input/initial-00.png") returns the bytes of a picture
    ...  # give the instruction to your agent
```

If it needs a package: `uv run --with PACKAGE bench.py my_agent.py`.

**Your own server**, such as vLLM: set `OPENAI_BASE_URL=http://localhost:8000/v1` and `OPENAI_API_KEY`, then run `openai/YOUR-MODEL`.

The answers are public, so give your agent no web access and no trained vision models. This version has not been run with a real model yet, so scores may differ from the paper. The results and code of the paper are in [v1.0](https://github.com/hokindeng/code-vision-bench/tree/v1.0).

[License](LICENSES.md)
