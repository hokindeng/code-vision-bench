<h1 align="center"><b><i>Code Vision Bench</i></b></h1>
<p align="center">
  <strong>Coding Agents Are State-of-the-Art Computer Vision Models</strong><br>
  <a href="https://hokindeng.com/code-vision.pdf">Paper</a> ·
  <a href="https://code-vision-model.com/">Website</a> ·
  <a href="https://huggingface.co/datasets/Omni-Reason/code-vision">Dataset</a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/hokindeng/code-vision-bench/v1.0/assets/nine-tasks.jpg" width="960" alt="One sample for each of nine tasks, with the prediction and score of the agent and of the specialist. The agent scores better on the samples shown for segmentation, point tracking, depth, camera trajectory, moment retrieval and repetition counting. The specialist scores better on the samples shown for single-object tracking, multi-object tracking and optical flow.">
</p>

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

If it needs a package: 

```uv run --with PACKAGE bench.py my_agent.py```

[License](LICENSES.md)
