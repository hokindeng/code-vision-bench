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

## Test your model

You need Linux, Docker with buildx, and [uv](https://docs.astral.sh/uv/).

```sh
curl -LO https://raw.githubusercontent.com/hokindeng/code-vision-bench/main/bench.py

export OPENAI_API_KEY=...
export OPENAI_BASE_URL=http://localhost:8000/v1    # only for your own server, such as vLLM
uv run bench.py openai/YOUR-MODEL
```

This runs two short samples and prints a table of scores. A simple agent is included: it runs the commands of your model and shows it the pictures it asks for. Other providers work with the names and keys of [LiteLLM](https://docs.litellm.ai/docs/providers).

| Add | To run |
| --- | --- |
| `--sample` | One sample of each task |
| `--all` | All 303. This downloads 18.8 GB. In the paper it took 52.7 hours of sessions and 153.8 million input tokens |

`uv run bench.py check` tests your machine with known answers, without a model.

## Test an agent

```sh
uv run bench.py codex openai/YOUR-MODEL
uv run bench.py claude-code anthropic/YOUR-MODEL
uv run bench.py my_agent.py
```

The last one is your own. Write a file with one function:

```python
def agent(instruction, shell):
    # shell("ls /task") runs a command where the video is and returns its output
    # shell.read("/input/initial-00.png") returns the bytes of a picture
    ...  # give the instruction to your agent
```

If it needs packages: `uv run --with PACKAGE bench.py my_agent.py`.

## Rules for a valid result

- **One attempt per sample. A failure counts.** Repeat only samples that the table lists as without a score.
- **Compare only rows where all samples were scored.** Check `Delivered`: a missing answer gets a fixed substitute score.
- **No learned vision models, other language models or web search.** Nothing enforces this.
- **Open no host except the one of your model.** The answers are public, and Hugging Face, GitHub, PyPI, Debian and Google hosts lead to some of them. For the same reason, keep the dataset away from an agent that runs on your computer.
- **Do not run a Gemini model inside the container.** Harbor opens its host by itself, and that host leads to the point-tracking answers. Call Gemini from your computer, as above, or use [this relay](https://github.com/hokindeng/code-vision-bench/blob/v1.0/docs/harbor.md#gemini).

[More on the sandbox, other agents and errors](https://github.com/hokindeng/code-vision-bench/blob/v1.0/docs/harbor.md). To share a result, open an issue with your command, the table and a link to the job folder. Remove keys from the folder first.

## Results of the paper

| Task | Samples | Metric | Agent | Specialist | Specialist model |
| --- | ---: | --- | ---: | ---: | --- |
| Segmentation | 30 | J&F ↑ | **0.846** | 0.731 | ReferFormer |
| Point tracking | 75 | AJ ↑ | **0.780** | 0.707 | CoTracker3 |
| Metric depth | 9 | AbsRel ↓ | **0.127** | 0.207 | Metric Video Depth Anything |
| Camera trajectory | 11 | ATE RMSE ↓ | **0.116** | 0.126 | DROID-SLAM |
| Moment retrieval | 98 | mAP ↑ | **0.579** | 0.495 | CG-DETR |
| Single-object tracking | 31 | Success AUC ↑ | 0.730 | **0.733** | MixFormerV2-B |
| Multi-object tracking | 13 | HOTA ↑ | 0.397 | **0.516** | DiffMOT |
| Optical flow | 12 | EPE ↓ | 2.837 | **1.690** | VideoFlow |
| Repetition counting | 24 | Normalized MAE ↓ | 2.642 | **0.826** | IVAC-P2L |

The agent is Codex CLI 0.177.4 with GPT-6.3 Astra. Its average is better in five of nine tasks. This does not show that either is better overall. In this table, 21 answers missing at the first attempt were filled in later. One run of your agent is a first attempt, so after `--all` the table shows the first attempts of the paper beside it. Each sample here is a [Harbor](https://docs.harborframework.com) task. This version has not been run with a model yet, so scores may differ from the paper.

The code and analysis of the paper are in [v1.0](https://github.com/hokindeng/code-vision-bench/tree/v1.0).

## License

Our own files are under the [Apache License 2.0](LICENSE), copyright 2026 Hokin Deng. This also applies to our own files in v1.0 and all earlier commits, which still carry the previous license text.

The videos, the questions and annotations taken from the nine source datasets (also those copied into `tasks/`), and the specialist models belong to their authors and keep their own terms. Some allow non-commercial use only. See [SOURCES.md](https://huggingface.co/datasets/Omni-Reason/code-vision/blob/main/SOURCES.md). The frames in the picture come from Ref-DAVIS17, TAP-Vid (RGB-Stacking), Bonn RGB-D Dynamic, TUM RGB-D, QVHighlights, RepCount-A, LaSOT, DanceTrack and MPI Sintel (© Blender Foundation, [durian.blender.org](https://durian.blender.org/)).
