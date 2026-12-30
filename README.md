<h1 align="center">Code Vision Bench</h1>
<p align="center">
  <strong>Coding Agents Are State-of-the-Art Computer Vision Models</strong><br>
  <a href="https://code-vision-model.com/">Website</a> ·
  <a href="https://huggingface.co/datasets/Omni-Reason/code-vision">Dataset</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/tutorial.md">Tutorial</a> ·
  <a href="#citation">Citation</a>
</p>

Code Vision is an agentic visual programming framework: a coding agent looks at frames, writes programs and returns the result, using code to solve computer vision. This repository is its benchmark, Code Vision Bench. It has 303 visual samples, each belonging to one of nine video tasks, and scores a coding agent against the specialist model built for that task.

<p align="center">
  <img src="docs/assets/nine-tasks.jpg" width="960" alt="One sample for each of nine tasks, with the prediction and score of the agent and of the specialist. The agent scores better on the samples shown for segmentation, point tracking, depth, camera trajectory, moment retrieval and repetition counting. The specialist scores better on the samples shown for single-object tracking, multi-object tracking and optical flow.">
</p>
<p align="center"><sub>Real predictions on one sample per task. Each score is for that sample, not the task average. <a href="docs/tutorial.md#the-picture-in-the-readme">How the samples were chosen</a></sub></p>

## Results

One agent, Codex CLI 0.177.4 with GPT-6.3 Astra, does all nine tasks without task training or another vision model. Its average is better than the specialist's in **five of nine tasks**.

| Task | Samples | Metric | Agent | Specialist | Specialist model |
| --- | ---: | --- | ---: | ---: | --- |
| Segmentation | 30 | J&F ↑ | **0.846** | 0.731 | ReferFormer |
| Point tracking | 75 | AJ ↑ | **0.780** | 0.707 | CoTracker3 |
| Metric depth | 9 | AbsRel ↓ | **0.127** | 0.207 | Metric Video Depth Anything |
| Camera trajectory | 11 | ATE RMSE ↓ | **0.116** | 0.126 | DROID-SLAM |
| Moment retrieval | 98 | mAP ↑ | **0.579** | 0.495 | CG-DETR |
| Repetition counting | 24 | Normalized MAE ↓ | 2.642 | **0.826** | IVAC-P2L |
| Single-object tracking | 31 | Success AUC ↑ | 0.730 | **0.733** | MixFormerV2-B |
| Multi-object tracking | 13 | HOTA ↑ | 0.397 | **0.516** | DiffMOT |
| Optical flow | 12 | EPE ↓ | 2.837 | **1.690** | VideoFlow |

↑ higher is better, ↓ lower is better. These are completed scores: 21 of the 303 pairs lacked a valid answer at the first attempt and were filled in later. [First-attempt scores](results/RESULTS.md#first-attempts) favor the agent in the same five tasks. Compare a single run of your own agent with those.

## Quick start

Each sample is a [Harbor](https://docs.harborframework.com) task that runs in Docker. You need Linux, Docker with buildx, and [uv](https://docs.astral.sh/uv/). You do not need to clone this repository or download the data.

```sh
uv tool install harbor==0.31.0
CV=https://github.com/hokindeng/code-vision-bench/blob/v1.0/configs
RAW=https://raw.githubusercontent.com/hokindeng/code-vision-bench/main

# Check the setup with known answers: one sample per task, 1 GB, no model
harbor run -c $CV/oracle.yaml --job-name check
uv run $RAW/adapter/report.py jobs/check

# Run a built-in agent on two short samples. This calls a paid model
export OPENAI_API_KEY=...
harbor run -c $CV/quick.yaml -a codex -m openai/YOUR-MODEL --job-name first
uv run $RAW/adapter/report.py jobs/first
```

The report prints your scores next to the first attempts of the paper. Use `sample.yaml` for one sample of each task and `full.yaml` for all 303. The full set is large: it downloads 18.8 GB, and its 303 sessions took 52.7 hours in the paper. See [requirements, rules, expected output and cost](docs/harbor.md).

## Run your own agent

The example agent is one Python file. It calls no model, so you can try it for free and then replace one method with your own.

```sh
curl -LO $RAW/examples/my_agent.py
PYTHONPATH=. harbor run -c $CV/quick.yaml -a my_agent:MyAgent --job-name mine
```

The agent gets the frames and a question, and has one hour for each sample. See how to [write an agent](docs/custom-agents.md) and [submit a result](CONTRIBUTING.md#submit-a-result).

## What the comparison shows

- **It does not show that either system is better overall.** The averages favor the agent in five tasks and the specialist in four.
- **Most differences could be chance.** On first attempts, no full task met the conditions we set in advance for calling the agent better. One subgroup did: 47 point-tracking videos from RGB-Stacking.
- **The completed scores are exploratory.** The 21 missing answers come from later runs with different budgets, or were rebuilt from recorded frames. The moment-retrieval specialist was repaired and run again.
- **Some tasks are small.** Depth has nine samples from one source, and camera trajectory has eleven from two.
- **Compute is not matched.** The agent had two CPU cores and a remote model. The specialists had a GPU.
- **The Harbor version has not been run with a model yet.** Its samples, scorer and time limit are those of the paper, but we do not claim that an agent scores the same in both.

[All results](results/RESULTS.md) · [Protocol](results/PROTOCOL.md) · [Harbor and the paper compared](docs/harbor.md#differences-from-the-paper)

## Reproduce our numbers

Run these from a clone with Python 3.10 or later. They need no packages and no network.

```sh
python3 -B results/analysis compare   # completed and first-attempt scores, task by task
python3 -B results/analysis check     # recompute the reported tables and figures
```

These commands start from aggregate scores and take the intervals and raw p-values as given. The [tutorial](docs/tutorial.md) explains the numbers and reads an agent session. To score the published predictions again, use the [adapter](adapter/README.md#when-the-dataset-changes). To study the original experiment, see the [runner](docs/runner.md) (its sandbox needs Linux with `bubblewrap`) and the [nine specialists](docs/specialists.md).

## Repository layout

| Path | Contents |
| --- | --- |
| [`tasks/`](tasks), [`configs/`](configs), [`registry.json`](registry.json) | The 303 Harbor tasks and the run configurations |
| [`adapter/`](adapter/README.md) | The generator of these tasks, and the score report |
| [`examples/`](examples) | An agent to start from, and a relay for Gemini models |
| [`results/`](results/README.md) | Tables, figures, protocol and analysis scripts |
| [`src/code_vision/`](src/code_vision) | The runner, sandbox, scorers and specialist adapters of the paper |
| [`docs/`](docs), [`tests/`](tests) | Documentation and tests |

## License

Our code, tables, figures and text are under the [Apache License 2.0](LICENSE), copyright 2026 Hokin Deng. This also applies to our own files in v1.0 and all earlier commits, which still carry the previous license text.

The videos, the questions and annotations taken from the nine source datasets, and the specialist models belong to their authors and keep their own terms. This also holds for the questions copied into `tasks/` and `adapter/manifest.jsonl`. Some of them allow non-commercial use only. See [SOURCES.md](https://huggingface.co/datasets/Omni-Reason/code-vision/blob/main/SOURCES.md) in the dataset for the data and [docs/specialists.md](docs/specialists.md) for the models. The frames in the picture above come from Ref-DAVIS17, TAP-Vid (RGB-Stacking), Bonn RGB-D Dynamic, TUM RGB-D, QVHighlights, RepCount-A, LaSOT, DanceTrack and MPI Sintel (© Blender Foundation, [durian.blender.org](https://durian.blender.org/)).

## Citation

```bibtex
@misc{codevision2026,
  title  = {Coding Agents Are State-of-the-Art Computer Vision Models},
  author = {Luo, Zixuan and Luo, Dezhi and Zhao, Zehong and Gao, Qingying and Wu, Yuhan and Zhang, Yilan and Huang, Junruo and Zee, Desmond and Tong, Jingqi and Juefei-Xu, Felix and Zhang, Renrui and Guo, Ziyu and An, Xiang and Yang, Mengyue and Huang, Ziqi and Liu, Ziwei and Yang, Lei and Cai, Zhongang and Wang, Maijunxian and Ji, Ran and Deng, Hokin},
  year   = {2026},
  url    = {https://code-vision-model.com/}
}
```
