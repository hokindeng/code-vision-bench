<h1 align="center">Code Vision Bench</h1>
<p align="center">
  <strong>Coding Agents Are State-of-the-Art Computer Vision Models</strong><br>
  <a href="https://code-vision-model.com/"><b>Website</b></a> ·
  <a href="https://huggingface.co/datasets/Omni-Reason/code-vision"><b>Data and agent traces</b></a> ·
  <a href="#test-your-own-agent"><b>Test your own agent</b></a> ·
  <a href="study/README.md"><b>Tutorial</b></a> ·
  <a href="#citation"><b>Cite</b></a>
</p>

**One coding agent, nine vision tasks.** For each video it looks at some frames, writes its own program and hands in the result. It gets no training for the task and no other vision model. On average it beats the specialist model built for the task in **five of nine tasks**. This repository has the 303 inputs as [Harbor](https://docs.harborframework.com) tasks, so you can test your own agent on them.

<p align="center">
  <img src="assets/nine-tasks.jpg" width="960" alt="One input for each of nine tasks, with the prediction and score of the agent and of the specialist. The agent scores better on the inputs shown for segmentation, point tracking, depth, camera trajectory, moment retrieval and repetition counting. The specialist scores better on the inputs shown for single-object tracking, multi-object tracking and optical flow.">
</p>
<p align="center"><sub>Real predictions. For each task: the input in the middle of the score differences, among inputs where both gave a valid first answer. The scores are for that input only. <a href="#about-the-picture">Sources</a></sub></p>

| Task | Inputs | Metric | Agent | Specialist | Agent, first attempt | Specialist, first attempt | Name of the specialist |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| Segmentation | 30 | J&F ↑ | **0.846** | 0.731 | **0.765** | 0.731 | ReferFormer |
| Point tracking | 75 | AJ ↑ | **0.780** | 0.707 | **0.749** | 0.707 | CoTracker3 |
| Metric depth | 9 | AbsRel ↓ | **0.127** | 0.207 | **0.127** | 0.207 | Metric Video Depth Anything |
| Camera trajectory | 11 | ATE RMSE ↓ | **0.116** | 0.126 | **0.116** | 0.126 | DROID-SLAM |
| Moment retrieval | 98 | mAP ↑ | **0.579** | 0.495 | **0.579** | 0.434 | CG-DETR |
| Repetition counting | 24 | Normalized MAE ↓ | 2.642 | **0.826** | 2.642 | **0.826** | IVAC-P2L |
| Single-object tracking | 31 | Success AUC ↑ | 0.730 | **0.733** | 0.714 | **0.733** | MixFormerV2-B |
| Multi-object tracking | 13 | HOTA ↑ | 0.397 | **0.516** | 0.369 | **0.516** | DiffMOT |
| Optical flow | 12 | EPE ↓ | 2.837 | **1.690** | 5.303 | **1.690** | VideoFlow |

↑ higher is better, ↓ lower is better. The agent is Codex CLI 0.177.4 with GPT-6.3 Astra, the same for every task. **21 answers were missing at the first attempt and were filled in later. The same five tasks lead either way.** In the first-attempt columns a missing answer counts with a substitute score. If you run your own agent once, compare it with the first-attempt columns. The table does not show that either system is better overall. [What it shows and what it does not](#what-the-comparison-shows)

## Test your own agent

You need Linux, Docker with buildx, and [uv](https://docs.astral.sh/uv/). You do not need to clone this repository or download the data.

```sh
uv tool install harbor==0.31.0
CV=https://github.com/hokindeng/code-vision-bench/blob/v1.0/configs
RAW=https://raw.githubusercontent.com/hokindeng/code-vision-bench/v1.0

# 1. Check your setup: nine inputs with known answers, 0.8 GB. No model, no key
harbor run -c $CV/oracle.yaml --job-name check

# 2. A built-in agent on two short inputs. You pay your model provider
export OPENAI_API_KEY=...        # for claude-code: ANTHROPIC_API_KEY
harbor run -c $CV/quick.yaml -a codex -m openai/YOUR-MODEL --job-name first

# 3. Your own agent. This example calls no model, so it is free to try
curl -LO $RAW/examples/my_agent.py
PYTHONPATH=. harbor run -c $CV/quick.yaml -a my_agent:MyAgent --job-name mine

# 4. Your scores, next to the first attempts of the paper
uv run $RAW/report.py jobs/first
```

The setup is fine if step 1 ends without errors and `report.py jobs/check` shows 1 delivered answer for each task, with the best possible score: 1 for segmentation, point tracking, multi-object tracking and moment retrieval, 0 for depth, camera trajectory, counting and flow, and 0.95 for single-object tracking, [where 1 cannot be reached](docs/harbor.md#read-the-score).

Then use `sample.yaml` for one input of each task, or `full.yaml` for all 303. **The full run is large.** It downloads 18.8 GB of inputs and reference answers. In the paper the 303 first attempts took 52.7 hours of session time, 153.8 million input tokens and 4.6 million output tokens.

- [Write your agent](docs/custom-agents.md). Replace one method in the example, or install your program in the container.
- [Requirements, rules and differences from the paper](docs/harbor.md). The inputs, scorer and time limit are those of the paper. No agent with a model has been run through the Harbor version yet, so we make no claim that scores are the same.
- [Send us a result](CONTRIBUTING.md#send-us-a-result).

The agent gets the frames and one question, and has one hour. During that hour it can reach only its model and the place where it hands in its answer. When the hour is over the answer is final. The reference answers stay in a separate container without network. [What this protects against](docs/harbor.md#what-the-sandbox-guarantees) In the two box-tracking tasks the agent sees frame *t* + 1 only after it has committed its answer for frame *t*.

## What the comparison shows

- **Five averages favor the agent, four favor the specialist,** in both pairs of columns. The points below are about first attempts, which our test was planned for. Input by input, the agent wins more often than it loses in six tasks. The sixth is counting: it wins 14 of 24 videos and ties on five, yet has the worse average, because one video with no complete repetition makes up 95% of its error.
- **Most of these differences could be chance.** No full task met all the conditions we had set in advance for calling the agent better. After correction for nine tests only moment retrieval has a small p-value (0.0081), and eleven missing specialist answers inflate that gap. The study shows neither that the agent is better overall nor that the two are equal.
- **One group met the rule: the 47 point-tracking videos of a robot moving blocks**, all from RGB-Stacking and kept out of our development. The agent led on 42, by 8.50 AJ points on average (Holm p = 0.0432). On the 28 DAVIS videos it trailed by 2.89.
- **Small tasks say little.** Depth has nine inputs from one source, and camera trajectory has eleven from two.
- **Compute is not matched.** The agent had two CPU cores and a remote model. The specialists had a GPU.

<p align="center">
  <a href="results/first-attempts.csv">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="study/tracking-dark.svg">
      <img src="study/tracking-light.svg" width="680" alt="First attempts in AJ points, with marginal 95% intervals. RGB-Stacking +8.50 [1.77, 13.69], DAVIS −2.89 [−8.86, 1.71], all 75 videos +4.25 [−0.48, 8.26].">
    </picture>
  </a>
</p>

## How failures are counted

Both systems gave a valid answer on **282 of 303** first attempts. The agent missed ten answers and the specialists missed eleven, all of them in moment retrieval. The first-attempt columns give each missing answer a fixed substitute, such as empty masks.

The main columns fill these 21 gaps with later runs and with two answers rebuilt from recorded tracking boxes. The budgets differ, so this comparison is exploratory and does not replace the planned test of first attempts. **Six of nine gaps change in size, and none changes direction.**

<p align="center">
  <a href="study/README.md#compare-the-same-inputs">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="study/gaps-dark.svg">
      <img src="study/gaps-light.svg" width="680" alt="Of 303 first attempts, 282 pairs were valid. The agent missed 10 submissions and specialists missed 11. Completing the pairs changed six of nine gaps without reversing any. Positive values favor the agent.">
    </picture>
  </a>
</p>

- **Point tracking.** The lead over CoTracker3 is **4.25 AJ points** on first attempts and **7.31** after completion. The three added answers replace a large penalty for missing files. [Rebuild the comparison](study/README.md#rebuild-the-point-tracking-comparison)
- **Moment retrieval.** The eleven missing specialist answers inflate the first gap to **14.44 mAP points**. With a [repaired specialist](docs/specialists.md#moment-retrieval-cg-detr), run again on all 98 inputs, it is **8.33**, and no longer significant: Holm p = 0.2808 for this repair alone, 0.2106 after completing all tasks. [Why the two values differ](study/README.md#why-the-adjustment-changes)

[Scores and counts](results/comparison.svg) · [First attempts](results/first-attempts.csv) · [Completed pairs](results/completed.csv) · [What changed](results/transitions.csv) · [All results](results/RESULTS.md) · [Protocol](results/PROTOCOL.md)

## Read what the agent did

The [dataset](https://huggingface.co/datasets/Omni-Reason/code-vision) has all 388 sessions with every request, program and image, and the predictions and scores of both systems. Print one session:

```sh
curl -LO https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/main/traces/v04-point-tracking/tapvid-judo-formal__primary.jsonl.gz
python3 -B study trace tapvid-judo-formal__primary.jsonl.gz
```

- **A horse, outlined.** In a scheduled segmentation repeat, the agent drew 11 outlines, carried them along with optical flow and made local edits on 45 of 50 frames. There are no scores for the steps in between.
- **From zero lifts to five.** In a counting video it found five peaks but rejected them all. A new threshold changed the count from zero to five. [Replay the decision in Python](study/README.md#replay-a-counting-decision)
- **One program for each task.** [Nine sessions, step by step](results/FIELDNOTES.md)

A valid file can still follow the wrong object, because the format check says nothing about quality. [What a check can establish](study/README.md#what-a-successful-check-establishes)

## Check our numbers

From a clone, with Python 3.10 or later. No packages, no network.

```sh
python3 -B study compare        # both comparisons, task by task
python3 -B study check          # recompute the reported numbers and figures
python3 -B study --mix 0.5      # equal weight for the two sources of point tracking: the lead falls from 4.25 to 2.81
python3 -B study profiles       # how often each system leads
python3 -B study score --shift 1      # score a synthetic track that is one pixel off: AJ 0.80
python3 -B study score --shift 0.99   # 0.01 pixel closer: AJ 1.00, because the threshold is strict
```

The [analysis](results/reproduce.py) starts from aggregates, and takes the intervals and raw p-values as given. To compute every score again from the predictions, see [the adapter](adapter/README.md#when-the-dataset-changes). This gave the published value for all 691 scores in the dataset. The answers of the repaired retrieval specialist are not there, so its 0.495 cannot be computed again from here. We give [two averages](results/retrieval.csv), one for the 87 inputs it had answered before and one for the 11 new ones. [Score your own coordinates](study/README.md#score-one-track)

## The runner of the paper

The study used its own runner, with a limit of 64 model requests for each input. It is in [`packages/agent-vision-bench`](packages/agent-vision-bench/README.md), with the adapters of the nine specialists. Its demo runs all nine tasks with a scripted model and makes no API calls. [Nine specialists: source, weights, license and setup](docs/specialists.md) · [From video input to a reported number](docs/implementation.md)

```sh
python3 -m venv .venv
.venv/bin/pip install -r packages/agent-vision-bench/requirements.lock
.venv/bin/pip install --no-deps -e . -e packages/agent-vision-bench
.venv/bin/avb doctor
.venv/bin/avb demo runs/demo
```

This needs Linux, Python 3.12, `bubblewrap` and `libseccomp`. `doctor` has to print `"isolation_namespace_probe":true`. On Ubuntu 24.04 it is `false` until [the sandbox is allowed](packages/agent-vision-bench/README.md#install-and-test), and the demo stops with an error.

## What is here

| Path | Contents |
| --- | --- |
| [configs/](configs), [tasks/](tasks), [registry.json](registry.json) | The 303 Harbor tasks, written by [adapter/](adapter/README.md) |
| [examples/](examples) | [`my_agent.py`](examples/my_agent.py), a complete agent to start from, and [`gemini_relay.py`](examples/gemini_relay.py) for [agents that call Gemini](docs/harbor.md#gemini) |
| [report.py](report.py) | The nine-task table for a Harbor job |
| [docs/](docs) | Your own agent, Harbor, the specialists, and how a score is computed |
| [study/](study/README.md) | Tutorial: compare the systems, score a track, replay a decision, read a trace |
| [results/](results/README.md) | Score tables, protocol, and the scripts that recompute the reported numbers |
| [packages/agent-vision-bench/](packages/agent-vision-bench/README.md), [src/](src/code_vision) | The runner, specialist adapters, scorer and statistics of the paper, with tests |

## About the picture

It shows the middle frame of each video, and the whole path for camera trajectory. For moment retrieval it shows the middle of the first correct moment. Each score belongs to the whole input, not to the frame. In repetition counting the agent is better on this input but worse on average.

Sources: Ref-DAVIS17, TAP-Vid (RGB-Stacking), Bonn RGB-D Dynamic, TUM RGB-D, QVHighlights, RepCount-A, LaSOT, DanceTrack, and MPI Sintel (© Blender Foundation, [durian.blender.org](https://durian.blender.org/)). The [dataset card](https://huggingface.co/datasets/Omni-Reason/code-vision) lists their terms.

## License

CC BY-NC 4.0 for our own files, see [LICENSE](LICENSE). The videos, reference answers and specialist models belong to their authors and keep their own terms.

## Citation

```bibtex
@misc{codevision2026,
  title  = {Coding Agents Are State-of-the-Art Computer Vision Models},
  author = {Luo, Zixuan and Luo, Dezhi and Zhao, Zehong and Gao, Qingying and Wu, Yuhan and Zhang, Yilan and Huang, Junruo and Zee, Desmond and Tong, Jingqi and Juefei-Xu, Felix and Zhang, Renrui and Guo, Ziyu and An, Xiang and Yang, Mengyue and Huang, Ziqi and Liu, Ziwei and Yang, Lei and Cai, Zhongang and Wang, Maijunxian and Ji, Ran and Deng, Hokin},
  year   = {2026},
  url    = {https://code-vision-model.com/}
}
```
