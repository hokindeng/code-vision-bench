<h1 align="center">Code Vision Bench</h1>
<p align="center">
  <strong>Coding Agents Are State-of-the-Art Computer Vision Models</strong><br>
  <a href="https://code-vision-model.com/"><b>Website</b></a> ·
  <a href="https://huggingface.co/datasets/Omni-Reason/code-vision"><b>Data and agent traces</b></a> ·
  <a href="study/README.md"><b>Tutorial</b></a>
</p>

**The same coding agent writes a vision algorithm for each new video.** Across 303 inputs it scores higher than the corresponding specialist on **five of nine tasks**. It wins more inputs than it loses on six. Counting explains the difference. The agent wins on 14 of 24 videos and ties on five, yet a single large mistake leaves it with a higher mean error.

Both systems delivered valid predictions on **282 of 303 first attempts**. We report all 303 first attempts with failures scored. A second, exploratory comparison keeps valid predictions and uses 19 later submissions plus two reconstructions from recorded tracking boxes. The same five tasks favor the agent in both comparisons. The point tracking lead is concentrated in videos of a robot moving blocks.

[Nine programs](results/FIELDNOTES.md) · [Results](results/RESULTS.md) · [Protocol](results/PROTOCOL.md) · [Data](results/SOURCES.md) · [Cite](#citation)

```sh
python3 -B study compare
python3 -B study check
```

Use Python 3.10+ from the repository root. Both commands run offline with the standard library.

## Accuracy and delivery

**Completed pairs** measure accuracy on all 303 inputs. Follow-ups and a specialist repair brought valid submissions to 301 pairs. We reconstructed two more from frame records. This comparison is exploratory because budgets differ.

**First attempts** retain the planned failure scores for ten missing agent files and eleven missing specialist files. The agent could inspect frames and run code without task training or additional learned predictors.

<p align="center">
  <a href="study/README.md#compare-the-same-inputs">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="study/gaps-dark.svg">
      <img src="study/gaps-light.svg" width="680" alt="Of 303 first attempts, 282 pairs were valid. The agent missed 10 submissions and specialists missed 11. Completing the pairs changed six of nine gaps without reversing any. Positive values favor the agent.">
    </picture>
  </a>
</p>

[Scores and counts](results/comparison.svg) · [Completed pairs](results/completed.csv) · [First attempts](results/first-attempts.csv) · [What changed](results/transitions.csv)

Six gaps changed in size. None reversed direction. A missing prediction can hurt either side.

- **Point tracking.** Across 75 videos, the agent led CoTracker3 by **7.31 AJ points** after completion and **4.25** on first attempts. The three additional tracks contributed −0.05 points on the full denominator. They replaced a much larger penalty for missing files. [Rebuild the comparison](study/README.md#rebuild-the-point-tracking-comparison).
- **Moment retrieval.** Eleven missing specialist outputs inflated the first gap to **14.44 mAP points**. Repairing the specialist reduced it to **8.33**. Adjusting for nine tests gives Holm p = 0.2808 for that repair alone and 0.2106 after completing all tasks. [Why the two values differ](study/README.md#why-the-adjustment-changes).

## When can a program change its answer?

In a scheduled segmentation repeat, the agent drew 11 outlines of a horse, propagated them with optical flow and made local edits on 45 of 50 frames. There are no scores for the intermediate masks.

In a first attempt at counting lifts, the agent found five peaks but rejected them all. A new threshold changed the count from **zero to five**. [Replay the decision in Python](study/README.md#replay-a-counting-decision).

An offline program can revisit earlier frames. An online tracker must commit each box before seeing the next frame. A file can pass a format check even if its coordinates drift to the wrong object. Run `python3 -B study programs` to [see what a check can establish](study/README.md#what-a-successful-check-establishes).

```sh
python3 -B study score --shift 1
python3 -B study score --shift 0.99
```

On a synthetic track, moving the prediction 0.01 pixel closer changes Average Jaccard from **0.80 to 1.00**. The scorer uses a strict distance threshold. [Try your own coordinates](study/README.md#score-one-track).

## Does the tracking lead generalize?

Only the 47 project-held-out RGB-Stacking videos met the prespecified rule for a subgroup. On first attempts, the agent led on 42 of 47, with a mean gap of **+8.50 AJ points** (holdout Holm p = 0.0432). On 28 DAVIS videos it trailed by **2.89**. Source and split coincide.

<p align="center">
  <a href="results/first-attempts.csv">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="study/tracking-dark.svg">
      <img src="study/tracking-light.svg" width="680" alt="First attempts in AJ points, with marginal 95% intervals. RGB-Stacking +8.50 [1.77, 13.69], DAVIS −2.89 [−8.86, 1.71], all 75 videos +4.25 [−0.48, 8.26].">
    </picture>
  </a>
</p>

```sh
python3 -B study --mix 0.5
python3 -B study profiles
```

Equal source weights move the first-attempt gap from +4.25 to +2.81 AJ points. The second command counts how often each system leads. A narrow lead counts as much as a large one. [Read the frequency chart](study/README.md#how-often-and-by-how-much).

## Read what the agent did

The [dataset](https://huggingface.co/datasets/Omni-Reason/code-vision) holds all 388 sessions with every request, program and image, and the score of each input for both systems. Download a trace and print it.

```sh
curl -LO https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/main/traces/v04-point-tracking/tapvid-judo-formal__primary.jsonl.gz
python3 -B study trace tapvid-judo-formal__primary.jsonl.gz
```

## Run the benchmark

Linux, Python 3.12, `bubblewrap` and `libseccomp`. The demo runs all nine tasks with a scripted model and makes no API calls.

```sh
python3 -m venv .venv
.venv/bin/pip install -r packages/agent-vision-bench/requirements.lock
.venv/bin/pip install --no-deps -e . -e packages/agent-vision-bench
.venv/bin/avb doctor
.venv/bin/avb demo runs/demo
```

[Benchmark package](packages/agent-vision-bench/README.md) · [From video input to a reported number](docs/implementation.md)

## What is here

| Path | Contents |
| --- | --- |
| [study/](study/README.md) | Hands-on tutorial. Compare systems, score a track, replay a decision, read a trace |
| [results/](results/README.md) | Score tables, protocol and the scripts that recompute the reported numbers |
| [packages/agent-vision-bench/](packages/agent-vision-bench/README.md) | The benchmark: agent runner, nine specialists, dataset converters, scoring, statistics and tests |
| [src/code_vision/](src/code_vision) | Sandboxed execution and the experiment store |

## Reproducibility

The [analysis](results/reproduce.py) checks the score differences, corrections and sensitivity calculations from aggregates. Intervals and raw p-values are supplied. A full run needs the original datasets, the specialist weights and a model endpoint. The study establishes neither overall superiority nor equivalence.

## License

CC BY-NC 4.0, see [LICENSE](LICENSE). The datasets and the specialist models belong to their authors and keep their own terms.

## Citation

```bibtex
@misc{codevision2026,
  title  = {Coding Agents Are State-of-the-Art Computer Vision Models},
  author = {Luo, Zixuan and Wang, Maijunxian and Zhao, Zehong and Gao, Qingying and Wu, Yuhan and Zhang, Yilan and Huang, Junruo and Ji, Ran and Tong, Jingqi and Cai, Zhongang and Yang, Lei and Juefei-Xu, Felix and Zhang, Renrui and Guo, Ziyu and Yang, Mengyue and Huang, Ziqi and An, Xiang and Liu, Ziwei and Zee, Desmond and Luo, Dezhi and Deng, Hokin},
  year   = {2026},
  url    = {https://code-vision-model.com/}
}
```
