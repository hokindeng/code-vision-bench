# Results and analysis

The tables behind the numbers of the study, and the scripts that recompute them. The [main page](../README.md) says what the numbers mean.

[Results](RESULTS.md) · [Protocol](PROTOCOL.md) · [Nine programs](FIELDNOTES.md) · [Data dictionary](DATA.md) · [Tutorial](../docs/tutorial.md)

| Path | Contents |
| --- | --- |
| [RESULTS.md](RESULTS.md) | The reported numbers in one page, written by `analysis/reproduce.py` |
| [PROTOCOL.md](PROTOCOL.md) | What each system saw, limits, metrics, substitutes for failures, tests |
| [FIELDNOTES.md](FIELDNOTES.md) | One agent program for each task, step by step |
| [DATA.md](DATA.md) | What each table and column means, and which script draws each figure |
| [tables/](tables), [figures/](figures) | The data (CSV, JSON) and the charts (SVG) |
| [analysis/](analysis) | The scripts. They use the standard library only |
| [SHA256SUMS](SHA256SUMS) | Checksums of the tables, and of the figures that no script draws |

## Recompute the numbers

Run these from the repository root with Python 3.10 or later. They need no packages and no network.

```sh
python3 -B results/analysis compare        # both comparisons, task by task
python3 -B results/analysis check          # checksums, report, figures and tests
python3 -B results/analysis --mix 0.5      # equal weight for the two point-tracking sources
python3 -B results/analysis profiles       # how often each system leads
```

The [tutorial](../docs/tutorial.md) explains these and the other commands. Three scripts can also be called directly, for the full report and for other output formats:

```sh
python3 -B results/analysis/reproduce.py                # print RESULTS.md, add --mix 0.5 to reweight the sources
python3 -B results/analysis/comparison.py --json        # completed scores, also --csv and --svg
python3 -B results/analysis/comparison.py --programs    # checks in the nine examples and in all first attempts
python3 -B results/analysis/profiles.py --bounds        # overlap of faster and more accurate answers, also --svg
```

## Three charts

![Paired scores and exact outcome counts with first-attempt gaps on the same 303 inputs](figures/comparison.svg)

![Nine tasks compared on the same inputs, with exact counts and tie-adjusted shares](figures/radar.svg)

![Jaccard gaps by spatial tolerance and video source](figures/tracking.svg)

In point tracking, the source matters. The first-attempt gap differs by 11.40 points between RGB-Stacking and DAVIS, with an exploratory bootstrap interval of 3.30 to 19.19. The source and split coincide. The strictest spatial tolerance carries the largest gain: on RGB-Stacking the gap falls from 14.84 Jaccard points at one pixel to 4.01 at sixteen pixels on the evaluation grid. Each threshold reuses the same predictions.

## What can be reproduced?

- **From this folder.** The reported comparisons, from aggregate statistics. The scripts check the arithmetic of the exact tracking swaps and recompute the nine-task corrections from the reported counts and p-values. [metrics.py](analysis/metrics.py) defines the metrics and has a reference implementation of point-track scoring.
- **Taken as given.** The bootstrap intervals and randomization p-values. Repeating the original paired resampling requires the source-group records.
- **From the dataset.** The [public traces](https://huggingface.co/datasets/Omni-Reason/code-vision) hold every request and response of the 388 sessions, and per-input scores for both systems.
- **Not from here.** Rerunning the agent requires the model service, authorized benchmark access and the evaluation environment.

## Citation and use

Cite the study with [CITATION.cff](../CITATION.cff). The code, tables, figures and text here are under the [Apache License 2.0](../LICENSE). They contain no video frames, labels or model weights, and the license conveys no rights to third-party media, labels or model weights. Refer to the providers of the original benchmarks and methods for access and terms.
