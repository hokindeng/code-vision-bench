# Results and analysis

Can a coding agent write a vision algorithm for the video in front of it? We let the agent inspect frames, write and run programs, and submit the same kinds of predictions as nine task specialists. It can use conventional vision algorithms and its own visual capabilities. Task training and additional learned predictors are excluded.

[Nine programs](FIELDNOTES.md) · [Results](RESULTS.md) · [Protocol](PROTOCOL.md) · [Data dictionary](SOURCES.md) · [Cite](../CITATION.cff)

![Paired scores and exact outcome counts with first-attempt gaps on the same 303 inputs](comparison.svg)

The agent scores higher on five of nine tasks in both comparisons. In counting, it wins more videos but has a higher mean error. The counting example in the [field notes](FIELDNOTES.md) shows one way the agent measures a repetition. The program finds five peaks and prints zero. At the next request, it changes one threshold. The count becomes five. A motorcycle tracker faces a different constraint. By the time it checks its file, all 1,660 boxes are fixed. [Follow these two decisions and seven others](FIELDNOTES.md), or [explore the aggregate results online](https://code-vision-model.com/).

## Start here

Python 3.10 or later is sufficient. All analysis runs offline using the standard library.

```sh
python3 -B comparison.py
python3 -B comparison.py --programs
python3 -B reproduce.py
python3 -B profiles.py
python3 -B profiles.py --bounds
python3 -B -m unittest -v test_analysis
python3 -B reproduce.py --mix 0.5
```

Start with the two comparisons on the same 303 inputs. Add `--csv`, `--json` or `--svg` to export the paired results. The programs view checks the traces of nine examples and the validation counts for all first attempts. Run `reproduce.py` for the full report and checksum checks. The profiles commands show the first-attempt counts and bounds on the overlap of faster and more accurate responses.

![Nine tasks compared on the same inputs, with exact counts and tie-adjusted shares](radar.svg)

**Try counting.** The agent predicts more accurately than the specialist on 14 inputs, ties on five and trails on five. Its share is (14 + 2.5) / 24 = 68.75%. A single zero reference accounts for 94.6% of its normalized error and reverses the comparison of means. See the signed quartiles in [profiles.csv](profiles.csv).

**Try changing the source mix.** The last command gives the two point-tracking sources equal weight. The mean gap drops from +4.25 to +2.81 AJ points. Use any weight from 0 to 1 for RGB-Stacking.

![Jaccard gaps by spatial tolerance and video source](tracking.svg)

## How to read the results

- **Two comparisons share the same inputs.** The 303 scored pairs include 282 with both outputs valid, 10 with only the specialist valid, and 11 with only the agent valid. No full task satisfies all four prespecified conditions for agent superiority.
- **The source matters.** Within 47 project-held-out RGB-Stacking inputs the agent leads on 42 and gains 8.50 AJ points. Within 28 public DAVIS comparisons it trails by 2.89. The first-attempt gap differs by 11.40 points across sources, with an exploratory bootstrap interval of 3.30 to 19.19. The source and split coincide.
- **The strictest spatial tolerance carries the largest gain.** On RGB-Stacking the gap falls from 14.84 Jaccard points at one pixel to 4.01 at sixteen pixels on the evaluation grid. Each threshold reuses the same predictions.
- **Scoring and delivery interact.** After a post hoc specialist adapter repair on 98 retrieval inputs, the lead falls from 14.44 to 8.33 mAP points. The adjusted p-value for this isolated revision is 0.2808.
- **Completing missing files changes the question.** A mixed-budget follow-up yields 301 pairs of valid submissions. Two more multi-object files can be reconstructed from immutable frame records. The exploratory comparison keeps these separate from native submissions.

## What can be reproduced?

This package reproduces the reported comparisons from aggregate statistics. It includes metric definitions, a reference implementation of point-track scoring, matched request-budget controls, nine submission examples and a comparison of delivery and prediction errors. It contains no video frames, labels or model weights. The package supplies the bootstrap intervals and randomization p-values. It checks the arithmetic of the exact tracking swaps and recomputes the nine-task corrections from the reported counts and p-values. Repeating the original paired resampling requires the source-group records. Rerunning the agent requires the model service, authorized benchmark access and the evaluation environment.

The [public traces](https://huggingface.co/datasets/Omni-Reason/code-vision) hold every request and response of the 388 sessions, and per-input scores for both systems.

## Citation and use

Use the metadata in [CITATION.cff](../CITATION.cff) to cite the study. The paper lists all original benchmarks and methods. Refer to their providers for data access and terms. This package conveys no rights to third-party media, labels or model weights.
