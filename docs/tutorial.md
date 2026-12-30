# Tutorial: check the results and read a session

[Overview](../README.md) · [Protocol](../results/PROTOCOL.md) · [All results](../results/RESULTS.md) · [Data dictionary](../results/DATA.md)

This page works through the published numbers with small commands. Run them from the root of a clone with Python 3.10 or newer. They use local files and the standard library, so nothing has to be installed. The [dataset](https://huggingface.co/datasets/Omni-Reason/code-vision) holds the full agent sessions.

## Compare the same inputs

```sh
python3 -B results/analysis compare
python3 -B results/analysis compare --csv
python3 -B results/analysis compare --svg light > gaps.svg
```

The **completed** and **first** scores cover the same 303 inputs. In the first scores, every missing answer counts with a fixed substitute, such as empty masks. In the completed scores, later answers take its place. Positive gaps favor the coding agent. For scores such as AJ, subtract the specialist score from the agent score. For errors such as EPE, reverse the subtraction. Read across a row because the metrics have different units.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../results/figures/gaps-dark.svg">
    <img src="../results/figures/gaps-light.svg" width="680" alt="Of 303 first attempts, 282 pairs were valid. The agent missed 10 submissions and specialists missed 11. Completing the pairs changed six of nine gaps without reversing any. Positive values favor the agent.">
  </picture>
</p>

**The completed scores are exploratory.** We filled gaps in a fixed order. Some inputs received additional computation. Two multi-object tracking submissions were reconstructed from immutable frame records. The column of first attempts retains every failure under the original scoring rule. The six changes preserve the direction of all nine differences.

The CSV command joins the nine `All` rows of [first-attempts.csv](../results/tables/first-attempts.csv) and [completed.csv](../results/tables/completed.csv) by task. It keeps both sets of scores, intervals, raw p-values and Holm adjustments at source precision. Fields for the depth test stay empty because it has only one source group. The last command redraws the overview. Use `dark` for the other theme.

### Where the 21 missing pairs went

First attempts yielded 293 valid agent files and 292 valid specialist files, with 282 valid pairs. Ten pairs lacked an agent file, and eleven lacked a specialist file. The two systems' scores stayed fixed for the original 282 valid pairs. The follow-up order determined which submission to use.

| Step | Added | Pairs available |
| --- | ---: | ---: |
| Two valid first attempts | 282 | 282 |
| Repair the retrieval adapter across 98 inputs | 11 | 293 |
| Use scheduled repeats | 2 | 295 |
| Use diagnostic runs | 5 | 300 |
| Use one additional attempt | 1 | 301 |
| Recover two multi-object predictions from frame records | 2 | 303 |

Check the running totals in [design.json](../results/tables/design.json). In [transitions.csv](../results/tables/transitions.csv), sum `pair_score_changes` and `outcome_changes`. Scores changed on 21 pairs. Twelve changed the leader or tie status. In the other nine, the outcome stayed the same. Accuracy comes from a separate evaluation against hidden labels.

### Why the adjustment changes

In [retrieval.csv](../results/tables/retrieval.csv), the 87 valid specialist results stay fixed. The other 11 move from a failure score of zero to a mean near 0.54394. Over all 98 inputs, this removes `100 × 11 × 0.54394 / 98 ≈ 6.11` points from the **+14.44 mAP** first-attempt gap.

The answers of the repaired specialist are not in the dataset. Its completed score of 0.495 can therefore not be computed again from predictions, only from these two averages.

Both follow-up comparisons have the same **+8.33 mAP** gap and raw p = 0.0351. The other eight tasks determine the rank of this p-value in each Holm correction.

- Replace only the retrieval p-value in the first-attempt family. The corrected value is **0.2808**.
- Recompute the family with all tasks completed. The corrected value is **0.2106**.

Neither follow-up meets the 0.05 threshold. The small adjusted p-value in the original row cannot establish superiority because the specialist had eleven failures.

## Rebuild the point tracking comparison

The completed mean is 0.77965245 for the agent and 0.70655547 for CoTracker3. Multiply their difference by 100 for **+7.31 AJ points** (exploratory Holm p = 0.0009). The first-attempt gap is **+4.25** (Holm p = 0.4151). Only the first-attempt comparison uses the original decision rule.

| Contribution on the denominator of 75 | Completed | First |
| --- | ---: | ---: |
| 72 original valid pairs | +7.36 | +7.36 |
| 3 other inputs | −0.05 | −3.11 |
| Total AJ points | **+7.31** | **+4.25** |

The later tracks still trailed the specialist on average. Their smaller deficit accounts for the larger overall gap. Removing those three inputs entirely would give +7.66 on 72 pairs, a third comparison. Within the 47 RGB-Stacking videos, the agent led on 44 completed pairs and 42 first attempts. On DAVIS it led on 12 of 28 completed pairs.

**Rebuild the first-attempt column from five spatial tolerances.**

```sh
python3 -B results/analysis
python3 -B results/analysis --mix 0.5
python3 -B results/analysis --mix 0
```

1. Open [tolerances.csv](../results/tables/tolerances.csv). Take the two `RGB-Stacking` rows with population `All`. At one pixel the agent scores 0.6703383 and CoTracker3 scores 0.5219809. Subtract and multiply by 100 for **+14.84 Jaccard points**.
2. Repeat for 2, 4, 8 and 16 pixels. Average the five unrounded differences for **+8.50 AJ points**. Each threshold uses the same predictions. DAVIS gives **−2.89**. Only the 47 held-out RGB-Stacking inputs satisfy the prespecified subgroup rule (Holm p = 0.0432).
3. Weight the two source means by 47/75 and 28/75 for **+4.25**. Equal weights give **+2.81**. Zero RGB-Stacking weight leaves DAVIS alone. This calculation keeps the observed means fixed. It cannot test a source interaction because source and split coincide.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../results/figures/tracking-dark.svg">
    <img src="../results/figures/tracking-light.svg" width="680" alt="First attempts in AJ points, with marginal 95% intervals. RGB-Stacking +8.50 [1.77, 13.69], DAVIS −2.89 [−8.86, 1.71], all 75 videos +4.25 [−0.48, 8.26].">
  </picture>
</p>

All 75 completed pairs have AJ scores, but only 73 have all five components. Use the completed AJ directly. The bounds on individual tolerances are in Figure 3 of the paper. A three-pixel error can miss at two pixels and count as a hit at four.

[Five tolerances, plotted](../results/figures/tracking.svg) · [First-attempt estimates and intervals](../results/tables/first-attempts.csv)

## Score one track

A point moves right on a 256 × 256 grid. We reveal its location at frame zero. A synthetic tracker predicts the correct motion but stays one pixel to the right in every subsequent frame. All points remain visible.

```sh
python3 -B results/analysis score --shift 1
python3 -B results/analysis score --shift 0.99
```

| Shift in pixels | J at 1 px | J at 2, 4, 8 and 16 px | Average Jaccard |
| ---: | ---: | ---: | ---: |
| 1.00 | 0 | 1 | 0.80 |
| 0.99 | 1 | 1 | 1.00 |

Why does 0.01 pixel matter? The [scorer](../results/analysis/metrics.py) scales both axes to 256 pixels, skips the query frame and uses a **strict** distance threshold. A hit requires both points to be visible. At each tolerance, divide hits by the number of visible reference and predicted points combined, minus hits. Average the five Jaccard values to get AJ. A one-pixel error misses the first threshold on every frame.

To score a different trajectory, edit a copy of [track.csv](../results/tables/track.csv) and pass its path. This synthetic example includes one correct match, one false visibility and one missed visibility.

```sh
python3 -B results/analysis score --csv results/tables/track.csv
```

Expect **0.3333 AJ** at the default size. Use the header as written, one row per frame starting at zero, coordinates in original pixels, and `1` for visible or `0` for hidden. Supply numeric coordinates even when hidden. For another raster, add `--width 512 --height 288`. This exercise scores one query. Paper inputs contain many queries and use the full benchmark protocol.

## Check all nine tasks

```sh
python3 -B results/analysis tasks
python3 -B results/analysis tasks --csv
python3 -B results/analysis tables
python3 -B results/analysis check
```

`tasks` compares the nine full samples. Read each row in its own metric. The arrow marks the better direction, and a positive signed gap favors the agent. Use `--csv` to print all fields from the nine `All` rows of [first-attempts.csv](../results/tables/first-attempts.csv) at their original precision. The displayed scores are rounded. For point tracking, subtracting the displayed four-decimal scores can give 0.0424, while the gap computed before rounding is 0.04249038, or +4.25 AJ points.

`tables` prints the checked [results](../results/RESULTS.md). `check` checks the tables against `results/SHA256SUMS`, compares the rebuilt report with the stored one, redraws both themes of the gap chart and tracking intervals and runs the analysis tests. A changed file should stop the check. Restore a verified copy before interpreting results.

- **Primary comparison.** All 303 pairs enter, including 10 missing agent submissions and 11 missing specialist submissions. Follow the [task-specific fallbacks](../results/PROTOCOL.md). For error metrics, a lower score is better. The reported gap always favors the agent when positive. Metrics use different units, so there is no pooled nine-task score.
- **Decision rule.** Check for a positive gap, a positive lower interval bound, Holm-adjusted p ≤ 0.05 and zero specialist failures. The full, project-held-out and public panels each reserve nine slots. [The analysis](../results/analysis/reproduce.py) recalculates Holm adjustments from supplied raw p-values. Bootstrap intervals and raw randomization p-values require restricted source-group records to regenerate.
- **Iteration.** [Matched controls](../results/tables/matched.csv) allow code execution on both sides. Six of nine estimates favor iteration on the 50 matched inputs. None survives correction. Image presentations include repeated history and total 4,767 for iteration versus 170 for one request. This comparison cannot isolate the effect of feedback. The 35 [scheduled repeats](../results/tables/sensitivity.csv) are separate from this comparison.

### How often and by how much

```sh
python3 -B results/analysis profiles
python3 -B results/analysis profiles --svg > my-profile.svg
```

The second command writes a local copy of the [first-attempt radar chart](../results/figures/radar.svg). It calls the [same analysis script](../results/analysis/profiles.py). To reconstruct the axes from [profiles.csv](../results/tables/profiles.csv), select `split=All`, `population=All` and `comparator=Specialist`. Only these nine rows describe the full first attempts. The other 50 rows reuse inputs in subgroups, paired controls, repeats or the specialist revision.

A per-input win counts once, regardless of the size of the gap. In repetition counting, the agent led on 14 inputs, tied on five and trailed on five. Its strict win rate was 14/24, or 58.33%. Giving each system half credit for ties yields (14 + 5/2)/24 = **68.75%** for the agent. Yet its mean normalized error was **2.6425** against the specialist's **0.8262**, where lower is better. The frequency of wins and the size of errors answer different questions.

In the [interactive radar chart](https://code-vision-model.com/#radar), compare the two systems along one axis at a time. Each share uses exact ties and the prescribed substitutes for failures. The area of the polygon has no statistical meaning. These comparisons cannot establish an overall ranking.

For optical flow, the task score weights valid pixels. For multiple-object tracking, HOTA aggregates detection and association statistics across thresholds. Averaging per-input differences cannot reconstruct either task score. Depth has one source group and camera trajectories have two. The number of inputs alone can overstate independent evidence.

### Matched requests

```sh
python3 -B results/analysis profiles --bounds
python3 -B results/analysis examples
```

On ten matched retrieval inputs, iteration was more accurate on six and had a shorter request span on eight. At least four and at most six inputs satisfy both conditions. The overlap is bounded by `max(0, 6 + 8 − 10)` and `min(6, 8)`. See the [matched scores](../results/tables/matched.csv) and [timing definitions](../results/DATA.md#timing-and-delivery).

The second command reads [examples.csv](../results/tables/examples.csv). Each task contributes its first verified primary submission in anonymized ID order. The point tracking example spans 250 frames and 56 requests. This selection rule does not use scores.

## What a successful check establishes

Run `python3 -B results/analysis programs` to call [comparison.py](../results/analysis/comparison.py) with `--programs`. Read [programs.csv](../results/tables/programs.csv) for the first-attempt groups and [episodes.csv](../results/tables/episodes.csv) for the [nine illustrated programs](../results/FIELDNOTES.md). The nine sessions account for 425 requests and form a subset of the 303 first attempts.

In offline frame tasks, the first check appeared at median request 4, with a median of 55 requests still to come. Online trackers reached their first check at median request 60 with one request left. They could inspect earlier boxes but could no longer change them.

Across the 303 first attempts, 302 sessions contained a validation statement. For 290 the first statement could be matched to an adjacent return. In 284 the return was positive without a detected error. Of those, 255 later received an image. In 205 an image preceded another successful check. This sequence cannot tell us what changed, whether the image prompted a revision or how a revision affected the score. The online group lacks matched later returns, so its rate is unobserved.

Keep two denominators separate. The 303 first attempts account for 11,387 model requests. Adding 35 scheduled repeats and 50 one-request controls brings the total to 388 sessions and 12,819 requests. An HTTP success code describes transport. It cannot establish that a prediction reached the scorer.

## Replay a counting decision

In a first attempt on a weightlifting video, the agent identified five peaks. To count a lift, it checked whether the signal after that peak fell below a threshold. The five local minima were already available by request 4. Run this reduced decision rule in Python.

```python
lows = [18, 17, 17, 15, 17]
for limit in (11, 21):
    print(limit, sum(value < limit for value in lows))
```

The two lines print `11 0` and `21 5`. The agent recorded zero lifts on request 4 and five on request 5. The images shown in Figure 8 of the paper arrived on request 6. They cannot explain the earlier change. The snippet replays the threshold decision from measured values and leaves out peak detection.

## Read two programs

**Segmentation, scheduled repeat.** The agent drew 11 outlines of a horse, propagated them with optical flow and made local edits on 45 of 50 frames. At least 34 edited frames were outside the 11 keyframes. We have no intermediate mask scores, so we cannot quantify the effect of the edits.

**Point tracking, first attempt.** In a judo clip, a point moved 125 pixels left between frames 23 and 24 while the agent still marked it visible. This is a change in identity inside a visible stretch. The tracker used Lucas–Kanade flow, anchors and interpolation. The file passed structural validation, which says nothing about quality: a valid file can still follow the wrong object.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../results/figures/requests-dark.svg">
    <img src="../results/figures/requests-light.svg" width="680" alt="Horse, planned repeat, 62 HTTP requests over 1,438.5 seconds. Judo, first attempt, 51 requests over 832.3 seconds. Each bar covers a request. Gaps have no action labels.">
  </picture>
</p>

## Read a full session

The [dataset](https://huggingface.co/datasets/Omni-Reason/code-vision) contains every request, program and image of all 388 sessions. Download one trace and print what the agent said and ran.

```sh
curl -LO https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/main/traces/v04-point-tracking/tapvid-judo-formal__primary.jsonl.gz
python3 -B results/analysis trace tapvid-judo-formal__primary.jsonl.gz
```

The 388 sessions comprise 303 primary runs, 35 repeats and 50 one-request controls. Of those, 373 have verified submissions. The model provider returns private reasoning only in encrypted form, so the traces show messages, programs and outputs.

## The picture in the README

The picture shows one input for each task, with the real predictions of both systems. It is the input in the middle of the score differences, among the inputs where both gave a valid first answer. It shows the middle frame of the video, and the whole path for camera trajectory. For moment retrieval it shows the middle of the first correct moment.

Each score belongs to the whole input, not to the frame and not to the task. In repetition counting the agent is better on this input but worse on average.
