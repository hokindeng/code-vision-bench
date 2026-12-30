# Numerical results

[Protocol](PROTOCOL.md) · [Analysis](README.md) · [Nine cases](FIELDNOTES.md)

## Paired predictions on all 303 inputs

![Completed scores and first-attempt gaps](figures/comparison.svg)

The two comparisons score the same 303 inputs. The completed set contains 301 submitted pairs and two reconstructions from frame records. The first-attempt column includes delivery failures. Each row uses its own metric. A positive gap favors the agent.

| Task | Inputs | Metric | Agent | Specialist | Gap | First gap | Leads / ties / trails |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Segmentation | 30 | J&F ↑ | 0.8460 | 0.7311 | +0.1150 | +0.0343 | 25 / 0 / 5 |
| Single object | 31 | success_AUC ↑ | 0.7298 | 0.7328 | -0.0031 | -0.0187 | 9 / 0 / 22 |
| Multiple objects | 13 | HOTA ↑ | 0.3971 | 0.5158 | -0.1187 | -0.1466 | 2 / 0 / 11 |
| Point tracking | 75 | AJ ↑ | 0.7797 | 0.7066 | +0.0731 | +0.0425 | 56 / 0 / 19 |
| Optical flow | 12 | EPE ↓ | 2.8373 | 1.6900 | -1.1474 | -3.6132 | 2 / 0 / 10 |
| Depth | 9 | AbsRel ↓ | 0.1270 | 0.2065 | +0.0796 | +0.0796 | 8 / 0 / 1 |
| Camera path | 11 | ATE_RMSE ↓ | 0.1157 | 0.1259 | +0.0102 | +0.0102 | 9 / 0 / 2 |
| Repetition count | 24 | normalized_MAE ↓ | 2.6425 | 0.8262 | -1.8163 | -1.8163 | 14 / 5 / 5 |
| Moment retrieval | 98 | moment_mAP ↑ | 0.5787 | 0.4954 | +0.0833 | +0.1444 | 55 / 16 / 27 |

Of the 21 pairs with a changed score, 12 change which system leads or whether the scores tie. The 282 pairs with two valid first submissions keep their scores. [Transition counts](tables/transitions.csv) · [All groups, intervals and tests](tables/completed.csv)

## First attempts

Every input counts, including those with a missing submission.
The final column counts agent and specialist failures in that order.

| Task | n | Metric | Agent | Specialist | Gap | Holm p | Failures |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Segmentation | 30 | J&F ↑ | 0.7654 | 0.7311 | +0.0343 | 1.0000 | 3/0 |
| Single object | 31 | success_AUC ↑ | 0.7142 | 0.7328 | -0.0187 | 1.0000 | 1/0 |
| Multiple objects | 13 | HOTA ↑ | 0.3692 | 0.5158 | -0.1466 | 0.0936 | 2/0 |
| Point tracking | 75 | AJ ↑ | 0.7490 | 0.7066 | +0.0425 | 0.4151 | 3/0 |
| Optical flow | 12 | EPE ↓ | 5.3032 | 1.6900 | -3.6132 | 0.4151 | 1/0 |
| Depth | 9 | AbsRel ↓ | 0.1270 | 0.2065 | +0.0796 | — | 0/0 |
| Camera path | 11 | ATE_RMSE ↓ | 0.1157 | 0.1259 | +0.0102 | 1.0000 | 0/0 |
| Repetition count | 24 | normalized_MAE ↓ | 2.6425 | 0.8262 | -1.8163 | 1.0000 | 0/0 |
| Moment retrieval | 98 | moment_mAP ↑ | 0.5787 | 0.4343 | +0.1444 | 0.0081 | 0/11 |

No full task clears the prespecified criterion. The only supported subgroup is point tracking on the 47 project-held-out RGB-Stacking inputs.

## How often does each side lead?

![Task profiles with exact outcome counts](figures/radar.svg)

These counts use first attempts. A tie earns half credit. The shares retain frequency and discard the size of each gap.

| Task | Agent leads | Ties | Specialist leads | Agent share | Specialist share | Median signed gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Segmentation | 22 | 0 | 8 | 73.33% | 26.67% | +0.0220 |
| Single object | 9 | 0 | 22 | 29.03% | 70.97% | -0.0418 |
| Multiple objects | 2 | 0 | 11 | 15.38% | 84.62% | -0.1856 |
| Point tracking | 54 | 0 | 21 | 72.00% | 28.00% | +0.0776 |
| Optical flow | 2 | 0 | 10 | 16.67% | 83.33% | -0.1402 |
| Depth | 8 | 0 | 1 | 88.89% | 11.11% | +0.0837 |
| Camera path | 9 | 0 | 2 | 81.82% | 18.18% | +0.0089 |
| Repetition count | 14 | 5 | 5 | 68.75% | 31.25% | +0.2267 |
| Moment retrieval | 61 | 14 | 23 | 69.39% | 30.61% | +0.1000 |

The agent leads on 14 counting videos and trails on five, yet has higher mean error. One zero reference contributes 94.6% of the agent’s total normalized error. The depth and camera comparisons use only one and two source groups, respectively.

## Point tracking

Mean Jaccard differences in points by tolerance.

| Source | Inclusion | 1 px | 2 px | 4 px | 8 px | 16 px | AJ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | All | +8.22 | +4.42 | +3.43 | +2.77 | +2.40 | +4.25 |
| All | Both | +10.62 | +7.52 | +7.05 | +6.69 | +6.45 | +7.66 |
| RGB-Stacking | All | +14.84 | +10.20 | +8.02 | +5.45 | +4.01 | +8.50 |
| RGB-Stacking | Both | +18.18 | +14.34 | +12.48 | +9.85 | +8.36 | +12.64 |
| DAVIS | All | -2.90 | -5.28 | -4.27 | -1.73 | -0.30 | -2.89 |
| DAVIS | Both | -1.97 | -3.84 | -2.01 | +1.41 | +3.26 | -0.63 |

The 72 jointly valid pairs contribute +7.36 points and three missing outputs contribute -3.11 points to the mean across all 75 inputs.

Giving RGB-Stacking 62.67% of the weight yields +4.25 AJ points at the observed source means. This is descriptive reweighting.

## Matched controls

6 of nine point estimates favor iteration. No comparison survives its own nine-task correction. Both conditions allow code.

## Model request windows

Primary sessions recorded 26,374 image presentations. On the matched inputs the median request span was 13.64 minutes for iteration and 6.11 minutes for one request. This excludes execution after the final response.

## Specialist repair and later coverage

The first-attempt retrieval gap of +14.44 points becomes +8.33 after the isolated specialist repair (raw p = 0.0351, adjusted p = 0.2808).

The mixed-budget analysis has a different family ranking (adjusted p = 0.2106). It includes 301 submitted pairs and two reconstructed files. It is exploratory.

## What do the matched inputs imply?

A response can keep executing after the last recorded request. The clock below covers only the interval from the first request to the last response. No matched spans tie. The last column bounds the intersection of the preceding counts.

| Task | Inputs | Iterative more accurate | Iterative shorter | Both |
| --- | ---: | ---: | ---: | ---: |
| Segmentation | 6 | 2 | 0 | 0 |
| Single object | 7 | 6 | 1 | 0–1 |
| Multiple objects | 3 | 3 | 0 | 0 |
| Point tracking | 10 | 7 | 0 | 0 |
| Optical flow | 3 | 1 | 1 | 0–1 |
| Depth | 3 | 2 | 0 | 0 |
| Camera path | 3 | 2 | 0 | 0 |
| Repetition count | 5 | 0 | 3 | 0 |
| Moment retrieval | 10 | 6 | 8 | 4–6 |

## What does the agent check?

The first column counts sessions with a validation statement. The next counts sessions with a positive return linked to the first check. The last two columns require evidence after that check. A blank return leaves the outcome unknown.

| Task | Check / sessions | Positive | Later return | Image then positive | Example | Linked / typed blocks |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Segmentation | 29 / 30 | 29 | 29 | 26 | C017-primary | 45 / 46 |
| Single object | 31 / 31 | 24 | 0 | 0 | C002-primary | 41 / 43 |
| Multiple objects | 13 / 13 | 4 | 0 | 0 | C025-primary | 54 / 55 |
| Point tracking | 75 / 75 | 73 | 73 | 64 | C006-primary | 43 / 44 |
| Optical flow | 12 / 12 | 12 | 12 | 10 | C010-primary | 50 / 51 |
| Depth | 9 / 9 | 9 | 9 | 5 | C001-primary | 48 / 51 |
| Camera path | 11 / 11 | 11 | 11 | 11 | C015-primary | 46 / 47 |
| Repetition count | 24 / 24 | 24 | 24 | 8 | C008-primary | 6 / 7 |
| Moment retrieval | 98 / 98 | 98 | 98 | 81 | C004-primary | 7 / 8 |

Among 284 positive first checks, 255 sessions later returned an image. In 205 the image preceded another positive check. No later return was linked in the 28 online sessions with positive first checks. [Read the nine cases](FIELDNOTES.md).


See [paired distributions](tables/profiles.csv) for all 59 comparisons, [nine examples](tables/examples.csv) for the shape of one submission per task and [the protocol](PROTOCOL.md) for inclusion and weighting.
