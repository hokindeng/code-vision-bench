# Evaluation protocol

[Overview](README.md) · [Results](RESULTS.md) · [Data dictionary](DATA.md)

Figure and table numbers refer to the paper.

## What the agent sees

Each input starts a fresh official Codex CLI 0.177.4 session backed by GPT-6.3 Astra. An offline program can read the allowed sequence from disk. The model initially sees up to four evenly spaced previews, each no larger than 768 pixels on its long edge. It can request other images, compose contact sheets and inspect crops. The model sees only the images actually presented to it.

For online box tracking, frame zero is the only initial view. Code can process a stream inside one model request. It must commit the current prediction before the next frame and timestamp are revealed. Earlier rows cannot be changed.

The shared instruction includes the following excerpt.

> First produce a complete, format-valid end-to-end candidate for the entire required timeline, using your own chosen method. Then improve it if resources permit. Do not spend the whole session exploring methods without creating a complete deliverable.

The environment provides shell execution, a file editor, Python, NumPy, SciPy, Pillow, OpenCV, image viewing and structural validation. It excludes external learned tools, network access from the workspace, other sessions, task training and hidden evaluation labels. Validation checks coverage and file structure. Scores arrive only after sealing.

| Limit | Primary or repeat | Single-request control |
| --- | ---: | ---: |
| Model requests | 64 | 1 |
| Seconds per session | 3,600 | 3,600 |
| Seconds per request | 900 | 900 |
| Output tokens per response | 24,000 | 24,000 |
| Images per request | 175 | 175 |
| Image presentations per session | 8,400 | 8,400 |
| Frame observations per session | 5,000 | 5,000 |

Task limits can be tighter. Remote model inference is separate from local agent code, which uses two CPU cores and 5 GiB. Specialists use a local GPU, two CPU cores and 40 GiB. Compute and latency are not matched.

## Prediction interfaces

| Task | Dataset | Fixed comparator | Metric | Substitute on failure |
| --- | --- | --- | --- | --- |
| Referring segmentation | Ref-DAVIS17 | ReferFormer, Video Swin-B | J&F ↑ | Empty masks |
| Single-object tracking | LaSOT | MixFormerV2-B | Success AUC ↑ | Initial box repeated |
| Multiple-object tracking | DanceTrack | DiffMOT, YOLOX-X, FastReID | HOTA ↑ | No detections |
| Point tracking | TAP-Vid | CoTracker3 scaled offline joint | AJ ↑ | Fixed query coordinates, all occluded |
| Optical flow | Sintel | VideoFlow MOF-Things | EPE ↓ | Zero flow |
| Metric depth | Bonn | Metric Video Depth Anything Large | AbsRel ↓ | One meter |
| Camera trajectory | TUM RGB-D | DROID-SLAM, RGB only | ATE RMSE ↓ | Identity poses |
| Repetition counting | RepCount-A | IVAC-P2L | nMAE ↓ | Zero |
| Moment retrieval | QVHighlights | CG-DETR, SlowFast and CLIP | mAP ↑ | Empty interval list |

One source group is the unit of paired resampling. Aggregate HOTA over detection and association statistics for 19 thresholds. Weight EPE by valid pixel count. Give other inputs equal weight within their tasks. For point tracking, the per-video procedure in [metrics.py](analysis/metrics.py) starts after the query frame. Each Jaccard value counts visibility and positional agreement. Thresholds are measured on a 256 × 256 grid.

## Comparing first attempts

The first comparison scores all 303 attempts using the same task-specific fallbacks on either side. It compares 303 inputs derived from 239 identifiable sources. We separately report project holdouts and public comparisons. Holdout refers to project development exposure. Pretraining exposure is unknown.

We use 10,000 paired source-group bootstrap draws for marginal 95% intervals and 10,000 two-sided source-group label swaps. We count ties and use the plus-one correction. Seeds are 20261215 and 20261216, respectively. Apply Holm correction to nine slots in each of the three families. Empty and single-source tasks use one for adjustment only. Agent superiority requires a positive gap, a strictly positive lower bound, adjusted p ≤ 0.05 and no specialist failures. No across-task metric or equivalence claim is defined.

## Additional analyses

- The planned 35 repeats provide a sensitivity check. Replace every designated result together, including worse results.
- The 50 single-request controls can execute code and must finish within one response. Compare on the same inputs including failures. Changing the budget also changes the opportunity for feedback.
- The specialist repair reruns all 98 moment-retrieval inputs. Keep the original agent, specialist weights, queries and scorer. Only the adapter changes.
- First-valid selection takes the earliest valid primary, repeat, diagnostic or additional output in that order. The two reconstructed multi-object files come from immutable first-attempt receipts. No reconstruction is counted as a submitted file.

## Reading a program trace

For each task, select the first valid primary submission in a fixed anonymized order. Selection uses neither the final score nor the contents of the program. Figures 4 and 20 describe the nine sessions, and Table 27 reports their scores. In [episodes.csv](tables/episodes.csv), an issued tool block can be linked to a return on a later request. Validation tests the file structure. Final delivery is checked independently. [Nine cases](FIELDNOTES.md) describes how to follow the observations.

Across all 303 first attempts, 302 sessions contain validation syntax. A return can be linked to the first check in 290 sessions, and 284 show a positive marker. Of these 284, a later return is observed in 256, a later image in 255 and an image followed by another positive check in 205. The remaining 28 all have an online deadline and no linked later return. They contribute no observation about the contents of later returns.

## Two additional cases

In one scheduled segmentation repeat the agent marked 11 keyframes, propagated masks with dense inverse search flow, refined boundaries and edited regions on 45 frames. In a separate first-attempt point-tracking case it combined Lucas–Kanade flow, sparse anchors, cubic interpolation and occlusion intervals. A visible marker moved 125 pixels left between two adjacent frames. These are observations about specific procedures. They provide no per-operation causal estimate and no estimate of drift prevalence.

## Reading the task profile

Within each task, compare the original unrounded scores after applying the fallback policies. For score metrics form the paired difference as agent minus specialist. For errors reverse the subtraction. Count positive, zero and negative differences. Replacing exact zero by an absolute tolerance of 1e−12 changes no result. The first-attempt figure uses only the nine full-sample comparisons. Each spoke starts at zero and ends at one. Markers give the fraction of inputs won plus half the fraction tied. The polygon has no overall score. A source may contribute several inputs. Statistical resampling uses source groups.

The 50 budget comparisons and 35 repeats are separate, with four common inputs. The clock runs from the first request start through the last request end. For n matched inputs, let w be the number of iterative wins and s the number with shorter iterative spans. Between max(0, w + s − n) and min(w, s) inputs satisfy both. No recorded spans tie on this control panel. This calculation requires no model of dependence and does not identify end-to-end execution time.

The released traces contain timing for 303 first attempts, 35 repeats and 50 single-request controls. The nine annotated sessions and the two separate cases above lie within those 388 records. The later diagnostic and coverage runs enter the comparison of delivered predictions only.
