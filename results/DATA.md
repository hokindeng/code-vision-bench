# Data dictionary

[Overview](README.md) · [Results](RESULTS.md) · [Scoring rules](PROTOCOL.md)

The numerical tables summarize task scores, subgroup comparisons and program observations. The two paired analyses cover the same inputs. First attempts score delivery failures. The completed comparison takes the earliest eligible predictions and includes two reconstructions. Nine anonymous timing series link the case descriptions to observed events. Input videos, query coordinates and reference labels are not here. The [dataset](https://huggingface.co/datasets/Omni-Reason/code-vision) lists their sources and terms.

| File | Unit | Contents |
| --- | --- | --- |
| [completed.csv](tables/completed.csv) | 20 task and split combinations | Paired predictions, source groups, metric direction, scores, gap, interval, raw and Holm p-values |
| [transitions.csv](tables/transitions.csv) | Nine tasks | Outcome matrices, provenance of completed files, score changes and stability counts |
| [programs.csv](tables/programs.csv) | Nine tasks, three task groups and one total | Validation timing, linked returns, subsequent images and positive checks |
| [episodes.csv](tables/episodes.csv) | 425 requests from nine first attempts | Anonymous intervals, issued blocks, linked returns and session endings |
| [robustness.json](tables/robustness.json) | Sensitivity analyses | Tracking swap counts, precision bounds, first-attempt source contrast, missing-file bounds and signature overlap |
| [first-attempts.csv](tables/first-attempts.csv) | 20 nonempty task and split combinations | Input and source counts, direction, scores, failures, uncorrected intervals, raw and Holm p-values |
| [matched.csv](tables/matched.csv) | Nine tasks on 50 selected inputs | Iterative and one-request scores, submission failures, intervals and separate correction |
| [request-spans.csv](tables/request-spans.csv) | Nine tasks and the full panel | Image presentation counts and within-session spans between the first request start and the last response end, including inter-request gaps |
| [usage.csv](tables/usage.csv) | Nine primary groups | Request totals and linearly interpolated quartiles, including failures |
| [tolerances.csv](tables/tolerances.csv) | Two systems × two inclusion rules × three tracking groups | Mean Jaccard at five position tolerances and their mean AJ |
| [sensitivity.csv](tables/sensitivity.csv) | Nine tasks | Both-valid comparison and fixed repeat replacement |
| [retrieval.csv](tables/retrieval.csv) | Two strata defined by original specialist validity | Counts and scores before and after repair, using the same agent output |
| [profiles.csv](tables/profiles.csv) | 59 task, split and comparison rows | Exact outcome counts, tie-adjusted shares, failures and signed gap quartiles where available |
| [diagnostics.json](tables/diagnostics.json) | Tracking, request spans and frame reconstruction | Signed AJ contributions, tail counts, decisecond totals, recovery and delivery checks |
| [examples.csv](tables/examples.csv) | One verified first-attempt session per task | Input length, previews, presentations, requests, spans and required output shape |
| [design.json](tables/design.json) | Study | Input, source and frame counts, coverage stages and revision inference |
| [track.csv](tables/track.csv) | One synthetic query, one row per frame | Reference and predicted positions and visibility, for the scoring exercise in the [tutorial](../docs/tutorial.md#score-one-track) |

| Figure | Drawn by |
| --- | --- |
| [comparison.svg](figures/comparison.svg) | `python3 -B results/analysis/comparison.py --svg` |
| [radar.svg](figures/radar.svg) | `python3 -B results/analysis/profiles.py --svg` |
| gaps-[light](figures/gaps-light.svg), [dark](figures/gaps-dark.svg) | `python3 -B results/analysis compare --svg light` or `dark` |
| tracking-[light](figures/tracking-light.svg), [dark](figures/tracking-dark.svg) | `python3 -B results/analysis figure light` or `dark` |
| [tracking.svg](figures/tracking.svg) | No script here. The curves are the gaps in [tolerances.csv](tables/tolerances.csv) |
| requests-[light](figures/requests-light.svg), [dark](figures/requests-dark.svg) | No script here. Request times of two sessions in the public traces |

Scores retain their native units. Positive signed differences favor the agent, or the iterative condition in the matched comparison. The notation “points” in the paper means a difference multiplied by 100 for scores on the unit interval. Empty statistical fields mean inference was unavailable.

The five position thresholds reuse the same videos. The full tracking set contains 47 RGB-Stacking inputs and 28 DAVIS inputs. The two sources coincide with the two splits. The three missing agent files have zero AJ. The completed table must never be substituted for the first-attempt table.

## Paired comparisons

Select `split=All`, `population=All`, `comparator=Specialist` to reproduce the first-attempt series in Figure 15 of the paper. `Holdout` and `Public` partition the inputs. `Both` restricts to inputs where both first predictions passed validation. The 59 rows comprise 20 full comparisons, 20 corresponding both-valid comparisons, nine one-request controls, nine repeat comparisons and one post hoc retrieval revision. Some are the same videos under more than one filter. Never add all rows together.

- The left system is the primary coding agent. The right system is given by `comparator`. `n` counts pairs and `groups` counts distinct statistical units within the task and split. Higher values win for `up`, lower values for `down`.
- `agent_leads`, `ties`, `other_leads` are exhaustive. Shares use one point for a lead and half a point per exact tie. Failures use the prescribed task fallback. `both_valid` is the number with two valid files. `agent_failed` and `other_failed` both include `both_failed`.
- `gap_q1`, `gap_median`, `gap_q3` use signed differences in original units, positive for a better primary prediction. Quantiles interpolate at zero-based position (n − 1)q. `median_absolute_gap` compares scheduled repeats, with the single depth pair omitted. Blank cells denote unavailable or inapplicable estimates, never zero.
- `agent_score` and `other_score` are the aggregate scores. HOTA pools counts by threshold and flow pools valid pixels. Every input gets one vote in the profile. The visualization gives no common measure of effect size.

## Timing and delivery

In [diagnostics.json](tables/diagnostics.json), `points` is a sum of signed differences times 100 divided by the full row size. The three-element tracking arrays count margins strictly above 5, 10 and 20 points in that order. The loss array covers valid submissions. Missing files are counted separately. `cohort_hota` compares the specialist, the first attempt and a diagnostic reconstruction from already committed frames.

In the time records, `_ds` means tenths of a second. `first_ds` and `comparator_ds` are totals across matched sessions. `positive` counts pairs with larger primary duration. The four delivery cells count both, primary only, comparator only and neither. These timing fields exclude work outside the outer request boundaries. The frames and output descriptions in [examples.csv](tables/examples.csv) come from the validated task interfaces. The released traces independently support example selection, the eligible counts, presentations, calls and time spans.

## Completed predictions

In [transitions.csv](tables/transitions.csv), W, T and L denote an agent lead, tie and specialist lead. The first letter indexes the outcome on the first attempt and the second indexes the completed result. For example, `LW` counts reversals from a specialist lead to an agent lead. The `stable_` columns count the diagonal contributions of the 282 pairs with two valid first submissions. Other diagonal entries can retain the same winner despite a changed score. The `expert_` prefix refers to the specialist. The 98 revised retrieval comparisons include 11 newly filled outputs. The `agent_primary_frame_receipts` column counts the two reconstructions.

In [completed.csv](tables/completed.csv) the interval and p-values describe the mixed-budget comparison. The raw retrieval p-value is 0.0351 in both follow-ups. Correcting just the adapter while holding all other tasks at their first attempts gives 0.2808. Computing the family with all completed tasks gives 0.2106.

## Program observations

The final four rows of [programs.csv](tables/programs.csv) are summaries. Offline dense includes masks, points, flow, depth and camera path. Online covers both box trackers. Events covers counting and retrieval. First validation and remaining requests use only sessions with a marker. `first_check_tool_result` counts linked returns at the first check, and `eligible` counts positive first checks. Later counts condition on eligibility. `later_matched` requires an observed return. An online zero in `later_image` is a count of observations under missing follow-up. Only the last two columns count blocks instead of sessions among later events.

In [episodes.csv](tables/episodes.csv), `request` starts at one and `start_ds` and `end_ds` use tenths of a second. A typed block is a recorded tool invocation. Shell, validation and submission syntax and replacement expressions describe the issued block. A linked return can contain an image, a positive marker, a zero exit, a nonzero exit or traceback, or a JSON error. Multiple markers may occur together. Missing return fields are blank. The session terminal flag records independent verification at the end of the sequence.

[robustness.json](tables/robustness.json) stores score ranges in points. Holding every other score fixed, the unit-score ranges allow missing predictions to take values from zero to one. The precision ranges bound completed Jaccard gaps at each tolerance. The exact swap counts and the source contrast are supplementary analyses. The source and project split coincide. Signature intersections count programs containing both operation patterns, regardless of whether they occurred in one code block. Structural observations alone do not give the change in accuracy caused by an edit.
