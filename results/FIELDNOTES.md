# Nine programs, one per task

[Results](RESULTS.md) · [Protocol](PROTOCOL.md) · [Definitions](DATA.md) · [Request markers](tables/episodes.csv)

A structurally valid file can still put a wheel outside a box, call a hidden point visible or miss a lift. To follow a particular decision, start with the request that issued the code, find the later request that received the result and then check what reached the scorer. The three events can be far apart.

Figure, table and page numbers refer to the paper. For each task we took the first valid primary session in a fixed anonymized order. The nine sessions cover 425 requests. Of 352 recorded tool blocks, 340 have a linked return, including 186 that returned an image. The output and timing table in Figure 21 and the scores in Table 27 refer to these same sessions. The horse in Figure 2 is a separate repeat. The judo clip in Figure 12 is a separate first attempt.

## Segmentation

**C017-primary · Figure 5 · p. 9.** A car shares its colors with the barrier behind it. By request 4, a table of boxes and polygon vertices yields a valid set of masks. The visible grid helps separate the mirror, tires and road. At 52 the program reads the masks back and draws their contours over the image. Across 50 frames, region overlap is 0.9483 and boundary accuracy is 0.9552. The scores cover the final masks. There is no corresponding score for the first file.

## Single object

**C002-primary · Figure 13 · p. 15.** The motorcycle turns and its box narrows. The agent uses corners to estimate motion and tests for blue pixels at request 15. The test finds part of a sign as well as the motorcycle body and misses the tires. By the first structural check at 47 all 1,660 boxes are already fixed. The submitted track trails MixFormerV2 by 8.42 AUC points.

## Multiple objects

**C025-primary · Table 4 · p. 16.** The program finds connected regions at 7 and assigns identities at 13. Two dancers can merge into one region or exchange identities. The first check at 61 hits a read limit after tracking 923 frames. The final submission succeeds after request 64. Detection and association accuracy are 0.478 and 0.143, against 0.799 and 0.322 for DiffMOT. Two other sessions on this task needed reconstruction from frame records.

## Point tracking

**C006-primary · Figure 11 · p. 14.** A valid file at request 4 gives 30 tracks across 250 frames. Nineteen blocks return images between the checks at 4 and 53. Request 32 contains two interpolation methods and smoothing. By 52 the program updates occlusion flags. Against CoTracker3, the Jaccard gap narrows from 0.3265 at one pixel to 0.1051 at sixteen pixels. The program marks corners at 25 keyframes for one block and 24 for the other. It moves points with each face and estimates visibility separately. Among 5,275 visible point–frame pairs, 4,416 agent estimates and 2,828 specialist estimates fall within one pixel. At sixteen pixels the difference in hits drops from 1,588 to 259. This clip illustrates one RGB-Stacking solution. See Table 3 for both sources.

## Optical flow

**C010-primary · Figure 14 · p. 16.** Motion on opposite sides of a face boundary can differ sharply. The agent starts with dense inverse search, tries sparse tracking with a polygon mask at request 30 and inspects the field again at 39. Across 49 submitted fields, endpoint error is 0.2145 pixels against 0.2596 for VideoFlow. This clip is one of the two agent leads in twelve comparisons.

## Depth

**C001-primary · Figure 6 · p. 10.** As a person crosses the room, the agent tries a two-view pose estimate and later describes floor and wall regions with geometric primitives. The return from request 61 contains a positive check and a nonzero exit. Delivery is verified separately. The 469 submitted maps score 0.1412 absolute relative error against 0.2416. The program intersects camera rays with the room model, interpolates the person’s position and depth from 25 keyframes, and uses an assumed ball size. The conversion to meters includes a final factor of 0.625. We can identify these steps without knowing which block last wrote each of the 469 maps.

## Camera path

**C015-primary · Figure 7 · p. 10.** The agent specifies angle, radius and height at 33 frames, fits a spline and later tracks corners. It checks timestamps at 56. Of 1,011 poses, 1,006 match the reference in time. After alignment, translation RMSE is 0.0381 against 0.0557 for DROID-SLAM. Alignment fits a global scale, so the length of each step is a separate question.

## Repetition count

**C008-primary · Figure 8 · p. 11.** Measuring the area selected by color gives three peaks. Measuring the change from the resting frame gives five. The program uses the second signal. The five minima after them are 18, 17, 17, 15 and 17. A threshold of 11 rejects every return to the starting pose. Block 4 prints zero. Request 5 receives that result, changes 11 to 21 and runs the code again. Request 6 receives five. Request 7 submits five. The later frame inspection comes after the edit.

## Moment retrieval

**C004-primary · Figure 9 · p. 12.** After sampling a 4,309-frame video, the agent writes a list of candidate intervals at 5. A second list passes a check at 7. Seven windows recur. Adding a window at the start pushes the 40–64 second window from second to third. Neither system's top answer reaches 0.50 overlap. Lower ranks earn the credit, giving the agent 0.2914 mAP and CG-DETR 0.1695. In a retrospective check, extending the 0–20 second interval to 24 seconds or moving it from fourth to second raises the first list’s score from 20.14 to 23.14 points. Making both edits gives 29.14. Table 30 shows the threshold breakdown for this query.

## How common are these operations?

Figure 4 counts the first attempts in which a function call appears, including abandoned approaches. Of 98 retrieval attempts, 61 use `absdiff`, 20 use peak detection and eight contain both. Peak detection also appears in 19 of the 24 counting attempts. A call in the code need not contribute to the final answer.

## Inspect the evidence

From the repository root:

```sh
python3 -B results/analysis/comparison.py --programs
python3 -B results/analysis/comparison.py --programs --csv
```

The first command checks nine individual records and the task totals for 303 first attempts. Each row in [episodes.csv](tables/episodes.csv) is one request. The event flags describe a block issued then. Its linked return, if observed, arrives at the later index in `observed_return_request`. Blank result flags mean unobserved. The final verified submission is a separate session fact.

The timeline contains structural markers. The full text of every request, program and output is in the [public traces](https://huggingface.co/datasets/Omni-Reason/code-vision).
