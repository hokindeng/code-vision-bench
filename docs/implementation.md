# From video input to a reported number

[Overview](../README.md) · [Hands-on tutorial](../study/README.md) · [Study protocol](../results/PROTOCOL.md)

The two columns in [the tutorial](../study/README.md#compare-the-same-inputs) refer to the same 303 inputs. A task defines the file contract, metric and fallback for a missing submission. Structural checks happen while the agent works. Reference labels stay with the independent evaluator. The completed comparison includes follow-ups and reconstructions. It cannot replace the prespecified test of first attempts.

## Follow a point through the code

1. **Define the input.** The [task contracts](../packages/agent-vision-bench/src/agent_video_bench/tasks.py) define queries and prediction schemas. In point tracking the query gives the point's first visible location. The model can inspect selected images. Code can process the permitted sequence from disk.
2. **Collect a prediction.** The [Codex adapter](../packages/agent-vision-bench/src/agent_video_bench/native_codex.py) handles validation and sealing. The [causal stream](../packages/agent-vision-bench/src/agent_video_bench/native_causal.py) serves a different purpose in online box tracking, where the current frame must be committed before the next is visible.
3. **Score after sealing.** The [scoring gate](../packages/agent-vision-bench/src/agent_video_bench/native_formal_scoring.py) checks the release of sealed predictions to the evaluator. The [scorer](../packages/agent-vision-bench/src/agent_video_bench/protocol_scorer.py) uses [`score_V04`](../packages/agent-vision-bench/src/agent_video_bench/protocol_metrics.py) to convert coordinates to the 256 × 256 grid and invoke the TAP-Vid reference metric. The [small Python implementation](../results/metrics.py) lets you test the same Jaccard calculation on synthetic tracks.
4. **Compare systems.** [Resampling code](../packages/agent-vision-bench/src/agent_video_bench/statistics.py) keeps source groups together. The [analysis](../results/reproduce.py) checks gap directions and adjusts the supplied p-values within each family. The [reader](../study/__main__.py) joins full-sample rows by task. The [chart code](../study/figure.py) draws delivery counts and both sets of gaps. Its separate tracking plot uses the first-attempt intervals.

## Run the checks

```sh
python3 -B study check                                          # reported numbers and figures
python3 -m unittest discover -s packages/agent-vision-bench/tests   # runner, scoring and adapters
```

The first command needs only the standard library. The second needs the [installed package](../packages/agent-vision-bench/README.md).
