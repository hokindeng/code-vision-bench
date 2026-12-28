# Agent Vision Bench

> This runner produced the results of the paper. To test your own agent, use the [Harbor tasks](../../README.md#test-your-own-agent). They have the same inputs and the same scorer.

The benchmark behind the paper. It gives a coding agent and a specialist the same complete video, seals both predictions and scores them with the same code.

[Overview](../../README.md) · [Protocol](../../results/PROTOCOL.md) · [From video input to a reported number](../../docs/implementation.md)

| Path | Contents |
| --- | --- |
| `src/agent_video_bench/tasks.py` | Input and prediction formats of the nine tasks |
| `src/agent_video_bench/native_codex.py`, `native_causal.py` | The agent session, and the frame-by-frame stream for online tracking |
| `src/agent_video_bench/protocol_scorer.py`, `protocol_metrics.py` | Scoring with each dataset's official metric |
| `src/agent_video_bench/statistics.py`, `analysis.py` | Paired resampling over source groups and Holm correction |
| `src/agent_video_bench/ledger.py`, `store` in `code_vision` | Budgets, receipts and recovery without repeated requests |
| `deploy/export_*.py`, `prepare_real_assets.py` | Convert the official datasets to the input format |
| `deploy/run_*.py`, `expert_adapter.py` | Adapters for the nine specialists |
| `tests/` | Offline tests. No API calls and no GPU |

## Install and test

Linux, Python 3.12, `bubblewrap` and `libseccomp`. Run from the repository root.

```sh
python3 -m venv .venv
.venv/bin/pip install -r packages/agent-vision-bench/requirements.lock
.venv/bin/pip install --no-deps -e . -e packages/agent-vision-bench
.venv/bin/avb doctor
.venv/bin/avb demo runs/demo
.venv/bin/python -m unittest discover -s packages/agent-vision-bench/tests
```

`doctor` has to report `"isolation_namespace_probe":true`. Ubuntu 24.04 restricts unprivileged user namespaces, so the sandbox needs an AppArmor profile that permits them for `bwrap`. Without it, `demo` stops with an error. A good `demo` ends with `"valid_trials":18` of 18. It exits with an error if a trial has no valid prediction. The HTTP tests need `curl` and the FFmpeg tests `ffmpeg`. The tests that load specialist weights need PyTorch, and the comparisons with the official scorers need `AVB_REFERENCE_ROOT`. They are skipped otherwise.

## Run an experiment

1. Download the original datasets and convert them with `deploy/export_*.py`.
2. Install each specialist from its official repository and wrap it with the matching `deploy/run_*.py`. [Source, weights and setup of all nine](../../docs/specialists.md).
3. Provide a model endpoint and Codex CLI 0.177.4.
4. `avb prepare` freezes inputs, limits and prices. `avb run` executes, `avb seal` closes the predictions, `avb evaluate` scores them and `avb report` writes the tables.

The paper used GPT-6.3 Astra with up to 64 requests and one hour per input. `src/` is the version that ran the experiment, with three kinds of change. A person's name in the approval fields and one display label were replaced. Answers with numbers above a billion are refused, and very long lists of tracks no longer exhaust the memory. Error messages say more. The published scores do not move. The scripts that spread the work over our own machines are not included.
