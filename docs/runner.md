# The runner of the paper

[Overview](../README.md) · [Protocol](../results/PROTOCOL.md) · [The nine specialists](specialists.md)

This is the program that produced the results of the paper. It gives a coding agent and a specialist the same complete video, seals both predictions and scores them with the same code. You need it only to study the original experiment. To test your own agent, use the [Harbor tasks](../README.md#quick-start), which have the same inputs and the same scorer.

## Install and test

You need Linux, Python 3.12, `bubblewrap` and `libseccomp`. Run these commands from the root of a clone.

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.lock
.venv/bin/pip install --no-deps -e .
.venv/bin/avb doctor
.venv/bin/avb demo runs/demo
.venv/bin/python -m unittest discover -s tests/bench
```

- **`avb doctor`** checks the machine. It has to report `"isolation_namespace_probe":true`. Ubuntu 24.04 restricts unprivileged user namespaces, so the sandbox needs an AppArmor profile that permits them for `bwrap`.
- **`avb demo`** runs all nine tasks with a scripted model and makes no API calls. A good run ends with `"valid_trials":18` of 18. It stops with an error if the sandbox does not start or if a trial has no valid prediction.
- **The tests** make no API calls and need no GPU. The HTTP tests need `curl`. Some tests are skipped unless `ffmpeg`, Octave or PyTorch is installed, or `AVB_REFERENCE_ROOT` names a folder made with `avb reference-fetch`.

## Run an experiment

1. Download the original datasets. Moment retrieval, segmentation and point tracking need one more step: `export_qvhighlights.py`, `export_ref_davis.py` and `export_tapvid.py` in [`specialists/`](../src/code_vision/specialists).
2. Set up each specialist from its official repository. [Source, weights, license and setup of all nine](specialists.md).
3. Provide a model endpoint and Codex CLI 0.177.4.
4. Run the stages in this order. `avb <command> --help` lists the arguments.

| Command | What it does |
| --- | --- |
| `avb settings-template`, `avb reference-fetch` | Write the scoring settings, and fetch the official scorers at fixed versions |
| `avb data-prepare` | Converts the datasets into inputs, with the reference answers in a separate place |
| `avb scorer-build` | Builds the scorer. It also needs `scikit-image==0.25.2` and the CPU build of `torch==2.6.0` |
| `avb prepare` | Freezes inputs, limits and prices |
| `avb run` | Runs the sessions |
| `avb seal` | Closes the predictions |
| `avb evaluate` | Scores the sealed predictions |
| `avb report` | Writes the tables |

For a new experiment, set the mode to `development`. The `formal` mode accepts only the original 388 sessions of the paper, and no command in this repository completes it.

The paper used GPT-6.3 Astra with up to 64 model requests and one hour for each input. A run with a real model costs money.

## How a score is computed

The path of one input, with point tracking as the example. All files are in [`src/code_vision/bench/`](../src/code_vision/bench).

1. **Define the input.** [`tasks.py`](../src/code_vision/bench/tasks.py) holds the questions and answer formats of the nine tasks. In point tracking, the question gives the first visible location of each point.
2. **Collect a prediction.** [`native_codex.py`](../src/code_vision/bench/native_codex.py) runs the agent session, checks the format of the answer and seals it. In the two box-tracking tasks, [`native_causal.py`](../src/code_vision/bench/native_causal.py) releases one frame at a time, and the agent has to commit each frame before it sees the next.
3. **Score after sealing.** [`native_formal_scoring.py`](../src/code_vision/bench/native_formal_scoring.py) releases only sealed predictions to the scorer. [`protocol_scorer.py`](../src/code_vision/bench/protocol_scorer.py) and [`protocol_metrics.py`](../src/code_vision/bench/protocol_metrics.py) apply the official metric of each dataset. For point tracking, `score_V04` converts the coordinates to a 256 × 256 grid and calls the TAP-Vid metric. The tracking metric for single objects is a Python port of the [LaSOT toolkit](https://github.com/HengLan/LaSOT_Evaluation_Toolkit) (Apache-2.0). The agent never sees the reference answers.
4. **Compare the systems.** [`statistics.py`](../src/code_vision/bench/statistics.py) resamples whole source groups, and [`reproduce.py`](../results/analysis/reproduce.py) corrects the p-values for nine tests.

An answer that is missing or invalid gets the [fixed substitute of its task](../results/PROTOCOL.md#prediction-interfaces). To try the point-tracking metric on a small track of your own, see [the tutorial](tutorial.md#score-one-track).

## Other parts

| Path | Contents |
| --- | --- |
| [`bench/ledger.py`](../src/code_vision/bench/ledger.py), [`sandbox/store.py`](../src/code_vision/sandbox/store.py) | Budgets, receipts and recovery without repeated requests |
| [`sandbox/`](../src/code_vision/sandbox) | The bubblewrap sandbox in which programs of the agent run |
| [`specialists/`](../src/code_vision/specialists) | Dataset export, and one adapter for each specialist |

## Differences from the code that ran the experiment

The published scores are unchanged. These things differ:

- The code has a new folder layout.
- The commands that planned the full study and shared its budget between sessions were removed, and so were unused modules. `avb` runs one campaign at a time.
- A person's name in the approval fields and one display label were replaced.
- Answers with numbers above a billion are refused, and very long lists of tracks no longer exhaust the memory.
- Error messages say more.
- The scripts that spread the work over our own machines are not included.
