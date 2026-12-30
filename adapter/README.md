# Harbor adapter

For maintainers. The adapter writes the 303 Harbor tasks in `tasks/`, `configs/` and `registry.json`. To test an agent you need only `report.py`, and [the guide](../docs/harbor.md) runs it by its address.

| File | Purpose |
|---|---|
| `build_manifest.py` | Reads a local copy of the dataset, checks every archive and writes `manifest.jsonl` |
| `generate.py` | Writes the tasks from `manifest.jsonl` and `templates/` |
| `replay.py` | Runs the verifier on published predictions and on the reference answers, without Docker |
| `report.py` | Prints the nine-task table of one or more Harbor jobs |
| `check_job.py` | Checks a finished Harbor job of the oracle or of an agent that does nothing |
| `manifest.jsonl` | One line for each input: files, hashes, metric and question. `generate.py` reads it |
| `oracle-values.csv` | The best value the metric can give for each input. `check_job.py` compares with it |
| `templates/` | The files of a task. `{{NAME}}` marks what the generator fills in. `offline/` is for the seven tasks that give all frames at once, `online/` for the two that give one frame at a time. `offline/desk` and `online/stream` are the helper containers that take the answers, `gate.py` is what they share |

## Change something

Edit a template, never a file in `tasks/`. The scorer in every task is a copy of seven modules of [`src/code_vision/bench`](../src/code_vision/bench) and one function of its `evaluation.py`. In the tasks the folder is called `agent_video_bench`, its name in version 1.0, because published tasks do not change.

```sh
pip install harbor==0.31.0 numpy==2.5.5 scipy==1.18.1 pillow==12.3.0 opencv-python-headless==4.14.0.94 scikit-image==0.25.2 zstandard==0.26.0
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu  # for depth
python adapter/generate.py
python adapter/generate.py --check
python -m unittest discover -s tests/adapter
```

Run these from the root of the repository. The package itself need not be installed.

## Rules for the network

- `SETUP_HOSTS` in `generate.py` is open during setup and again after the agent's hour. Do not add a host that leads to reference answers. Hosts that share a delivery network with GitHub do: ask them over TLS for a file with `Host: raw.githubusercontent.com` before you add one.
- A helper container keeps no connection, and a request has to be complete within one second. Harbor needs about two seconds to switch the network, and this order is what makes a submission final. Measure it again before you move to another version of Harbor.

## Test in containers, without the public dataset

`make_fixture.py` writes nine small synthetic inputs in the layout of the dataset.

```sh
python tests/adapter/make_fixture.py /tmp/cv/data
python adapter/build_manifest.py --data-dir /tmp/cv/data --out /tmp/cv/manifest.jsonl
python -m http.server 8731 --bind 172.17.0.1 --directory /tmp/cv/data &
python adapter/generate.py --manifest /tmp/cv/manifest.jsonl --base-url http://172.17.0.1:8731 --out /tmp/cv/bench
python adapter/replay.py oracle --data-dir /tmp/cv/data --out /tmp/cv/oracle.csv
cd /tmp/cv/bench && harbor run -c configs/oracle.yaml --job-name check
```

Then, from the repository: `python adapter/check_job.py /tmp/cv/bench/jobs/check --expect oracle --oracle-values /tmp/cv/oracle.csv`. `172.17.0.1` is the usual address of the host on Docker's default network.

## When the dataset changes

`DATASET` is a local copy of the dataset. Every step stops if a file is missing or has another hash.

```sh
python adapter/build_manifest.py --data-dir DATASET --out adapter/manifest.jsonl
python adapter/generate.py
python adapter/replay.py predictions --data-dir DATASET
python adapter/replay.py oracle --data-dir DATASET --out adapter/oracle-values.csv
```

`replay.py predictions` scores the published predictions of both systems again and compares every number with `scores.jsonl`. It also computes the nine-task table of the paper from the result.

## What the verifier writes

`reward.json` has three numbers: `reward`, `valid` (1 or 0) and the metric of the task. `reward` is the metric if higher is better, `1 / (1 + metric)` if lower is better, and 0 without a valid submission. In that case the metric holds the score of the paper's fixed substitute answer. `score.json` adds the reason, the auxiliary metrics and the statistics that `report.py` needs to pool HOTA and EPE over a task.

A missing, incomplete or malformed answer is a failed attempt. So is an answer that makes the scorer fail while the substitute can be scored, with the error as the reason. If the substitute cannot be scored either, the verifier is broken: it writes no reward, and `report.py` lists the input as not scored.
