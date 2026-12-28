# Harbor adapter

For maintainers. It writes the 303 Harbor tasks in `tasks/`, `registry.json` and `configs/`. To test an agent you do not need this folder.

| File | Purpose |
|---|---|
| `build_manifest.py` | Reads a local copy of the dataset, checks every archive and writes `manifest.jsonl` |
| `generate.py` | Writes the tasks from `manifest.jsonl` and `templates/` |
| `replay.py` | Runs the verifier on published predictions and on the reference answers, without Docker |
| `check_job.py` | Checks a finished Harbor job of the oracle or of an agent that does nothing |
| `oracle-values.csv` | The best value the metric can give for each input |
| `templates/` | The files of a task. `{{NAME}}` marks what the generator fills in |
| `tests/make_fixture.py` | Nine small synthetic inputs in the layout of the dataset |

## Change something

Edit a template, never a file in `tasks/`. The scorer in every task is copied from `packages/agent-vision-bench`.

```sh
pip install harbor==0.31.0 numpy==2.5.5 scipy==1.18.1 pillow==12.3.0 opencv-python-headless==4.14.0.94 scikit-image==0.25.2 zstandard
python adapter/generate.py
python adapter/generate.py --check
python -m unittest discover -s adapter/tests
```

## Test in containers, without the public dataset

```sh
python adapter/tests/make_fixture.py /tmp/cv/data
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

`replay.py predictions` scores the published predictions of both systems again and compares every number with `scores.jsonl`. It also computes the nine-task table of the paper from the result. Depth needs CPU torch: `pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu`.

## What the verifier writes

`reward.json` has three numbers: `reward`, `valid` (1 or 0) and the metric of the task. `reward` is the metric if higher is better, `1 / (1 + metric)` if lower is better, and 0 without a valid submission. In that case the metric holds the score of the paper's fixed substitute answer. `score.json` adds the reason, the auxiliary metrics and the statistics that `report.py` needs to pool HOTA and EPE over a task.

A missing, incomplete or malformed answer is a failed attempt. An error in the scorer is not: it writes no reward, and `report.py` lists the input as not scored.
