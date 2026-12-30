# Contributing

You can submit a result, report a problem or change the code.

## Submit a result

There is no leaderboard yet. The first complete result from outside starts one.

1. Run your agent once on all 303 inputs with `configs/full.yaml`, following the [rules for a valid result](docs/harbor.md#rules-for-a-valid-result). A single task is welcome too, if all of its inputs were run.
2. Write the table: `python adapter/report.py jobs/<job> --json <system>.json`.
3. Open a pull request that adds the file as `leaderboard/<date>_<system>.json`, and answer these questions in it.

```text
Agent and version:
Model and version, date of the run:
Command, and the config file if you changed it:
Limits you set, such as requests or tokens:
Hosts the agent could reach, during its setup and during its hour:
What the setup of the agent does, or where its code is:
Web search or other tools on the side of the model provider (expected: none):
Other models or learned vision tools it used (expected: none):
Inputs without a score, and why:
Tokens and cost, if you know them:
Where the job folder can be downloaded:
How others can run the agent, or "not public":
```

The job folder holds the submitted answers, so we can score them again with `harbor job regrade`. It also shows the hosts, the setup and the commands of the agent. The reference answers are public and [your setup code is trusted](docs/harbor.md#what-the-sandbox-guarantees), so this folder is what makes a result credible. **Look for keys in it before you upload it.** Without the folder we list a result as reported by its authors, not as checked by us.

Please report failures as they are. An input where the agent or its provider failed counts with the substitute score. Do not run it a second time. The one exception are inputs that `report.py` lists as without a score. [Which ones these are](docs/harbor.md#inputs-without-a-score)

## Report a problem

Open an issue with the command, the version of Harbor, and `trial.log` of one trial. If you think a reference answer or a score is wrong, name the input and attach the answer.

## Change the code

- Edit `adapter/templates/`, never `tasks/`, `registry.json` or `configs/`. [The adapter](adapter/README.md) writes these.
- The scorer lives in `src/code_vision/bench/` and is copied into every task. A change that moves a published number needs a new version of the benchmark.
- Run the tests that need no Docker, no GPU and no model:

```sh
python3 -B results/analysis check
python3 adapter/generate.py --check
python3 -m unittest discover -s tests/adapter
python3 -m unittest discover -s tests/bench
```

The last two need packages: see [the adapter](adapter/README.md#change-something) and [the runner](docs/runner.md#install-and-test).

## License of contributions

Contributions are published under the [Apache License 2.0](LICENSE), like the rest of our own files. By sending one you confirm that you have the right to do so.
