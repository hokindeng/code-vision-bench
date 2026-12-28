# The benchmark on Harbor

[Overview](../README.md) · [Test your own agent](custom-agents.md) · [Send us a result](../CONTRIBUTING.md)

Every input of the paper is one [Harbor](https://docs.harborframework.com) task, 303 in all. The folder `tasks/` is generated from [one manifest](../adapter/README.md). The scorer is the one of the paper.

## What you need

- Linux on x86-64 with Docker. This is what we tested. `docker buildx version` has to work.
- Harbor 0.31.0: `uv tool install harbor==0.31.0`. Other versions are not tested.
- 2 CPUs and 5 GB of memory for each input that runs at the same time. The configs run two. `-n 4` runs four.
- Nothing else is downloaded by hand. Each task gets its own input and reference answer while its container is built, and checks both against a checksum.

**Time and space, measured on a shared 8-core machine.**

- The first task builds the shared layers: 49 seconds for the agent's image and 65 for the scorer's, or 111 for depth. The images take 1.1 GB and 0.8 GB, and 2.9 GB for the depth scorer.
- After that, each of the nine sample inputs took 1 to 3 minutes in all with an agent that needs only seconds. So this is the time to add to your agent's own.
- A counting or retrieval video is decoded before the hour starts. One of the longest took 113 seconds.
- The sample downloads 0.8 GB. The full set downloads 16.6 GB of inputs and 2.2 GB of reference answers.
- In the paper, the median session took between 2 minutes (counting) and 21 minutes (depth).

macOS, ARM and cloud sandboxes are not tested. The two box-tracking tasks need a sandbox that supports Docker Compose.

## Which command

`CV=https://github.com/hokindeng/code-vision-bench/blob/v1.0/configs`

| To run | Command |
| --- | --- |
| Known answers, no model | `harbor run -c $CV/oracle.yaml` |
| Two short inputs | `harbor run -c $CV/quick.yaml -a <agent> -m <model>` |
| One input of each task | `harbor run -c $CV/sample.yaml -a <agent> -m <model>` |
| All 303 inputs | `harbor run -c $CV/full.yaml -a <agent> -m <model>` |
| One task | `harbor run --repo hokindeng/code-vision-bench@v1.0 -d depth -a <agent> -m <model>` |
| One task, from a clone | `harbor run --registry-path registry.json -d depth -a <agent> -m <model>`, in the root of the clone |
| Go on with an interrupted job | `harbor job resume -p jobs/<job>` |
| Score a finished job again, from a clone | `harbor job regrade jobs/<job> -p tasks` |

The nine names for `-d` are `segmentation`, `single-object-tracking`, `multi-object-tracking`, `point-tracking`, `optical-flow`, `depth`, `camera-trajectory`, `repetition-counting` and `moment-retrieval`.

## Read the score

```sh
uv run https://raw.githubusercontent.com/hokindeng/code-vision-bench/v1.0/report.py jobs/<job>
```

**Only this table can be compared with the paper, and only in rows where all inputs were scored.** HOTA and EPE are pooled over the inputs of a task, so Harbor's own average gives other numbers for them. There is no overall score, because the nine metrics have different units.

Harbor shows three numbers for each input:

- **The metric of the task**, as in the paper. Without a valid answer it is the score of the paper's fixed substitute, such as empty masks or a count of zero.
- **`valid`**: 1 if there was a valid answer, else 0.
- **`reward`**, from 0 to 1, for tools that need one number where higher is better. It is the metric if higher is better, `1 / (1 + metric)` if lower is better, and 0 without a valid answer. It is not a result of the paper. Do not rank systems by its average: for repetition counting this turns the paper's result around.

The known answers reach the best value in eight tasks. In single-object tracking they reach between 0.71 and 0.95, 0.92 on average, because the metric gives no credit for frames where the object is absent, and none at its strictest threshold.

## Rules for a valid result

- **Labels are public files.** They are not in the agent's container, and the agent cannot reach them while it works. Do not change that: no public network, and no `--allow-agent-host` for huggingface.co or the sites of the source datasets.
- **An agent that runs on your computer is not behind this wall.** Do not give it web search or files of this dataset.
- **No learned vision models and no other language models.** The task text says so. Harbor does not check it, so please do.
- **One attempt for each input.** `report.py` counts the first. An error of the agent or of its model counts as a failure, as in the paper. If the setup broke before the agent could start, there is no score, and that input may be run again.
- A model may have seen the videos or the labels in training. We cannot check that, for our own runs either.

## Differences from the paper

The task text, inputs, answer formats, time limit, substitute answers and scorer are those of the paper. These things differ:

| | Paper | Here |
| --- | --- | --- |
| Agent | Codex CLI 0.177.4 with GPT-6.3 Astra | Any |
| Budget | One hour, 64 model requests, and limits on tokens and images | One hour. The text names no other limit |
| First pictures | Up to four previews attached to the prompt | The same previews as files in `/input` |
| Where the model is called | Outside the sandbox | An installed agent calls it from the container |
| `avb validate`, `avb submit` | Tools of the runner | Shell commands |
| Submitting | Once | Again until the hour ends. The last accepted answer counts |
| Box tracking | Ends with a submission | Counts as soon as every frame is committed |
| Sandbox | bubblewrap | Docker |
| Frames for counting and retrieval | PNG files | Decoded from the original video when the container starts, and compared with the checksums of the paper's PNG files |

**No agent with a model has been run through the Harbor version yet.** We checked the scorer: it gives the published value for all 691 scored results of the paper. We have not checked whether the same agent scores the same here as in the paper.

## If something goes wrong

- **`cannot change network policy after start`**, on a busy machine: a test of Harbor ran into its 30-second limit. Run the job again, with a lower `-n`.
- **`unknown flag: --file`** or a message about buildx: install the Docker buildx plugin.
- **`No module named`**: put `PYTHONPATH=.` in front of `harbor run`, in the folder of your agent.
- **The agent cannot reach its model**: Harbor allows the usual host of a built-in agent. As soon as you use `--allow-agent-host`, your list replaces it, so name every host.
- **`exposes no native web search`**: only a note. Your agent has no web tool that Harbor could switch off.
- **The disk fills up**: `docker builder prune` frees the build cache of all your projects, `harbor` and others.
- Harbor sends usage statistics to its authors. `HARBOR_TELEMETRY=off` stops that.
