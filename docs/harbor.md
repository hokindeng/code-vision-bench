# The benchmark on Harbor

[Overview](../README.md) · [Test your own agent](custom-agents.md) · [Submit a result](../CONTRIBUTING.md#submit-a-result)

Every visual sample of the paper is one [Harbor](https://docs.harborframework.com) task, 303 in all. These pages and the tools call a sample an *input*. The folder `tasks/` is generated from [one manifest](../adapter/README.md). The scorer is the one of the paper.

## What you need

- Linux on x86-64 with Docker. This is what we tested. `docker buildx version` has to work.
- Harbor 0.31.0: `uv tool install harbor==0.31.0`. Other versions are not tested.
- 2 CPUs and 5 GB of memory for each input that runs at the same time. The configs run two. `-n 4` runs four.
- Nothing else is downloaded by hand. Each task gets its own input and reference answer while its container is built, and checks both against a checksum.

**Time and space, measured on a shared 8-core machine.**

- The first task builds the shared layers: 88 seconds for the agent's image and 65 for the scorer's, or 111 for depth. The images take 1.7 GB and 0.8 GB, 2.9 GB for the depth scorer, and 0.2 GB for the helper.
- After that, each of the nine sample inputs took 1 to 3 minutes in all with an agent that needs only seconds. So this is the time to add to your agent's own.
- A counting or retrieval video is decoded before the hour starts. One of the longest took 113 seconds.
- The sample downloads 0.8 GB. The full set downloads 16.6 GB of inputs and 2.2 GB of reference answers.
- In the paper, the median session took between 2 minutes (counting) and 21 minutes (depth). All 303 first attempts together took 52.7 hours of session time, 153.8 million input tokens and 4.6 million output tokens.

macOS, ARM and cloud sandboxes are not tested. Every task needs a sandbox that supports Docker Compose, because a small helper container takes the answers.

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
| Repeat trials that ended with one kind of error | `harbor job resume -p jobs/<job> -f AgentAuthenticationError`. `report.py` prints the command for [inputs without a score](#inputs-without-a-score) |
| Score a finished job again, from a clone | `harbor job regrade jobs/<job> -p tasks` |

The nine names for `-d` are `segmentation`, `single-object-tracking`, `multi-object-tracking`, `point-tracking`, `optical-flow`, `depth`, `camera-trajectory`, `repetition-counting` and `moment-retrieval`.

## Check the setup

Run `oracle.yaml` first. It hands in known answers for nine inputs, one of each task, and needs no model and no key. It downloads 1 GB.

```sh
harbor run -c https://github.com/hokindeng/code-vision-bench/blob/v1.0/configs/oracle.yaml --job-name check
uv run https://raw.githubusercontent.com/hokindeng/code-vision-bench/main/adapter/report.py jobs/check
```

The setup is fine if the job ends without errors and the report shows one delivered answer for each task, with these scores:

| Tasks | Expected score |
| --- | ---: |
| Segmentation, point tracking, multi-object tracking, moment retrieval | 1 |
| Depth, camera trajectory, repetition counting, optical flow | 0 |
| Single-object tracking, [where 1 cannot be reached](#read-the-score) | 0.95 |

## Read the score

```sh
uv run https://raw.githubusercontent.com/hokindeng/code-vision-bench/main/adapter/report.py jobs/<job>
```

**Only this table can be compared with the paper, and only in rows where all inputs were scored.** It shows the first attempts of the paper beside your scores, because one run of your agent is a first attempt too. The main table of the paper has later answers in place of 21 that were missing. HOTA and EPE are pooled over the inputs of a task, so Harbor's own average gives other numbers for them. There is no overall score, because the nine metrics have different units.

Harbor shows three numbers for each input:

- **The metric of the task**, as in the paper. Without a valid answer it is the score of the paper's fixed substitute, such as empty masks or a count of zero.
- **`valid`**: 1 if there was a valid answer, else 0. Read it together with the metric: in one counting video, `repcount-train143-formal`, the right count is zero, so there even a missing answer has the best metric, 0. The reward is 0 all the same. This is the rule of the paper.
- **`reward`**, from 0 to 1, for tools that need one number where higher is better. It is the metric if higher is better, `1 / (1 + metric)` if lower is better, and 0 without a valid answer. It is not a result of the paper. Do not rank systems by its average: for repetition counting this turns the paper's result around.

The known answers reach the best value in eight tasks. In single-object tracking they reach between 0.71 and 0.95, 0.92 on average, because the metric gives no credit for frames where the object is absent, and none at its strictest threshold.

## Rules for a valid result

- **Labels are public files.** They are not in the agent's container, and the agent cannot reach them while it works. Do not change that: no public network, and neither `--allow-agent-host` nor `--allow-environment-host` for huggingface.co, GitHub or the sites of the source datasets, except as described [below](#installing-other-agents).
- **The setup code of your agent is trusted.** It runs before the hour starts. It must not fetch reference answers or leave anything about them behind. Harbor cannot check that, so we ask for the job folder and for how the agent is set up.
- **An agent that runs on your computer is not behind this wall.** Do not give it web search or files of this dataset.
- **No learned vision models and no other language models.** The task text says so. Harbor does not check it, so please do.
- **One attempt for each input.** `report.py` counts the first. An error of the agent or of its model counts as a failure, as in the paper. Only [inputs without a score](#inputs-without-a-score) may be run again.
- A model may have seen the videos or the labels in training. We cannot check that, for our own runs either.

### Inputs without a score

For some errors Harbor does not score the trial. `report.py` lists these inputs and leaves them out of the table.

- **The setup broke before the agent could start**: the container, the installation, or the memory of the machine.
- **The model refused the key, the model name or the version of the agent**: `AgentAuthenticationError`, `ModelNotFoundError`, `AgentVersionTooOldError` and similar. Harbor treats them like this also when the agent had already worked for a while, for example because the key was revoked.

You may run these again. `report.py` prints the command where it can. If the agent had already worked on the input, say so when you send us the result.

## What the sandbox guarantees

The answers are public, so the question is who can reach them, and when.

| When | What can be reached | Who runs |
| --- | --- | --- |
| Setup, before the hour | `registry.npmjs.org` and `downloads.claude.ai` | Your setup code. It is trusted |
| The agent's hour | The host of its model, and the helper container that takes answers | The model and every program it starts |
| After the hour, until the container stops | The two hosts of the setup again | Only programs that the agent left running |

- **The model cannot reach the answers, and neither can anything it starts.** The two setup hosts do not lead to them, and neither do `api.openai.com`, `api.anthropic.com` and `openrouter.ai`. We tested these. Connections that setup code opened and left open do not help either: at that time there was nothing to connect to but the two hosts. The host of the Gemini API does lead to answers, so [Gemini needs a relay](#gemini).
- **The answer is final when the hour is over.** `avb submit` sends it to the helper container, and only this copy is scored. For box tracking it is the list of committed frames. The network to the helper closes with the hour. The helper answers one request per connection and drops a request that has not arrived completely within one second, so a program that was left running cannot finish one later. Harbor takes about two seconds to close the hour. A request that was sent before the network switched can still arrive in that time.
- **Not covered.** Your setup code and an agent that runs on your own computer. What a model remembers from training. And web search that your model provider runs on its side: Harbor switches it off for the built-in agents that let it, for others switch it off yourself.
- **Hosts that you open yourself.** `report.py` names every open host that we know to lead to reference answers, with the tasks concerned.

We attacked this with scripted agents in Harbor 0.31.0, one offline and one online task: with connections opened during setup, with requests half sent before the end, and with a program left running. No answer was reached and no submission changed.

### Gemini

**Do not open `generativelanguage.googleapis.com` to the container.** Google serves its public storage under the same addresses, and the reference answers of TAP-Vid are in that storage. A program can get them by naming the storage host inside a request to the model host. We tried it in Harbor, and it works. Harbor opens this host by itself for a built-in agent with a Gemini model.

Use [`gemini_relay.py`](../examples/gemini_relay.py) instead. It runs on your computer and passes on calls to a model, nothing else. The container then reaches only the relay:

```sh
curl -LO https://raw.githubusercontent.com/hokindeng/code-vision-bench/main/examples/gemini_relay.py
python3 gemini_relay.py &
export GEMINI_API_KEY=... GOOGLE_GEMINI_BASE_URL=http://172.17.0.1:8790
harbor run -c <config> -a gemini-cli -m gemini/YOUR-MODEL \
  --allow-environment-host raw.githubusercontent.com --allow-environment-host github.com --allow-environment-host nodejs.org
```

`172.17.0.1` is the usual address of your computer on Docker's default network. Harbor opens whole addresses, so the container reaches every other server that listens there too. Do not have one with files of this dataset. A model behind another provider, such as `openrouter.ai`, needs no relay.

## Installing other agents

- **Codex** is in the image, in the version of the paper, 0.177.4. Harbor uses it if you name no version.
- **Claude Code** is installed by Harbor during setup.
- **Your own program**: upload it from your computer in `install` or `setup`, or install it from npm.
- **Other agents of Harbor** need more hosts for their setup. Open them with one `--allow-environment-host` for each. These were enough when we installed the agents, without calling a model:

| Agent | `--allow-environment-host` |
| --- | --- |
| Gemini CLI, OpenCode, another version of Codex | `raw.githubusercontent.com`, `github.com`, `nodejs.org` |
| mini-SWE-agent | `deb.debian.org`, `astral.sh`, `releases.astral.sh`, `pypi.org`, `files.pythonhosted.org` |

GitHub is not open by default because it holds reference answers of LaSOT and QVHighlights. PyPI and the Debian servers are not open because they share a delivery network with GitHub and pass on requests to it. If you open one of them, a program that the agent left running can reach those answers after the hour, and in the first second it may still finish a request that it began before. So the guarantee above does not hold for LaSOT and QVHighlights then. Name the hosts when you send us a result, and look for programs that were left running.

## Differences from the paper

The task text, inputs, answer formats, time limit, substitute answers and scorer are those of the paper. These things differ:

| | Paper | Here |
| --- | --- | --- |
| Agent | Codex CLI 0.177.4 with GPT-6.3 Astra | Any |
| Budget | One hour, 64 model requests, and limits on tokens and images | One hour. The text names no other limit |
| First pictures | Up to four previews attached to the prompt | The same previews as files in `/input` |
| Where the model is called | Outside the sandbox | An installed agent calls it from the container |
| `avb validate`, `avb submit` | Tools of the runner | Shell commands. `submit` sends the files to a helper container |
| Numbers above a billion | Accepted, and could break the scorer | Refused by `avb validate`. No published answer has one |
| Submitting | Once | Again until the hour ends. The last accepted answer counts |
| Box tracking | Ends with a submission | Counts as soon as every frame is committed |
| Sandbox | bubblewrap | Docker |
| Frames for counting and retrieval | PNG files | Decoded from the original video when the container starts, and compared with the checksums of the paper's PNG files |

**No agent with a model has been run through the Harbor version yet.** We checked the scorer: it gives the published value for all 691 scores in the dataset. These do not include the 0.495 of the repaired retrieval specialist, [whose answers are not there](specialists.md#moment-retrieval-cg-detr). We have not checked whether the same agent scores the same here as in the paper.

## If something goes wrong

- **`network_mode='allowlist' is not supported`**: Harbor starts a small container to test the kernel, and on a busy machine this test can run into its 30-second limit. Run the job again, with a lower `-n`. If it happens every time, the kernel lacks what Harbor needs to restrict the network.
- **`unknown flag: --file`** or a message about buildx: install the Docker buildx plugin.
- **`No module named`**: put `PYTHONPATH=.` in front of `harbor run`, in the folder of your agent.
- **The agent cannot be installed**: its setup needs a host that is not open. See [installing other agents](#installing-other-agents).
- **`AgentAuthenticationError`**, or **`could not determine or estimate the inference endpoint`** for a built-in agent: the key of the model is not set. Harbor adds the host of the model only if it finds the key, so do not open hosts by hand. Set it, for example `export OPENAI_API_KEY=...`, and run `harbor job resume -p jobs/<job> -f AgentAuthenticationError`. The same `harbor run` command again would only print the old result.
- **The agent cannot reach its model**: Harbor allows the usual host of a built-in agent. As soon as you use `--allow-agent-host`, your list replaces it, so name every host.
- **`exposes no native web search`**: only a note. Your agent has no web tool that Harbor could switch off.
- **The disk fills up**: `docker builder prune` frees the build cache of all your projects, `harbor` and others.
- Harbor sends usage statistics to its authors. `HARBOR_TELEMETRY=off` stops that.
