<h1 align="center">Code Vision Bench</h1>
<p align="center">
  <strong>Coding Agents Are State-of-the-Art Computer Vision Models</strong><br>
  <a href="https://code-vision-model.com/">Website</a> ·
  <a href="https://huggingface.co/datasets/Omni-Reason/code-vision">Dataset</a> ·
  <a href="#citation">Citation</a>
</p>

Test your coding agent on computer vision. It gets the frames of a video and a question, writes programs, and hands in an answer. There are 303 visual samples in nine tasks, each scored with the metric of its field and compared with a specialist model.

<p align="center">
  <img src="https://raw.githubusercontent.com/hokindeng/code-vision-bench/v1.0/assets/nine-tasks.jpg" width="960" alt="One sample for each of nine tasks, with the prediction and score of the agent and of the specialist. The agent scores better on the samples shown for segmentation, point tracking, depth, camera trajectory, moment retrieval and repetition counting. The specialist scores better on the samples shown for single-object tracking, multi-object tracking and optical flow.">
</p>

## Test an agent

You need Linux on x86-64, Docker with buildx, and [uv](https://docs.astral.sh/uv/). Each sample is a [Harbor](https://docs.harborframework.com) task and takes 2 CPUs and 5 GB of memory. Two run at a time. You do not need to clone this repository.

```sh
uv tool install harbor==0.31.0
CV=https://github.com/hokindeng/code-vision-bench/blob/v1.0/configs
RAW=https://raw.githubusercontent.com/hokindeng/code-vision-bench/main

# 1. Check your setup: known answers for nine samples, 1 GB, no model
harbor run -c $CV/oracle.yaml --job-name check
uv run $RAW/report.py jobs/check

# 2. Run an agent on two short samples. This calls a paid model
export OPENAI_API_KEY=...
harbor run -c $CV/quick.yaml -a codex -m openai/YOUR-MODEL --job-name first
uv run $RAW/report.py jobs/first
```

The check is fine if every task shows 1 delivered answer, with a score of 0 where lower is better (↓), 0.95 for single-object tracking and 1 for the rest.

For Claude Code, set `ANTHROPIC_API_KEY` and use `-a claude-code -m anthropic/YOUR-MODEL`. `sample.yaml` runs one sample of each task and `full.yaml` all 303. The full set downloads 18.8 GB. In the paper it took 52.7 hours of sessions and 153.8 million input tokens.

If Harbor says `network_mode='allowlist' is not supported`, its 30-second network check probably timed out on a busy machine. Run the same command again.

## Test your own agent

Save this as `my_agent.py` and replace `ask_model`. The loop runs on your computer. Only its shell commands run in the container.

```python
import litellm  # installed with Harbor
from harbor.agents.base import BaseAgent

RULE = "Reply with one shell command and nothing else, no Markdown. Reply DONE once `avb submit` has succeeded."


class MyAgent(BaseAgent):
    async def ask_model(self, messages):  # REPLACE with your own model call. Returns the next shell command.
        reply = await litellm.acompletion(model=self.model_name, messages=messages)
        return reply.choices[0].message.content.strip()

    async def run(self, instruction, environment, context):
        messages = [{"role": "system", "content": RULE}, {"role": "user", "content": instruction}]
        for _ in range(64):  # the paper's limit on model calls
            command = await self.ask_model(messages)
            if command == "DONE":
                break
            result = await environment.exec(command, cwd="/work")
            output = f"exit code {result.return_code}\n{(result.stdout or '')[-20000:]}"
            messages += [{"role": "assistant", "content": command}, {"role": "user", "content": output}]

    async def setup(self, environment): ...

    def version(self): return "1"

    @staticmethod
    def name(): return "my-agent"
```

```sh
PYTHONPATH=. harbor run -c $CV/quick.yaml -a my_agent:MyAgent -m openai/YOUR-MODEL --job-name mine
uv run $RAW/report.py jobs/mine
```

This model sees text only. To show it a frame, fetch the file in `run` with `await environment.download_file("/input/initial-00.png", self.logs_dir / "0.png")`. For an agent that has to be installed in the container, start from [this class](https://github.com/hokindeng/code-vision-bench/blob/v1.0/docs/custom-agents.md#an-agent-that-runs-in-the-container) and name the host of your model with `--allow-agent-host`.

## Rules for a valid result

- **One attempt per sample. A failure counts.** Repeat only samples that `report.py` lists as without a score.
- **Compare with `report.py`,** not with Harbor's own average, and only rows where all samples were scored. Check `Delivered`: a missing answer gets a fixed substitute score.
- **No learned vision models, other language models or web search.** Nothing enforces this.
- **Open no host except the one of your model.** The answers are public, and Hugging Face, GitHub, PyPI, Debian and Google hosts lead to some of them. For the same reason, keep the dataset away from an agent that runs on your computer.
- **Do not run a Gemini model inside the container.** Harbor opens its host by itself, and that host leads to the point-tracking answers. Call Gemini from your computer, as above, or use [this relay](https://github.com/hokindeng/code-vision-bench/blob/v1.0/docs/harbor.md#gemini).

[More on the sandbox, other agents and errors](https://github.com/hokindeng/code-vision-bench/blob/v1.0/docs/harbor.md). To share a result, open an issue with your command, the table and a link to the job folder. Remove keys from the folder first.

## Results of the paper

| Task | Samples | Metric | Agent | Specialist | Specialist model |
| --- | ---: | --- | ---: | ---: | --- |
| Segmentation | 30 | J&F ↑ | **0.846** | 0.731 | ReferFormer |
| Point tracking | 75 | AJ ↑ | **0.780** | 0.707 | CoTracker3 |
| Metric depth | 9 | AbsRel ↓ | **0.127** | 0.207 | Metric Video Depth Anything |
| Camera trajectory | 11 | ATE RMSE ↓ | **0.116** | 0.126 | DROID-SLAM |
| Moment retrieval | 98 | mAP ↑ | **0.579** | 0.495 | CG-DETR |
| Single-object tracking | 31 | Success AUC ↑ | 0.730 | **0.733** | MixFormerV2-B |
| Multi-object tracking | 13 | HOTA ↑ | 0.397 | **0.516** | DiffMOT |
| Optical flow | 12 | EPE ↓ | 2.837 | **1.690** | VideoFlow |
| Repetition counting | 24 | Normalized MAE ↓ | 2.642 | **0.826** | IVAC-P2L |

The agent is Codex CLI 0.177.4 with GPT-6.3 Astra. Its average is better in five of nine tasks. This does not show that either is better overall. In this table, 21 answers missing at the first attempt were filled in later. One run of your agent is a first attempt, so `report.py` shows the first attempts of the paper beside it. The Harbor version has not been run with a model yet, so scores may differ from the paper.

The code and analysis of the paper are in [v1.0](https://github.com/hokindeng/code-vision-bench/tree/v1.0).

## License

Our own files are under the [Apache License 2.0](LICENSE), copyright 2026 Hokin Deng. This also applies to our own files in v1.0 and all earlier commits, which still carry the previous license text.

The videos, the questions and annotations taken from the nine source datasets (also those copied into `tasks/`), and the specialist models belong to their authors and keep their own terms. Some allow non-commercial use only. See [SOURCES.md](https://huggingface.co/datasets/Omni-Reason/code-vision/blob/main/SOURCES.md). The frames in the picture come from Ref-DAVIS17, TAP-Vid (RGB-Stacking), Bonn RGB-D Dynamic, TUM RGB-D, QVHighlights, RepCount-A, LaSOT, DanceTrack and MPI Sintel (© Blender Foundation, [durian.blender.org](https://durian.blender.org/)).

## Citation

```bibtex
@misc{codevision2026,
  title  = {Coding Agents Are State-of-the-Art Computer Vision Models},
  author = {Luo, Zixuan and Luo, Dezhi and Zhao, Zehong and Gao, Qingying and Wu, Yuhan and Zhang, Yilan and Huang, Junruo and Zee, Desmond and Tong, Jingqi and Juefei-Xu, Felix and Zhang, Renrui and Guo, Ziyu and An, Xiang and Yang, Mengyue and Huang, Ziqi and Liu, Ziwei and Yang, Lei and Cai, Zhongang and Wang, Maijunxian and Ji, Ran and Deng, Hokin},
  year   = {2026},
  url    = {https://code-vision-model.com/}
}
```
