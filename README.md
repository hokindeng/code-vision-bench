# Code Vision

Code for the paper **Coding Agents Are State-of-the-Art Computer Vision Models**.

[Website](https://code-vision-model.com/) · [Data and full agent traces](https://huggingface.co/datasets/Omni-Reason/code-vision)

A general-purpose coding agent receives a video and a task. It inspects frames, writes and runs a program, checks the result and submits a prediction. It uses no task-specific training and no other learned vision model. We compare it with nine task specialists on the same 303 video inputs.

| Task | Dataset | Specialist | Metric | Agent | Specialist score | Agent wins / ties / losses |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Referring segmentation | Ref-DAVIS17 | ReferFormer | J&F ↑ | **0.8460** | 0.7311 | 25 / 0 / 5 |
| Single-object tracking | LaSOT | MixFormerV2-B | Success AUC ↑ | 0.7298 | **0.7328** | 9 / 0 / 22 |
| Multi-object tracking | DanceTrack | DiffMOT | HOTA ↑ | 0.3971 | **0.5158** | 2 / 0 / 11 |
| Point tracking | TAP-Vid | CoTracker3 | AJ ↑ | **0.7797** | 0.7066 | 56 / 0 / 19 |
| Optical flow | Sintel | VideoFlow | EPE ↓ | 2.8373 | **1.6900** | 2 / 0 / 10 |
| Metric depth | Bonn | Metric Video Depth Anything | AbsRel ↓ | **0.1270** | 0.2065 | 8 / 0 / 1 |
| Camera trajectory | TUM RGB-D | DROID-SLAM | ATE RMSE ↓ | **0.1157** | 0.1259 | 9 / 0 / 2 |
| Repetition counting | RepCount-A | IVAC-P2L | nMAE ↓ | 2.6425 | **0.8262** | 14 / 5 / 5 |
| Moment retrieval | QVHighlights | CG-DETR | mAP ↑ | **0.5787** | 0.4954 | 55 / 16 / 27 |

These are the scores with a prediction from both systems on every input. On the first attempt, 282 of the 303 pairs were valid. [results/RESULTS.md](results/RESULTS.md) reports both comparisons, and [results/PROTOCOL.md](results/PROTOCOL.md) explains the scoring and statistics.

## Layout

```
src/agent_video_bench/   agent runner, budgets, sealing, scoring and statistics
src/code_vision/         sandboxed execution and the experiment store
specialists/             adapters for the nine specialist models
datasets/                converters from the original datasets to our input format
results/                 score tables and the scripts that recompute them
```

`src/agent_video_bench` is the version that ran the reported experiment. Only a person's name in the approval fields and one display label were replaced.

## Recompute the reported numbers

Python 3.10 or later, no installation and no network:

```bash
cd results
python3 -B comparison.py      # both comparisons on the 303 inputs
python3 -B reproduce.py       # full report, with corrections and checksums
python3 -B -m unittest test_analysis
```

## Install the runner

Linux, Python 3.12, with `bubblewrap` and `libseccomp` for the sandbox. The sandbox needs unprivileged user namespaces, which Ubuntu 24.04 restricts by default.

```bash
git clone https://github.com/hokindeng/code-vision.git
cd code-vision
python3 -m venv .venv
.venv/bin/pip install -r requirements.lock
.venv/bin/pip install --no-deps -e .
.venv/bin/avb doctor                      # checks the sandbox
.venv/bin/avb demo runs/demo              # nine tasks with a scripted model: no API calls
.venv/bin/avb status runs/demo/campaign
```

## Run the full experiment

1. Download the original datasets from their providers and convert them with `datasets/`. Run the scripts with `PYTHONPATH=specialists`.
2. Install each specialist from its official repository and wrap it with the matching `specialists/run_*.py`.
3. Provide a model endpoint and Codex CLI 0.177.4. `avb prepare` freezes the inputs, limits and prices. `avb run` executes them, `avb seal` closes the predictions and `avb evaluate` scores them.

The experiment used GPT-6.3 Astra with up to 64 requests and one hour per input. The scripts that spread the work over our own machines are not included.

## License

CC BY-NC 4.0, see [LICENSE](LICENSE). The datasets and the specialist models belong to their authors and keep their own terms.

## Citation

```bibtex
@misc{codevision2026,
  title  = {Coding Agents Are State-of-the-Art Computer Vision Models},
  author = {Luo, Zixuan and Wang, Maijunxian and Zhao, Zehong and Gao, Qingying and Wu, Yuhan and Zhang, Yilan and Huang, Junruo and Ji, Ran and Tong, Jingqi and Cai, Zhongang and Yang, Lei and Juefei-Xu, Felix and Zhang, Renrui and Guo, Ziyu and Yang, Mengyue and Huang, Ziqi and Zee, Desmond and Luo, Dezhi and Deng, Hokin},
  year   = {2026},
  url    = {https://code-vision-model.com/}
}
```
