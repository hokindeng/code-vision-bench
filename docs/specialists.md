# The nine specialists

[Overview](../README.md) · [Protocol](../results/PROTOCOL.md) · [Adapters](../packages/agent-vision-bench/deploy)

Each task has one published model as its specialist. You do not need any of them to test your own agent. The [dataset](https://huggingface.co/datasets/Omni-Reason/code-vision) already holds their predictions for all 303 inputs.

| Task | Specialist | Name below |
| --- | --- | --- |
| Segmentation | [ReferFormer](#segmentation-referformer), Video-Swin-B | `referformer` |
| Single-object tracking | [MixFormerV2-B](#single-object-tracking-mixformerv2-b) | `mixformer2` |
| Multi-object tracking | [DiffMOT](#multi-object-tracking-diffmot) with YOLOX-X and FastReID | `diffmot` |
| Point tracking | [CoTracker3](#point-tracking-cotracker3), scaled offline | `cotracker3` |
| Optical flow | [VideoFlow](#optical-flow-videoflow), MOF, Things | `videoflow` |
| Metric depth | [Metric Video Depth Anything](#depth-metric-video-depth-anything), Large | `metric_vda` |
| Camera trajectory | [DROID-SLAM](#camera-trajectory-droid-slam), RGB only | `droid` |
| Repetition counting | [IVAC-P2L](#repetition-counting-ivac-p2l), RepCount-A | `ivac` |
| Moment retrieval | [CG-DETR](#moment-retrieval-cg-detr), SlowFast and CLIP | `cg_detr` |

## What was checked for this release

The specialists were not rerun on a GPU for this release. The table says what was tried, on a machine without one.

| Specialist | Weights from the link below | Checkpoint loads without a GPU | Predictions on a CPU |
| --- | --- | --- | --- |
| ReferFormer | same sha256 | yes, without its compiled extension | not tried |
| MixFormerV2-B | same sha256 | yes | `lasot-hippo-20-formal`, first 57 of 1,659 frames, then stopped: boxes differ by 0.015 px at most |
| DiffMOT | same sha256 | yes, all three models | not tried |
| CoTracker3 | same sha256 | yes | `tapvid-judo-formal`: same occlusions, positions differ by 0.002 px (median), 0.99 px at most |
| VideoFlow | same sha256 | yes | not tried |
| Metric Video Depth Anything | same sha256 | yes | not tried |
| DROID-SLAM | same sha256 | yes, without its compiled extensions | not tried |
| IVAC-P2L | same sha256 | yes | `repcount-test1454-formal`: same count of 6 |
| CG-DETR | not downloaded, see its section | only SlowFast and CLIP | not tried |

The last column compares with the published prediction. The compiled extensions of ReferFormer and DROID-SLAM need the CUDA compiler. They were built in the study, and their build commands below are the official ones, not tried here with these versions.

- **Source and weights.** Commits and sha256 values are the ones of the study. Every link below was downloaded and gives the recorded file, except the CG-DETR checkpoint, whose link was over its download quota.
- **Packages.** The study used PyTorch 2.7.0 with CUDA 12.6 for the newly built environments. Its full package lists are not recorded here. The lists below are new. They install on Python 3.11 with the CPU build of PyTorch 2.7.0, and the adapter then loads the complete checkpoint.
- **Licenses.** Each section gives the license stated in the source at that commit and, for weights on Hugging Face, on their page. Read the original before you use a model, because this repository gives you no rights to it.
- **Hardware.** The adapters stop without a CUDA GPU. The study used one NVIDIA L40S. The memory each model needs is not recorded here.

The environments in the official READMEs are often older. Several adapters read checkpoints with functions that need PyTorch 2.6 or later, so use the lists below.

## Common steps

Linux, an NVIDIA GPU, `git`, `curl` and [uv](https://docs.astral.sh/uv/). Every specialist has its own folder and its own environment. Set the name once, then follow its section.

```sh
export NAME=cotracker3
git clone https://github.com/hokindeng/code-vision-bench && cd code-vision-bench
export DEPLOY=$PWD/packages/agent-vision-bench/deploy
mkdir -p ../specialists && cd ../specialists

python3 $DEPLOY/prepare_specialist.py fetch $NAME $NAME     # official source at the commit of the study
cd $NAME
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126
```

Now do the steps of the section: packages, then weights. Then check the files and record the environment. Run this again after any change of a package, because the adapter refuses to start in an environment it does not know.

```sh
python $DEPLOY/prepare_specialist.py lock $NAME .
```

Get an input. The archive names are in `inputs/` of the dataset, one folder per task.

```sh
mkdir input
curl -fL https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/inputs/point-tracking/tapvid-judo-formal.tar | tar -x -C input
uv run --no-project --with opencv-python-headless==4.14.0.94 --with pillow==12.3.0 \
  python $DEPLOY/prepare_specialist.py input input
```

The last command writes `input/sample.json`. For counting and retrieval it also decodes `video.mp4` to the exact frames of the study and checks each one. It runs in a throwaway environment, so the recorded one stays as it is.

Run the adapter. `WEIGHTS` is the file named in the section. The output folder must be new or empty.

```sh
python run_$NAME.py --sample input/sample.json --weights weights/$WEIGHTS --output output
```

`output/prediction.json` has the [format of the task](../packages/agent-vision-bench/src/agent_video_bench/tasks.py), with arrays beside it as `.npy` files. `adapter-receipt.json` records settings, time and memory.

Weights on Google Drive are fetched with `gdown`. Install it outside the environment: `uv tool install gdown`.

## Segmentation: ReferFormer

- **Source** [wjn922/ReferFormer](https://github.com/wjn922/ReferFormer) at `06fc218f5d8f04730f81471a15ed89ea7e4d30d8`
- **Weights** the Video-Swin-B checkpoint linked in the official `docs/Ref-DAVIS17.md`, 1.9 GB, sha256 `606084506eacbce84d41079fd7202738672e0bac98d9d53d73511bfabc123016`
- **License** code Apache-2.0. The README names no separate license for the weights. RoBERTa is MIT
- **Also needed** the text encoder [FacebookAI/roberta-base](https://huggingface.co/FacebookAI/roberta-base), six files, checked by `lock`
- **Input** all frames and one referring expression, in windows of 36 frames
- **Output** one binary mask per frame

```sh
uv pip install numpy==1.26.4 opencv-python-headless==4.11.0.86 pillow==11.1.0 einops==0.8.1 \
  fvcore==0.1.5.post20221221 pycocotools==2.0.8 scipy==1.15.2 setuptools==75.8.0 timm==1.0.15 transformers==4.50.0
(cd referformer/models/ops && python setup.py build install)     # needs the CUDA 12.6 compiler
gdown 1_dS8hyZJFdijvsDVmoVcHjWhRE6sAXvS -O weights/referformer-video-swin-base.pth
mkdir -p roberta-base
for f in config.json merges.txt model.safetensors tokenizer.json tokenizer_config.json vocab.json; do
  curl -fL https://huggingface.co/FacebookAI/roberta-base/resolve/main/$f -o roberta-base/$f
done
export WEIGHTS=referformer-video-swin-base.pth
```

## Single-object tracking: MixFormerV2-B

- **Source** [MCG-NJU/MixFormerV2](https://github.com/MCG-NJU/MixFormerV2) at `10414383d20de5587b74ffcc07f4b5cc2bec2449`
- **Weights** `mixformerv2_base.pth.tar` from the official Google Drive folder, 240 MB, sha256 `14a44d0c90ee856f3fe36af31c4f0af643cbc2ba47546de98c7162d3d704a228`
- **License** code MIT. The README names no separate license for the weights
- **Settings** configuration `288_depth8_score` with search area scale 5.0, the authors' values for LaSOT
- **Input** the frames one at a time and the box of the target in the first frame
- **Output** one box per frame. Each box is fixed before the next frame is read

```sh
uv pip install numpy==1.26.4 opencv-python-headless==4.11.0.86 pillow==11.1.0 easydict==1.13 einops==0.8.1 \
  jpeg4py==0.1.4 matplotlib==3.10.1 pyyaml==6.0.2 tensorboardX==2.6.2.2 timm==1.0.15
gdown 1povUjoidqk20PBVePzrwY7uu7B6fCvNE -O weights/mixformerv2_base.pth.tar
export WEIGHTS=mixformerv2_base.pth.tar
```

## Multi-object tracking: DiffMOT

- **Source** [Kroery/DiffMOT](https://github.com/Kroery/DiffMOT) at `eada72e74e54c153b30674d277b97882edc568b8`. It contains YOLOX and FastReID
- **Weights** three files of the official release v1.0
  - motion model `DanceTrack_epoch800.pt`, 176 MB, sha256 `2eb5f1a61705796f03ee05aaefab13d25ffbb84e7d7e7da0133c133bdbd209f6`
  - detector `DanceTrack_yolox_x.tar`, 793 MB, sha256 `b8d1afba08f801f3fe2cb122faf3fc9af6c7856405a0da94cf91cdd5eb9b3321`. Do not unpack it
  - appearance model `dance_sbs_S50.pth`, 315 MB, sha256 `004beb12f0dd9dcf355bc57f5b8cc66b6904fc6d5599fb41ee9403c4c659ab29`
- **License** code MIT, with YOLOX and FastReID inside under Apache-2.0. The README names no separate license for the weights
- **Settings** seed 123, detector preprocessing without the legacy normalization
- **Input** the frames one at a time
- **Output** the boxes of each frame with an identity and a score. Each frame is fixed before the next one is read

```sh
uv pip install numpy==1.26.4 opencv-python-headless==4.11.0.86 pillow==11.1.0 cython==3.0.12 cython-bbox==0.1.5 \
  easydict==1.13 einops==0.8.1 gdown==5.2.0 lap==0.5.12 loguru==0.7.3 matplotlib==3.10.1 pycocotools==2.0.8 \
  pyyaml==6.0.2 scipy==1.15.2 setuptools==75.8.0 tabulate==0.9.0 tensorboard==2.19.0 termcolor==2.5.0 \
  tqdm==4.67.1 yacs==0.1.8
for f in DanceTrack_epoch800.pt DanceTrack_yolox_x.tar dance_sbs_S50.pth; do
  curl -fL https://github.com/Kroery/DiffMOT/releases/download/v1.0/$f -o weights/$f
done
export WEIGHTS=DanceTrack_epoch800.pt
```

The adapter puts the three external packages on the path itself. They need no `setup.py develop`.

## Point tracking: CoTracker3

- **Source** [facebookresearch/co-tracker](https://github.com/facebookresearch/co-tracker) at `82e02e8029753ad4ef13cf06be7f4fc5facdda4d`
- **Weights** `scaled_offline.pth` from [facebook/cotracker3](https://huggingface.co/facebook/cotracker3), 102 MB, sha256 `2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834`
- **License** code and weights CC BY-NC 4.0, so no commercial use
- **Settings** all queries together, resolution 384 × 512, 6 iterations, visibility threshold 0.6
- **Input** all frames and the query points
- **Output** the position and the occlusion of each point in each frame

```sh
uv pip install numpy==1.26.4 pillow==11.1.0 tqdm==4.67.1
curl -fL https://huggingface.co/facebook/cotracker3/resolve/main/scaled_offline.pth -o weights/scaled_offline.pth
export WEIGHTS=scaled_offline.pth
```

## Optical flow: VideoFlow

- **Source** [XiaoyuShi97/VideoFlow](https://github.com/XiaoyuShi97/VideoFlow) at `51489304db6e75fbdd9ff64d4656c1d120b5a673`
- **Weights** `MOF_things.pth` from the official Google Drive folder, 54 MB, sha256 `aae6d106e52eead5395a4d3e84f1ebddd1a29d72b84cf70854fed3684bfaaccf`. The folder also has `MOF_things_288960noise.pth`, which is a different file
- **License** the official README says "Apache License". The repository has no license file at this commit. The README names no separate license for the weights
- **Settings** the authors' Sintel submission configuration
- **Input** all frames
- **Output** the forward flow between each pair of neighboring frames, in pixels

```sh
uv pip install numpy==1.26.4 pillow==11.1.0 einops==0.8.1 scipy==1.15.2 timm==1.0.15 yacs==0.1.8
gdown 1iGqWSnikcpkWLJVl9ZLZXoE3es6QCn_4 -O weights/MOF_things.pth
export WEIGHTS=MOF_things.pth
```

## Depth: Metric Video Depth Anything

- **Source** [DepthAnything/Video-Depth-Anything](https://github.com/DepthAnything/Video-Depth-Anything) at `4f5ae23172ba60fd7bc11ef671cca678842c7072`
- **Weights** `metric_video_depth_anything_vitl.pth` from [Metric-Video-Depth-Anything-Large](https://huggingface.co/depth-anything/Metric-Video-Depth-Anything-Large), 1.5 GB, sha256 `24eba25342e7ee0f054be25da6a852ebd7cfa40cd6bf41a353ecb6abfe24e620`
- **License** code Apache-2.0. The Large weights are CC BY-NC 4.0, so no commercial use
- **Settings** input size 518, windows of 32 frames
- **Input** all frames
- **Output** one depth map per frame, in meters

```sh
uv pip install numpy==1.26.4 opencv-python-headless==4.11.0.86 pillow==11.1.0 easydict==1.13 einops==0.8.1 tqdm==4.67.1
curl -fL https://huggingface.co/depth-anything/Metric-Video-Depth-Anything-Large/resolve/main/metric_video_depth_anything_vitl.pth \
  -o weights/metric_video_depth_anything_vitl.pth
export WEIGHTS=metric_video_depth_anything_vitl.pth
```

The code prints "xFormers not available". It then uses its own attention. Whether the study had xFormers is not recorded here.

## Camera trajectory: DROID-SLAM

- **Source** [princeton-vl/DROID-SLAM](https://github.com/princeton-vl/DROID-SLAM) at `2dfd39f0dcad44012ca7bbb8aa70b55edbfa9c99`, with its submodules
- **Weights** `droid.pth`, the file of the official `tools/download_model.sh`, 16 MB, sha256 `46476ef64cde45a97504910d6f3de2eef7b398ec1c6e4e668815c29076024526`
- **License** code BSD-3-Clause. The README names no separate license for the weights
- **Input** all frames and the camera intrinsics. No depth
- **Output** one camera-to-world matrix per frame. The scorer aligns the scale

```sh
uv pip install numpy==1.26.4 opencv-python-headless==4.11.0.86 pillow==11.1.0 matplotlib==3.10.1 scipy==1.15.2 setuptools==75.8.0
uv pip install --no-build-isolation ./droid/thirdparty/lietorch ./droid/thirdparty/pytorch_scatter     # CUDA 12.6 compiler, takes a while
uv pip install --no-build-isolation ./droid
gdown 1PpqVt1H4maBa_GbPJp4NwxRsd9jk-elh -O weights/droid.pth
export WEIGHTS=droid.pth
```

## Repetition counting: IVAC-P2L

- **Source** [hwang-cs-ime/IVAC-P2L](https://github.com/hwang-cs-ime/IVAC-P2L) at `0b1149e6958268ca5131d60ff66498c6e07f3b79`. It contains its copy of `mmaction`
- **Weights** the RepCount-A checkpoint linked in the official README, 298 MB, sha256 `5f3be1c0b09ffc000cb9e9c41cc6e83fa4c69445eeaa678fda252569a15dafdd`
- **License** code MIT. The README names no separate license for the weights
- **Settings** 64 frames sampled from the video, scales 1, 4 and 8
- **Input** all frames
- **Output** one count, and the density it is the sum of

```sh
uv pip install numpy==1.26.4 opencv-python-headless==4.11.0.86 pillow==11.1.0 einops==0.8.1 scipy==1.15.2 \
  setuptools==75.8.0 timm==1.0.15
uv pip install --no-build-isolation mmcv==1.4.0
gdown 1gFUhs-Kjacpy6wMxvIi0B4VnVlAlxnhP -O weights/ivac-p2l-repcount-a.pt
export WEIGHTS=ivac-p2l-repcount-a.pt
```

## Moment retrieval: CG-DETR

- **Source** [wjun0830/CGDETR](https://github.com/wjun0830/CGDETR) at `212b2e49a0893512930d63b9294a8c066347e606`, and [HERO_Video_Feature_Extractor](https://github.com/linjieli222/HERO_Video_Feature_Extractor) at `edcc012a655f00a18a34e12b75719e08c7e2f034` for the SlowFast features. `fetch` makes the import of `detectron2` optional in one file of the extractor, as in the study
- **Weights** four files
  - the QVHighlights checkpoint with SlowFast and CLIP features, sha256 `882fa5f45291717d456e513e06318f72a5176ac086be3da8073855d8625f2b66`. The link below is the `model_best.ckpt` of the official folder. It could not be downloaded for this check, so `lock` decides whether it is the file of the study
  - SlowFast 8x8 R50 from the PySlowFast model zoo, 277 MB, sha256 `8988deb84b65226669eba1a5da6d14fd170dba374891b21439079c90dd80c026`
  - CLIP ViT-B/32 of OpenAI as [safetensors](https://huggingface.co/timm/vit_base_patch32_clip_224.openai), 605 MB, sha256 `e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31`
  - the CLIP vocabulary, which is in the source
- **License** code MIT, its `data` folder CC BY-NC-SA 4.0. The extractor is MIT, with SlowFast inside under Apache-2.0. The CLIP file is Apache-2.0 on its page. The README names no separate license for the checkpoints
- **Also needed** your `ffmpeg`, copied into the folder. The build of the study is not recorded here
- **Input** all frames and one sentence. Features are computed from the frames, none are precomputed
- **Output** up to ten intervals with scores

```sh
uv pip install numpy==1.26.4 pillow==11.1.0 ftfy==6.3.1 fvcore==0.1.5.post20221221 pandas==2.2.3 regex==2024.11.6 \
  safetensors==0.5.3 scikit-learn==1.6.1 scipy==1.15.2 tqdm==4.67.1
gdown 1mV_wd3b_rDWNOw6Eq5fYAnxnVRiN1Aqt -O weights/cg-detr-qvhighlights.ckpt
curl -fL https://dl.fbaipublicfiles.com/pyslowfast/model_zoo/kinetics400/SLOWFAST_8x8_R50.pkl -o weights/slowfast-8x8-r50.pkl
curl -fL https://huggingface.co/timm/vit_base_patch32_clip_224.openai/resolve/main/open_clip_model.safetensors \
  -o weights/clip-openai-vit-b32.safetensors
cp "$(command -v ffmpeg)" ffmpeg
export WEIGHTS=cg-detr-qvhighlights.ckpt
```

Two adapters are here, and `fetch` copies both.

| Adapter | Score in the README | What it does |
| --- | --- | --- |
| [`run_cg_detr.py`](../packages/agent-vision-bench/deploy/run_cg_detr.py) | 0.434, first attempt | Produced no answer for 11 of the 98 inputs |
| [`run_cg_detr_repaired.py`](../packages/agent-vision-bench/deploy/run_cg_detr_repaired.py) | 0.495, main column | Answered all 98 |

The repair was made after we had seen the failures. It changes two things. If `ffmpeg` leaves out the last, incomplete two-second unit of a video, the frame nearest to its middle fills it. Intervals are cut to the length of the video, and empty ones are dropped, where the first version stopped. The model, the weights and the scores of the intervals are the same, and so are the scores on the 87 inputs that had an answer before. To use it:

```sh
python run_cg_detr_repaired.py --sample input/sample.json --weights weights/$WEIGHTS --output output
```

The scores of both are in [`results/retrieval.csv`](../results/retrieval.csv). The predictions of the repaired version are not in the dataset, and we have not run this copy again.
