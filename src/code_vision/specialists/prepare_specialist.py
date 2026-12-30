"""Set up one of the nine specialists for its adapter, and an input of the dataset for it.

    python src/code_vision/specialists/prepare_specialist.py fetch NAME DIR    official source at the recorded commit, and the adapter
    python src/code_vision/specialists/prepare_specialist.py lock NAME DIR     check the weights and write the files the adapter verifies
    python src/code_vision/specialists/prepare_specialist.py input DIR         turn an unpacked input archive into sample.json and frames

NAME is one of the keys of SPECIALISTS. Run `lock` with the Python of the specialist, after everything is installed:
the adapter refuses to run if a source file, the weights or the installed packages change afterwards.
`input` needs opencv-python-headless 4.14.0.94 and pillow 12.3.0 for the two tasks whose archive holds a video.
No model is loaded here. The steps for each specialist are in docs/specialists.md.
"""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from expert_adapter import digest, environment, file_hash, write

HERE = Path(__file__).resolve().parent
HERO = "edcc012a655f00a18a34e12b75719e08c7e2f034"
SPECIALISTS = {
    "referformer": dict(
        repository="wjn922/ReferFormer",
        commit="06fc218f5d8f04730f81471a15ed89ea7e4d30d8",
        source="referformer",
        weights=("referformer-video-swin-base.pth", "606084506eacbce84d41079fd7202738672e0bac98d9d53d73511bfabc123016"),
        settings={
            "schema": "avb.referformer-settings.v1",
            "backbone": "video_swin_b_p4w7",
            "chunk_frames": 36,
            "threshold": 0.5,
            "with_box_refine": True,
            "binary": True,
            "freeze_text_encoder": True,
            "architecture": {},
        },
        files={
            "roberta-base/config.json": "ef0185e2aae6e06c5f105a285006952c340e20c7dbf43c86ec82601b13fc45e9",
            "roberta-base/merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
            "roberta-base/model.safetensors": "5bde1d28afb363d0103324efeb5afc8b2b397fe5e04beabb9b1ef355255ade81",
            "roberta-base/tokenizer.json": "847bbeab6174d66a88898f729d52fa8d355fafe1bea101cf960dd404581df70e",
            "roberta-base/tokenizer_config.json": "994f46754c5bf4014f1aa92d34b1374319c3a6b3f702105cd5b742beaecd18ce",
            "roberta-base/vocab.json": "9e7f63c2d15d666b52e21d250d2e513b87c9b713cfa6987a82ed89e5e6e50655",
        },
    ),
    "mixformer2": dict(
        repository="MCG-NJU/MixFormerV2",
        commit="10414383d20de5587b74ffcc07f4b5cc2bec2449",
        source="mixformer2",
        weights=("mixformerv2_base.pth.tar", "14a44d0c90ee856f3fe36af31c4f0af643cbc2ba47546de98c7162d3d704a228"),
    ),
    "diffmot": dict(
        repository="Kroery/DiffMOT",
        commit="eada72e74e54c153b30674d277b97882edc568b8",
        source="diffmot",
        weights=("DanceTrack_epoch800.pt", "2eb5f1a61705796f03ee05aaefab13d25ffbb84e7d7e7da0133c133bdbd209f6"),
        settings={
            "schema": "avb.diffmot-settings.v1",
            "detector": "DanceTrack-YOLOX-X",
            "reid": "dance_sbs_S50",
            "reid_num_classes": 373,
            "seed": 123,
            "detector_legacy_preprocessing": False,
        },
        assets={
            "detector": (
                "weights/DanceTrack_yolox_x.tar",
                "b8d1afba08f801f3fe2cb122faf3fc9af6c7856405a0da94cf91cdd5eb9b3321",
            ),
            "reid": ("weights/dance_sbs_S50.pth", "004beb12f0dd9dcf355bc57f5b8cc66b6904fc6d5599fb41ee9403c4c659ab29"),
        },
    ),
    "cotracker3": dict(
        repository="facebookresearch/co-tracker",
        commit="82e02e8029753ad4ef13cf06be7f4fc5facdda4d",
        source="cotracker3-source",
        weights=("scaled_offline.pth", "2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834"),
    ),
    "videoflow": dict(
        repository="XiaoyuShi97/VideoFlow",
        commit="51489304db6e75fbdd9ff64d4656c1d120b5a673",
        source="videoflow-source",
        weights=("MOF_things.pth", "aae6d106e52eead5395a4d3e84f1ebddd1a29d72b84cf70854fed3684bfaaccf"),
    ),
    "metric_vda": dict(
        repository="DepthAnything/Video-Depth-Anything",
        commit="4f5ae23172ba60fd7bc11ef671cca678842c7072",
        source="metric-vda-source",
        weights=(
            "metric_video_depth_anything_vitl.pth",
            "24eba25342e7ee0f054be25da6a852ebd7cfa40cd6bf41a353ecb6abfe24e620",
        ),
    ),
    "droid": dict(
        repository="princeton-vl/DROID-SLAM",
        commit="2dfd39f0dcad44012ca7bbb8aa70b55edbfa9c99",
        source="droid",
        weights=("droid.pth", "46476ef64cde45a97504910d6f3de2eef7b398ec1c6e4e668815c29076024526"),
    ),
    "ivac": dict(
        repository="hwang-cs-ime/IVAC-P2L",
        commit="0b1149e6958268ca5131d60ff66498c6e07f3b79",
        source="ivac",
        weights=("ivac-p2l-repcount-a.pt", "5f3be1c0b09ffc000cb9e9c41cc6e83fa4c69445eeaa678fda252569a15dafdd"),
    ),
    "cg_detr": dict(
        repository="wjun0830/CGDETR",
        commit="212b2e49a0893512930d63b9294a8c066347e606",
        source="cg-detr",
        weights=("cg-detr-qvhighlights.ckpt", "882fa5f45291717d456e513e06318f72a5176ac086be3da8073855d8625f2b66"),
        settings={
            "schema": "avb.cg-detr-settings.v1",
            "clip_length_s": 2,
            "feature_pipeline": "slowfast-2304+clip-512+tef-2",
            "hero_commit": HERO,
            "architecture": {},
        },
        assets={
            "clip": (
                "weights/clip-openai-vit-b32.safetensors",
                "e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31",
            ),
            "slowfast": (
                "weights/slowfast-8x8-r50.pkl",
                "8988deb84b65226669eba1a5da6d14fd170dba374891b21439079c90dd80c026",
            ),
            "clip_bpe": (
                "cg-detr/run_on_video/clip/bpe_simple_vocab_16e6.txt.gz",
                "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a",
            ),
            "ffmpeg": ("ffmpeg", None),
        },
    ),  # any build with the fps, scale and crop filters
}


def git(directory, *arguments):
    # Large files that the sources keep in Git LFS are not needed: the weights come from the links in docs/specialists.md.
    return subprocess.run(
        ["git", "-C", str(directory), *arguments],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"},
    ).stdout


def clone(repository, commit, target):
    target.mkdir(parents=True)
    git(target, "init", "-q")
    git(target, "fetch", "-q", "--depth", "1", f"https://github.com/{repository}.git", commit)
    git(target, "checkout", "-q", "FETCH_HEAD")
    if (target / ".gitmodules").is_file():
        git(target, "submodule", "-q", "update", "--init", "--recursive", "--depth", "1")


def fetch(name, directory):
    spec = SPECIALISTS[name]
    if (directory / spec["source"]).exists():
        sys.exit(f"{directory / spec['source']} exists already")
    clone(spec["repository"], spec["commit"], directory / spec["source"])
    if name == "cg_detr":
        clone("linjieli222/HERO_Video_Feature_Extractor", HERO, directory / "hero")
        # The feature extractor never builds a detection head, so detectron2 is not needed.
        path, line = (
            directory / "hero/slowfast/slowfast/models/head_helper.py",
            "from detectron2.layers import ROIAlign\n",
        )
        text = path.read_text()
        if text.count(line) != 1:
            sys.exit(f"{path} is not the expected file")
        path.write_text(text.replace(line, "try:\n    " + line + "except ImportError:\n    ROIAlign = None\n"))
    (directory / "weights").mkdir(exist_ok=True)
    repaired = ("run_cg_detr_repaired.py",) if name == "cg_detr" else ()
    for script in (f"run_{name}.py", "expert_adapter.py", *repaired):
        shutil.copyfile(HERE / script, directory / script)
    print(
        f"{spec['repository']} at {spec['commit']} is in {directory / spec['source']}. Next: weights/{spec['weights'][0]}"
    )


def check(path, expected):
    if not path.is_file() or path.is_symlink():
        sys.exit(f"{path} is missing or is a link")
    actual = file_hash(path)
    if expected and actual != expected:
        sys.exit(f"{path} is not the recorded file\n  expected sha256 {expected}\n  found    sha256 {actual}")
    return actual


def lock_source(source, commit):
    names = [n for n in git(source, "ls-files", "-z").split("\0") if n]
    files = {
        n: {"sha256": file_hash(source / n)} for n in names if (source / n).is_file() and not (source / n).is_symlink()
    }
    if git(source, "rev-parse", "HEAD").strip() != commit:
        sys.exit(f"{source} is not at commit {commit}")
    write(source / "source-lock.json", {"commit": commit, "files": files})


def lock(name, directory):
    spec = SPECIALISTS[name]
    weights = check(directory / "weights" / spec["weights"][0], spec["weights"][1])
    lock_source(directory / spec["source"], spec["commit"])
    if name == "cg_detr":
        lock_source(directory / "hero", HERO)
    if "settings" in spec:
        write(directory / "adapter-settings.json", spec["settings"])
    if "files" in spec:
        write(
            directory / "auxiliary-lock.json",
            {"files": {n: check(directory / n, sha) for n, sha in spec["files"].items()}},
        )
    if "assets" in spec:
        write(
            directory / "auxiliary-lock.json",
            {
                "assets": {
                    key: {"path": path, "sha256": check(directory / path, sha)}
                    for key, (path, sha) in spec["assets"].items()
                }
            },
        )
    write(
        directory / "expert-identity.json",
        {
            "model_id": name,
            "source_commit": spec["commit"],
            "weights_sha256": weights,
            "environment_sha256": digest(environment()),
        },
    )
    print(f"{name} is ready in {directory}")


def prepare_input(directory):
    public = json.loads((directory / "input.json").read_text(encoding="utf-8"))
    video = directory / "video.mp4"
    if video.is_file():
        import cv2
        from PIL import Image

        reader = cv2.VideoCapture(str(video))
        for row in public["frames"]:
            ok, frame = reader.read()
            if not ok:
                sys.exit(f"{video} ends before frame {row['index']}")
            out = io.BytesIO()
            Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).save(out, format="PNG")
            if hashlib.sha256(out.getvalue()).hexdigest() != row["sha256"]:
                sys.exit(f"frame {row['index']} differs from input.json. Use the package versions named in this file")
            path = directory / row["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(out.getvalue())
        if reader.read()[0]:
            sys.exit(f"{video} has more than {len(public['frames'])} frames")
    write(directory / "sample.json", {**public, "synthetic": False})
    print(f"{directory / 'sample.json'}: {len(public['frames'])} frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("fetch", "lock"):
        sub = commands.add_parser(command)
        sub.add_argument("name", choices=SPECIALISTS)
        sub.add_argument("directory", type=Path)
    commands.add_parser("input").add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.command == "input":
        prepare_input(directory)
    else:
        (fetch if args.command == "fetch" else lock)(args.name, directory)
