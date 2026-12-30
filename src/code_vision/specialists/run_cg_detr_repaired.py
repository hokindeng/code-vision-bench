"""Complete public RGB/text -> SlowFast + CLIP -> CG-DETR.

Uses the pinned author's QVHighlights checkpoint and feature conventions. No
precomputed features, audio, annotations or CLIP-only substitute is accepted.
The canonical public RGB/PTS is the source for both feature branches.
The model construction and the postprocessing settings follow CG-DETR (MIT License, Copyright (c) 2023 WonJun Moon).

This is the repaired version. run_cg_detr.py is the one of the first attempts, which gave no answer for 11 of the 98
inputs. Two things differ. If ffmpeg leaves out the last, incomplete two-second unit of a video, the frame nearest to
its middle fills it. Intervals are cut to the length of the video, and those that are then empty are dropped, where the
first version stopped. Model, weights, order and scores are the same. In the study this code kept the two temporary
.rgb files in a private /tmp; here they stay in the output folder, as in the first version.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import pickle
import subprocess
import sys
import time
from types import SimpleNamespace

from expert_adapter import Context, auxiliary_path, file_hash, frame_path, tensor_checkpoint, write


class NumericCheckpoint(pickle.Unpickler):
    """Caffe2 numeric blobs only; never import a checkpoint-supplied class."""

    def find_class(self, module, name):
        import numpy as np
        from numpy.core import multiarray, numeric

        if module in {"numpy.core.multiarray", "numpy._core.multiarray"} and name in {"_reconstruct", "scalar"}:
            return getattr(multiarray, name)
        if module in {"numpy.core.numeric", "numpy._core.numeric"} and name == "_frombuffer":
            return numeric._frombuffer
        if module == "numpy" and name in {"ndarray", "dtype"}:
            return getattr(np, name)
        if module == "_codecs" and name == "encode":

            def latin1(value, encoding):
                if not isinstance(value, str) or encoding != "latin1":
                    raise ValueError("Only numeric legacy byte reconstruction is permitted")
                return value.encode("latin1")

            return latin1
        raise ValueError("Non-numeric Caffe2 checkpoint global rejected")

    def persistent_load(self, value):
        raise ValueError("Caffe2 persistent objects are not permitted")


def slowfast_state(path, model, convert_name):
    import numpy as np
    import torch

    with Path(path).open("rb") as stream:
        value = NumericCheckpoint(stream, encoding="latin1").load()
        if stream.read(1):
            raise ValueError("Trailing Caffe2 checkpoint content")
    if not isinstance(value, dict) or not isinstance(value.get("blobs"), dict):
        raise ValueError("Expected the published Caffe2 blobs dictionary")
    expected, state = model.state_dict(), {}
    for key, array in value["blobs"].items():
        if not isinstance(key, str):
            raise ValueError("Invalid Caffe2 parameter name")
        target = convert_name(key)
        if target not in expected:
            if any(label in key for label in ("momentum", "lr", "model_iter")):
                continue
            raise ValueError("An unrecognized Caffe2 model parameter would be discarded")
        if (
            target in state
            or not isinstance(array, np.ndarray)
            or array.dtype.hasobject
            or array.dtype.kind not in "fiu"
            or tuple(array.shape) != tuple(expected[target].shape)
            or not np.isfinite(array).all()
        ):
            raise ValueError("Caffe2 tensor shape, type or mapping differs")
        state[target] = torch.from_numpy(array.copy())
    missing = set(expected) - set(state)
    # Caffe2 BatchNorm has no PyTorch training-step counters. No trained
    # weight or running mean/variance may be filled from random initialization.
    if any(not key.endswith(".num_batches_tracked") for key in missing):
        raise ValueError("SlowFast checkpoint is missing learned model state")
    state.update({key: torch.zeros_like(expected[key]) for key in missing})
    model.load_state_dict(state, strict=True)
    return sorted(missing)


def verify_source(directory, expected_commit):
    lock = json.loads((directory / "source-lock.json").read_text())
    if lock["commit"] != expected_commit:
        raise ValueError("Auxiliary feature source commit differs")
    for name, row in lock["files"].items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or file_hash(directory / relative) != row["sha256"]:
            raise ValueError("Auxiliary feature source changed")


def build_models(context, weights):
    import torch
    from safetensors.torch import load_file

    settings = json.loads((context.root / "adapter-settings.json").read_text())
    if (
        settings.get("schema") != "avb.cg-detr-settings.v1"
        or settings.get("clip_length_s") != 2
        or settings.get("feature_pipeline") != "slowfast-2304+clip-512+tef-2"
        or settings.get("hero_commit") != "edcc012a655f00a18a34e12b75719e08c7e2f034"
    ):
        raise ValueError("Explicit complete QVHighlights feature settings required")
    hero = context.root / "hero"
    verify_source(hero, settings["hero_commit"])
    sys.path[:0] = [str(context.source), str(hero / "slowfast")]
    from cg_detr.model import CGDETR, build_transformer, build_position_encoding
    from run_on_video.clip.model import build_model as build_clip
    from run_on_video.clip.simple_tokenizer import SimpleTokenizer
    from slowfast.config.defaults import get_cfg
    from slowfast.models.model_builder import build_model as build_slowfast
    from slowfast.utils.c2_model_loading import get_name_convert_func

    checkpoint = tensor_checkpoint(weights)
    options = vars(checkpoint["opt"]) if isinstance(checkpoint["opt"], argparse.Namespace) else checkpoint["opt"]
    if not isinstance(options, dict):
        raise ValueError("CG-DETR checkpoint options are missing")
    for key, expected in settings["architecture"].items():
        if options.get(key) != expected:
            raise ValueError("CG-DETR checkpoint architecture differs: " + key)
    if (
        options.get("v_feat_dim") != 2818
        or options.get("t_feat_dim") != 512
        or options.get("a_feat_dir") is not None
        or options.get("span_loss_type") != "l1"
        or options.get("max_v_l") != 75
        or options.get("clip_length") != 2
        or options.get("no_norm_vfeat")
        or options.get("no_norm_tfeat")
    ):
        raise ValueError("The full SlowFast+CLIP QVHighlights checkpoint is required")
    args = SimpleNamespace(**options)
    transformer = build_transformer(args)
    position, text_position = build_position_encoding(args)
    model = CGDETR(
        transformer,
        position,
        text_position,
        txt_dim=args.t_feat_dim,
        vid_dim=args.v_feat_dim,
        num_queries=args.num_queries,
        input_dropout=args.input_dropout,
        aux_loss=args.aux_loss,
        contrastive_align_loss=args.contrastive_align_loss,
        contrastive_hdim=args.contrastive_hdim,
        span_loss_type=args.span_loss_type,
        use_txt_pos=args.use_txt_pos,
        n_input_proj=args.n_input_proj,
        args=args,
    )
    state = checkpoint["model"]
    if not isinstance(state, dict) or not all(isinstance(x, torch.Tensor) for x in state.values()):
        raise ValueError("Complete CG-DETR tensor dictionary required")
    model.load_state_dict(state, strict=True)
    clip_state = load_file(str(auxiliary_path(context, "clip")), device="cpu")
    clip = build_clip(clip_state)
    tokenizer = SimpleTokenizer(str(auxiliary_path(context, "clip_bpe")))
    cfg = get_cfg()
    cfg.merge_from_file(str(hero / "slowfast/configs/Kinetics/c2/extract_SLOWFAST_8x8_R50.yaml"))
    slowfast = build_slowfast(cfg)
    counters = slowfast_state(auxiliary_path(context, "slowfast"), slowfast, get_name_convert_func())
    return model.cuda().eval(), clip.cuda().eval(), slowfast.cuda().eval(), tokenizer, args, counters


def final_unit(times, duration, rendered):
    """Only a missing partial last unit can use a replacement frame."""
    total = math.ceil(duration / 2)
    if rendered == total:
        return None
    if not 0 < duration <= 150 or rendered != total - 1 or duration % 2 == 0:
        raise ValueError("Interior or full-unit coverage deficit")
    start = rendered * 2
    candidates = [i for i, t in enumerate(times) if start <= t < duration]
    if not candidates:
        raise ValueError("Tail has no public input")
    return min(candidates, key=lambda i: (abs(times[i] - (start + duration) / 2), i))


def valid_windows(rows, duration):
    """Keep the fixed order. Only clip to physical bounds and remove empty grid cells."""
    kept = []
    empty = []
    clipped = []
    for rank, (a, b, score) in enumerate(rows):
        if not all(math.isfinite(x) for x in (a, b, score)) or not 0 <= score <= 1 or a > b:
            raise ValueError("Malformed CG-DETR output")
        start, end = max(0.0, a), min(duration, b)
        if (a, b) != (start, end):
            clipped.append(rank)
        if end <= start:
            empty.append(rank)
            continue
        kept.append([start, end, score])
    if not kept:
        raise ValueError("No positive-duration candidates")
    return kept, empty, clipped


def append_tail(ctx, output, rendered, filters):
    import subprocess

    frames = ctx.sample["frames"]
    duration = ctx.sample["inputs"]["duration_s"]
    times = [f["timestamp_s"] - frames[0]["timestamp_s"] for f in frames]
    i = final_unit(times, duration, rendered)
    meta = {"seconds": duration, "emitted": rendered, "required": math.ceil(duration / 2), "extra_frame": i}
    if i is not None:
        path = frame_path(ctx.sample_path, frames[i])
        if file_hash(path) != frames[i]["sha256"]:
            raise ValueError("Tail frame hash changed")
        command = [
            str(auxiliary_path(ctx, "ffmpeg")),
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            str(path),
            "-vf",
            filters.split(",", 1)[1],
            "-frames:v",
            "1",
            "-threads",
            "2",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
        rgb = subprocess.run(command, capture_output=True, check=True, timeout=60).stdout
        if len(rgb) != 224 * 224 * 3:
            raise ValueError("Tail RGB frame incomplete")
        with output.open("ab") as stream:
            stream.write(rgb)
        meta["public_timestamp"] = times[i]
    write(ctx.output / "coverage.json", meta)


def render_rgb(context, fps, label):
    """Preserve each public PTS, then run the author's FFmpeg scale/crop/fps."""
    frames = context.sample["frames"]
    duration = context.sample["inputs"]["duration_s"]
    timestamps = [float(row["timestamp_s"]) for row in frames]
    times = [value - timestamps[0] for value in timestamps]
    if (
        not 0 < duration <= 150
        or len(frames) < 2
        or times[-1] >= duration
        or any(b <= a for a, b in zip(times, times[1:]))
        or len({(r["height"], r["width"]) for r in frames}) != 1
    ):
        raise ValueError("Complete, monotonic, constant-geometry QVHighlights RGB/PTS required")
    rows = ["ffconcat version 1.0"]
    for i, row in enumerate(frames):
        path = str(frame_path(context.sample_path, row).absolute())
        if "\n" in path or "\r" in path:
            raise ValueError("Newline in public frame path")
        escaped = "'" + path.replace("'", "'\\''") + "'"
        end = times[i + 1] if i + 1 < len(times) else duration
        rows += ["file " + escaped, "option framerate 1000000", f"duration {end - times[i]:.9f}"]
    rows += ["file " + escaped, "option framerate 1000000"]
    concat = context.output / (label + ".ffconcat")
    concat.write_text("\n".join(rows) + "\n")
    height, width = frames[0]["height"], frames[0]["width"]
    h, w = (int(height * 224 / width), 224) if height >= width else (224, int(width * 224 / height))
    output = context.output / (label + ".rgb")
    filters = f"fps={fps},scale={w}:{h},crop=224:224:{(w - 224) // 2}:{(h - 224) // 2}"
    executable = auxiliary_path(context, "ffmpeg")
    with (context.output / (label + "-ffmpeg.log")).open("wb") as log:
        subprocess.run(
            [
                str(executable),
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-n",
                "-protocol_whitelist",
                "file,pipe",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat),
                "-t",
                str(duration),
                "-vf",
                filters,
                "-threads",
                "2",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                str(output),
            ],
            stdout=log,
            stderr=log,
            check=True,
            timeout=600,
        )
    size = output.stat().st_size
    if not size or size % (224 * 224 * 3):
        raise ValueError("Incomplete canonical RGB feature input")
    if label == "clip-input":
        append_tail(context, output, size // (224 * 224 * 3), filters)
    return output, output.stat().st_size // (224 * 224 * 3)


def slowfast_indices(frame_count, original_fps, clips):
    """Author 30 Hz, two-second blocks; pad seconds, then duplicate last second."""
    import numpy as np

    if min(frame_count, original_fps, clips) <= 0:
        raise ValueError("Positive complete video geometry required")
    timeline = list(range(frame_count))
    timeline += [timeline[-1]] * ((-len(timeline)) % 30)
    if (len(timeline) // 30) % 2:
        timeline += timeline[-30:]
    if len(timeline) // 60 != clips:
        raise ValueError("SlowFast temporal coverage differs from the complete video")
    selected = np.linspace(0, 32 * 2 * original_fps / 30 - 1, 32).clip(0, 59).astype(np.int64)
    return np.asarray(timeline).reshape(clips, 60)[:, selected]


def run(sample, weights, output):
    import numpy as np
    import torch

    ctx = Context(__file__, sample, weights, output, task="V09", source_directory="cg-detr")
    started = time.monotonic()
    model, clip, slowfast, tokenizer, args, counters = build_models(ctx, weights)
    phase_calls = {"slowfast": 0, "clip_image": 0, "clip_text": 0, "localizer": 0}

    def forward(name, function, *values, **kwargs):
        phase_calls[name] += 1
        ctx.before_forward()
        with torch.inference_mode():
            value = function(*values, **kwargs)
        torch.cuda.synchronize()
        ctx.after_forward()
        return value

    torch.cuda.reset_peak_memory_stats()
    sf_path, sf_frames = render_rgb(ctx, 30, "slowfast-input")
    clip_path, clip_frames = render_rgb(ctx, 0.5, "clip-input")
    count = math.ceil(ctx.sample["inputs"]["duration_s"] / 2)
    if clip_frames != count or count > args.max_v_l:
        raise ValueError("Both full-video feature branches must cover every two-second unit")
    frames = ctx.sample["frames"]
    original_fps = math.floor((len(frames) - 1) / (frames[-1]["timestamp_s"] - frames[0]["timestamp_s"]) + 1e-6)
    indices = slowfast_indices(sf_frames, original_fps, count)
    sf_rgb = np.memmap(sf_path, dtype=np.uint8, mode="r", shape=(sf_frames, 224, 224, 3))
    features = []
    for row in indices:
        fast = torch.from_numpy(np.asarray(sf_rgb[row]).copy()).cuda().permute(3, 0, 1, 2)[None].float() / 255
        fast = (fast - 0.45) / (0.225 + 1e-8)
        slow_indices = torch.linspace(0, 31, 8, device="cuda").long()
        features.append(forward("slowfast", slowfast, [fast.index_select(2, slow_indices), fast]).half().float().cpu())
    sf_features = torch.cat(features)
    clip_rgb = np.memmap(clip_path, dtype=np.uint8, mode="r", shape=(count, 224, 224, 3))
    image_features = []
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device="cuda")[None, :, None, None]
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device="cuda")[None, :, None, None]
    for start in range(0, count, 60):
        images = (
            torch.from_numpy(np.asarray(clip_rgb[start : start + 60]).copy()).cuda().permute(0, 3, 1, 2).float() / 255
        )
        image_features.append(forward("clip_image", clip.encode_image, (images - mean) / (std + 1e-8)).float().cpu())
    image_features = torch.cat(image_features)
    if sf_features.shape != (count, 2304) or image_features.shape != (count, 512):
        raise ValueError("Complete expert feature dimensions differ")
    encoded = [
        tokenizer.encoder["<|startoftext|>"],
        *tokenizer.encode(ctx.sample["inputs"]["query"]),
        tokenizer.encoder["<|endoftext|>"],
    ]
    if len(encoded) > 77:
        raise ValueError("Query exceeds the published CLIP tokenizer envelope")
    tokens = torch.zeros(1, 77, dtype=torch.long, device="cuda")
    tokens[0, : len(encoded)] = torch.tensor(encoded, device="cuda")
    text = forward("clip_text", clip.encode_text, tokens)["last_hidden_state"][
        :, : min(len(encoded), args.max_q_l)
    ].float()
    norm = lambda value: value / (value.norm(dim=-1, keepdim=True) + 1e-5)
    positions = torch.arange(count).float() / count
    tef = torch.stack([positions, positions + 1 / count], dim=1)
    video = torch.cat([norm(sf_features), norm(image_features), tef], dim=1).cuda()[None]
    predictions = forward(
        "localizer",
        model,
        src_vid=video,
        src_vid_mask=torch.ones(1, count, device="cuda"),
        src_txt=norm(text),
        src_txt_mask=torch.ones(text.shape[:2], device="cuda"),
        vid=None,
        qid=None,
    )
    from cg_detr.span_utils import span_cxw_to_xx
    from cg_detr.postprocessing_cg_detr import PostProcessorDETR

    duration = ctx.sample["inputs"]["duration_s"]
    spans = (span_cxw_to_xx(predictions["pred_spans"][0]).cpu() * duration).clamp(0, duration)
    scores = predictions["pred_logits"][0].softmax(-1)[:, 0].cpu()
    rows = sorted(torch.cat([spans, scores[:, None]], dim=1).tolist(), key=lambda row: row[2], reverse=True)
    write(ctx.output / "raw-windows.json", {"windows": rows})
    rows = [[float(f"{value:.4f}") for value in row] for row in rows]
    post = PostProcessorDETR(
        clip_length=2,
        min_ts_val=0,
        max_ts_val=150,
        min_w_l=2,
        max_w_l=150,
        move_window_method="left",
        process_func_names=("clip_ts", "round_multiple"),
    )
    rows = post([{"pred_relevant_windows": rows}])[0]["pred_relevant_windows"]
    write(ctx.output / "grid-windows.json", {"windows": rows})
    rows, empty, clipped = valid_windows(rows, duration)
    write(
        ctx.output / "filter.json", {"dropped_zero_length": empty, "boundary_clipped": clipped, "retained": len(rows)}
    )
    write(
        ctx.output / "prediction.json",
        {"moments": [{"start_s": a, "end_s": b, "score": score} for a, b, score in rows]},
    )
    return ctx.finish(
        time.monotonic() - started,
        {
            "model": "CG-DETR-QVHighlights-SlowFast-CLIP",
            "complete_rgb_frames": len(frames),
            "feature_units": count,
            "clip_length_s": 2,
            "precomputed_features": False,
            "audio": False,
            "text_tokens": len(encoded),
            "localizer_text_tokens": min(len(encoded), args.max_q_l),
            "caffe2_zero_training_counters": counters,
            "canonical_public_rgb_pts": True,
        },
        phase_forwards=phase_calls,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run(args.sample, args.weights, args.output)
