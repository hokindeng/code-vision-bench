"""Ref-DAVIS single-expression binary masks over every frame.

Uses the author's 36-frame inference windows and query selection. It does not
read palettes, object annotations or expressions for other comparison members.
An explicit reviewed architecture/settings file and local RoBERTa are required.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

from expert_adapter import Context, file_hash, tensor_checkpoint, write


def windows(count):
    if type(count) is not int or count < 1:
        raise ValueError("Complete positive video timeline required")
    return [list(range(start, min(count, start + 36))) for start in range(0, count, 36)]


def load_state(model, state):
    import torch

    ignored = sorted(k for k in state if k.endswith(("total_ops", "total_params")))
    position = "text_encoder.embeddings.position_ids"
    if position in state and position not in model.state_dict():
        current = dict(model.named_buffers()).get(position)
        if (
            current is None
            or current.dtype != state[position].dtype
            or not torch.equal(current.cpu(), state[position].cpu())
        ):
            raise ValueError("Nonpersistent RoBERTa position IDs differ from the checkpoint")
        ignored.append(position)
    model.load_state_dict({k: v for k, v in state.items() if k not in ignored}, strict=True)
    return ignored


def build_model(ctx, weights):
    import torch

    settings = json.loads((ctx.root / "adapter-settings.json").read_text())
    if (
        settings.get("schema") != "avb.referformer-settings.v1"
        or settings.get("backbone") != "video_swin_b_p4w7"
        or settings.get("chunk_frames") != 36
        or settings.get("threshold") != 0.5
        or settings.get("with_box_refine") is not True
        or settings.get("binary") is not True
        or settings.get("freeze_text_encoder") is not True
    ):
        raise ValueError("Reviewed fixed ReferFormer architecture and binary-output settings required")
    auxiliary = json.loads((ctx.root / "auxiliary-lock.json").read_text())
    for name, expected in auxiliary["files"].items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != "roberta-base":
            raise ValueError("Only the pinned local RoBERTa artifact is permitted")
        if file_hash(ctx.root / relative) != expected:
            raise ValueError("Local text encoder or tokenizer changed")
    if not (ctx.root / "roberta-base/config.json").is_file():
        raise ValueError("Local RoBERTa must be prepared before offline inference")
    os.chdir(ctx.root)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    sys.path.insert(0, str(ctx.source))
    import opts
    from models import build_model

    arguments = opts.get_args_parser().parse_args([])
    arguments.dataset_file, arguments.device = "davis", "cuda"
    arguments.masks, arguments.batch_size, arguments.backbone_pretrained = True, 1, None
    arguments.backbone = settings["backbone"]
    arguments.with_box_refine, arguments.binary = settings["with_box_refine"], settings["binary"]
    arguments.freeze_text_encoder = settings["freeze_text_encoder"]
    checkpoint = tensor_checkpoint(weights)
    metadata = vars(checkpoint["args"])
    for key, expected in settings["architecture"].items():
        if metadata.get(key) != expected or not hasattr(arguments, key):
            raise ValueError("ReferFormer checkpoint architecture differs: " + key)
        setattr(arguments, key, expected)
    model, _, _ = build_model(arguments)
    state = checkpoint["model"]
    if not isinstance(state, dict) or not state or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError("Complete ReferFormer tensor dictionary required")
    # Author profiling buffers are not trainable model weights. No other key
    # may be discarded and no randomly initialized missing key is tolerated.
    ignored = load_state(model, state)
    model.cuda().eval()
    return model, settings, ignored


def run(sample, weights, output):
    import numpy as np
    import torch
    import torch.nn.functional as functional
    import torchvision.transforms as transforms
    from PIL import Image

    ctx = Context(__file__, sample, weights, output, task="V01", source_directory="referformer")
    model, settings, ignored = build_model(ctx, weights)
    transform = transforms.Compose(
        [
            transforms.Resize(360),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    rows = []
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    for indices in windows(len(ctx.sample["frames"])):
        images = [transform(Image.fromarray(ctx.rgb(i))) for i in indices]
        if len({tuple(image.shape) for image in images}) != 1:
            raise ValueError("Author clip batching requires constant frame geometry")
        tensor = torch.stack(images).cuda()
        target = {"size": torch.as_tensor(list(tensor.shape[-2:]), device="cuda")}
        ctx.before_forward()
        with torch.inference_mode():
            outputs = model([tensor], [ctx.sample["inputs"]["expression"]], [target])
        torch.cuda.synchronize()
        ctx.after_forward()
        logits, masks = outputs["pred_logits"][0], outputs["pred_masks"][0]
        selected = logits.sigmoid().mean(0).max(-1).values.argmax()
        selected_masks = masks[:, selected]
        for offset, index in enumerate(indices):
            frame = ctx.sample["frames"][index]
            expanded = functional.interpolate(
                selected_masks[offset : offset + 1, None],
                size=(frame["height"], frame["width"]),
                mode="bilinear",
                align_corners=False,
            )
            mask = (expanded.sigmoid()[0, 0] > 0.5).cpu().numpy().astype(np.uint8)
            name = f"mask-{index:06d}.npy"
            np.save(ctx.output / name, mask, allow_pickle=False)
            rows.append({"frame": index, "path": name})
    write(ctx.output / "prediction.json", {"masks": rows})
    return ctx.finish(
        time.monotonic() - started,
        {
            **settings,
            "resize_short_edge": 360,
            "query_selection": "author-mean-temporal-class-score-per-clip",
            "output_protocol": "single-expression-binary-mask",
            "checkpoint_load": "weights_only-strict",
            "verified_nonlearned_buffers": ignored,
            "all_frames": True,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run(args.sample, args.weights, args.output)
