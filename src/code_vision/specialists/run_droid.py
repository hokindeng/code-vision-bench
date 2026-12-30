"""Synchronous RGB-only DROID-SLAM, full input and complete filled trajectory.

No visualizer, depth, GT poses, stride, calibration fitting or scale alignment is
used. Camera-to-world conversion follows the author's terminate() convention.
"""

from __future__ import annotations

import argparse
import sys
import time
from types import SimpleNamespace

from expert_adapter import Context, tensor_state, write


def image_geometry(height, width):
    import math

    scale = math.sqrt(384 * 512 / (height * width))
    h, w = int(height * scale), int(width * scale)
    return h, w, h - h % 8, w - w % 8


def pose_rows(trajectory, frames):
    import numpy as np
    from scipy.spatial.transform import Rotation

    trajectory = np.asarray(trajectory)
    if (
        trajectory.shape != (len(frames), 7)
        or not np.isfinite(trajectory).all()
        or not np.allclose(np.linalg.norm(trajectory[:, 3:], axis=1), 1, atol=1e-3, rtol=0)
    ):
        raise ValueError("DROID must return one valid pose for every original frame")
    rotations = Rotation.from_quat(trajectory[:, 3:]).as_matrix()
    rows = []
    for i, frame in enumerate(frames):
        matrix = np.eye(4)
        matrix[:3, :3], matrix[:3, 3] = rotations[i], trajectory[i, :3]
        rows.append({"frame": i, "timestamp_s": frame["timestamp_s"], "matrix": matrix.tolist()})
    return rows


def build_network(ctx, weights):
    sys.path.insert(0, str(ctx.source / "droid_slam"))
    sys.path.insert(0, str(ctx.source))
    # Import the full tracking path as well, so load acceptance includes its
    # required compiled extensions without constructing a trajectory or forward.
    from droid import Droid
    from droid_net import DroidNet

    model = DroidNet()
    state = tensor_state(weights, None, strip_data_parallel=True)
    # These four slices are exactly the author's load_weights adapter.
    for key in ("update.weight.2.weight", "update.weight.2.bias", "update.delta.2.weight", "update.delta.2.bias"):
        state[key] = state[key][:2]
    model.load_state_dict(state, strict=True)
    return model.cuda().eval(), Droid


def run(sample, weights, output):
    import cv2
    import numpy as np
    import torch

    ctx = Context(__file__, sample, weights, output, task="V07", source_directory="droid")
    network, Droid = build_network(ctx, weights)
    phase_calls = {"feature": 0, "context": 0, "update": 0}

    class SafeDroid(Droid):
        def load_weights(self, path):
            self.net = network
            for label, module in [("feature", self.net.fnet), ("context", self.net.cnet), ("update", self.net.update)]:

                def before(*_, name=label):
                    phase_calls[name] += 1
                    ctx.before_forward()

                module.register_forward_pre_hook(before)
                module.register_forward_hook(lambda *_: ctx.after_forward())

    first = ctx.sample["frames"][0]
    _, _, h, w = image_geometry(first["height"], first["width"])
    args = SimpleNamespace(
        weights=weights,
        image_size=[h, w],
        buffer=max(512, len(ctx.sample["frames"])),
        stereo=False,
        disable_vis=True,
        beta=0.3,
        filter_thresh=2.4,
        warmup=8,
        keyframe_thresh=4.0,
        frontend_thresh=16.0,
        frontend_window=25,
        frontend_radius=2,
        frontend_nms=1,
        backend_thresh=22.0,
        backend_radius=2,
        backend_nms=3,
        upsample=False,
        frontend_device="cuda",
        backend_device="cuda",
    )
    calibration = np.asarray(ctx.sample["inputs"]["intrinsics"], dtype=np.float32)

    def stream():
        for index, row in enumerate(ctx.sample["frames"]):
            height, width, crop_h, crop_w = image_geometry(row["height"], row["width"])
            if (crop_h, crop_w) != (h, w):
                raise ValueError("DROID requires constant resized geometry over the complete sequence")
            # Author cv2.imread uses BGR; the public protocol stores RGB.
            image = cv2.resize(ctx.rgb(index)[:, :, ::-1], (width, height))[:crop_h, :crop_w]
            intrinsics = np.asarray([calibration[0, 0], calibration[1, 1], calibration[0, 2], calibration[1, 2]])
            intrinsics[0::2] *= width / row["width"]
            intrinsics[1::2] *= height / row["height"]
            yield index, torch.from_numpy(image.copy()).permute(2, 0, 1)[None], torch.from_numpy(intrinsics)

    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    model = SafeDroid(args)
    for index, image, intrinsics in stream():
        model.track(index, image, intrinsics=intrinsics)
    trajectory = model.terminate(stream())
    torch.cuda.synchronize()
    rows = pose_rows(trajectory, ctx.sample["frames"])
    write(ctx.output / "prediction.json", {"convention": "camera_to_world", "poses": rows})
    return ctx.finish(
        time.monotonic() - started,
        {
            "model": "DROID-SLAM",
            "input": "RGB-only",
            "stride": 1,
            "all_frames": True,
            "buffer": args.buffer,
            "author_resize_area": 384 * 512,
            "distortion": "not supplied",
            "trajectory_fill": "all-protocol-frame-indices",
            "checkpoint_load": "weights_only-strict",
            "forward_count_unit": "feature/context/update network invocations",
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
