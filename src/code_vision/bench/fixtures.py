"""Explicitly synthetic, zero-service engineering inputs and deterministic replies."""

from __future__ import annotations

from pathlib import Path
import time

from PIL import Image, ImageDraw

from .common import Invalid, file_hash, write_json
from .config import DEFAULT_LIMITS
from .tasks import TASKS


PROGRAM = """import json, os
from pathlib import Path
import numpy as np
from PIL import Image
root = Path(os.environ['AVB_INPUT'])
work = Path(os.environ['AVB_WORK'])
s = json.loads((root/'input.json').read_text())
frames = s['frames']; task = s['task_id']; n = s['frame_count']
im = Image.open(root/frames[0]['path'])
im.save(work/'preview.png')
if task == 'V01':
    rows=[]
    for f in frames:
        name='mask%d.npy'%f['index']; np.save(work/name,np.zeros((f['height'],f['width']),dtype=np.uint8))
        rows.append({'frame':f['index'],'path':name})
    p={'masks':rows}
elif task == 'V02':
    p={'box':s['inputs']['initial_box']}
elif task == 'V03':
    p={'detections':[]}
elif task == 'V04':
    q=s['inputs']['queries']; a=np.array([[v['x'],v['y']] for v in q],dtype=np.float32)
    np.save(work/'tracks.npy',np.repeat(a[:,None,:],n,axis=1))
    np.save(work/'occluded.npy',np.zeros((len(q),n),dtype=bool))
    p={'tracks':'tracks.npy','occluded':'occluded.npy','query_ids':[v['id'] for v in q]}
elif task == 'V05':
    rows=[]
    for f in frames[:-1]:
        name='flow%d.npy'%f['index']; np.save(work/name,np.zeros((f['height'],f['width'],2),dtype=np.float32))
        rows.append({'frame':f['index'],'path':name})
    p={'flows':rows}
elif task == 'V06':
    rows=[]
    for f in frames:
        name='depth%d.npy'%f['index']; np.save(work/name,np.ones((f['height'],f['width']),dtype=np.float32))
        rows.append({'frame':f['index'],'path':name})
    p={'unit':'m','depths':rows}
elif task == 'V07':
    p={'convention':'camera_to_world','poses':[{'frame':f['index'],'timestamp_s':f['timestamp_s'],'matrix':np.eye(4).tolist()} for f in frames]}
elif task == 'V08':
    p={'count':2.0}
elif task == 'V09':
    p={'moments':[{'start_s':0.0,'end_s':s['inputs']['duration_s'],'score':1.0}]}
(work/'prediction.json').write_text(json.dumps(p,allow_nan=False))
"""


def make_samples(root, task_ids=None):
    root = Path(root)
    if root.exists():
        raise Invalid("Synthetic input destination must be new")
    paths = []
    for task_id in task_ids or TASKS:
        directory = root / ("synthetic-" + task_id)
        directory.mkdir(parents=True, mode=0o700)
        frames = []
        for i in range(3):
            name = f"frames/{i:05d}.png"
            p = directory / name
            p.parent.mkdir(exist_ok=True)
            im = Image.new("RGB", (32, 24), (16, 32, 48))
            ImageDraw.Draw(im).rectangle((4 + i, 5, 10 + i, 12), fill=(240, 80, 30))
            im.save(p)
            frames.append(
                {"index": i, "path": name, "sha256": file_hash(p), "timestamp_s": i / 5, "width": 32, "height": 24}
            )
        inputs = {
            "V01": {"expression": "the orange rectangle"},
            "V02": {"initial_box": [4, 5, 7, 8]},
            "V03": {},
            "V04": {
                "query_mode": "first",
                "queries": [{"id": "q0", "frame": 0, "x": 5, "y": 6}, {"id": "q1", "frame": 1, "x": 6, "y": 8}],
            },
            "V05": {},
            "V06": {"intrinsics": [[24, 0, 16], [0, 24, 12], [0, 0, 1]]},
            "V07": {"intrinsics": [[24, 0, 16], [0, 24, 12], [0, 0, 1]]},
            "V08": {"instruction": "Count repetitions over the complete video."},
            "V09": {"query": "an orange rectangle moves", "duration_s": 0.6},
        }[task_id]
        manifest = {
            "schema": "avb.sample.v1",
            "id": "synthetic-" + task_id,
            "task_id": task_id,
            "benchmark": "synthetic-contract-check",
            "split": "discovery-dev",
            "source_id": "synthetic-moving-rectangle",
            "source_family": "synthetic-moving-rectangle",
            "synthetic": True,
            "frames": frames,
            "inputs": inputs,
            "provenance": {
                "license": "generated engineering fixture",
                "source_uri": "synthetic://moving-rectangle",
                "exposure": "fully known synthetic data; not benchmark evidence",
            },
        }
        write_json(directory / "sample.json", manifest, immutable=True)
        paths.append(str((directory / "sample.json").resolve()))
    return paths


def demo_config(name="synthetic-demo", arms=None):
    return {
        "schema": "avb.campaign.v1",
        "name": name,
        "mode": "synthetic",
        "execution_enabled": True,
        "limits": {
            **DEFAULT_LIMITS,
            "api_concurrency": 2,
            "cpu_concurrency": 1,
            "requests_per_minute": 10000,
            "tokens_per_minute": 2_000_000_000,
        },
        "arms": arms or ["native", "one_pass"],
        "provider": {"kind": "fixture", "model": "avb-fixture-v1"},
        "pricing": {"input_usd_per_million": 0, "output_usd_per_million": 0},
        "generation": {"reasoning_effort": None, "temperature": None},
        "deadline_epoch": time.time() + 7200,
        "learned_vision_tools_allowed": False,
        "training_enabled": False,
    }
