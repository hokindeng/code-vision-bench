"""Prediction format validation only; no labels, metric functions or data bundle."""
from __future__ import annotations

import hashlib
import io

import numpy as np

from .contracts import ContractError, read_bytes

SUPPORTED_TASKS = {'referring_seg', 'depth', 'camera_pose', 'optical_flow', 'point_tracking',
                   'object_tracking', 'object_count', 'temporal_event'}


def validate_array(value, task, shape):
    x = np.asarray(value)
    if x.shape != tuple(shape) or not x.size or x.dtype.kind not in 'bufi':
        raise ContractError('Numeric output shape or dtype mismatch')
    if not np.isfinite(x).all():
        raise ContractError('Nonfinite numeric output')
    if task == 'referring_seg':
        if x.ndim != 3 or not np.isin(x, [0, 1]).all():
            raise ContractError('Masks must be T,H,W binary arrays')
    elif task == 'depth':
        if x.ndim != 3 or x.dtype.kind != 'f' or (x <= 0).any():
            raise ContractError('Depth must be finite positive T,H,W floating point')
    elif task == 'optical_flow':
        if x.ndim != 4 or x.shape[-1] != 2 or x.dtype.kind != 'f':
            raise ContractError('Optical flow must be floating point pairs,H,W,2')
    elif task == 'point_tracking':
        if (x.ndim != 3 or x.shape[-1] != 3 or x.dtype.kind != 'f'
                or not np.isin(x[..., 2], [0, 1]).all()):
            raise ContractError('Point tracks must be floating point T,N,(x,y,binary-visible)')
    elif task == 'object_tracking':
        if (x.ndim != 3 or x.shape[-1] != 5 or x.dtype.kind != 'f'
                or not np.isin(x[..., 4], [0, 1]).all()
                or (x[..., :4] < 0).any() or (x[..., :4] > 256).any()
                or (x[..., 2:4] < x[..., :2]).any()
                or ((x[..., 4] == 1) & (x[..., 2:4] <= x[..., :2]).any(-1)).any()):
            raise ContractError('Object boxes require ordered 256-pixel bounds and binary visibility')
    elif task == 'object_count':
        if (x.ndim != 2 or x.shape[1] < 1 or x.dtype.kind != 'f'
                or (x < 0).any() or (x != np.floor(x)).any()):
            raise ContractError('Counts must be nonnegative floating point integers T,regions')
    elif task == 'temporal_event':
        if x.ndim != 2 or x.dtype.kind != 'f' or not np.isin(x, [0, 1]).all():
            raise ContractError('Temporal events must be binary floating point T,N')
    elif task == 'camera_pose':
        if x.ndim != 3 or x.shape[1:] != (4, 4) or len(x) < 2:
            raise ContractError('Camera-to-world poses must be T,4,4 with T>=2')
        r = x[:, :3, :3]
        if not (np.allclose(x[:, 3], [0, 0, 0, 1], atol=1e-5, rtol=0)
                and np.allclose(r @ r.transpose(0, 2, 1), np.eye(3), atol=1e-4, rtol=0)
                and np.allclose(np.linalg.det(r), 1, atol=1e-4, rtol=0)):
            raise ContractError('Invalid homogeneous pose or rotation')
    else:
        raise ContractError('Unknown numeric task')
    return x


def load_array(root, relative, contract, expected_sha256=None):
    """Validate the bounded NPY header BEFORE allocation; disallow pickle and tails."""
    data = read_bytes(root, relative, max_bytes=contract['max_bytes'])
    checksum = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and checksum != expected_sha256:
        raise ContractError('Numeric artifact checksum mismatch')
    stream = io.BytesIO(data)
    try:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream, max_header_size=4096)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream, max_header_size=4096)
        else:
            raise ContractError('Only NPY v1/v2 accepted')
    except (ValueError, EOFError) as exc:
        raise ContractError('Malformed numeric artifact header') from exc
    if list(shape) != contract['shape'] or fortran or dtype.str not in contract['dtype'] or dtype.hasobject:
        raise ContractError('NPY shape, layout or dtype violates output contract')
    count = int(np.prod(shape, dtype=np.int64))
    if len(data)-stream.tell() != count*dtype.itemsize:
        raise ContractError('Truncated or trailing numeric artifact bytes')
    array = np.frombuffer(data, dtype=dtype, count=count, offset=stream.tell()).reshape(shape)
    return validate_array(array, contract['task'], shape), checksum
