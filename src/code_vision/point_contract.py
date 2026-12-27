"""Input-only first-query contract and pure numeric CoTracker3 adapter.

This module does not load models, read labels, or certify semantic track identity.
Existing B2 outputs retain their historical contract.
"""
import hashlib
import json

import numpy as np

from .contracts import ContractError

VERSION = 'point-first-query-v1'


def _require(ok, reason):
    if not ok:
        raise ContractError(reason)


def validate_queries(contract):
    _require(isinstance(contract, dict) and set(contract) == {
        'schema', 'frame_ids', 'source_width', 'source_height', 'queries'}, 'Query fields')
    _require(contract['schema'] == VERSION, 'Query schema')
    frames = contract['frame_ids']
    _require(isinstance(frames, list) and len(frames) > 1 and all(
        isinstance(x, str) and 0 < len(x) <= 128 for x in frames)
        and len(set(frames)) == len(frames), 'Frame identities')
    for key in ['source_width', 'source_height']:
        _require(type(contract[key]) is int and 1 < contract[key] <= 16384, 'Source dimensions')
    queries = contract['queries']
    _require(isinstance(queries, list) and 0 < len(queries) <= 4096, 'Query count')
    ids, values = [], []
    for q in queries:
        _require(isinstance(q, dict) and set(q) == {'query_id', 't', 'y', 'x'}, 'Query fields')
        _require(isinstance(q['query_id'], str) and 0 < len(q['query_id']) <= 128, 'Query identity')
        _require(type(q['t']) is int and 0 <= q['t'] < len(frames), 'Query time')
        for key in ['x', 'y']:
            _require(type(q[key]) in (int, float) and np.isfinite(q[key])
                     and 0 <= q[key] < 256, 'Query coordinate')
        ids.append(q['query_id'])
        values.append([q['t'], q['y'], q['x']])
    _require(len(set(ids)) == len(ids), 'Duplicate query identity')
    return np.asarray(values, dtype=np.float32)


def query_digest(contract):
    validate_queries(contract)
    return hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def descriptor(contract):
    return dict(schema=VERSION, query_digest=query_digest(contract),
                frame_ids=list(contract['frame_ids']),
                query_ids=[q['query_id'] for q in contract['queries']])


def validate_prediction(prediction, binding, contract):
    q = validate_queries(contract)
    _require(isinstance(binding, dict) and binding == descriptor(contract), 'Prediction identity binding')
    p = np.asarray(prediction)
    _require(p.dtype == np.float32 and p.shape == (len(contract['frame_ids']), len(q), 3),
             'Expected float32[T,N,3]')
    _require(np.isfinite(p).all(), 'Nonfinite trajectory')
    _require(np.isin(p[..., 2], [0, 1]).all(), 'Nonbinary visibility')
    xy = p[..., :2]
    visible = p[..., 2] == 1
    _require(((xy[visible] >= 0) & (xy[visible] < 256)).all(), 'Visible point out of bounds')
    _require(((xy >= -256) & (xy <= 512)).all(), 'Unbounded invisible coordinates')
    for i, (t, y, x) in enumerate(q):
        t = int(t)
        _require(np.allclose(p[:t+1, i, :2], [x, y], rtol=0, atol=1e-4), 'Query initialization')
        _require((p[:t, i, 2] == 0).all() and p[t, i, 2] == 1, 'Query visibility')
    return p


def cotracker_queries(contract):
    """Return sorted-ID B,N,(t,x,y) queries in original continuous pixels."""
    q = validate_queries(contract)
    order = np.asarray(sorted(range(len(q)), key=lambda i: contract['queries'][i]['query_id']))
    result = q[order][:, [0, 2, 1]].copy()
    result[:, 1] *= contract['source_width'] / 256
    result[:, 2] *= contract['source_height'] / 256
    return result[None], order


def cotracker_prediction(tracks, visibility, contract):
    """Adapt official wrapper output, sorted-ID order; never clip future tracks.

    Official boolean visibility already thresholds at >0.9. Query/pre-query
    normalization is the explicit first-query policy, not a semantic repair.
    """
    q = validate_queries(contract)
    _, order = cotracker_queries(contract)
    xy, vis = np.asarray(tracks), np.asarray(visibility)
    shape = (1, len(contract['frame_ids']), len(q))
    _require(xy.shape == (*shape, 2) and xy.dtype.kind == 'f' and np.isfinite(xy).all(),
             'CoTracker track layout')
    _require(vis.shape == shape and vis.dtype == np.bool_, 'Expected official boolean visibility')
    p = np.empty((*shape[1:], 3), dtype=np.float32)
    p[:, order, :2] = xy[0] * [256 / contract['source_width'], 256 / contract['source_height']]
    p[:, order, 2] = vis[0]
    for i, (t, y, x) in enumerate(q):
        t = int(t)
        p[:t+1, i, :2] = [x, y]
        p[:t, i, 2] = 0
        p[t, i, 2] = 1
    return validate_prediction(p, descriptor(contract), contract)
