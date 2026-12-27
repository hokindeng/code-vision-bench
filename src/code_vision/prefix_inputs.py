"""Explicit bounded video-prefix inputs. No labels, scorer, provider or dispatch."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import re

from PIL import Image

from .contracts import ContractError, digest, inside, read_bytes


VERSION = 'video-prefix-inputs-v1'
LIMIT = 96_000_000
TASKS = {'referring_seg', 'depth', 'camera_pose'}
FIELDS = {'id', 'task', 'sequence', 'scene_family', 'instruction', 'metadata',
          'frames', 'output', 'input_digest'}
META_FIELDS = {'frame_count', 'initial_view_positions', 'parent_development_input_digest',
               'prepared_height', 'prepared_width', 'preprocessing', 'purpose',
               'source_frame_ids', 'source_sequence', 'task', 'time_unit'}


def checksum(value):
    if not isinstance(value, str) or not re.fullmatch('[a-f0-9]{64}', value):
        raise ContractError('Explicit SHA256 identity required')
    return value


def preview_positions(n):
    count = min(8, n)
    return [round(i * (n - 1) / (count - 1)) for i in range(count)]


def numeric_contract(task, n):
    if (task not in TASKS or type(n) is not int
            or not 2 <= n <= (81 if task == 'referring_seg' else 50)):
        raise ContractError('Explicit video-prefix frame bounds required')
    start = 0 if task == 'referring_seg' else 1
    return dict(task=task, shape=[n, 4, 4] if task == 'camera_pose' else [n, 480, 832],
                frame_ids=list(range(start, start + n)), format='npy', max_bytes=LIMIT,
                dtype=['|u1', '|b1'] if task == 'referring_seg' else
                      ['<f4'] if task == 'depth' else ['<f4', '<f8'])


def validate_episode(e):
    if not isinstance(e, dict) or set(e) != FIELDS:
        raise ContractError('Only public episode fields permitted')
    for field in ['id', 'sequence', 'scene_family']:
        if not isinstance(e[field], str) or not re.fullmatch('[A-Za-z0-9_-]{1,128}', e[field]):
            raise ContractError('Bounded public identity required')
    if (not isinstance(e['instruction'], str) or not e['instruction'].strip()
            or len(e['instruction'].encode()) > 4096 or '\x00' in e['instruction']):
        raise ContractError('Bounded original task instruction required')
    if not isinstance(e['frames'], list):
        raise ContractError('Explicit ordered frames required')
    n = len(e['frames'])
    expected = numeric_contract(e['task'], n)
    if e['output'] != expected:
        raise ContractError('Video-prefix numeric contract differs')
    views = preview_positions(n)
    for i, f in enumerate(e['frames']):
        if (not isinstance(f, dict) or set(f) != {'position', 'frame_id', 'initial_view', 'path', 'sha256', 'bytes'}
                or type(f['position']) is not int or f['position'] != i
                or type(f['frame_id']) is not int or f['frame_id'] != expected['frame_ids'][i]
                or type(f['initial_view']) is not bool or f['initial_view'] != (i in views)):
            raise ContractError('Frame order or initial observations differ')
        _asset(f, 'inputs/' + e['id'] + f'/frames/{i:03d}.png')
    if not isinstance(e['metadata'], dict) or set(e['metadata']) != {'path', 'bytes', 'sha256'}:
        raise ContractError('Explicit input-only metadata required')
    _asset(e['metadata'], 'inputs/' + e['id'] + '/metadata.json')
    if checksum(e['input_digest']) != digest({k: v for k, v in e.items() if k != 'input_digest'}):
        raise ContractError('Episode input digest mismatch')
    return n


def _asset(record, expected_path):
    if (record['path'] != expected_path or type(record['bytes']) is not int
            or not 0 < record['bytes'] <= 2_000_000):
        raise ContractError('Asset crosses episode boundary or capacity')
    checksum(record['sha256'])


def manifest(root, expected_sha256, expected_spec_sha256):
    """Expected identities come from the controller's frozen plan, never the agent."""
    root = Path(root).resolve(strict=True)
    data = read_bytes(root, 'inputs.json', 8_000_000)
    if hashlib.sha256(data).hexdigest() != checksum(expected_sha256):
        raise ContractError('Frozen public manifest identity mismatch')
    value = json.loads(data)
    if (not isinstance(value, dict) or set(value) != {'schema_version', 'spec_sha256', 'episodes'}
            or type(value['schema_version']) is not int or value['schema_version'] != 1
            or value['spec_sha256'] != checksum(expected_spec_sha256)
            or not isinstance(value['episodes'], list) or not 1 <= len(value['episodes']) <= 128):
        raise ContractError('Explicit finite video-prefix manifest required')
    for e in value['episodes']:
        validate_episode(e)
    if len({e['id'] for e in value['episodes']}) != len(value['episodes']):
        raise ContractError('Duplicate episode identity')
    for sequence in {e['sequence'] for e in value['episodes']}:
        if len({e['scene_family'] for e in value['episodes'] if e['sequence'] == sequence}) != 1:
            raise ContractError('One video cannot have multiple scene families')
    return root, value


def runtime_episodes(root, expected_sha256, expected_spec_sha256):
    """Validate actual RGB and allowlisted metadata; never open an evaluator tree."""
    root, public = manifest(root, expected_sha256, expected_spec_sha256)
    result = []
    total_bytes = 0
    for e in public['episodes']:
        assets = []
        for f in e['frames'] + [e['metadata']]:
            data = read_bytes(root, f['path'], 2_000_000)
            if len(data) != f['bytes'] or hashlib.sha256(data).hexdigest() != f['sha256']:
                raise ContractError('Public asset bytes changed')
            total_bytes += len(data)
            if 'frame_id' in f:
                with Image.open(io.BytesIO(data)) as image:
                    if image.mode != 'RGB' or image.size != (832, 480):
                        raise ContractError('Video-prefix RGB layout differs')
                    image.verify()
                name, role = f"frames/{f['position']:03d}.png", 'rgb' if f['initial_view'] else 'video_frame'
            else:
                meta = json.loads(data)
                if (not isinstance(meta, dict) or set(meta) != META_FIELDS
                        or meta['frame_count'] != len(e['frames'])
                        or meta['initial_view_positions'] != preview_positions(len(e['frames']))
                        or meta['source_frame_ids'] != e['output']['frame_ids']
                        or meta['source_sequence'] != e['sequence'] or meta['task'] != e['task']
                        or meta['prepared_width'] != 832 or meta['prepared_height'] != 480
                        or meta['time_unit'] != 'source_frame_index'):
                    raise ContractError('Input metadata does not match the public contract')
                if meta['parent_development_input_digest'] is not None:
                    checksum(meta['parent_development_input_digest'])
                for field in ['preprocessing', 'purpose']:
                    if not isinstance(meta[field], str) or len(meta[field].encode()) > 2048:
                        raise ContractError('Bounded preprocessing metadata required')
                name, role = 'metadata.json', 'metadata'
            assets.append(dict(name=name, role=role, source=str(inside(root, f['path'])), sha256=f['sha256']))
        result.append(dict(id=e['id'], task=e['task'], assets=assets, seed=0,
            instruction=e['instruction'] + ' Read metadata.json for the ordered frame contract. '
                'Submit a JSON descriptor containing path to your NPY file, sha256, frame_ids and input_digest; '
                'do not submit a visualization as the numeric answer.',
            output=dict(required=['path', 'sha256', 'frame_ids', 'input_digest'],
                        numeric=e['output'], input_digest=e['input_digest'])))
    return dict(version=VERSION, spec_sha256=expected_spec_sha256, input_manifest_sha256=expected_sha256,
                episodes=result, verified_input_bytes=total_bytes, execution_enabled=False,
                required_code_file_limit_bytes=LIMIT, new_model_calls=0,
                note='Input adapter only; expert, verifier and paid run configuration are separate.')
