"""Trusted expert boundary: fixed full-video tools, no credentials or GT in actions."""
from __future__ import annotations

import hashlib
import math
import re

from .contracts import ContractError, canonical, digest, relative_name

VERSION = 'frozen-video-tools-v1'
PREFIX_VERSION = 'frozen-video-prefix-tools-v1'
VIDEO_VERSION = 'frozen-video-mask-models-v1'
WAN_VERSION = 'frozen-wan-mask-models-v1'
TRACKING_VERSION = 'frozen-sam3-box-tracking-v1'
POINT_VERSION = 'frozen-cotracker-point-tracking-v1'
OMNI_TRACKING_VERSION = 'frozen-omni-box-tracking-v1'
WAN_TRACKING_VERSION = 'frozen-wan-box-tracking-v1'
VIDEO_TRACKING_VERSIONS = {OMNI_TRACKING_VERSION, WAN_TRACKING_VERSION}
TRACKING_VERSIONS = {TRACKING_VERSION, *VIDEO_TRACKING_VERSIONS}
VIDEO_VERSIONS = {VIDEO_VERSION, WAN_VERSION}
TOOLS = {'da3': {'depth', 'camera_pose'}, 'sam3': {'referring_seg'}}
VIDEO_TOOLS = {'omni': {'referring_seg'}}
WAN_TOOLS = {'wan': {'referring_seg'}}


def tools_for(version):
    if version == POINT_VERSION:return {'cotracker': {'point_tracking'}}
    if version == OMNI_TRACKING_VERSION:return {'omni': {'object_tracking'}}
    if version == WAN_TRACKING_VERSION:return {'wan': {'object_tracking'}}
    if version == TRACKING_VERSION:return {'sam3': {'object_tracking'}}
    if version == VIDEO_VERSION:return VIDEO_TOOLS
    if version == WAN_VERSION:return WAN_TOOLS
    if version in {VERSION,PREFIX_VERSION}:return TOOLS
    raise ContractError('Unknown tool registry version')


def validate_registry(value):
    if (not isinstance(value, dict) or set(value) != {
            'version', 'input_manifest_sha256', 'spec_sha256', 'bridge_sha256', 'tools'}
            or value['version'] not in {VERSION, PREFIX_VERSION, POINT_VERSION, *TRACKING_VERSIONS, *VIDEO_VERSIONS} or not isinstance(value['tools'], dict)
            or set(value['tools']) != set(tools_for(value['version']))):
        raise ContractError('Explicit frozen video-tool registry required')
    hashes = [value[k] for k in ['input_manifest_sha256', 'spec_sha256', 'bridge_sha256']]
    for spec in value['tools'].values():
        if not isinstance(spec, dict) or set(spec) != {'worker_sha256', 'model_sha256', 'settings_sha256'}:
            raise ContractError('Frozen expert identity required')
        hashes.extend(spec.values())
    if any(not isinstance(v, str) or not re.fullmatch('[a-f0-9]{64}', v) for v in hashes):
        raise ContractError('Registry identities must be SHA256')
    canonical(value)
    return value


def validate_action(action):
    if (not isinstance(action, dict) or set(action) - {'type', 'path', 'tool', 'prompt'}
            or action.get('type') != 'vision' or action.get('tool') not in {**TOOLS, **VIDEO_TOOLS, **WAN_TOOLS, 'cotracker': {'point_tracking'}}):
        raise ContractError('Unknown vision action or argument')
    relative_name(action.get('path'))
    if not action['path'].endswith('.json'):
        raise ContractError('Vision output path must be a JSON descriptor')
    if 'prompt' in action and (action['tool'] not in {'sam3', 'omni', 'wan'} or not isinstance(action['prompt'], str)
            or not action['prompt'].strip() or len(action['prompt'].encode()) > 512
            or '\x00' in action['prompt']):
        raise ContractError('Only registered text-conditioned tools accept bounded prompts')


def validate_context(context, action, *, version=VERSION):
    validate_action(action)
    permitted = tools_for(version)
    if action['tool'] not in permitted or context['task'] not in permitted[action['tool']]:
        raise ContractError('Expert does not implement this task')
    output = context['output'].get('numeric', {})
    if version == POINT_VERSION:
        from .point_runtime import validate_runtime_context
        query = validate_runtime_context(context)
        n = len(query['frame_ids'])
        if 'prompt' in action:raise ContractError('CoTracker accepts public queries only')
    elif version in TRACKING_VERSIONS:
        from .tracking_contract import validate_runtime_context
        validate_runtime_context(context)
        n = output['shape'][0]
        if (n != 25 or version == TRACKING_VERSION and 'prompt' in action or context['output']['query']['source_width'] != 832
                or context['output']['query']['source_height'] != 480):
            raise ContractError('Tracking tool requires 25 source frames and the supplied box only')
        if version in VIDEO_TRACKING_VERSIONS:
            from .video_tracking import target
            target(action.get('prompt',''))
    elif version in {PREFIX_VERSION, *VIDEO_VERSIONS}:
        from .prefix_inputs import numeric_contract
        shape = output.get('shape', [])
        n = shape[0] if shape else None
        if output != numeric_contract(context['task'], n):
            raise ContractError('Explicit prefix tool output contract required')
        if version in VIDEO_VERSIONS and n != 25:
            raise ContractError('Video model v1 is limited to the explicit 25-frame mask interface')
    elif version == VERSION:
        n = 17
        if (output.get('task') != context['task'] or output.get('shape') != (
            [17, 4, 4] if context['task'] == 'camera_pose' else [17, 480, 832])
            or output.get('frame_ids') != list(range(17) if context['task'] == 'referring_seg' else range(1, 18))):
            raise ContractError('Registered tools require the frozen full 17-frame contract')
    else:
        raise ContractError('Unknown registered tool input version')
    frames = sorted(a['name'] for a in context['assets'] if a['role'] in {'rgb', 'video_frame'})
    if frames != [f'frames/{i:03d}.png' for i in range(n)]:
        raise ContractError('Registered tools require exactly the staged full RGB video')
    return n


def validate_result(result, context, action, operation_id, registry):
    """Accept only allowlisted receipt fields; payload shape is checked separately."""
    n = validate_context(context, action, version=registry['version'])
    if not isinstance(result, dict) or set(result) != {'receipt', 'prediction'}:
        raise ContractError('Expert receipt and prediction required')
    r = result['receipt']
    fields = {'ok', 'tool', 'operation_id', 'episode_id', 'input_digest', 'tool_identity',
              'frames', 'input_pixels', 'model_calls_attempted', 'model_calls_completed',
              'forward_seconds', 'prediction_sha256', 'worker_receipt_sha256', 'error'}
    if registry['version'] in VIDEO_VERSIONS:
        fields.add('diagnostics')
    if not isinstance(r, dict) or set(r) != fields:
        raise ContractError('Unexpected expert receipt fields')
    if registry['version'] in VIDEO_VERSIONS:
        from .video_model_contract import validate_diagnostics
        validate_diagnostics(r['diagnostics'], n, r['ok'])
    if (type(r['ok']) is not bool or r['tool'] != action['tool'] or r['operation_id'] != operation_id
            or r['episode_id'] != context['id'] or r['input_digest'] != context['output']['input_digest']
            or r['tool_identity'] != digest(registry['tools'][action['tool']])
            or r['frames'] != n or r['input_pixels'] != input_pixels(context, registry['version'])):
        raise ContractError('Expert result belongs to different inputs or tool')
    if (type(r['model_calls_attempted']) is not int or type(r['model_calls_completed']) is not int
            or not 0 <= r['model_calls_completed'] <= r['model_calls_attempted'] <= 1
            or r['ok'] and r['model_calls_completed'] != 1):
        raise ContractError('Expert call allowance or accounting invalid')
    seconds = r['forward_seconds']
    if seconds is not None and (type(seconds) not in {int, float} or not math.isfinite(seconds) or seconds < 0):
        raise ContractError('Invalid expert timing')
    if not isinstance(r['worker_receipt_sha256'], str) or not re.fullmatch('[a-f0-9]{64}', r['worker_receipt_sha256']):
        raise ContractError('Worker receipt identity required')
    if r['error'] is not None and (not isinstance(r['error'], str) or not re.fullmatch('[a-zA-Z0-9_]{1,100}', r['error'])):
        raise ContractError('Unbounded expert error rejected')
    payload = result['prediction']
    if r['ok']:
        if not isinstance(payload, bytes) or len(payload) > context['output']['numeric']['max_bytes']:
            raise ContractError('Missing or oversized numeric expert output')
        if hashlib.sha256(payload).hexdigest() != r['prediction_sha256']:
            raise ContractError('Expert numeric hash mismatch')
    elif payload is not None or r['prediction_sha256'] is not None:
        raise ContractError('Failed expert cannot submit a prediction')
    canonical(r)
    return r


def input_pixels(context, version):
    if version == POINT_VERSION:
        q = context['output']['point_query']
        return len(q['frame_ids']) * q['source_height'] * q['source_width']
    return context['output']['numeric']['shape'][0] * 480 * 832
