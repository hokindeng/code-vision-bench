"""Lossless, independently checked backups of decoded video datasets.

Store original encoded media and every non-frame file. Verification decodes
every frame and compares the exact PNG bytes, including on the second device.
This does not downsample, recompress the media, or replace an input identity.
"""
from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
import platform
import shutil
import time

from .common import (Invalid, digest, file_hash, inside, integer, load_artifact_json,
                     load_json, relative_path, tree_manifest, write_json)


def decoder_identity():
    import cv2
    import numpy
    import PIL
    return {'python': platform.python_version(), 'opencv': cv2.__version__,
            'numpy': numpy.__version__, 'pillow': PIL.__version__,
            'recipe': 'cv2.VideoCapture;BGR2RGB;PIL.Image.save(PNG,defaults)'}


def _root(value):
    path = Path(value).absolute()
    if '..' in path.parts or any(p.is_symlink() for p in [path, *path.parents]):
        raise Invalid('Video backup paths cannot follow symlinks')
    return path


def _copy(source, target, expected):
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open('rb') as incoming, target.open('xb') as outgoing:
        shutil.copyfileobj(incoming, outgoing, 4 * 1024 * 1024)
    if target.stat().st_size != expected['bytes'] or file_hash(target) != expected['sha256']:
        raise Invalid('Original video backup bytes changed during copying')


def pack(dataset, source_root, output, *, deadline, reserve_bytes):
    integer(reserve_bytes, 'video backup disk reserve')
    dataset, source_root, output = map(_root, (dataset, source_root, output))
    if (not dataset.is_dir() or not source_root.is_dir() or output.exists()
            or dataset in output.parents or source_root in output.parents):
        raise Invalid('Video backup requires a sealed dataset and a distinct new output')
    seal = load_json(dataset/'dataset-seal.json')
    lock = load_json(dataset/'preparation-lock.json')
    if (seal['preparation_sha256'] != digest(lock)
            or seal['public_samples_sha256'] != file_hash(dataset/'samples.json')
            or seal['annotation_manifest_sha256'] != file_hash(dataset/'private/annotations.json')):
        raise Invalid('Original sealed video dataset changed')
    recipes = {r['id']: r for r in lock['plan']['samples']}
    samples, frame_files, metadata_files, media = [], {}, {}, {}
    for sample_path in load_json(dataset/'samples.json'):
        if time.time() >= deadline:
            raise TimeoutError('Video backup preparation window elapsed')
        path = _root(sample_path)
        if dataset not in path.parents:
            raise Invalid('Sample must belong to the original sealed dataset')
        relative = path.relative_to(dataset).as_posix()
        sample = load_json(path)
        receipt_path = dataset/'private'/(sample['id']+'.receipt.json')
        receipt = load_json(receipt_path)
        sealed = [r for r in seal['samples'] if r['sample_sha256'] == digest(sample)]
        if (len(sealed) != 1 or sealed[0]['receipt_sha256'] != file_hash(receipt_path)
                or receipt['sample_sha256'] != digest(sample)
                or receipt['preparation_sha256'] != digest(lock)
                or receipt['recipe_sha256'] != digest(recipes[sample['id']])):
            raise Invalid('Original sample receipt or recipe differs')
        rgb = recipes[sample['id']]['rgb']
        if rgb['kind'] != 'video':
            raise Invalid('Only a complete original video may replace its decoded PNG storage')
        source = inside(source_root, rgb['file'])
        identity = file_hash(source)
        if receipt['source_files'].get(rgb['file']) != identity:
            raise Invalid('Original encoded source differs from its conversion receipt')
        name = 'media/'+identity+'.mp4'
        media.setdefault(name, {'source': str(source), 'bytes': source.stat().st_size, 'sha256': identity})
        for index, frame in enumerate(sample['frames']):
            if time.time() >= deadline:
                raise TimeoutError('Video backup preparation window elapsed')
            if (frame['index'] != index or frame['path'] != f'frames/{index:06d}.png'):
                raise Invalid('Reconstruction requires the exact complete PNG frame order')
            key = (path.parent.relative_to(dataset)/frame['path']).as_posix()
            expected = receipt['public_files'][frame['path']]
            original = inside(dataset, key)
            if (expected['sha256'] != frame['sha256'] or original.stat().st_size != expected['bytes']
                    or file_hash(original) != expected['sha256'] or key in frame_files):
                raise Invalid('Original complete frame inventory changed')
            frame_files[key] = expected
        samples.append({'manifest': relative, 'sample_sha256': digest(sample), 'media': name})
    for path in sorted(dataset.rglob('*')):
        if path.is_symlink() or (not path.is_dir() and not path.is_file()):
            raise Invalid('Video dataset contains a link or special file')
        if path.is_file():
            key = path.relative_to(dataset).as_posix()
            if key not in frame_files:
                metadata_files[key] = {'bytes': path.stat().st_size, 'sha256': file_hash(path)}
    needed = sum(r['bytes'] for r in metadata_files.values()) + sum(r['bytes'] for r in media.values())
    if shutil.disk_usage(output.parent).free < needed + reserve_bytes:
        raise Invalid('Insufficient space for the compact complete input copy')
    output.mkdir(mode=0o700)
    for key, row in metadata_files.items():
        if shutil.disk_usage(output).free < reserve_bytes + row['bytes']:
            raise Invalid('Video backup reached its disk reserve')
        _copy(inside(dataset, key), output/'metadata'/key, row)
    for key, row in media.items():
        if time.time() >= deadline:
            raise TimeoutError('Video backup preparation window elapsed')
        if shutil.disk_usage(output).free < reserve_bytes + row['bytes']:
            raise Invalid('Video backup reached its disk reserve')
        _copy(Path(row['source']), output/key, row)
    manifest = {'schema': 'avb.reconstructable-video-inputs.v1',
        'dataset_seal_sha256': digest(seal), 'decoder': decoder_identity(), 'samples': samples,
        'metadata_files': metadata_files, 'frame_files': frame_files,
        'media_files': {k: {f: r[f] for f in ['bytes', 'sha256']} for k, r in media.items()}}
    write_json(output/'manifest.json', manifest, immutable=True)
    receipt = {'schema': 'avb.reconstructable-video-input-receipt.v1',
        'manifest_sha256': file_hash(output/'manifest.json'), 'dataset_seal_sha256': digest(seal),
        'samples': len(samples), 'frames': len(frame_files), 'stored_payload_bytes': needed,
        'original_dataset_bytes': sum(r['bytes'] for r in frame_files.values()) + sum(r['bytes'] for r in metadata_files.values()),
        'second_device_verified': False, 'model_requests': 0, 'gpu_forwards': 0}
    write_json(output/'receipt.json', receipt, immutable=True)
    return receipt


def verify(bundle, receipt, *, deadline, restore_to=None, reserve_bytes=0):
    """Stream every restored PNG; optionally write a separate complete dataset."""
    import cv2
    from PIL import Image
    integer(reserve_bytes, 'video restoration disk reserve')
    bundle = _root(bundle)
    if (receipt.get('schema') != 'avb.reconstructable-video-input-receipt.v1'
            or file_hash(bundle/'manifest.json') != receipt['manifest_sha256']):
        raise Invalid('Compact video archive identity changed')
    manifest = load_artifact_json(bundle/'manifest.json')
    if (manifest.get('schema') != 'avb.reconstructable-video-inputs.v1'
            or manifest['decoder'] != decoder_identity()
            or manifest['dataset_seal_sha256'] != receipt['dataset_seal_sha256']):
        raise Invalid('Original video archive or decoder identity changed')
    actual = tree_manifest(bundle)
    expected = {'metadata/'+k: v for k, v in manifest['metadata_files'].items()}
    expected.update(manifest['media_files'])
    if ({k: v for k, v in actual.items() if k not in {'manifest.json', 'receipt.json'}} != expected
            or load_json(bundle/'receipt.json') != receipt):
        raise Invalid('Video source or retained metadata was changed, added or omitted')
    if digest(load_json(bundle/'metadata/dataset-seal.json')) != manifest['dataset_seal_sha256']:
        raise Invalid('Restorable metadata does not preserve the original seal')
    destination = _root(restore_to) if restore_to is not None else None
    if destination:
        if destination.exists() or bundle in destination.parents or destination in bundle.parents:
            raise Invalid('Restore must use a separate new output')
        if shutil.disk_usage(destination.parent).free < receipt['original_dataset_bytes'] + reserve_bytes:
            raise Invalid('Insufficient space for the complete restored video dataset')
        destination.mkdir(mode=0o700)
        for key, row in manifest['metadata_files'].items():
            _copy(inside(bundle, 'metadata/'+key), destination/key, row)
    seen = set()
    for item in manifest['samples']:
        sample = load_json(inside(bundle, 'metadata/'+relative_path(item['manifest']).as_posix()))
        if digest(sample) != item['sample_sha256'] or item['media'] not in manifest['media_files']:
            raise Invalid('Restored sample identity changed')
        capture = cv2.VideoCapture(str(inside(bundle, item['media'])))
        if not capture.isOpened():
            raise Invalid('Original encoded video cannot be decoded')
        try:
            for index, row in enumerate(sample['frames']):
                if time.time() >= deadline:
                    raise TimeoutError('Video restoration verification window elapsed')
                ok, bgr = capture.read()
                if not ok or row['index'] != index:
                    raise Invalid('Restored video has fewer frames or a changed order')
                with Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)) as image:
                    with io.BytesIO() as buffer:
                        image.save(buffer, format='PNG'); raw = buffer.getvalue()
                    if image.size != (row['width'], row['height']):
                        raise Invalid('Restored frame geometry differs')
                key = (Path(item['manifest']).parent/relative_path(row['path'])).as_posix()
                info = {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
                if key in seen or manifest['frame_files'].get(key) != info or row['sha256'] != info['sha256']:
                    raise Invalid('Restored PNG bytes differ from the frozen input')
                seen.add(key)
                if destination:
                    if shutil.disk_usage(destination).free < reserve_bytes + len(raw):
                        raise Invalid('Restoration reached its disk reserve')
                    target = destination/key; target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open('xb') as stream:stream.write(raw)
            if capture.read()[0]:
                raise Invalid('Restored video has extra frames')
        finally:
            capture.release()
    if (seen != set(manifest['frame_files']) or len(seen) != receipt['frames']
            or len(manifest['samples']) != receipt['samples']):
        raise Invalid('Video reconstruction omitted part of the frozen input')
    if destination and tree_manifest(destination) != {**manifest['metadata_files'], **manifest['frame_files']}:
        raise Invalid('Restored dataset does not preserve every original file')
    return {'schema': 'avb.video-input-reconstruction-verification.v1',
        'manifest_sha256': receipt['manifest_sha256'], 'dataset_seal_sha256': receipt['dataset_seal_sha256'],
        'verified_samples': len(manifest['samples']), 'verified_frames': len(seen),
        'all_original_file_bytes_preserved': True, 'complete_dataset_written': bool(destination),
        'model_requests': 0, 'gpu_forwards': 0}
