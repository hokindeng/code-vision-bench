"""Export complete, hash-pinned RepCount video blobs with private annotations."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 2**20), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    fd, temporary = tempfile.mkstemp(prefix='.inventory-', dir=path.parent)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(canonical(value) + b'\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def matching_annotations(rows, standard_rows):
    standard = {r['name']: r for r in standard_rows}
    actual = {r['source_name']: r for r in rows}
    if (len(standard) != len(standard_rows) or len(actual) != len(rows) or set(standard) != set(actual)):
        raise ValueError('Mirror and standard annotation members differ or repeat')
    for name, row in actual.items():
        if not re.fullmatch(r'[A-Za-z0-9_-]+\.mp4', name) or int(standard[name]['count']) != row['count']:
            raise ValueError('Unsafe filename or changed standard count')
        bounds = [int(float(standard[name][key])) for key in sorted(
            (k for k in standard[name] if re.fullmatch(r'L[0-9]+', k)), key=lambda k: int(k[1:]))
            if standard[name][key].strip()]
        if bounds != json.loads(row['cycle_bounds_json']):
            raise ValueError('Mirror changed an original cycle boundary')


def export(plan, output):
    import lance
    if plan.get('schema') != 'avb.repcount-lance-export.v1' or lance.__version__ != '0.37.0':
        raise ValueError('Fixed Lance export plan/environment required')
    output = Path(output).absolute()
    if any(p.is_symlink() for p in [output, *output.parents]):
        raise ValueError('Export must remain in its project directory')
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    identity = {'plan_sha256': hashlib.sha256(canonical(plan)).hexdigest(), 'script_sha256': sha(__file__)}
    state_path = output / 'export-state.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else {'identity': identity, 'files': {}}
    if state['identity'] != identity:
        raise ValueError('Frozen export changed')
    total = 0
    for name, expected in plan['source_files'].items():
        path = Path(plan['source_root']) / name
        if path.is_symlink() or sha(path) != expected:
            raise ValueError('Original pinned Lance source changed')
    for split, record in plan['splits'].items():
        annotation = Path(record['annotation_csv'])
        if sha(annotation) != record['annotation_sha256']:
            raise ValueError('Reviewed annotation source changed')
        standard = list(csv.DictReader(annotation.open()))
        dataset = lance.dataset(str(Path(plan['source_root']) / record['dataset']))
        rows = dataset.to_table(columns=['source_name', 'split', 'count', 'cycle_bounds_json', 'video_size_bytes']).to_pylist()
        matching_annotations(rows, standard)
        if len(rows) != record['rows'] or any(r['split'] != split for r in rows):
            raise ValueError('Complete official split inventory required')
        total += sum(r['video_size_bytes'] for r in rows)
        if total > plan['maximum_output_bytes']:
            raise ValueError('Complete raw-video inventory exceeds the output allowance')
        destination = output / 'videos' / split
        destination.mkdir(parents=True, exist_ok=True)
        for index, row in enumerate(rows):
            if time.time() >= plan['deadline_epoch']:
                raise TimeoutError('Finite export window elapsed; all existing bytes retained')
            name = 'videos/' + split + '/' + row['source_name']
            path = output / name
            old = state['files'].get(name)
            if old:
                if path.stat().st_size != old['bytes'] or sha(path) != old['sha256']:
                    raise ValueError('Previously exported video changed')
                continue
            if shutil.disk_usage(output).free < plan['reserve_free_bytes'] + row['video_size_bytes']:
                raise ValueError('Disk reserve reached before exporting a complete video')
            blob = dataset.take_blobs('video_blob', indices=[index])[0]
            if blob.size() != row['video_size_bytes']:
                raise ValueError('Original blob length differs from the reviewed metadata')
            existing = path.open('rb') if path.exists() else None
            fd, temporary = tempfile.mkstemp(prefix='.video-', dir=destination)
            count, h = 0, hashlib.sha256()
            try:
                with os.fdopen(fd, 'wb') as stream:
                    while True:
                        block = blob.read(2**20)
                        if not block:
                            break
                        count += len(block); h.update(block)
                        if count > row['video_size_bytes']:
                            raise ValueError('Blob expanded beyond the reviewed size')
                        if existing:
                            if existing.read(len(block)) != block:
                                raise ValueError('Unrecorded prior video differs from the pinned blob')
                        else:
                            stream.write(block)
                    if count != row['video_size_bytes'] or (existing and existing.read(1)):
                        raise ValueError('Incomplete original video blob')
                    stream.flush(); os.fsync(stream.fileno())
                if not existing:
                    os.link(temporary, path)
                state['files'][name] = {'bytes': count, 'sha256': h.hexdigest(), 'source_row': index, 'split': split}
                save(state_path, state)
            finally:
                blob.close()
                if existing:
                    existing.close()
                os.unlink(temporary)
        annotations = output / 'private' / (split + '.csv')
        annotations.parent.mkdir(exist_ok=True, mode=0o700)
        if annotations.exists():
            if sha(annotations) != record['annotation_sha256']:
                raise ValueError('Exported private annotation changed')
        else:
            annotations.write_bytes(annotation.read_bytes())
    receipt = {'schema': 'avb.repcount-export-seal.v1', 'identity': identity, 'videos': len(state['files']),
               'bytes': sum(r['bytes'] for r in state['files'].values()),
               'source_revision': plan['source_revision'], 'inventory_sha256': hashlib.sha256(canonical(state['files'])).hexdigest(),
               'full_blobs': True, 'frames_decoded': 0, 'new_model_requests': 0, 'new_gpu_forwards': 0}
    save(output / 'export-seal.json', receipt)
    return receipt


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(export(json.loads(a.plan.read_text()), a.output)))
