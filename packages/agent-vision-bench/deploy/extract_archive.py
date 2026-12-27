"""Bounded extraction of a hash-pinned public archive into project raw data.

No extractall(), links, special files, implicit selections, or overwrite of
changed artifacts. This prepares sources only; it does not expose GT to agents.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tarfile
import tempfile
import time
import zipfile


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def save(path, value):
    data = canonical(value) + b'\n'
    partial = path.with_suffix(path.suffix + '.writing')
    with partial.open('wb') as stream:
        stream.write(data); stream.flush(); os.fsync(stream.fileno())
    os.replace(partial, path)


def relative(name):
    p = PurePosixPath(name)
    if p.is_absolute() or '\\' in name or any(part in {'', '.', '..'} for part in name.split('/')):
        raise ValueError('Archive member must be a strict relative path')
    return p


def extract(plan, output):
    if plan.get('schema') != 'avb.archive-extract.v1' or plan.get('format') not in {'zip', 'tar'}:
        raise ValueError('Explicit archive extraction plan required')
    for key in ('maximum_files', 'maximum_output_bytes', 'reserve_free_bytes'):
        if type(plan.get(key)) is not int or plan[key] <= 0:
            raise ValueError('Explicit positive archive capacity required')
    if not isinstance(plan.get('prefixes'), list) or not plan['prefixes']:
        raise ValueError('Freeze explicit archive prefixes, including empty prefix for the complete archive')
    for prefix in plan['prefixes']:
        if prefix:
            relative(prefix.rstrip('/'))
            if not prefix.endswith('/'):
                raise ValueError('Selected prefixes must name complete directories')
    archive_path = Path(plan['archive'])
    if archive_path.is_symlink() or sha(archive_path) != plan['archive_sha256']:
        raise ValueError('Original archive changed')
    output = Path(output).absolute()
    if output.is_symlink() or any(p.is_symlink() for p in output.parents):
        raise ValueError('Private extraction root must not follow symlinks')
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    identity = {'plan_sha256': hashlib.sha256(canonical(plan)).hexdigest(), 'script_sha256': sha(__file__)}
    with (output / 'extraction.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = output / 'extraction-state.json'
        state = json.loads(state_path.read_text()) if state_path.exists() else {'identity': identity, 'files': {}}
        if state['identity'] != identity:
            raise ValueError('Frozen extraction identity changed')
        archive = zipfile.ZipFile(archive_path) if plan['format'] == 'zip' else tarfile.open(archive_path, 'r:*')
        with archive:
            raw = archive.infolist() if plan['format'] == 'zip' else archive.getmembers()
            members, seen = [], set()
            for entry in raw:
                name = entry.filename if plan['format'] == 'zip' else entry.name
                if not any(name.startswith(prefix) for prefix in plan['prefixes']):
                    continue
                if (entry.is_dir() if plan['format'] == 'zip' else entry.isdir()):
                    relative(name.rstrip('/')); continue
                relative(name)
                regular = (stat.S_IFMT(entry.external_attr >> 16) in {0, stat.S_IFREG}) if plan['format'] == 'zip' else entry.isfile()
                if not regular or name in seen or name.split('/')[0] in {'extraction.lock', 'extraction-state.json', 'extraction-seal.json'}:
                    raise ValueError('Archive contains a link, special file, reserved name or duplicate')
                size = entry.file_size if plan['format'] == 'zip' else entry.size
                if size < 0:
                    raise ValueError('Invalid archive member size')
                seen.add(name); members.append((name, size, entry))
            total = sum(size for _, size, _ in members)
            if not members or len(members) > plan['maximum_files'] or total > plan['maximum_output_bytes']:
                raise ValueError('Archive exceeds the frozen member/byte allowance')
            if set(state['files']) - seen:
                raise ValueError('Previously extracted members no longer match the archive')
            needed = sum(size for name, size, _ in members if not (output / name).exists())
            if shutil.disk_usage(output).free < needed + plan['reserve_free_bytes']:
                raise ValueError('Insufficient disk reserve for complete extraction')
            for index, (name, size, entry) in enumerate(members):
                if time.time() >= plan['deadline_epoch']:
                    save(state_path, state)
                    raise TimeoutError('Finite extraction window elapsed; original members retained')
                path = output / name
                if path.is_symlink() or any(p.is_symlink() for p in path.parents):
                    raise ValueError('Extracted path was replaced by a symlink')
                if name in state['files']:
                    if not path.is_file() or path.stat().st_size != size or sha(path) != state['files'][name]['sha256']:
                        raise ValueError('Previously extracted source changed')
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                opener = archive.open(entry) if plan['format'] == 'zip' else archive.extractfile(entry)
                h, count = hashlib.sha256(), 0
                # Existing, unrecorded files are compared against the complete
                # authenticated archive stream after an interrupted receipt.
                existing = path.open('rb') if path.exists() else None
                temporary = None
                target = None
                if not existing:
                    fd, temporary = tempfile.mkstemp(prefix='.extract-', dir=path.parent)
                    target = os.fdopen(fd, 'wb')
                try:
                    with opener as source:
                        for block in iter(lambda: source.read(1024 * 1024), b''):
                            if time.time() >= plan['deadline_epoch'] or shutil.disk_usage(output).free < plan['reserve_free_bytes'] + len(block):
                                raise TimeoutError('Extraction time/disk reserve reached')
                            count += len(block); h.update(block)
                            if count > size:
                                raise ValueError('Archive member expanded beyond its declared size')
                            if existing:
                                if existing.read(len(block)) != block:
                                    raise ValueError('Unrecorded extraction differs from the pinned source')
                            else:
                                target.write(block)
                    if count != size or (existing and existing.read(1)):
                        raise ValueError('Incomplete or changed archive member')
                    if target:
                        target.flush(); os.fsync(target.fileno())
                        os.link(temporary, path)
                        os.unlink(temporary)
                finally:
                    if existing: existing.close()
                    if target: target.close()
                state['files'][name] = {'bytes': size, 'sha256': h.hexdigest()}
                if index % 100 == 0:
                    save(state_path, state)
            save(state_path, state)
            result = {'schema': 'avb.archive-extract-seal.v1', 'identity': identity,
                'files': len(members), 'bytes': total, 'inventory_sha256': hashlib.sha256(canonical(state['files'])).hexdigest(),
                'new_model_requests': 0, 'new_gpu_forwards': 0}
            save(output / 'extraction-seal.json', result)
            return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(extract(json.loads(args.plan.read_text()), args.output)))
