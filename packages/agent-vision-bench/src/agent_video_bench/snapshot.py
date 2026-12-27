"""Portable, content-addressed snapshots of explicitly sealed evidence.

Callers must nominate stable evidence roots, including a SQLite backup rather
than a live ledger. Packing and verification never invoke models or transport,
and verification alone does not claim a second physical device exists.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tarfile
import time

from .common import (ARTIFACT_JSON_MAX_BYTES, Invalid, canonical, digest, file_hash, inside, integer,
                     load_artifact_json, load_json, relative_path, tree_manifest, write_json)


class CheckedReader:
    def __init__(self, stream, expected, deadline):
        self.stream, self.expected, self.deadline = stream, expected, deadline
        self.sha, self.count = hashlib.sha256(), 0

    def read(self, size):
        if time.time() >= self.deadline:
            raise TimeoutError('Evidence snapshot window elapsed')
        value = self.stream.read(size)
        self.count += len(value); self.sha.update(value)
        return value

    def finish(self):
        if (self.count != self.expected['bytes'] or self.stream.read(1)
                or self.sha.hexdigest() != self.expected['sha256']):
            raise Invalid('Evidence changed while packing its original snapshot')


def pack(root, entries, output, *, identity, maximum_bytes, reserve_bytes, deadline):
    root, output = Path(root).absolute(), Path(output).absolute()
    for path in (root, output):
        if any(p.is_symlink() for p in [path, *path.parents]):
            raise Invalid('Snapshot roots cannot follow symlinks')
    if (not root.is_dir() or output.exists() or root == output or output in root.parents
            or root in output.parents):
        raise Invalid('Snapshot output must be new and separate from its source root')
    integer(maximum_bytes, 'snapshot byte allowance', 1)
    integer(reserve_bytes, 'snapshot disk reserve')
    if not isinstance(identity, str) or len(identity) != 64 or any(c not in '0123456789abcdef' for c in identity):
        raise Invalid('A frozen evidence identity is required')
    if not entries or len(entries) != len(set(entries)):
        raise Invalid('Distinct explicit evidence paths are required')
    files = {}
    for name in entries:
        path = root / relative_path(name)
        if any(p.is_symlink() for p in [path, *path.parents]) or not path.exists():
            raise Invalid('Missing or symlinked snapshot entry')
        if not path.is_dir():
            inside(root, name)
        rows = tree_manifest(path) if path.is_dir() else {path.name: {'bytes': path.stat().st_size, 'sha256': file_hash(path)}}
        for relative, row in rows.items():
            key = (Path(name) / relative).as_posix() if path.is_dir() else name
            if key in files:
                raise Invalid('Overlapping snapshot entries')
            # A live WAL cannot be reconstructed by arbitrary file copying.
            if key.endswith(('-wal', '-shm')):
                raise Invalid('Nominate a closed SQLite backup, never a live WAL')
            if key.endswith('.sqlite3'):
                database = inside(root, key)
                # Accounting recovery preserves prior closed ledgers inside
                # the campaign backup. Its enclosing inventory binds those
                # nested snapshots just as it binds the current state.sqlite3.
                parents = [p for p in database.parents if p == root or root in p.parents]
                receipt_path = next((p / 'backup-manifest.json' for p in parents
                                     if (p / 'backup-manifest.json').is_file()), None)
                relative = database.relative_to(receipt_path.parent).as_posix() if receipt_path else None
                if (receipt_path is None or receipt_path.is_symlink()
                        or load_artifact_json(receipt_path)['files'].get(relative) != row):
                    raise Invalid('SQLite snapshots require the matching campaign backup manifest')
                with sqlite3.connect(database.as_uri() + '?mode=ro&immutable=1', uri=True) as connection:
                    if connection.execute('pragma integrity_check').fetchall() != [('ok',)]:
                        raise Invalid('Original SQLite snapshot failed its integrity check')
            files[key] = row
    if not files or sum(r['bytes'] for r in files.values()) > maximum_bytes:
        raise Invalid('Complete snapshot exceeds its explicit byte allowance')
    objects = {}
    for name, row in files.items():
        old = objects.setdefault(row['sha256'], (name, row))
        if old[1]['bytes'] != row['bytes']:
            raise Invalid('Content identity has conflicting sizes')
    needed = sum(r['bytes'] for _, r in objects.values())
    if shutil.disk_usage(output.parent).free < reserve_bytes + needed:
        raise Invalid('Insufficient reserve for a complete evidence snapshot')
    output.mkdir(mode=0o700)
    manifest = {'schema': 'avb.evidence-snapshot.v1', 'source_identity_sha256': identity,
                'files': files, 'unique_objects': len(objects)}
    raw = (canonical(manifest) + '\n').encode()
    if len(raw) > ARTIFACT_JSON_MAX_BYTES:
        raise Invalid('Snapshot manifest exceeds its bounded reader')
    write_json(output / 'intent.json', {'identity': identity, 'manifest_sha256': hashlib.sha256(raw).hexdigest(),
               'deadline_epoch': deadline, 'maximum_bytes': maximum_bytes}, immutable=True)
    archive = output / 'evidence.tar.gz'
    with tarfile.open(archive, 'x:gz', compresslevel=1) as tar:
        info = tarfile.TarInfo('manifest.json'); info.size = len(raw); info.mode = 0o600
        tar.addfile(info, io.BytesIO(raw))
        for sha, (name, row) in sorted(objects.items()):
            if shutil.disk_usage(output).free < reserve_bytes:
                raise Invalid('Evidence snapshot reached its disk reserve')
            with inside(root, name).open('rb') as stream:
                reader = CheckedReader(stream, row, deadline)
                info = tarfile.TarInfo('objects/' + sha); info.size = row['bytes']; info.mode = 0o600
                tar.addfile(info, reader); reader.finish()
    receipt = {'schema': 'avb.evidence-snapshot-receipt.v1',
               'source_identity_sha256': identity, 'manifest_sha256': hashlib.sha256(raw).hexdigest(),
               'archive_sha256': file_hash(archive), 'archive_bytes': archive.stat().st_size,
               'files': len(files), 'logical_bytes': sum(r['bytes'] for r in files.values()),
               'unique_objects': len(objects), 'unique_bytes': needed,
               'second_device_verified': False, 'model_requests': 0, 'gpu_forwards': 0}
    write_json(output / 'receipt.json', receipt, immutable=True)
    return receipt


def verify(archive, receipt):
    archive = Path(archive)
    if (archive.is_symlink() or archive.stat().st_size != receipt['archive_bytes']
            or file_hash(archive) != receipt['archive_sha256']):
        raise Invalid('Transferred evidence archive identity differs')
    with tarfile.open(archive, 'r|gz') as tar:
        first = tar.next()
        if not first or first.name != 'manifest.json' or not first.isfile() or first.size > ARTIFACT_JSON_MAX_BYTES:
            raise Invalid('Snapshot must begin with its bounded regular manifest')
        raw = tar.extractfile(first).read()
        if hashlib.sha256(raw).hexdigest() != receipt['manifest_sha256']:
            raise Invalid('Snapshot manifest differs from its original receipt')
        manifest = json.loads(raw)
        if (manifest.get('schema') != 'avb.evidence-snapshot.v1'
                or manifest['source_identity_sha256'] != receipt['source_identity_sha256']):
            raise Invalid('Snapshot source identity differs')
        files, expected = manifest['files'], {}
        for name, row in files.items():
            relative_path(name)
            integer(row['bytes'], 'evidence file bytes')
            sha = row['sha256']
            if not isinstance(sha, str) or len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha):
                raise Invalid('Invalid evidence object identity')
            if expected.setdefault(sha, row['bytes']) != row['bytes']:
                raise Invalid('Evidence object size differs')
        seen = set()
        # tar's iterator yields the cached first member once; skip that exact
        # object, but never accept a second manifest entry with the same name.
        for member in tar:
            if member is first:
                continue
            sha = member.name.removeprefix('objects/')
            if (not member.isfile() or member.name != 'objects/' + sha or sha not in expected
                    or sha in seen or member.size != expected[sha]):
                raise Invalid('Unexpected, duplicated or unsafe evidence object')
            h = hashlib.sha256(); size = 0
            with tar.extractfile(member) as stream:
                for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                    h.update(chunk); size += len(chunk)
            if size != expected[sha] or h.hexdigest() != sha:
                raise Invalid('Evidence object content differs')
            seen.add(sha)
    if (seen != set(expected) or len(files) != receipt['files']
            or len(seen) != receipt['unique_objects']
            or len(seen) != manifest['unique_objects']
            or sum(r['bytes'] for r in files.values()) != receipt['logical_bytes']
            or sum(expected.values()) != receipt['unique_bytes']):
        raise Invalid('Snapshot omitted part of its complete file inventory')
    return {'schema': 'avb.evidence-verification.v1', 'archive_sha256': receipt['archive_sha256'],
            'manifest_sha256': receipt['manifest_sha256'], 'verified_files': len(files),
            'verified_objects': len(seen), 'verified_logical_bytes': receipt['logical_bytes'],
            'model_requests': 0, 'gpu_forwards': 0}


def restore(archive, receipt, output, *, reserve_bytes=0):
    verified = verify(archive, receipt)
    output = Path(output).absolute()
    if output.exists() or any(p.is_symlink() for p in [output, *output.parents]):
        raise Invalid('Restore requires a new directory without symlinks')
    integer(reserve_bytes, 'restore disk reserve')
    if shutil.disk_usage(output.parent).free < receipt['logical_bytes'] + reserve_bytes:
        raise Invalid('Insufficient disk for the complete restored evidence')
    output.mkdir(mode=0o700)
    with tarfile.open(archive, 'r|gz') as tar:
        first = tar.next(); manifest = json.loads(tar.extractfile(first).read())
        destinations = {}
        for name, row in manifest['files'].items():
            destinations.setdefault(row['sha256'], []).append(name)
        for member in tar:
            if member is first:
                continue
            sha = member.name.removeprefix('objects/')
            names = destinations[sha]
            path = inside(output, names[0], must_exist=False); path.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, path.open('xb') as target:
                shutil.copyfileobj(source, target, length=4 * 1024 * 1024)
            path.chmod(0o600)
            if file_hash(path) != sha:
                raise Invalid('Restored original object differs')
            for name in names[1:]:
                target = inside(output, name, must_exist=False); target.parent.mkdir(parents=True, exist_ok=True)
                with path.open('rb') as source, target.open('xb') as destination:
                    shutil.copyfileobj(source, destination, length=4 * 1024 * 1024)
                target.chmod(0o600)
                if file_hash(target) != sha:
                    raise Invalid('Restored duplicate object differs')
    if tree_manifest(output) != manifest['files']:
        raise Invalid('Restored file inventory differs')
    return {**verified, 'restored_files': len(manifest['files']), 'hardlinks_created': 0}


def receive(receipt, output, read_chunk, *, reserve_bytes, deadline, chunk_bytes=4 * 1024**2,
            operating_window=None):
    """Resume a private byte transfer; only full verification makes it usable.

    ``read_chunk(offset, count)`` is a deployment-owned read-only transport.
    No inference or source mutation occurs here. The caller separately proves
    that the transport really crossed devices; a local mock cannot do so.
    """
    output = Path(output).absolute()
    if any(p.is_symlink() for p in [output, *output.parents]):
        raise Invalid('Evidence receiver cannot follow symlinks')
    integer(reserve_bytes, 'receiver disk reserve')
    integer(chunk_bytes, 'receiver chunk size', 1, 16 * 1024**2)
    integer(receipt.get('archive_bytes'), 'complete archive bytes', 1)
    if type(deadline) not in (int, float) or not 0 < deadline < float('inf'):
        raise Invalid('An original finite transfer deadline is required')
    intent = {'schema': 'avb.evidence-transfer.v1', 'receipt': receipt, 'chunk_bytes': chunk_bytes,
              'reserve_bytes': reserve_bytes, 'deadline_epoch': deadline}
    effective_deadline = deadline
    if operating_window is not None:
        required = {'schema', 'approved_by', 'authorization_reference', 'transfer_intent_sha256',
                    'original_deadline_epoch', 'deadline_epoch', 'allocation_deadline_epoch'}
        if (set(operating_window) != required
                or operating_window['schema'] != 'avb.evidence-operating-window.v1'
                or operating_window['approved_by'] != 'operator'
                or not operating_window['authorization_reference']
                or operating_window['transfer_intent_sha256'] != digest(intent)
                or operating_window['original_deadline_epoch'] != deadline):
            raise Invalid('Read-only transfer extension requires its exact original identity and operating authority')
        effective_deadline = operating_window['deadline_epoch']
        allocation_deadline = operating_window['allocation_deadline_epoch']
        if (type(effective_deadline) not in (int, float)
                or type(allocation_deadline) not in (int, float)
                or not deadline < effective_deadline <= allocation_deadline < float('inf')):
            raise Invalid('Read-only transfer must stay inside its finite allocation window')
        if (not (output / 'transfer-intent.json').is_file()
                or load_json(output / 'transfer-intent.json') != intent):
            raise Invalid('Retain the original transfer intention before extending its operating window')
    if not time.time() < effective_deadline:
        raise Invalid('A future finite transfer deadline is required')
    output.mkdir(mode=0o700, exist_ok=True)
    # A changed receipt/deadline cannot silently reuse an earlier partial file.
    write_json(output / 'transfer-intent.json', intent, immutable=True)
    if operating_window is not None:
        write_json(output / 'operating-window.json', operating_window, immutable=True)
    archive, partial = output / 'evidence.tar.gz', output / 'evidence.tar.gz.partial'
    if archive.exists():
        verified = verify(archive, receipt)
        write_json(output / 'verification.json', verified, immutable=True)
        return verified
    state_path = output / 'transfer-state.json'
    state = load_json(state_path) if state_path.exists() else {'chunks': [], 'bytes': 0}
    if partial.is_symlink() or state_path.is_symlink():
        raise Invalid('Unsafe transfer checkpoint')
    if not partial.exists():
        if state['bytes'] or state['chunks']:
            raise Invalid('Acknowledged transfer bytes are missing')
        with partial.open('xb'):
            pass
        partial.chmod(0o600)
    cursor = 0
    with partial.open('rb') as stream:
        for row in state['chunks']:
            if row['offset'] != cursor or not 0 < row['bytes'] <= chunk_bytes:
                raise Invalid('Transfer chunk sequence changed')
            raw = stream.read(row['bytes'])
            if len(raw) != row['bytes'] or hashlib.sha256(raw).hexdigest() != row['sha256']:
                raise Invalid('Previously acknowledged transfer bytes changed')
            cursor += len(raw)
    if cursor != state['bytes'] or cursor > receipt['archive_bytes']:
        raise Invalid('Transfer checkpoint differs from its complete bound')
    trailing = partial.stat().st_size - cursor
    if trailing < 0 or trailing > chunk_bytes:
        raise Invalid('Unacknowledged transfer tail exceeds one bounded chunk')
    if trailing:
        # Preserve the original interrupted tail before completing that same
        # immutable read. No paid operation is retried by this recovery.
        with partial.open('rb') as source:
            source.seek(cursor); raw = source.read()
        name = f'interrupted-tail-{cursor}-{hashlib.sha256(raw).hexdigest()}.bin'
        target = output / name
        if target.exists():
            if target.read_bytes() != raw:
                raise Invalid('Interrupted transfer evidence changed')
        else:
            with target.open('xb') as stream:
                stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        with partial.open('r+b') as stream:
            stream.truncate(cursor); stream.flush(); os.fsync(stream.fileno())
    if shutil.disk_usage(output).free < reserve_bytes + receipt['archive_bytes'] - cursor:
        raise Invalid('Insufficient disk for the complete independent archive')
    with partial.open('ab') as stream:
        while cursor < receipt['archive_bytes']:
            if time.time() >= effective_deadline:
                raise TimeoutError('Finite evidence transfer window elapsed')
            count = min(chunk_bytes, receipt['archive_bytes'] - cursor)
            raw = read_chunk(cursor, count)
            if not isinstance(raw, bytes) or len(raw) != count:
                raise Invalid('Transport returned an incomplete evidence chunk')
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
            state['chunks'].append({'offset': cursor, 'bytes': count,
                                    'sha256': hashlib.sha256(raw).hexdigest()})
            cursor += count; state['bytes'] = cursor
            write_json(state_path, state)
    verified = verify(partial, receipt)
    # No file is exposed under the final archive name before byte verification.
    partial.rename(archive)
    write_json(output / 'verification.json', verified, immutable=True)
    return verified
