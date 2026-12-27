"""Complete result backups that reference already verified input copies.

Every original file remains in the reconstruction manifest. Byte-identical
input objects need not be stored in a second result archive. Dependencies are
explicit, immutable and required for verification/restoration; this is never
a self-contained archive claim or permission to discard original evidence.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import re
import shutil
import tarfile
import time

from .common import (Invalid, digest, file_hash, inside, integer, load_artifact_json,
                     relative_path, tree_manifest, write_json)
from .snapshot import pack as snapshot_pack, verify as snapshot_verify


MANIFEST = '__avb_reconstruction__.json'


def validate_dependencies(document):
    if (set(document) != {'schema', 'sources', 'objects'}
            or document['schema'] != 'avb.verified-input-dependencies.v1'
            or not document['sources'] or not document['objects']):
        raise Invalid('Explicit verified input-copy dependencies are required')
    for source in document['sources'].values():
        if (set(source) != {'source_receipt_sha256', 'second_device_verification_sha256'}
                or any(not isinstance(value, str) or not re.fullmatch('[0-9a-f]{64}', value)
                       for value in source.values())):
            raise Invalid('Bind the original archive and its second-device verification')
    for sha, row in document['objects'].items():
        if (not re.fullmatch('[0-9a-f]{64}', sha) or set(row) != {'bytes', 'source'}
                or row['source'] not in document['sources']):
            raise Invalid('External object identity or original dependency differs')
        integer(row['bytes'], 'external object bytes')
    return document


def _files(root, entries):
    files = {}
    if not entries or len(entries) != len(set(entries)):
        raise Invalid('Distinct stable evidence entries are required')
    for name in entries:
        path = root / relative_path(name)
        if not path.exists() or any(p.is_symlink() for p in [path, *path.parents]):
            raise Invalid('Missing or linked evidence entry')
        rows = tree_manifest(path) if path.is_dir() else {
            path.name: {'bytes': path.stat().st_size, 'sha256': file_hash(inside(root, name))}}
        for relative, row in rows.items():
            key = (Path(name) / relative).as_posix() if path.is_dir() else name
            if key in files or key == MANIFEST or key.endswith(('-wal', '-shm')):
                raise Invalid('Overlapping evidence, reserved names or live database files')
            files[key] = row
    return files


def prepare(root, entries, output, dependencies, *, identity, maximum_bytes, reserve_bytes, deadline):
    """Keep complete bytes/paths, storing known immutable inputs by reference."""
    dependencies = validate_dependencies(dependencies)
    root, output = Path(root).absolute(), Path(output).absolute()
    if (output.exists() or root == output or root in output.parents or output in root.parents
            or any(p.is_symlink() for p in [root, output, *root.parents, *output.parents])):
        raise Invalid('Referenced backup requires distinct original and new output roots')
    integer(maximum_bytes, 'complete logical evidence limit', 1)
    integer(reserve_bytes, 'referenced backup disk reserve')
    files = _files(root, entries)
    logical = sum(row['bytes'] for row in files.values())
    if not files or logical > maximum_bytes:
        raise Invalid('Complete evidence exceeds its declared logical allowance')
    external, internal = {}, {}
    for name, row in files.items():
        dependency = dependencies['objects'].get(row['sha256'])
        if dependency is not None:
            if dependency['bytes'] != row['bytes']:
                raise Invalid('External object size conflicts with original evidence')
            external[name] = dependency['source']
        else:
            internal[name] = row
    internal_bytes = sum(row['bytes'] for row in internal.values())
    # The payload and compressed archive coexist. Do not rely on a favorable
    # compression ratio to cross the remaining disk reserve.
    if shutil.disk_usage(output.parent).free < reserve_bytes + 2 * internal_bytes + 256 * 1024**2:
        raise Invalid('Insufficient space for complete result payload and archive')
    output.mkdir(mode=0o700)
    payload = output / 'payload'
    payload.mkdir(mode=0o700)
    for name, row in internal.items():
        if time.time() >= deadline:
            raise TimeoutError('Original evidence preparation window elapsed')
        source, target = inside(root, name), inside(payload, name, must_exist=False)
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open('rb') as incoming, target.open('xb') as outgoing:
            shutil.copyfileobj(incoming, outgoing, 4 * 1024**2)
        if target.stat().st_size != row['bytes'] or file_hash(target) != row['sha256']:
            raise Invalid('Original result bytes changed during backup')
    reconstruction = {'schema': 'avb.referenced-evidence.v1', 'source_identity_sha256': identity,
        'dependencies_sha256': digest(dependencies), 'files': files, 'external_files': external}
    write_json(payload / MANIFEST, reconstruction, immutable=True)
    archive = snapshot_pack(payload, sorted(p.name for p in payload.iterdir()), output / 'archive',
        identity=identity, maximum_bytes=maximum_bytes + 128_000_000,
        reserve_bytes=reserve_bytes, deadline=deadline)
    result = {'schema': 'avb.referenced-evidence-receipt.v1', 'archive': archive,
        'reconstruction_sha256': file_hash(payload / MANIFEST),
        'dependencies_sha256': digest(dependencies), 'complete_files': len(files),
        'complete_logical_bytes': logical, 'referenced_files': len(external),
        'referenced_logical_bytes': sum(files[name]['bytes'] for name in external),
        'stored_logical_bytes': internal_bytes, 'self_contained': False,
        'new_model_requests': 0, 'new_expert_forwards': 0}
    write_json(output / 'receipt.json', result, immutable=True)
    return result


def verify_payload(payload, receipt, dependencies):
    dependencies = validate_dependencies(dependencies)
    payload = Path(payload).absolute()
    if (receipt.get('schema') != 'avb.referenced-evidence-receipt.v1'
            or receipt['dependencies_sha256'] != digest(dependencies)
            or file_hash(payload / MANIFEST) != receipt['reconstruction_sha256']):
        raise Invalid('Result archive or its required input copies changed')
    reconstruction = load_artifact_json(payload / MANIFEST)
    if (reconstruction['schema'] != 'avb.referenced-evidence.v1'
            or reconstruction['dependencies_sha256'] != digest(dependencies)
            or reconstruction['source_identity_sha256'] != receipt['archive']['source_identity_sha256']):
        raise Invalid('Complete reconstruction identity differs')
    files, external = reconstruction['files'], reconstruction['external_files']
    if set(external) - set(files):
        raise Invalid('External references must belong to the complete original inventory')
    for name, row in files.items():
        relative_path(name)
        integer(row['bytes'], 'original evidence bytes')
        if name in external and dependencies['objects'].get(row['sha256']) != {
                'bytes': row['bytes'], 'source': external[name]}:
            raise Invalid('A required original input object is missing or changed')
    expected = {name: row for name, row in files.items() if name not in external}
    expected[MANIFEST] = {'sha256': receipt['reconstruction_sha256'],
                          'bytes': (payload / MANIFEST).stat().st_size}
    if tree_manifest(payload) != expected:
        raise Invalid('The result payload has changed, missing or extra evidence')
    if (len(files) != receipt['complete_files'] or len(external) != receipt['referenced_files']
            or sum(row['bytes'] for row in files.values()) != receipt['complete_logical_bytes']
            or sum(files[name]['bytes'] for name in external) != receipt['referenced_logical_bytes']
            or sum(row['bytes'] for name, row in files.items() if name not in external) != receipt['stored_logical_bytes']):
        raise Invalid('Complete result reconstruction denominator changed')
    return {'schema': 'avb.referenced-evidence-verification.v1',
        'reconstruction_sha256': receipt['reconstruction_sha256'],
        'dependencies_sha256': digest(dependencies), 'verified_complete_files': len(files),
        'verified_reference_files': len(external), 'all_original_bytes_accounted': True,
        'self_contained': False, 'model_requests': 0, 'gpu_forwards': 0}


def restore_payload(payload, receipt, dependencies, external_root, output, *, reserve_bytes=0):
    """Restore from a verified payload and the actual retained input objects."""
    verified = verify_payload(payload, receipt, dependencies)
    payload, external_root, output = map(lambda p: Path(p).absolute(), (payload, external_root, output))
    if (output.exists() or any(p.is_symlink() for p in [output, *output.parents])
            or payload in output.parents or external_root in output.parents):
        raise Invalid('Complete result restoration requires a separate new output')
    integer(reserve_bytes, 'complete restoration disk reserve')
    if shutil.disk_usage(output.parent).free < receipt['complete_logical_bytes'] + reserve_bytes:
        raise Invalid('Insufficient space for complete restored results')
    reconstruction = load_artifact_json(payload / MANIFEST)
    index = {}
    for name, row in tree_manifest(external_root).items():
        if row['sha256'] in dependencies['objects']:
            index[row['sha256']] = name
    for name in reconstruction['external_files']:
        row = reconstruction['files'][name]
        if row['sha256'] not in index:
            raise Invalid('Restore requires every actual original input object')
    output.mkdir(mode=0o700)
    for name, row in reconstruction['files'].items():
        source = (inside(external_root, index[row['sha256']]) if name in reconstruction['external_files']
                  else inside(payload, name))
        target = inside(output, name, must_exist=False)
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open('rb') as incoming, target.open('xb') as outgoing:
            shutil.copyfileobj(incoming, outgoing, 4 * 1024**2)
        if target.stat().st_size != row['bytes'] or file_hash(target) != row['sha256']:
            raise Invalid('Restored original evidence differs')
    if tree_manifest(output) != reconstruction['files']:
        raise Invalid('Complete restored evidence inventory differs')
    return {**verified, 'restored_complete_files': len(reconstruction['files']), 'hardlinks_created': 0}


def verify_archive(archive, receipt, dependencies):
    """Verify a transferred archive without expanding its full workspace tree."""
    dependencies = validate_dependencies(dependencies)
    if (receipt.get('schema') != 'avb.referenced-evidence-receipt.v1'
            or receipt['dependencies_sha256'] != digest(dependencies)):
        raise Invalid('Transferred result archive has different input dependencies')
    verified = snapshot_verify(archive, receipt['archive'])
    reconstruction = None
    with tarfile.open(archive, 'r|gz') as tar:
        first = tar.next()
        inventory = json.loads(tar.extractfile(first).read())
        row = inventory['files'].get(MANIFEST)
        if (not row or row['sha256'] != receipt['reconstruction_sha256']
                or row['bytes'] > 128_000_000):
            raise Invalid('Archive reconstruction manifest is missing or changed')
        for member in tar:
            if member.name == 'objects/' + row['sha256']:
                raw = tar.extractfile(member).read()
                if hashlib.sha256(raw).hexdigest() != row['sha256']:
                    raise Invalid('Archive reconstruction bytes changed')
                reconstruction = json.loads(raw)
                break
    if (not reconstruction or reconstruction.get('schema') != 'avb.referenced-evidence.v1'
            or reconstruction['dependencies_sha256'] != digest(dependencies)
            or reconstruction['source_identity_sha256'] != receipt['archive']['source_identity_sha256']):
        raise Invalid('Complete reconstruction identity differs')
    files, external = reconstruction['files'], reconstruction['external_files']
    if set(external) - set(files):
        raise Invalid('Referenced input was not in the original result inventory')
    for name, item in files.items():
        relative_path(name)
        if name in external and dependencies['objects'].get(item['sha256']) != {
                'bytes': item['bytes'], 'source': external[name]}:
            raise Invalid('A referenced result input is missing from its verified copy')
    expected = {name: item for name, item in files.items() if name not in external}
    expected[MANIFEST] = row
    if (inventory['files'] != expected or len(files) != receipt['complete_files']
            or len(external) != receipt['referenced_files']
            or sum(item['bytes'] for item in files.values()) != receipt['complete_logical_bytes']
            or sum(files[name]['bytes'] for name in external) != receipt['referenced_logical_bytes']
            or sum(item['bytes'] for name, item in files.items() if name not in external) != receipt['stored_logical_bytes']):
        raise Invalid('Transferred result evidence has incomplete or changed coverage')
    return {**verified, 'schema': 'avb.referenced-evidence-verification.v1',
        'reconstruction_sha256': receipt['reconstruction_sha256'],
        'dependencies_sha256': digest(dependencies), 'verified_complete_files': len(files),
        'verified_reference_files': len(external), 'all_original_bytes_accounted': True,
        'self_contained': False}
